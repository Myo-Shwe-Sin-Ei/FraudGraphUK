#!/usr/bin/env python3
"""
New in the third build (12 Sep 2026). Layer 1 of the master table: one row per in-scope company,
holding what that company FILED and how much of it there is.

THE FOUR LAYERS, and why they are separate files rather than one.

  1. paperwork    what the company filed, and counts of its officers, owners and statements.
                  Built here, from the tables on disk, before anything else exists.
  2. structure    who it stands next to: address occupancy, officer and owner degree, chain
                  depth, the control stamps. Needs the graph (step 7).
  3. rules        which of the four red flags it tripped. Needs Neo4j (step 8); `run_rules.py`
                  already writes it as `out/rules/red_flag_count.parquet`.
  4. answer key   whether it is planted and which typology it carries. EXISTS ALREADY, in
                  `data/scope/answer_key.parquet`, and STAYS THERE.

Layer 4 is the answer sheet. If it sat in the same file as the features, anything reading that
file would see the labels while still deciding what to flag, and the evaluation would stop
meaning anything. So this table carries NO synthetic marker and no typology. Join the key on at
scoring, and not before.

TWO OTHER THINGS THIS TABLE IS NOT.

It is not an input to any arm. The rules read the graph, TransE reads the triples, OWL2Vec* reads
the corpus. A flat table of aggregated structure would let a classifier see quantities no arm can
reach, and ranking companies from it would be a fourth arm nobody designed or reported. It exists
to be looked at, and to give the checks ONE definition of what a company looks like: the leak
check, the audit and the structural probes each built their own, and that is how the artefacts of
11 and 12 September stayed hidden, with one instrument computing an officer nationality share that
the other did not have.

It carries no person's name. Officer and owner attributes appear only as counts and shares, which
is what section 3.8 of the report allows: real personal data is processed at scale and reported
only in aggregate.

Layers 2 and 3 attach automatically when the files they need exist, so the same command works
before and after the graph is built. What was attached is printed and recorded in master.json.

Usage:
    python scripts/build_master.py                 # every layer that is available
    python scripts/build_master.py --excel         # also writes .xlsx (50,000 rows, fits a sheet)
    python scripts/build_master.py --layer1-only   # the paperwork alone
"""
import argparse
import sys
from pathlib import Path

import pandas as pd
import pyarrow.dataset as pds

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inject_plants import sic_section, status_band                      # noqa: E402
from paths import PROC, SCOPE                                           # noqa: E402

COMPANY_COLS = ["company_number", "name_raw", "category", "status", "incorporation_date",
                "accounts_account_category", "sic1", "sic2", "previous_names", "reg_country",
                "country_of_origin", "post_town", "postcode_norm", "reg_address_address_line2"]
PSC_COLS = ["company_number", "psc_type", "natures_of_control", "ownership_band", "nationality",
            "country_of_residence", "dob_year", "notified_on", "ceased_on"]
OFF_COLS = ["company_number", "officer_role", "is_corporate", "nationality",
            "country_of_residence", "dob_year", "appointed_on", "resigned_on"]

# Every column this table may hold. Asserted before writing, so a person's name cannot arrive by
# accident through a widened read somewhere upstream.
FORBIDDEN = ("officer_name", "person_name", "owner_name", "psc_name", "name_norm")


def scoped():
    return {ln.strip() for ln in
            (SCOPE / "scoped_company_numbers.txt").read_text().splitlines() if ln.strip()}


def stream(table, cols, keep):
    parts = []
    for b in pds.dataset(str(PROC / table)).to_batches(columns=cols, batch_size=500_000):
        d = b.to_pandas()
        d["company_number"] = d.company_number.astype(str)
        d = d[d.company_number.isin(keep)]
        if len(d):
            parts.append(d)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=cols)


def blank(s):
    return s.fillna("").astype(str).str.strip() == ""



def attach_layer2(out):
    """Who the company stands next to, read from the ONE model both writers share.

    Deliberately from `graph_model.pkl` and not re-derived from the filings. The project
    guarantees that the property graph and the ontology agree because both writers take every
    keying decision from one module; a table built independently from the parquet files would be a
    third source of truth with no such guarantee, and it would drift from the two that are checked.
    """
    import pickle
    from collections import Counter, defaultdict
    path = SCOPE / "graph_model.pkl"
    if not path.exists():
        print("  layer 2 skipped: %s does not exist yet (step 7)" % path.name)
        return out, False
    print("  layer 2: reading the shared graph model (93 MB)...")
    with open(path, "rb") as fh:
        m = pickle.load(fh)

    addr_occ = Counter(e["to"] for e in m.edges["REGISTERED_AT"])
    by_addr = {e["from"]: e["to"] for e in m.edges["REGISTERED_AT"]}
    off_edges = m.edges["HAS_OFFICER"] + m.edges["HAD_OFFICER"]
    own_edges = m.edges["HAS_BENEFICIAL_OWNER"] + m.edges["HAD_BENEFICIAL_OWNER"]
    off_deg = Counter(e["to"] for e in off_edges)
    own_deg = Counter(e["to"] for e in own_edges)
    by_off, by_own = defaultdict(list), defaultdict(list)
    for e in off_edges:
        by_off[e["from"]].append(e)
    for e in own_edges:
        by_own[e["from"]].append(e)
    nodes = {"Person": m.nodes["Person"], "Organisation": m.nodes["Organisation"],
             "Company": m.nodes["Company"]}
    inc = {e["from"]: e["to"] for e in m.edges["INCORPORATED_IN"]}
    located = Counter(e["to"] for e in m.edges.get("LOCATED_AT", []))

    # Upward company-to-company ownership, which is what rule 2 counts. Cut at 12 hops: a cycle is
    # a structure the design permits and a depth counter must not loop on one.
    parent = {}
    for e in own_edges:
        if e["to_label"] == "Company":
            parent.setdefault(e["from"], e["to"])

    def depth(c):
        seen, d, cur = {c}, 0, c
        while cur in parent and d < 12:
            cur = parent[cur]
            if cur in seen:
                break
            seen.add(cur)
            d += 1
        return d

    rows = []
    for c in out.company_number:
        offs, owns = by_off.get(c, []), by_own.get(c, [])
        own_nodes = [nodes[e["to_label"]].get(e["to"], {}) for e in owns]
        rows.append({
            "company_number": c,
            "address_occupants_in_graph": addr_occ.get(by_addr.get(c), 0),
            "address_icij_neighbours": located.get(by_addr.get(c), 0),
            "officer_edges": len(offs),
            "officers_shared_with_another": sum(1 for e in offs if off_deg[e["to"]] > 1),
            "officer_busiest_degree": max([off_deg[e["to"]] for e in offs], default=0),
            "officer_corporate_edges": sum(1 for e in offs if e["to_label"] == "Organisation"),
            "owner_edges": len(owns),
            "owners_shared_with_another": sum(1 for e in owns if own_deg[e["to"]] > 1),
            "owner_corporate_edges": sum(1 for e in owns if e["to_label"] != "Person"),
            "owner_control_count_max": max([n.get("control_count", 0) or 0
                                            for n in own_nodes], default=0),
            "owner_control_count_current_max": max([n.get("control_count_current", 0) or 0
                                                    for n in own_nodes], default=0),
            "ownership_depth_upward": depth(c),
            "jurisdiction": inc.get(c, ""),
        })
    l2 = pd.DataFrame(rows)
    print("  layer 2: %d columns; mean address occupants %.1f, mean owner stamp %.1f"
          % (l2.shape[1] - 1, l2.address_occupants_in_graph.mean(),
             l2.owner_control_count_max.mean()))
    return out.merge(l2, on="company_number", how="left"), True


def attach_layer3(out):
    """What the rules made of it. `run_rules.py` already writes this per company."""
    path = Path("out") / "rules" / "red_flag_count.parquet"
    if not path.exists():
        path = SCOPE.parent.parent / "out" / "rules" / "red_flag_count.parquet"
    if not path.exists():
        print("  layer 3 skipped: out/rules/red_flag_count.parquet does not exist yet (step 8)")
        return out, False
    rf = pd.read_parquet(path)
    rf = rf.rename(columns={"company": "company_number"})
    rf["company_number"] = rf.company_number.astype(str)
    keep = [c for c in rf.columns if c != "company_number"]
    rf = rf[["company_number"] + keep].add_prefix("")
    out = out.merge(rf, on="company_number", how="left")
    for c in keep:
        if out[c].dtype.kind in "fiu":
            out[c] = out[c].fillna(0)
    print("  layer 3: %d columns from the rules run" % len(keep))
    return out, True


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--excel", action="store_true", help="also write .xlsx")
    ap.add_argument("--layer1-only", action="store_true",
                    help="stop after the paperwork, even if the graph exists")
    args = ap.parse_args()

    keep = scoped()
    print("Layer 1: one row per in-scope company, from the filings alone.")

    # ---- the company row ------------------------------------------------------------------
    real = stream("companies.parquet", COMPANY_COLS, keep)
    synth = pd.read_parquet(SCOPE / "plants_companies.parquet")
    synth = synth.reindex(columns=COMPANY_COLS)
    synth["company_number"] = synth.company_number.astype(str)
    df = pd.concat([real, synth], ignore_index=True)
    print("  %s real + %s synthetic = %s companies" % (f"{len(real):,}", f"{len(synth):,}",
                                                       f"{len(df):,}"))

    inc = pd.to_datetime(df.incorporation_date, format="%d/%m/%Y", errors="coerce")
    out = pd.DataFrame({
        "company_number": df.company_number,
        "company_name": df.name_raw.fillna("").astype(str),
        "category": df.category.fillna("").astype(str),
        "status": df.status.fillna("").astype(str),
        "status_band": df.status.map(status_band),
        "accounts_category": df.accounts_account_category.fillna("").astype(str),
        "sic_primary": df.sic1.fillna("").astype(str),
        "sic_section": df.sic1.map(sic_section),
        "has_second_sic": (~blank(df.sic2)).astype(int),
        "reg_country": df.reg_country.fillna("").astype(str),
        "country_of_origin": df.country_of_origin.fillna("").astype(str),
        "post_town": df.post_town.fillna("").astype(str),
        "postcode": df.postcode_norm.fillna("").astype(str),
        "postcode_area": df.postcode_norm.fillna("").astype(str).str.extract(
            r"^([A-Z]{1,2})", expand=False).fillna(""),
        "has_address_line2": (~blank(df.reg_address_address_line2)).astype(int),
        "has_previous_name": (~blank(df.previous_names)).astype(int),
        "incorporation_date": df.incorporation_date.fillna("").astype(str),
        "incorporation_year": inc.dt.year.astype("Int64"),
        "age_years": (2026 - inc.dt.year).astype("Int64"),
    })

    # ---- officers, as counts and shares only ------------------------------------------------
    off = pd.concat([pd.read_parquet(SCOPE / "officers.parquet", columns=OFF_COLS),
                     pd.read_parquet(SCOPE / "plants_officers.parquet", columns=OFF_COLS)],
                    ignore_index=True)
    off["company_number"] = off.company_number.astype(str)
    off["_res"] = ~blank(off.resigned_on)
    off["_corp"] = off.is_corporate.fillna(False).astype(bool)
    off["_brit"] = off.nationality.fillna("").astype(str).str.strip().str.lower() == "british"
    off["_natblank"] = blank(off.nationality)
    off["_dob"] = off.dob_year.notna()
    off["_dir"] = off.officer_role.fillna("").astype(str).str.strip().str.lower() == "director"
    g = off.groupby("company_number")
    out["officers"] = out.company_number.map(g.size()).fillna(0).astype(int)
    for col, name in (("_res", "officers_resigned_share"), ("_corp", "officers_corporate_share"),
                      ("_brit", "officers_british_share"),
                      ("_natblank", "officers_nationality_blank_share"),
                      ("_dob", "officers_birth_year_share"), ("_dir", "officers_director_share")):
        out[name] = out.company_number.map(g[col].mean()).round(4)
    out["officer_roles_distinct"] = out.company_number.map(
        g.officer_role.nunique()).fillna(0).astype(int)
    dob = off[off._dob].groupby("company_number").dob_year.mean()
    out["officers_mean_birth_year"] = out.company_number.map(dob).round(1)
    first = pd.to_datetime(off.appointed_on, errors="coerce").groupby(off.company_number).min()
    out["first_appointment"] = out.company_number.map(first.dt.date.astype(str))

    # ---- owners --------------------------------------------------------------------------
    psc = pd.concat([stream("psc.parquet", PSC_COLS, keep),
                     pd.read_parquet(SCOPE / "plants_psc.parquet").reindex(columns=PSC_COLS)],
                    ignore_index=True)
    psc["company_number"] = psc.company_number.astype(str)
    psc["_ceased"] = ~blank(psc.ceased_on)
    psc["_corp"] = psc.psc_type.fillna("").astype(str) == "corporate"
    psc["_brit"] = psc.nationality.fillna("").astype(str).str.strip().str.lower() == "british"
    psc["_dob"] = psc.dob_year.notna()
    p = psc.groupby("company_number")
    out["owners"] = out.company_number.map(p.size()).fillna(0).astype(int)
    out["owners_current"] = out.company_number.map(
        psc[~psc._ceased].groupby("company_number").size()).fillna(0).astype(int)
    for col, name in (("_ceased", "owners_ceased_share"), ("_corp", "owners_corporate_share"),
                      ("_brit", "owners_british_share"), ("_dob", "owners_birth_year_share")):
        out[name] = out.company_number.map(p[col].mean()).round(4)
    out["owner_natures_distinct"] = out.company_number.map(
        p.natures_of_control.nunique()).fillna(0).astype(int)

    # ---- statements ----------------------------------------------------------------------
    st = pd.concat([stream("psc_statements.parquet", ["company_number", "statement"], keep),
                    pd.read_parquet(SCOPE / "plants_psc_statements.parquet")], ignore_index=True)
    st["company_number"] = st.company_number.astype(str)
    out["statements"] = out.company_number.map(
        st.groupby("company_number").size()).fillna(0).astype(int)
    no_psc = st[st.statement.astype(str).str.startswith("no-individual")]
    out["declares_no_psc"] = out.company_number.isin(no_psc.company_number).astype(int)

    out["has_no_owner_and_no_statement"] = (
        (out.owners == 0) & (out.statements == 0)).astype(int)

    # ---- the guards ----------------------------------------------------------------------
    assert out.company_number.is_unique, "a company appears twice"
    assert len(out) == len(keep) + len(synth), \
        "expected %d rows, got %d" % (len(keep) + len(synth), len(out))
    bad = [c for c in out.columns if any(f in c for f in FORBIDDEN)]
    assert not bad, "a person-name column reached layer 1: %s" % bad
    for banned in ("kind", "typolog", "synthetic", "twin", "plant", "answer"):
        assert not [c for c in out.columns if banned in c.lower()], \
            "layer 4 leaked into layer 1 through column %r" % banned

    layers = [1]
    n1 = out.shape[1]
    if not args.layer1_only:
        out, got2 = attach_layer2(out)
        if got2:
            layers.append(2)
        out, got3 = attach_layer3(out)
        if got3:
            layers.append(3)

    # The guards run again, because layers 2 and 3 brought columns from elsewhere.
    assert out.company_number.is_unique, "a company appears twice"
    bad = [c for c in out.columns if any(f in c for f in FORBIDDEN)]
    assert not bad, "a person-name column reached the master table: %s" % bad
    for banned in ("kind", "typolog", "synthetic", "twin", "plant", "answer"):
        assert not [c for c in out.columns if banned in c.lower()], \
            "layer 4 leaked into the table through column %r" % banned

    path = SCOPE / "master.parquet"
    out.to_parquet(path, index=False)
    import json as _json
    (SCOPE / "master.json").write_text(_json.dumps(
        {"layers": layers, "rows": len(out), "columns": list(out.columns),
         "layer1_columns": n1,
         "note": ("Layer 4, the answer key, is NOT here. It stays in answer_key.parquet and is "
                  "joined on company_number at scoring only. This table is never an input to an "
                  "arm.")}, indent=2), encoding="utf-8")
    print("  wrote %s: %s rows x %d columns, %.1f MB   layers %s"
          % (path.name, f"{len(out):,}", out.shape[1], path.stat().st_size / 1e6,
             "+".join(map(str, layers))))
    print("  no synthetic marker, no typology, no person's name. Join answer_key.parquet on")
    print("  company_number at scoring, and not before.")

    if args.excel:
        xl = SCOPE / "master.xlsx"
        try:
            out.to_excel(xl, index=False, sheet_name="master")
        except ImportError:
            print("  --excel needs openpyxl: conda install openpyxl. The .parquet is written.")
            return 0
        print("  wrote %s (%.1f MB). Company numbers are TEXT; Excel will show 08209948 as"
              % (xl.name, xl.stat().st_size / 1e6))
        print("  written, but never retype one into a numeric cell -- 34.8%% of them start with 0.")

    print("\n  %-34s %8s %8s" % ("", "mean", "median"))
    for c in ("officers", "owners", "officers_resigned_share", "owners_ceased_share",
              "officers_british_share", "age_years"):
        v = pd.to_numeric(out[c], errors="coerce")
        print("  %-34s %8.2f %8.2f" % (c, v.mean(), v.median()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
