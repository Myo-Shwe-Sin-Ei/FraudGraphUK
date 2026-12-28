#!/usr/bin/env python3
# New in this build (8 Sep 2026, plan step 7). Reads and writes only through scripts/paths.py.
"""
THE ONE GRAPH, built once in memory, that both representations are written from.

Plan step 7 asks for `build_abox.py` and `load_neo4j.py`, rewritten here rather than copied from the
first build. The first build had two builders that each re-derived the graph from the parquet files,
sharing only the identity module; every loading decision -- which rows become edges, how duplicates
collapse, what a node carries -- was made twice, and `verify_equivalence.py` exists because the two
copies drifted more than once. This build makes those decisions ONCE: this module produces a
`GraphModel` (five node tables and nine edge lists, every property already named), `build_abox.py`
serialises it to RDF/XML and `load_neo4j.py` writes it to Neo4j. The two representations therefore
agree by construction, and the equivalence check -- which still counts each artefact independently --
now verifies the two WRITERS rather than two builders.

WHAT IS IN THE GRAPH (draft 3.1.4, 3.3).

  Companies    the 49,500 sampled live companies + the 500 synthetic ones (50,000, all `in_scope`);
               the corporate owners of any of them that resolve to a Companies House number (the
               P2 expansion: minted with number and name, in_scope False) and, one hop further out,
               the corporate owners named in THOSE companies' own filings (minted; their filings are
               not read); and the ICIJ entities of the UK-touching Offshore Leaks subgraph.
  Persons      PSC individuals (keyed on normalised name + birth year), Companies House officers
               (keyed on person_number -- a separate identity space, see ingest_officers.py), ICIJ
               officers and intermediaries.
  Organisations corporate PSC owners with no Companies House number (keyed on normalised name +
               registered country, the identity rule 3 counts on), corporate officers, ICIJ
               corporate officers and intermediaries.
  Addresses    one node per clustered premises (graph_rules.register_address_clusters), keyed on the
               ONE register-wide map both writers and the rules read; occupancy = register-wide company
               count + the synthetic companies placed there. An ICIJ address that resolves onto a
               sampled premises below the hub cap becomes the SAME node (the only cross-layer contact).
               Officers carry no address: the synthetic officers have none (step-7 caution ii), so
               minting real officers' addresses would make every synthetic officer a dead end.
  Jurisdictions one node per index name the jurisdiction map resolves: a company's
               country_of_origin, an Organisation owner's registered country, an ICIJ entity's
               jurisdiction. UNSCORED strings get no node and no edge.

  Edges        hasBeneficialOwner / hadBeneficialOwner split by ceased_on; hasOfficer /
               hadOfficer split by resigned_on; registeredAt; incorporatedIn; the ICIJ relationships
               as graph_rules.ICIJ_REL maps them. One edge per (type, from, to): duplicates are
               merged, never dropped (roles and natures kept, earliest start), so the property graph
               carries exactly the triples the ABox does.

  Stamps       controlCount and controlCountCurrent on every agent that appears as an owner
               in the register or in the synthetic filings: distinct companies controlled, all
               filings and current filings, computed register-wide because in-graph degree reaches
               13 against a register maximum of 2,220. Computed on the GRAPH's own identity keys, so
               the stamp on a node is the count of the node -- and those keys partition owners exactly
               as rules.controller_key does, which is why rules.py predicts the Cypher.

  Held out     ~1,000 edges of real, ordinary sampled companies (500 registeredAt, 500 current
               hasBeneficialOwner), removed from the model BEFORE either writer runs and saved to
               data/scope/heldout_edges.parquet for layer 3's link-prediction check. Never a synthetic
               company, never a company sharing a premises with one.

WHAT IS NOT IN THE GRAPH. Nothing says which company is synthetic: the answer key stays outside
(R34). No secrecy score, no register-wide chain depth, nothing from the dropped sources.

Usage:
    python scripts/build_graph.py                      # full graph -> data/scope/graph_model.pkl
    python scripts/build_graph.py --sample-around 300  # a small graph around one hub host and one
                                                       #   busy officer, no ICIJ, for the streaming test
    python scripts/build_graph.py --dry-run            # build and report; write nothing
"""
import argparse
import datetime as dt
import json
import pickle
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
import pyarrow.dataset as pds

sys.path.insert(0, str(Path(__file__).resolve().parent))
import console_utf8                                                     # noqa: E402
console_utf8.enable()
from paths import PROC, SCOPE, assert_not_shared                        # noqa: E402
from graph_rules import (ch_number, address_key, icij_address_key, h,   # noqa: E402
                         load_register, icij_key, ICIJ_REL, icij_address_property,
                         register_address_clusters, psc_only_company_names, scoped_officers)
from jurisdiction_map import resolve as resolve_jurisdiction            # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent / "cleaning"))
from normalize import looks_corporate                                   # noqa: E402

MODEL_PATH = SCOPE / "graph_model.pkl"
HELDOUT_PATH = SCOPE / "heldout_edges.parquet"
HELDOUT_PER_TYPE = 500          # 500 registeredAt + 500 hasBeneficialOwner ~= 1,000
# Stratified, 9 Sep 2026: the registeredAt half is drawn in two strata of 250 by the ADDRESS's
# register-wide occupancy, at and below rule 1's cut and above it. Under the reconstructibility
# conditions alone, 425 of the 500 hidden address edges fell at factory addresses (an address with a
# second sampled occupant is almost always a big one in a 0.86% sample), so the gate would have tested
# the one-to-many case almost exclusively and cost the hub rule 425 hits. 100 is rules.HUB_OCCUPANCY.
HELDOUT_ADDRESS_STRATA = ((0, 100), (101, None))      # (min, max) occupancy, inclusive; None = open
HELDOUT_PER_STRATUM = HELDOUT_PER_TYPE // len(HELDOUT_ADDRESS_STRATA)
SEED = 42

# The nine edge types, in verify_equivalence.EDGE_PROPS order. Neo4j relationship type -> OWL property.
EDGE_TYPES = {
    "HAS_OFFICER": "hasOfficer", "HAD_OFFICER": "hadOfficer",
    "HAS_BENEFICIAL_OWNER": "hasBeneficialOwner", "HAD_BENEFICIAL_OWNER": "hadBeneficialOwner",
    "REGISTERED_AT": "registeredAt", "LOCATED_AT": "locatedAt", "LINKED_TO": "linkedTo",
    "INTERMEDIARY_FOR": "intermediaryFor", "INCORPORATED_IN": "incorporatedIn",
}
NODE_LABELS = ("Company", "Person", "Organisation", "Address", "Jurisdiction")
KEY_FIELD = {"Company": "number", "Person": "key", "Organisation": "key",
             "Address": "key", "Jurisdiction": "key"}
# The IRI local-name prefix per label. `org_` not `organisation_`: the walker's root_types alias
# table maps organisation -> org_ (full.cfg, OWL2Vec_Standalone.ROOT_TYPE_ALIASES).
IRI_PREFIX = {"Company": "company_", "Person": "person_", "Organisation": "org_",
              "Address": "address_", "Jurisdiction": "jurisdiction_"}


class GraphModel:
    """Five node tables (label -> key -> properties, Neo4j names) and nine edge lists."""

    def __init__(self):
        self.nodes = {lb: {} for lb in NODE_LABELS}
        self.edges = {rel: [] for rel in EDGE_TYPES}
        self.report = {}

    def local_name(self, label, key):
        return IRI_PREFIX[label] + str(key)

    def counts(self):
        return ({lb: len(v) for lb, v in self.nodes.items()},
                {rel: len(v) for rel, v in self.edges.items()})


# --------------------------------------------------------------------------- small helpers

def iso_date(value):
    """'11/09/2012', '2012-09-11' or '17-OCT-2006' -> '2012-09-11'; anything else -> ''."""
    s = str(value or "").strip()
    if not s:
        return ""
    for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%d-%b-%Y", "%d-%B-%Y"):
        try:
            return dt.datetime.strptime(s, fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return ""


def year_of(value):
    """A birth year as int, or None. psc.parquet holds doubles (1975.0 / NaN), officers a nullable
    Int64 whose missing value is pandas.NA, which is not falsy and cannot be tested with `or`."""
    if value is None or pd.isna(value):
        return None
    s = str(value).strip()
    if s in ("", "nan", "<NA>", "None"):
        return None
    try:
        y = int(float(s))
    except ValueError:
        return None
    return y if 1000 <= y <= 2100 else None


def person_key(name_norm, dob):
    """PSC individual identity: normalised name + birth year; missing year is its own value."""
    return h(f"{name_norm}|{dob if dob is not None else ''}")


def org_key(name_norm, reg_country):
    """Corporate owner with no Companies House number: name + registered country."""
    return h(f"{name_norm}|{str(reg_country or '').strip().upper()}")


def _stream(parquet, columns, keep=None, key="company_number"):
    out = []
    for batch in pds.dataset(str(parquet)).to_batches(columns=columns, batch_size=500_000):
        df = batch.to_pandas()
        if keep is not None:
            df = df[df[key].isin(keep)]
        if len(df):
            out.append(df)
    df = pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=columns)
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].fillna("")
    return df


def _is_current(value):
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return True
    return str(value).strip() in ("", "nan", "NaT", "None")


def fallback_label(label, key):
    """An individual is never unlabelled. Deterministic, from the source id, never bare digits.

    A Companies House company's key IS its number, so the fallback for one uses the hash of the
    number rather than the number: the label reaches the walker's literal channel, and the whole
    point is that the number never does. Fires on no Companies House company today (every register
    row has a name); ICIJ's nameless nodes get their ICIJ id.
    """
    k = str(key)
    if k.startswith("icij_"):
        return {"Company": "ICIJ ENTITY", "Person": "ICIJ OFFICER", "Organisation": "ICIJ ORGANISATION",
                "Address": "ICIJ ADDRESS"}.get(label, "ICIJ NODE") + " " + k[5:]
    if label == "Company":
        return "COMPANY " + h(k)
    return label.upper() + " " + k


# --------------------------------------------------------------------------- the build

def build(scope_real=None, scope_synthetic=None, icij=True, heldout=True, rng_seed=SEED, log=print):
    """Build the model. Returns (model, heldout_frame)."""
    m = GraphModel()
    nodes, edges = m.nodes, m.edges

    # ---- 1. the register and the scope ---------------------------------------------------------
    register = set(pd.read_parquet(PROC / "companies.parquet", columns=["company_number"])
                   .company_number.astype(str))
    load_register(register)
    if scope_real is None:
        scope_real = {ln.strip() for ln in (SCOPE / "scoped_company_numbers.txt").read_text().splitlines()
                      if ln.strip()}
    plants_co = pd.read_parquet(SCOPE / "plants_companies.parquet")
    for c in plants_co.columns:
        if plants_co[c].dtype == object:
            plants_co[c] = plants_co[c].fillna("")
    if scope_synthetic is None:
        scope_synthetic = set(plants_co.company_number.astype(str))
    else:
        plants_co = plants_co[plants_co.company_number.isin(scope_synthetic)]
    scope = set(scope_real) | set(scope_synthetic)
    if scope_real & register != set(scope_real):
        raise SystemExit("%d sampled companies are not in the register" % len(scope_real - register))
    if scope_synthetic & register:
        raise SystemExit("R18 violated: a synthetic number collides with the register")
    log(f"Scope: {len(scope_real):,} sampled + {len(scope_synthetic):,} synthetic = {len(scope):,} companies")

    # ---- 2. addresses: ONE register-wide cluster map, occupancy + the synthetic occupants ----------
    log("Clustering addresses register-wide (one map for keys and occupancy, ~2 min)...")
    clusters, occupancy, merged, biggest, skipped = register_address_clusters(PROC)
    log(f"  {merged:,} line variants merged (largest cluster {biggest}); {len(occupancy):,} distinct "
        f"addresses; busiest {max(occupancy.values()):,}; {len(skipped)} postcode(s) keyed exactly")
    occupancy = dict(occupancy)
    synthetic_keys = Counter()
    for r in plants_co.itertuples(index=False):
        k, _ = address_key(clusters, r.address_line1_norm, r.postcode_norm)
        if k:
            synthetic_keys[k] += 1
    for k, n in synthetic_keys.items():
        occupancy[k] = occupancy.get(k, 0) + n

    def ensure_address(key, text, postcode, source=None):
        k = h(key)
        if k not in nodes["Address"]:
            row = {"key": k, "postcode": postcode,
                   "address_text": ", ".join(x for x in (text, postcode) if x),
                   "occupancy": int(occupancy.get(key, 0))}
            if source:
                row["source"] = source
            nodes["Address"][k] = row
        return k

    def ensure_jurisdiction(raw):
        res = resolve_jurisdiction(raw)
        if res.name is None:
            return None
        k = h(res.name.upper())
        nodes["Jurisdiction"].setdefault(k, {"key": k, "name": res.name})
        return k

    # ---- 3. the 50,000 companies, full record ----------------------------------------------------
    cols = ["company_number", "name_raw", "name_norm", "status", "incorporation_date", "sic_codes",
            "country_of_origin", "address_line1_norm", "postcode_norm"]
    comp = pd.concat([_stream(PROC / "companies.parquet", cols, scope_real), plants_co[cols]],
                     ignore_index=True)
    comp["company_number"] = comp.company_number.astype(str)
    unscored_company = 0
    for r in comp.itertuples(index=False):
        nodes["Company"][r.company_number] = {
            "number": r.company_number, "name": r.name_raw, "name_norm": r.name_norm,
            "status": r.status, "incorporation_date": iso_date(r.incorporation_date),
            "sic_codes": r.sic_codes, "in_register": True, "in_scope": True}
        key, text = address_key(clusters, r.address_line1_norm, r.postcode_norm)
        if key:
            edges["REGISTERED_AT"].append({"from_label": "Company", "from": r.company_number,
                                           "to_label": "Address", "to": ensure_address(key, text, r.postcode_norm)})
        if r.country_of_origin:
            jk = ensure_jurisdiction(r.country_of_origin)
            if jk:
                edges["INCORPORATED_IN"].append({"from_label": "Company", "from": r.company_number,
                                                 "to_label": "Jurisdiction", "to": jk})
            else:
                unscored_company += 1
    log(f"Companies: {len(comp):,} with full records; {unscored_company:,} carry a jurisdiction the map "
        f"leaves UNSCORED (no node, no edge)")

    # ---- 4. ownership: the scope's filings, then the P2 expansion ----------------------
    psc_cols = ["company_number", "psc_type", "name_raw", "name_norm", "natures_of_control",
                "ownership_band", "reg_number", "reg_country", "nationality", "dob_year",
                "notified_on", "ceased_on"]
    plants_psc = pd.read_parquet(SCOPE / "plants_psc.parquet", columns=psc_cols)
    plants_psc = plants_psc[plants_psc.company_number.astype(str).isin(scope_synthetic)]
    psc_scope = pd.concat([_stream(PROC / "psc.parquet", psc_cols, scope_real), plants_psc],
                          ignore_index=True)
    for c in psc_scope.columns:
        if psc_scope[c].dtype == object:
            psc_scope[c] = psc_scope[c].fillna("")
    psc_scope["company_number"] = psc_scope.company_number.astype(str)
    corporate = psc_scope[psc_scope.psc_type == "corporate"]
    owners = {n for n in corporate.reg_number.map(ch_number).dropna()} - scope
    log(f"Ownership filings on the scope: {len(psc_scope):,} rows; {len(owners):,} corporate owners "
        f"outside the scope enter the graph and their own filings are read (P2)")
    psc_owners = _stream(PROC / "psc.parquet", psc_cols, owners) if owners else psc_scope.iloc[0:0]
    psc_owners["company_number"] = psc_owners.company_number.astype(str)
    grand = ({n for n in psc_owners[psc_owners.psc_type == "corporate"].reg_number.map(ch_number).dropna()}
             - scope - owners)
    log(f"  their filings: {len(psc_owners):,} rows naming {len(grand):,} further companies, minted "
        f"but not read (one hop further out and no more)")

    # Companies minted from a filing: number, name, whether the live register knows them. No address,
    # SIC, status or date -- the expansion buys chain visibility at ~2,200 nodes, not a second scope.
    names_live = _stream(PROC / "companies.parquet", ["company_number", "name_raw", "name_norm"],
                         (owners | grand) & register)
    live_name = dict(zip(names_live.company_number.astype(str), zip(names_live.name_raw, names_live.name_norm)))
    dissolved = (owners | grand) - register
    psc_names = psc_only_company_names(PROC, dissolved) if dissolved else {}

    def ensure_expansion_company(num, filed_name=""):
        if num in nodes["Company"]:
            return
        nm, nn = live_name.get(num, (psc_names.get(num, "") or filed_name, ""))
        nodes["Company"][num] = {"number": num, "name": nm, "name_norm": nn, "status": "",
                                 "incorporation_date": "", "sic_codes": "",
                                 "in_register": num in register, "in_scope": False}

    def owner_target(r):
        """(label, key) for one PSC row's owner, minting the node; None to skip the row."""
        if r.psc_type == "individual":
            if not r.name_norm:
                return None
            dob = year_of(r.dob_year)
            k = person_key(r.name_norm, dob)
            nodes["Person"].setdefault(k, {"key": k, "name": r.name_raw, "name_norm": r.name_norm,
                                           "nationality": r.nationality, "dob_year": dob, "source": "psc"})
            return "Person", k
        num = ch_number(r.reg_number) if r.psc_type == "corporate" else None
        if num:
            ensure_expansion_company(num, r.name_raw)
            return "Company", num
        if not r.name_norm:
            return None
        k = org_key(r.name_norm, r.reg_country)
        if k not in nodes["Organisation"]:
            nodes["Organisation"][k] = {"key": k, "name": r.name_raw, "name_norm": r.name_norm, "source": "psc"}
            if r.reg_country:
                jk = ensure_jurisdiction(r.reg_country)
                if jk:
                    edges["INCORPORATED_IN"].append({"from_label": "Organisation", "from": k,
                                                     "to_label": "Jurisdiction", "to": jk})
        return "Organisation", k

    skipped_rows = 0
    for frame in (psc_scope, psc_owners):
        for r in frame.itertuples(index=False):
            t = owner_target(r)
            if t is None:
                skipped_rows += 1
                continue
            rel = "HAS_BENEFICIAL_OWNER" if _is_current(r.ceased_on) else "HAD_BENEFICIAL_OWNER"
            edges[rel].append({"from_label": "Company", "from": r.company_number,
                               "to_label": t[0], "to": t[1],
                               "natures_of_control": r.natures_of_control, "ownership_band": r.ownership_band,
                               "notified_on": r.notified_on, "ceased_on": r.ceased_on})
    for num in sorted(grand):
        ensure_expansion_company(num)
    log(f"  {skipped_rows:,} filings skipped (no usable owner name)")

    # ---- 5. statements (a company property, not a flag) -------------------------------------
    plants_st = pd.read_parquet(SCOPE / "plants_psc_statements.parquet")
    plants_st = plants_st[plants_st.company_number.astype(str).isin(scope_synthetic)]
    st = pd.concat([_stream(PROC / "psc_statements.parquet", ["company_number", "statement"], scope_real),
                    plants_st], ignore_index=True)
    st["company_number"] = st.company_number.astype(str)
    for num, grp in st.groupby("company_number"):
        if num in nodes["Company"]:
            nodes["Company"][num]["psc_statement"] = ";".join(sorted({s for s in grp.statement if s}))

    # ---- 6. officers (no addresses; see the module docstring) -----------------------------------
    off = scoped_officers(SCOPE / "officers.parquet", scope_real)
    if off is None:
        raise SystemExit("data/scope/officers.parquet is missing: run ingest_officers.py first")
    poff = pd.read_parquet(SCOPE / "plants_officers.parquet")
    poff = poff[poff.company_number.astype(str).isin(scope_synthetic)]
    for c in poff.columns:
        if poff[c].dtype == object:
            poff[c] = poff[c].fillna("")
    off = pd.concat([off, poff[off.columns]], ignore_index=True)
    off["company_number"] = off.company_number.astype(str)
    for r in off.itertuples(index=False):
        k = str(r.officer_key or "")
        if not k or r.company_number not in nodes["Company"]:
            continue
        if bool(r.is_corporate):
            nodes["Organisation"].setdefault(k, {"key": k, "name": r.name_raw, "name_norm": r.name_norm,
                                                 "source": "ch_officer"})
            lbl = "Organisation"
        else:
            nodes["Person"].setdefault(k, {"key": k, "name": r.name_raw, "name_norm": r.name_norm,
                                           "nationality": r.nationality, "dob_year": year_of(r.dob_year),
                                           "source": "ch_officer"})
            lbl = "Person"
        rel = "HAS_OFFICER" if _is_current(r.resigned_on) else "HAD_OFFICER"
        edges[rel].append({"from_label": "Company", "from": r.company_number, "to_label": lbl, "to": k,
                           "role": r.officer_role, "appointed_on": r.appointed_on, "resigned_on": r.resigned_on})
    log(f"Officers: {len(off):,} appointments over {off.company_number.nunique():,} companies")

    # ---- 7. the controller stamps, register-wide on the graph's own keys ----------------
    log("Stamping controlCount / controlCountCurrent from the whole PSC file (~3 min)...")
    wanted = {lb + "|" + k for lb in ("Person", "Organisation", "Company") for k in nodes[lb]}
    plants_psc = pd.read_parquet(SCOPE / "plants_psc.parquet")
    stamp_all, stamp_cur = _control_counts(wanted, plants_psc[psc_cols])
    stamped = 0
    for (lbl, k), n in stamp_all.items():
        node = nodes[lbl].get(k)
        if node is not None:
            node["control_count"] = int(n)
            node["control_count_current"] = int(stamp_cur.get((lbl, k), 0))
            stamped += 1

    # 12 Sep 2026. The stamp above is DERIVED from the graph, and for a synthetic owner it
    # derives 1, because a synthetic owner can only ever own synthetic companies. A real company's
    # busiest owner carries 10.3, because most of the companies that owner controls sit outside
    # the 49,500 sample and the register still counts them. On that feature alone the twins
    # separated from matched real companies at 0.22, and it was the largest contributor to the
    # 0.927 structural probe after the address.
    #
    # The injector therefore draws a register-realistic value and carries it on the ownership row,
    # truncated below rule 3's cut so a twin cannot trip the rule by chance. It is ASSERTED rather
    # than derived, and the draft says so: the real stamp also counts companies this graph cannot
    # see, which is exactly why the derived one is wrong here. `max`, not assignment, so a
    # designed controller keeps the count its typology gives it -- the flagship files 101 and must
    # stay at 101.
    supplied = 0
    if "control_count" in plants_psc.columns:
        for r in plants_psc.itertuples():
            v = r.control_count
            if r.psc_type != "individual" or v is None or v != v or not v:
                continue
            node = nodes["Person"].get(person_key(str(r.name_norm or ""), year_of(r.dob_year)))
            if node is None:
                continue
            cur = r.control_count_current
            cur = 0 if (cur is None or cur != cur) else int(cur)
            if int(v) > node.get("control_count", 0):
                node["control_count"] = int(v)
                node["control_count_current"] = max(cur, node.get("control_count_current", 0))
                supplied += 1
    log(f"  {supplied:,} synthetic owners carry a stamped count, not a derived one")
    log(f"  {stamped:,} agents in the graph carry the stamp; busiest {max(stamp_all.values()):,}")

    # ---- 8. the ICIJ layer ------------------------------------------------------------------------
    if icij:
        _icij_layer(m, clusters, occupancy, ensure_address, ensure_jurisdiction, log)

    # ---- 9. one edge per (type, from, to), and every endpoint a node ------------------------------
    _collapse(m, log)
    _assert_endpoints(m)

    # ---- 10. hold out ~1,000 edges of ordinary real companies (layer 3) ------------------------------
    held = None
    if heldout:
        held = _hold_out(m, scope_real, synthetic_keys, random.Random(rng_seed), log)

    n, e = m.counts()
    m.report = {"scope_real": len(scope_real), "scope_synthetic": len(scope_synthetic),
                "expansion_owners": len(owners), "expansion_grand": len(grand), "nodes": n, "edges": e,
                "heldout": 0 if held is None else len(held), "icij": bool(icij),
                "built": dt.datetime.now().strftime("%Y-%m-%d %H:%M")}
    return m, held


def _control_counts(wanted, plants_psc):
    """(label, key) -> distinct companies controlled, all filings and current only, register + plants.

    Only keys that are nodes in the graph are kept (`wanted`, as 'label|key'), which is a filter on
    the OWNER and not on the company: every company an owner controls register-wide still counts,
    so the stamp is register-wide while the pass holds thousands of owners rather than millions.
    """
    pairs_all, pairs_cur = [], []
    frames = pds.dataset(str(PROC / "psc.parquet")).to_batches(
        columns=["company_number", "psc_type", "name_norm", "dob_year", "reg_number", "reg_country", "ceased_on"],
        batch_size=1_000_000)

    def keyed(d):
        d = d.copy()
        for c in ("name_norm", "reg_number", "reg_country", "ceased_on"):
            d[c] = d[c].fillna("").astype(str)
        ind = d.psc_type == "individual"
        # year_of is applied VALUE BY VALUE, never via Series.map: a mapped float column comes back as
        # float64 (1949.0), and the key would then differ from the node's ('1949') -- found on the
        # first dry run, when 0 of 147 owner keys matched.
        lbl = pd.Series("Organisation", index=d.index, dtype=object)
        key = pd.Series("", index=d.index, dtype=object)
        lbl[ind] = "Person"
        key[ind] = [person_key(n, year_of(y)) for n, y in zip(d.name_norm[ind], d.dob_year[ind])]
        corp = d.psc_type == "corporate"
        resolved = d.reg_number.where(corp, "").map(lambda v: ch_number(v) if v else None)
        is_co = resolved.notna()
        lbl[is_co] = "Company"
        key[is_co] = resolved[is_co]
        rest = ~ind & ~is_co
        key[rest] = [org_key(n, c) for n, c in zip(d.name_norm[rest], d.reg_country[rest])]
        out = pd.DataFrame({"lbl": lbl, "key": key, "company_number": d.company_number.astype(str),
                            "current": d.ceased_on.map(_is_current)})
        return out[(out.key != "") & (out.lbl + "|" + out.key).isin(wanted)]

    for b in frames:
        d = keyed(b.to_pandas())
        pairs_all.append(d[["lbl", "key", "company_number"]].drop_duplicates())
        pairs_cur.append(d[d.current][["lbl", "key", "company_number"]].drop_duplicates())
    d = keyed(plants_psc)
    pairs_all.append(d[["lbl", "key", "company_number"]].drop_duplicates())
    pairs_cur.append(d[d.current][["lbl", "key", "company_number"]].drop_duplicates())

    def count(parts):
        p = pd.concat(parts, ignore_index=True).drop_duplicates()
        s = p.groupby(["lbl", "key"]).company_number.size()
        return {(l, k): int(n) for (l, k), n in s.items()}
    return count(pairs_all), count(pairs_cur)


def _icij_layer(m, clusters, occupancy, ensure_address, ensure_jurisdiction, log):
    """The UK-touching Offshore Leaks subgraph, keyed icij_<node_id>, meeting the register only by
    co-location at a shared premises (graph_rules.icij_address_key)."""
    nodes, edges = m.nodes, m.edges
    f = lambda n: pd.read_parquet(PROC / f"icij_{n}.parquet").fillna("")   # noqa: E731
    ent, off, inter, addr, rels = f("entities"), f("officers"), f("intermediaries"), f("addresses"), f("relationships")
    where = {}
    ent_ids = set(ent.node_id)
    unscored = 0
    for r in ent.itertuples(index=False):
        k = icij_key(r.node_id)
        where[r.node_id] = ("Company", k)
        nodes["Company"][k] = {"number": k, "name": r.name_raw, "name_norm": r.name_norm, "status": r.status,
                               "incorporation_date": iso_date(r.incorporation_date), "sic_codes": "",
                               "in_register": False, "in_scope": False, "source": "icij"}
        if r.jurisdiction_description:
            jk = ensure_jurisdiction(r.jurisdiction_description)
            if jk:
                edges["INCORPORATED_IN"].append({"from_label": "Company", "from": k, "to_label": "Jurisdiction",
                                                 "to": jk, "source": "icij"})
            else:
                unscored += 1
    for r in off.itertuples(index=False):
        k = icij_key(r.node_id)
        lbl = "Organisation" if bool(r.is_corporate) else "Person"
        where[r.node_id] = (lbl, k)
        row = {"key": k, "name": r.name_raw, "name_norm": r.name_norm, "source": "icij_officer"}
        if lbl == "Person":
            row.update({"nationality": "", "dob_year": None})
        nodes[lbl].setdefault(k, row)
    for r in inter.itertuples(index=False):
        k = icij_key(r.node_id)
        lbl = "Organisation" if looks_corporate(r.name_norm or r.name_raw) else "Person"
        where[r.node_id] = (lbl, k)
        row = {"key": k, "name": r.name_raw, "name_norm": r.name_norm, "source": "icij_intermediary"}
        if lbl == "Person":
            row.update({"nationality": "", "dob_year": None})
        nodes[lbl].setdefault(k, row)
    n_merged = 0
    for r in addr.itertuples(index=False):
        key, text, merged_ch = icij_address_key(clusters, occupancy, r.node_id, r.address, r.postcode_norm)
        if merged_ch:
            k = ensure_address(key, text, r.postcode_norm)      # the SAME node as the register's
            n_merged += 1
        else:
            k = key                                              # unhashed icij_<id>, as always
            nodes["Address"].setdefault(k, {"key": k, "postcode": r.postcode_norm,
                                            "address_text": str(r.address) or k,
                                            "occupancy": 0, "source": "icij"})
        where[r.node_id] = ("Address", k)
    skipped = 0
    for r in rels.itertuples(index=False):
        a, b = where.get(r.node_id_start), where.get(r.node_id_end)
        if a is None or b is None:
            skipped += 1
            continue
        if r.rel_type == "registered_address":
            prop = icij_address_property(r.node_id_start in ent_ids)
            src, dst = a, b
        else:
            spec = ICIJ_REL.get(r.rel_type)
            if spec is None:
                skipped += 1
                continue
            prop, reverse = spec
            src, dst = (b, a) if reverse else (a, b)
        rel = {v: k for k, v in EDGE_TYPES.items()}[prop]
        edges[rel].append({"from_label": src[0], "from": src[1], "to_label": dst[0], "to": dst[1],
                           "source": "icij", "status": r.status, "start_date": r.start_date,
                           "end_date": r.end_date})
    log(f"ICIJ: {len(ent):,} entities, {len(off):,} officers, {len(inter):,} intermediaries, {len(addr):,} "
        f"addresses ({n_merged:,} merged onto a Companies House premises -- the cross-layer link); "
        f"{len(rels) - skipped:,} edges, {skipped:,} skipped (endpoint not ingested); "
        f"{unscored:,} entity jurisdictions UNSCORED")


def _assert_endpoints(m):
    """Every edge endpoint must be a node, or the writers drop the edge SILENTLY and agree with each
    other: found on the pipeline rehearsal of 8 Sep, when a sample scope took every synthetic filing
    and 379 ownership edges hung from companies that were not nodes -- the ABox writer never emitted
    them and Neo4j's MATCH found nothing, and only the loader's re-count noticed."""
    bad = Counter()
    for rel, rows in m.edges.items():
        for e in rows:
            if e["from"] not in m.nodes[e["from_label"]] or e["to"] not in m.nodes[e["to_label"]]:
                bad[rel] += 1
    if bad:
        raise SystemExit("edges with an endpoint that is not a node: %s" % dict(bad))


def _collapse(m, log):
    """One edge per (type, from, to). Duplicates are MERGED: roles and natures unioned, earliest start.
    rdflib would collapse them silently as a set; Neo4j MERGE would keep whichever was written last."""
    merge_fields = {"HAS_BENEFICIAL_OWNER": ("natures_of_control", "ownership_band"),
                    "HAD_BENEFICIAL_OWNER": ("natures_of_control", "ownership_band"),
                    "HAS_OFFICER": ("role",), "HAD_OFFICER": ("role",)}
    start_field = {"HAS_BENEFICIAL_OWNER": "notified_on", "HAD_BENEFICIAL_OWNER": "notified_on",
                   "HAS_OFFICER": "appointed_on", "HAD_OFFICER": "appointed_on"}
    for rel, rows in m.edges.items():
        best = {}
        for r in rows:
            k = (r["from_label"], r["from"], r["to_label"], r["to"])
            keep = best.get(k)
            if keep is None:
                best[k] = dict(r)
                continue
            for f in merge_fields.get(rel, ()):
                vals = {v for v in (keep.get(f, ""), r.get(f, "")) if v}
                keep[f] = ";".join(sorted(vals))
            sf = start_field.get(rel)
            if sf:
                vals = [v for v in (keep.get(sf, ""), r.get(sf, "")) if v]
                keep[sf] = min(vals) if vals else ""
        if len(best) != len(rows):
            log(f"  {rel}: {len(rows) - len(best):,} duplicate rows merged; {len(best):,} edges")
        m.edges[rel] = list(best.values())


def _hold_out(m, scope_real, synthetic_keys, rng, log):
    """Remove HELDOUT_PER_TYPE registeredAt and current-ownership edges of ordinary real companies.

    9 Sep 2026: a hidden edge must be RECONSTRUCTIBLE in principle, or the layer-3 gate measures
    the sample rather than the vectors. Two conditions, both measured on the first draw and both
    violated by it, and a stratification measured on the second (see HELDOUT_ADDRESS_STRATA):
    (1) every endpoint keeps at least one other edge after ALL the removals -- the
    first draw left 449 owners and 333 addresses with no edge at all, so 782 of the 1,000 targets had
    no TransE entity and no structure for the walk; (2) the pair is not still joined by any other
    edge in either direction -- 11 hidden current-ownership pairs were still joined by the ceased
    edge of the same owner, which makes them easy rather than hidden, and the first run of this code
    found a reciprocal pair (A owns B, B owns A) joined by the SAME relation. Edges are drawn one at a time
    from a shuffled candidate list under a live degree count, so the conditions hold for the SET, not
    only per edge. Everything else is as before: ordinary real companies only, never a synthetic
    company or a company at a synthetic address, seeded.
    """
    synthetic_addr = {h(k) for k in synthetic_keys}
    at_synthetic_addr = {e["from"] for e in m.edges["REGISTERED_AT"] if e["to"] in synthetic_addr}
    ordinary = set(scope_real) - at_synthetic_addr

    degree = Counter()
    joined = Counter()                             # unordered pair -> number of edges joining it
    for rel, lst in m.edges.items():
        for e in lst:
            a, b = (e["from_label"], e["from"]), (e["to_label"], e["to"])
            degree[a] += 1
            degree[b] += 1
            joined[frozenset((a, b))] += 1

    def stratum_of(rel, e):
        # registeredAt is stratified by the address's register-wide occupancy; ownership is one stratum
        if rel != "REGISTERED_AT":
            return 0
        occ = int(m.nodes["Address"][e["to"]].get("occupancy", 0))
        for si, (lo, hi) in enumerate(HELDOUT_ADDRESS_STRATA):
            if occ >= lo and (hi is None or occ <= hi):
                return si
        raise SystemExit("occupancy %d falls in no stratum" % occ)

    picked, rejected, per_stratum = [], Counter(), {}
    for rel in ("REGISTERED_AT", "HAS_BENEFICIAL_OWNER"):
        quota = ([HELDOUT_PER_STRATUM] * len(HELDOUT_ADDRESS_STRATA) if rel == "REGISTERED_AT"
                 else [HELDOUT_PER_TYPE])
        cand = [i for i, e in enumerate(m.edges[rel])
                if e["from_label"] == "Company" and e["from"] in ordinary and not e.get("source")]
        rng.shuffle(cand)
        chosen, filled = set(), [0] * len(quota)
        for i in cand:
            if filled == quota:
                break
            e = m.edges[rel][i]
            si = stratum_of(rel, e)
            if filled[si] == quota[si]:
                continue
            a, b = (e["from_label"], e["from"]), (e["to_label"], e["to"])
            if degree[a] < 2 or degree[b] < 2:
                rejected["endpoint would be isolated"] += 1
                continue
            if joined[frozenset((a, b))] != 1:
                rejected["pair joined by another edge"] += 1
                continue
            chosen.add(i)
            filled[si] += 1
            degree[a] -= 1
            degree[b] -= 1
            joined[frozenset((a, b))] -= 1
        if filled != quota:
            raise SystemExit("%s: hold-out strata filled %s of %s under the conditions" % (rel, filled, quota))
        per_stratum[rel] = filled
        for i in sorted(chosen):
            e = m.edges[rel][i]
            picked.append({"rel": rel, "property": EDGE_TYPES[rel], "from_label": e["from_label"], "from": e["from"],
                           "to_label": e["to_label"], "to": e["to"],
                           "from_iri": m.local_name(e["from_label"], e["from"]),
                           "to_iri": m.local_name(e["to_label"], e["to"])})
        m.edges[rel] = [e for i, e in enumerate(m.edges[rel]) if i not in chosen]

    # the conditions, re-measured on the model AFTER removal rather than trusted from the loop
    after = Counter()
    joined_after = defaultdict(set)
    for rel, lst in m.edges.items():
        for e in lst:
            a, b = (e["from_label"], e["from"]), (e["to_label"], e["to"])
            after[a] += 1
            after[b] += 1
            joined_after[frozenset((a, b))].add(rel + ("" if a == (e["from_label"], e["from"]) else "^-1"))
    for r in picked:
        a, b = (r["from_label"], r["from"]), (r["to_label"], r["to"])
        if after[a] == 0 or after[b] == 0:
            raise SystemExit("a held-out edge left %s or %s with no edge" % (a, b))
        if joined_after[frozenset((a, b))]:
            raise SystemExit("held-out pair %s-%s is still joined by %s" % (a, b, joined_after[frozenset((a, b))]))
    held = pd.DataFrame(picked)
    log(f"Held out {len(held):,} edges of ordinary real companies for layer 3 "
        f"({(held.rel == 'REGISTERED_AT').sum()} registeredAt, {(held.rel == 'HAS_BENEFICIAL_OWNER').sum()} "
        f"hasBeneficialOwner); absent from BOTH representations by construction; every endpoint keeps "
        f"another edge and no pair stays joined; registeredAt stratified by address occupancy "
        f"{HELDOUT_ADDRESS_STRATA} -> {per_stratum['REGISTERED_AT']} (candidates rejected: {dict(rejected)})")
    return held


# --------------------------------------------------------------------------- a small graph for the test

def sample_scope(n, log=print):
    """A scope of about n sampled companies built AROUND one mid-band hub host and one officer above
    rule 4's cut, so the walk cap is exercised, plus every synthetic company at that host."""
    hosts = pd.read_parquet(SCOPE / "hub_hosts.parquet")
    key = pd.read_parquet(SCOPE / "answer_key.parquet")
    plants_co = pd.read_parquet(SCOPE / "plants_companies.parquet", columns=["company_number", "address_line1_norm", "postcode_norm"])
    hub_plants = key[(key.kind == "plant") & (key.hub_band == "150-300")]
    if hub_plants.empty:
        raise SystemExit("no hub plant in the 150-300 band")
    host_key = hub_plants.address_key.iloc[0]
    band_host = hosts[hosts.address_key == host_key]
    log(f"  hub host {host_key} (band {band_host.band.iloc[0] if len(band_host) else '?'}, occupancy "
        f"{int(band_host.occupancy.iloc[0]) if len(band_host) else '?'})")
    scope_real = {ln.strip() for ln in (SCOPE / "scoped_company_numbers.txt").read_text().splitlines() if ln.strip()}
    clusters, *_ = register_address_clusters(PROC)
    comp = _stream(PROC / "companies.parquet", ["company_number", "address_line1_norm", "postcode_norm"], scope_real)
    comp["k"] = [address_key(clusters, l, p)[0] for l, p in zip(comp.address_line1_norm, comp.postcode_norm)]
    at_host = set(comp[comp.k == host_key].company_number)
    off = pd.read_parquet(SCOPE / "officers.parquet", columns=["company_number", "officer_key"])
    per = off.groupby("officer_key").company_number.nunique()
    busy = per[per > 100].sort_values().index[0]          # the least busy officer above the cut
    of_busy = set(off[off.officer_key == busy].company_number)
    log(f"  {len(at_host)} sampled companies at the host; officer {busy} on {per[busy]} companies")
    rng = random.Random(SEED)
    rest = sorted(scope_real - at_host - of_busy)
    fill = set(rng.sample(rest, max(0, n - len(at_host) - len(of_busy))))
    synth = set(plants_co.company_number[[address_key(clusters, l, p)[0] == host_key
                                          for l, p in zip(plants_co.address_line1_norm, plants_co.postcode_norm)]])
    synth |= set(hub_plants.company_number.iloc[:1])
    return at_host | of_busy | fill, synth


# --------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(MODEL_PATH), help="where the pickled model goes")
    ap.add_argument("--sample-around", type=int, metavar="N",
                    help="small graph around one hub host and one busy officer; no ICIJ, nothing held out")
    ap.add_argument("--sample-random", type=int, metavar="N",
                    help="plain random sample of N sampled companies, no ICIJ, nothing held out: the "
                         "UNCAPPED in-memory equivalence run of the streaming test needs a graph with no "
                         "busy officer, or its walk set explodes (measured: +200 MB every 30 s)")
    ap.add_argument("--without-icij", action="store_true", help="omit the ICIJ layer")
    ap.add_argument("--no-heldout", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="build and report; write nothing")
    args = ap.parse_args()

    scope_real = scope_synth = None
    icij, heldout = not args.without_icij, not args.no_heldout
    if args.sample_around:
        print(f"Sample scope of about {args.sample_around} around one hub host and one busy officer:")
        scope_real, scope_synth = sample_scope(args.sample_around)
        icij, heldout = False, False
    elif args.sample_random:
        allreal = sorted(ln.strip() for ln in (SCOPE / "scoped_company_numbers.txt").read_text().splitlines() if ln.strip())
        scope_real = set(random.Random(SEED).sample(allreal, args.sample_random))
        scope_synth = set()
        icij, heldout = False, False
        print(f"Random sample scope of {len(scope_real)} sampled companies, no synthetic, no ICIJ")
    model, held = build(scope_real, scope_synth, icij=icij, heldout=heldout)

    n, e = model.counts()
    print("\n=== built ===")
    for k, v in n.items():
        print(f"  {k:<22} {v:>9,}")
    for k, v in e.items():
        print(f"  {k:<22} {v:>9,}")
    print(f"  {'TOTAL':<22} {sum(n.values()):>9,} nodes, {sum(e.values()):,} edges")
    if args.dry_run:
        print("\n--dry-run: nothing written.")
        return
    out = assert_not_shared(Path(args.out))
    out.parent.mkdir(parents=True, exist_ok=True)
    # Run as a script, the class would be pickled as __main__.GraphModel and no reader could load
    # it; rebind to the importable module before dumping.
    import build_graph as _self
    model.__class__ = _self.GraphModel
    with open(out, "wb") as fh:
        pickle.dump(model, fh, protocol=pickle.HIGHEST_PROTOCOL)
    out.with_suffix(".json").write_text(json.dumps(model.report, indent=2), encoding="utf-8")
    print(f"\nWritten: {out} ({out.stat().st_size / 1e6:.0f} MB) and {out.with_suffix('.json').name}")
    if held is not None and not (args.sample_around or args.sample_random):
        held.to_parquet(assert_not_shared(HELDOUT_PATH), index=False)
        print(f"Written: {HELDOUT_PATH} ({len(held):,} edges, outside the graph directory)")


if __name__ == "__main__":
    main()
