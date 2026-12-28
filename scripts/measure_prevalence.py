#!/usr/bin/env python3
# New in this build (8 Sep 2026; approved 7 Sep). Reads only through scripts/paths.py.
"""
Global Witness's 2018 red-flag prevalence beside this project's 2026 measurements: draft 3.7.4 and
Table 4.10. Writes nothing but a table (out/rules/prevalence_2018_vs_2026.md, gitignored) and prints it.

THE 2018 COLUMN IS A SET OF LITERALS read from Global Witness's own notebook outputs under
Global Witness's published repository, the-companies-we-keep-public-master/companies_we_keep_analysis.ipynb -- the
numbers their code produced on the register of 1 March 2018 -- quoted with the cell that produced
them. Nothing here recomputes 2018.

THE 2026 COLUMNS ARE MEASURED HERE, on the cleaned files of the 1 July 2026 basic data and the 13 July
2026 PSC snapshot, register-wide where the data allows and on the 49,500-company sample where it does
not; every row says which. The synthetic companies are never counted (they are not in the register
files). Synthetic-free by construction.

THE RULES OF THE COMPARISON, decided before the table existed:
  --   threshold-matched, not key-matched. Their cuts are adopted (>100 companies for a controller;
       >1,000 records at one address for a company factory). Their identity keys are not: their PSC
       key is forename + surname + birth month/year + postcode, this project's is normalised name +
       birth year, so theirs splits and under-counts where this project's merges and over-counts.
       Individuals and corporate controllers are reported separately, since their key counted only
       individuals. No ratio between the columns is exact and none is quoted as one.
  --   the "no PSC" statement is a reported row, not a flag.
  --   the officer row is NOT here: their 802 directors came from an OpenCorporates dump of the whole
       register; this project pulled officers for the sample only. It belongs in 6.2.
  --   a shift is a BASELINE finding, not an evaluation of the Economic Crime and Corporate
       Transparency Act 2023: the snapshots predate identity verification binding on existing
       directors and PSCs (autumn 2026), the register grew, the PSC register was 23 months old in
       2018, and the key difference above all survive as explanations that public data cannot separate.
  Circular control is measured on CURRENT filings, directly, as their Cypher did.

TWO ROWS ARE NOT LIKE-FOR-LIKE AND SAY SO IN THE TABLE. Their "three or more red flags" band runs
over EIGHT flags (mailbox address, popular PSC, control via a trust, secrecy-jurisdiction owner or
officer, politician, >5 name changes, disqualified director, shared identifiers with a suspected
laundering company), three of which need lists this project dropped; this project's count runs
over four structural rules. And their secrecy-jurisdiction flag uses their own jurisdiction list;
this project's nearest measurable row is a corporate owner registered OUTSIDE the UK.

Usage:
    python scripts/measure_prevalence.py            # ~6 min: two register-wide passes and a clustering
"""
import argparse
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import console_utf8                                                     # noqa: E402
console_utf8.enable()
from paths import PROC, OUT, assert_not_shared                          # noqa: E402
import rules                                                            # noqa: E402
import measure_chain_depth as mcd                                       # noqa: E402
from build_scope import regime_filter                                   # noqa: E402
from jurisdiction_map import resolve as resolve_jurisdiction            # noqa: E402

OUT_PATH = OUT / "rules" / "prevalence_2018_vs_2026.md"

# ---------------------------------------------------------------- the 2018 literals (cell numbers
# are positions in the notebook's cell list, 0-based, as read on 8 Sep 2026)
GW = {
    "date": "1 March 2018",
    "active_companies": (4_154_291, "cell 15"),
    "psc_regime_applies": (4_096_049, "cell 18"),
    "no_psc_statement_companies": (335_010, "cell 66: statement CONTAINS 'no-individual-or-entity-with-signficant-control', active statements on active companies"),
    "pscs_over_100": (31, "cell 92: key forename + surname + birth month/year + postcode, current PSC records, > 100"),
    "companies_under_pscs_over_100": (9_199, "cell 95"),
    "circular_control_companies": (328, "cell 146: MATCH (c1)<-[:CONTROLS*1..]-(c1) on current corporate PSC records"),
    "largest_factory": (32_889, "cell 149: 20-22 WENLOCK ROAD, N1 7GU, exact first line + postcode, active companies"),
    "mailbox_flag_companies": (208_572, "cell 179: registered_at_mailbox -- an exact first line + postcode holding > 1,000 PSC records"),
    "secrecy_corporate_psc_companies": (11_559, "cell 109: at least one corporate PSC based in a secrecy jurisdiction, their list"),
    "three_or_more_flags": (2_660 + 22, "cell 181: 3 flags 2,660 + 4 flags 22, over EIGHT flags"),
}
NO_PSC = "no-individual-or-entity-with-signficant-control"   # the register's own typo; CONTAINS also
                                                              # catches the -partnership variant, as
                                                              # their code did (cell 66)


def pct(n, d):
    return f"{n:,} ({100.0 * n / d:.2f}%)" if d else f"{n:,}"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--out", default=str(OUT_PATH))
    args = ap.parse_args()
    t0 = time.perf_counter()

    # ---- bases -----------------------------------------------------------------------------------
    companies = pd.read_parquet(PROC / "companies.parquet",
                                columns=["company_number", "category", "address_line1_norm", "postcode_norm"])
    companies["company_number"] = companies.company_number.astype(str)
    n_live = len(companies)
    eligible, _ = regime_filter(companies)
    eligible_set = set(eligible.company_number)
    n_elig = len(eligible_set)
    scope = rules.load_scope()
    n_scope = len(scope)
    print(f"bases: live {n_live:,}; PSC regime {n_elig:,}; sample {n_scope:,}")

    # ---- row: no-PSC statement ----------------------------------------------------------------
    st = pd.read_parquet(PROC / "psc_statements.parquet")
    st["company_number"] = st.company_number.astype(str)
    no_psc = set(st[st.statement.astype(str).str.contains(NO_PSC)].company_number)
    no_psc_reg = len(no_psc & eligible_set)
    no_psc_scope = len(no_psc & scope)

    # ---- row: controllers over 100, both keys ------------------------------------------------------
    print("controller counts, current filings, register-wide (~3 min) ...")
    pairs_cur, counts_cur = rules.control_counts(current_only=True)
    big = counts_cur[counts_cur > rules.CONTROL_COMPANIES]
    ind_over = int((big.index.str.startswith("I|")).sum())
    corp_over = int((big.index.str.startswith("C|")).sum())
    under_big = pairs_cur[pairs_cur.k.isin(big.index)]
    under_ind = set(under_big[under_big.k.str.startswith("I|")].company_number.astype(str))
    under_any = set(under_big.company_number.astype(str))
    ctrl_reg_ind = len(under_ind & eligible_set)
    ctrl_reg_any = len(under_any & eligible_set)
    ctrl_scope_ind = len(under_ind & scope)
    ctrl_scope_any = len(under_any & scope)

    # ---- row: circular control, current filings ---------------------------------------------------
    print("circular control on current filings, register-wide ...")
    up = mcd.build(rules._ownership_edges(current_only=True))
    _, multi, loops = mcd.find_cycles(up)
    cyclic = {n for comp in multi for n in comp} | set(loops)
    circ_reg = len(cyclic & eligible_set)
    circ_scope = len(cyclic & scope)

    # ---- rows: factories and mailbox addresses ------------------------------------------------------
    print("clustering addresses register-wide (~2 min) ...")
    keys_by_company, occupancy = rules.hub_address_map(scope)
    busiest_clustered = max(occupancy.values())
    exact = companies.assign(k=companies.address_line1_norm.fillna("") + "|" + companies.postcode_norm.fillna(""))
    exact = exact[exact.postcode_norm.fillna("") != ""]
    exact_counts = exact.k.value_counts()
    busiest_exact, busiest_exact_key = int(exact_counts.iloc[0]), exact_counts.index[0]
    over_1000_reg = int(sum(n for n in occupancy.values() if n > 1000))
    over_100_reg = int(sum(n for n in occupancy.values() if n > rules.HUB_OCCUPANCY))
    occ_scope = {c: occupancy.get(k, 0) for c, k in keys_by_company.items()}
    over_1000_scope = sum(1 for v in occ_scope.values() if v > 1000)
    over_100_scope = sum(1 for v in occ_scope.values() if v > rules.HUB_OCCUPANCY)

    # ---- row: corporate owner registered outside the UK (nearest to their secrecy row) ----------
    print("corporate owners outside the UK (jurisdiction map, current filings) ...")
    psc = pd.read_parquet(PROC / "psc.parquet", columns=["company_number", "psc_type", "reg_country", "ceased_on"])
    psc = psc[(psc.psc_type == "corporate") & rules._is_current(psc.ceased_on)]
    kinds = {s: resolve_jurisdiction(s).kind for s in psc.reg_country.fillna("").unique()}
    foreign = set(psc[psc.reg_country.fillna("").map(kinds) == "SCORED"].company_number.astype(str))
    foreign_reg = len(foreign & eligible_set)
    foreign_scope = len(foreign & scope)

    # ---- row: three or more flags (this project's four rules, sample only) ----------
    # ⚠ FILTERED TO THE REAL COMPANIES, corrected 18 Sep 2026. The export carries all 50,000
    # IN-SCOPE companies, which includes the 500 synthetic ones, so an unfiltered count reads 172
    # where the real figure is 163. Every other row of this table is measured `& scope`, and the
    # table's own caption states that the synthetic companies are counted nowhere here, so this
    # row is filtered the same way. `rules.load_scope()` is the 49,500 drawn real companies.
    #
    # And no bare `except Exception: pass` around it: this row reaches Table 4.10, so a failure to
    # read the export must say so rather than fall through to a literal. The fallback it used to
    # fall through to was "175 (0.35%)", measured on 8 Sep on the SUPERSEDED second build, and it
    # is what reached the draft while §4.6 in the same chapter carried the rebuilt 163.
    three_plus_scope = None
    counts_path = OUT / "rules" / "red_flag_count.parquet"     # written by run_rules.py (step 8)
    if counts_path.exists():
        rf = pd.read_parquet(counts_path)
        rf["company"] = rf.company.astype(str)
        three_plus_scope = int((rf[rf.company.isin(scope)].red_flags >= 3).sum())

    g = GW
    rows = [
        ("Base: active companies", f"{g['active_companies'][0]:,}", f"{n_live:,} live", f"{n_scope:,}", "their base is the active register; this project's live file carries no dissolved company"),
        ("Base: companies in the PSC regime", f"{g['psc_regime_applies'][0]:,}", f"{n_elig:,}", f"{n_scope:,}", "both exclude the legal forms outside the regime; denominators below"),
        ("'No PSC' statement filed", pct(g['no_psc_statement_companies'][0], g['psc_regime_applies'][0]), pct(no_psc_reg, n_elig), pct(no_psc_scope, n_scope), "like-for-like: the same statement string, CONTAINS (both variants), current filings; a reported row, not a flag"),
        ("PSCs controlling > 100 companies, individuals", f"{g['pscs_over_100'][0]:,}", f"{ind_over:,}", "--", "threshold-matched, key-different: theirs splits, this project's merges; direction known, ratio not exact"),
        ("  corporate controllers > 100 companies", "not counted (their key was individuals only)", f"{corp_over:,}", "--", "reported separately so the individual row stays like-for-like"),
        ("Companies controlled by such a PSC (individuals)", pct(g['companies_under_pscs_over_100'][0], g['psc_regime_applies'][0]), pct(ctrl_reg_ind, n_elig), pct(ctrl_scope_ind, n_scope), "current filings, > 100, individuals"),
        ("  by any such controller, individual or corporate", "--", pct(ctrl_reg_any, n_elig), pct(ctrl_scope_any, n_scope), "this project's rule 3 on current filings (its headline reading counts ceased filings too)"),
        ("Companies in a circular control structure", pct(g['circular_control_companies'][0], g['active_companies'][0]), pct(circ_reg, n_elig), pct(circ_scope, n_scope), "like-for-like: cycles on current corporate PSC filings, measured directly"),
        ("Largest company factory (companies at one address)", f"{g['largest_factory'][0]:,} (20-22 Wenlock Road, exact line + postcode)", f"{busiest_clustered:,} clustered; {busiest_exact:,} exact line + postcode ({str(busiest_exact_key).replace('|', ', ')})", "--", "the clustered figure is an upper bound on their unit; the exact-string figure is their unit"),
        ("Companies at an address holding > 1,000", pct(g['mailbox_flag_companies'][0], g['active_companies'][0]), pct(over_1000_reg, n_live), pct(over_1000_scope, n_scope), "their flag counts PSC records at an exact line + postcode; this project counts companies at a clustered premises -- same cut, different unit"),
        ("  at an address holding > 100 (this project's rule 1)", "--", pct(over_100_reg, n_live), pct(over_100_scope, n_scope), "rule 1's cut; not one of their flags"),
        ("Corporate owner in a secrecy jurisdiction / outside the UK", pct(g['secrecy_corporate_psc_companies'][0], g['psc_regime_applies'][0]), pct(foreign_reg, n_elig), pct(foreign_scope, n_scope), "NOT like-for-like: their secrecy list vs. any owner the map resolves outside the UK (current filings); the rule itself was dropped"),
        ("Three or more red flags", pct(g['three_or_more_flags'][0], g['active_companies'][0]), "--", (pct(three_plus_scope, n_scope) if three_plus_scope is not None else "NOT MEASURED -- out/rules/red_flag_count.parquet is absent; run scripts/run_rules.py"), "NOT like-for-like: their band runs over EIGHT flags, this project's over four structural rules"),
    ]
    lines = [
        f"# Global Witness ({g['date']}) beside this project (basic data 1 Jul 2026, PSC 13 Jul 2026)",
        "",
        "Measured by scripts/measure_prevalence.py on %s. The 2018 column is quoted from Global Witness's own notebook outputs (cell numbers in the script); the 2026 columns are measured here. Threshold-matched, not key-matched; the officer row is omitted; a shift is a baseline finding, not an evaluation of the 2023 Act." % time.strftime("%Y-%m-%d %H:%M"),
        "",
        "| row | Global Witness, 1 Mar 2018 (register) | this project, 2026, register-wide | this project, 2026, the 49,500 sample | note |",
        "|---|---|---|---|---|",
    ]
    lines += [f"| {r} | {a} | {b} | {c} | {d} |" for r, a, b, c, d in rows]
    lines += ["", "Sources of the 2018 literals:"] + [f"- {k}: {v[0]:,} -- {v[1]}" for k, v in g.items() if k != "date"]
    text = "\n".join(lines) + "\n"
    print("\n" + text)
    out = assert_not_shared(Path(args.out))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(f"Written: {out}  ({(time.perf_counter() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    main()
