#!/usr/bin/env python3
"""
Draw the FraudGraph3 scope: a STRATIFIED RANDOM SAMPLE of live companies.

    49,500 companies from companies.parquet (the live register), restricted to the legal forms
    inside the PSC regime, stratified by company status so the sample keeps the register's
    proportions, seed 42. No seeds, no expansion, no selection on signal. The 500 synthetic
    companies are added later by the injector and are NOT drawn here.

WHY RANDOM AND NOT "THE COMPANIES WITH THE MOST SIGNAL". Selecting on what the rules read
would score the rules on companies chosen for firing them, break the register-prevalence claim
of Methods §3.7.4, and empty the layer-1 base-rate sample. The 49,500 are unlabelled, not
benign. "Signal" in step 1 of the plan means COMPLETENESS fixed register-wide before sampling,
never suspicion.

WHY LEGAL FORMS OUTSIDE THE PSC REGIME ARE REMOVED FIRST (measured 5 Sep 2026 on the
2026-07-01 snapshot). Seven categories in the live file never, or by a different regime, file
beneficial ownership: charitable incorporated organisations, Scottish CIOs, registered societies,
industrial and provident societies, Royal Charter companies and "Other company type" carry a PSC
row or a PSC statement on 0-0.2% of companies and have no UK postcode on 77-100% of them;
Overseas Entities file under the separate Register of Overseas Entities, carry a ROE statement on
every one and have no UK postcode on 59%. Kept in, they would enter both representations as
companies with no owner, no address and no statement, which the embedding detectors would rank as
anomalies of legal form rather than structure; excluded, the sample is a draw of the population
Global Witness (2018) measured. Together they are 105,298 companies, 1.84% of the file, so the
status proportions barely move. Limited partnerships stay (the Scottish ones are inside the
regime; a quarter carry a PSC row). The excluded counts are written into scope_strata.md.

WHY THIS IS NOT THE FIRST BUILD'S build_scope.py. That script grew a scope outward from 127
labelled companies (seeds, 2 ownership hops, capped shared-address expansion) and then added
a background sample. Every one of those stages is gone with the labels. Only its
`stratified_background()` survives, as `stratified_sample()` below, with the exclusion set
removed because there is nothing to exclude.

THE DRAW IS FROZEN ONCE THE OFFICERS PULL STARTS. The pull costs ~8 h and reads
scoped_shuffled.txt; redrawing under it produces a scope the pull does not cover. So this
script REFUSES to overwrite an existing scope unless --force is given, and a redraw means the
pull is redone too. The live-company definition is frozen: every row of
companies.parquet whose category is inside the PSC regime, status as published. If that
definition changes later, redraw and re-pull.

Outputs (data/scope/):
    scoped_company_numbers.txt   sorted, one company number per line
    scoped_shuffled.txt          same set, shuffled with the seed -- FEED THIS TO pull_officers.py,
                                 so an interrupted pull is itself a random sample
    scope_strata.md              the excluded legal forms, the strata table, seed, n, source row
                                 count -- for Methods §3.1.4
    MANIFEST.md                  created at the draw (append-only): one row per step in data/scope
    address_candidates.parquet   every canonical address in the register with its register-wide
                                 occupancy and whether a sampled company sits there (the hub-host pre-check reads it).
                                 Occupancy counts EVERY company at the premises, excluded forms
                                 included: it is a fact about the building, not about the sample.

Usage:
    python scripts/build_scope.py                         # 49,500, seed 42
    python scripts/build_scope.py --n 49500 --seed 42 --force
    python scripts/build_scope.py --no-address-table      # skip the ~3 min clustering pass
"""
import argparse
import datetime as dt
import random
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import console_utf8                                                    # noqa: E402
console_utf8.enable()
from paths import PROC, SCOPE, assert_not_shared                        # noqa: E402
from graph_rules import (normalise_number, load_register,               # noqa: E402
                         register_address_clusters, address_key)

OUTPUTS = ("scoped_company_numbers.txt", "scoped_shuffled.txt",
           "scope_strata.md", "address_candidates.parquet")
# scope_provenance.parquet (company_number, status, category, scope_source, in_register) was a
# fifth output until 8 Sep 2026. It was read by nothing: every script takes the scope from
# scoped_company_numbers.txt and "is this company synthetic" from the plants_*.parquet tables, and
# status and category are already in companies.parquet. Deleted rather than kept as a third
# registry beside those two (MANIFEST.md, 8 Sep).

# The strings are the register's own CompanyCategory values, exactly as published.
EXCLUDED_CATEGORIES = (
    "Charitable Incorporated Organisation",
    "Scottish Charitable Incorporated Organisation",
    "Registered Society",
    "Industrial and Provident Society",
    "Royal Charter Company",
    "Other company type",
    "Overseas Entity",
)
# Measured 5 Sep 2026 on the 2026-07-01 snapshot: 5,734,779 rows, 105,298 excluded. The draw is
# defined on THIS snapshot; a different count means a different file or a changed category
# vocabulary, and either is a change to the frozen definition, so the script stops.
EXPECTED_REGISTER = 5_734_779
EXPECTED_ELIGIBLE = 5_629_481


def regime_filter(companies: pd.DataFrame):
    """Rows whose legal form is inside the PSC regime, and the count removed per category."""
    cat = companies.category.fillna("")
    mask = cat.isin(EXCLUDED_CATEGORIES)
    excluded = cat[mask].value_counts().reindex(EXCLUDED_CATEGORIES, fill_value=0)
    return companies[~mask], excluded


def stratified_sample(companies: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """n rows proportional to the register's status mix, exactly n after rounding.

    Carried from the first build's stratified_background() (scripts/build_scope.py, commit
    0f667b3) with the exclusion set removed. The status column is the register's own
    CompanyStatus; the file is live-only, so no stratum is 'Dissolved' (history is kept
    as had* edges instead, at a measured cost of ~0.7% of a status-stratified scope).
    """
    if n > len(companies):
        raise SystemExit(f"asked for {n:,} companies but the register has {len(companies):,}")
    status = companies.status.fillna("UNKNOWN")
    shares = status.value_counts(normalize=True)

    picked = []
    for s, share in shares.items():
        stratum = companies[status == s]
        take = min(int(round(share * n)), len(stratum))
        if take:
            picked.append(stratum.sample(n=take, random_state=seed))
    sample = pd.concat(picked)

    if len(sample) < n:                                   # rounding landed short: top up
        rest = companies[~companies.company_number.isin(set(sample.company_number))]
        sample = pd.concat([sample, rest.sample(n=n - len(sample), random_state=seed)])
    elif len(sample) > n:                                 # rounding landed long: trim
        sample = sample.sample(n=n, random_state=seed)
    return sample.sort_values("company_number").reset_index(drop=True)


def strata_table(register_status: pd.Series, sample_status: pd.Series) -> str:
    reg = register_status.fillna("UNKNOWN").value_counts()
    smp = sample_status.fillna("UNKNOWN").value_counts()
    lines = ["| status | eligible register | share | sample | share |", "|---|---:|---:|---:|---:|"]
    for s, c in reg.items():
        k = int(smp.get(s, 0))
        lines.append(f"| {s} | {c:,} | {c / len(register_status):.2%} | "
                     f"{k:,} | {k / len(sample_status):.2%} |")
    return "\n".join(lines)


def exclusion_table(excluded: pd.Series, total: int) -> str:
    lines = ["| category excluded | companies | share of file |", "|---|---:|---:|"]
    for c, k in excluded.items():
        lines.append(f"| {c} | {k:,} | {k / total:.2%} |")
    lines.append(f"| **all excluded** | **{int(excluded.sum()):,}** | **{excluded.sum() / total:.2%}** |")
    return "\n".join(lines)


def address_table(sample: pd.DataFrame) -> pd.DataFrame:
    """Every canonical address, its register-wide occupancy, and whether the sample touches it.

    Occupancy is a data fact, not a rule decision, so it is exported at scope time; the address
    filters (hub bands, out-of-sample pool for non-hub synthetic companies) read this table
    once the thresholds are fixed. Identity comes from the same graph_rules clustering the
    builders use, so a key here IS the Address node's key. The clustering and the count run over
    the WHOLE register file, excluded forms included, because a building's occupancy does
    not depend on which of its tenants are eligible for the draw.
    """
    print("ADDRESS TABLE (register-wide clustering, ~3 min)")
    clusters, occupancy, merged, biggest, skipped = register_address_clusters(PROC)
    print(f"  merged {merged:,} line variants, biggest cluster {biggest}, "
          f"{len(skipped)} postcodes above the density cap")

    in_sample = {}
    for r in sample.itertuples(index=False):
        key, _ = address_key(clusters, r.address_line1_norm, r.postcode_norm)
        if key:
            in_sample[key] = in_sample.get(key, 0) + 1

    display = {}
    for key, text in clusters.values():
        display.setdefault(key, text)

    rows = [{"address_key": k,
             "display": display.get(k, k.split("|")[0]),
             "postcode": k.split("|")[-1],
             "occupancy": int(c),
             "in_sample": k in in_sample,
             "n_in_sample": int(in_sample.get(k, 0))}
            for k, c in occupancy.items()]
    df = pd.DataFrame(rows).sort_values(["occupancy", "address_key"],
                                        ascending=[False, True]).reset_index(drop=True)
    print(f"  {len(df):,} addresses; {df.in_sample.sum():,} hold at least one sampled company; "
          f"busiest {df.occupancy.max():,}")
    return df


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=49_500, help="sample size (49,500)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--force", action="store_true",
                    help="overwrite an existing scope (ONLY if the officers pull has not started)")
    ap.add_argument("--no-address-table", action="store_true")
    args = ap.parse_args()

    SCOPE.mkdir(parents=True, exist_ok=True)
    assert_not_shared(SCOPE)
    existing = [f for f in OUTPUTS if (SCOPE / f).exists()]
    if existing and not args.force:
        raise SystemExit("scope already drawn: " + ", ".join(existing) + "\n"
                         "The officers pull reads it. Pass --force only if the pull has not "
                         "started; a redraw after it has means re-pulling.")

    src = PROC / "companies.parquet"
    if not src.exists():
        raise SystemExit(f"{src} missing: run scripts/cleaning/clean_companies.py first")

    print("REGISTER")
    companies = pd.read_parquet(src, columns=["company_number", "status", "category",
                                              "address_line1_norm", "postcode_norm"])
    companies["company_number"] = companies.company_number.map(normalise_number)
    dup = companies.company_number.duplicated().sum()
    if dup:
        raise SystemExit(f"{dup} duplicate company numbers in {src.name}; the cleaner is wrong")
    load_register(companies.company_number)
    total = len(companies)
    if total != EXPECTED_REGISTER:
        raise SystemExit(f"{src.name} has {total:,} rows, not the {EXPECTED_REGISTER:,} of the "
                         "2026-07-01 snapshot the draw is defined on. Update the constant "
                         "deliberately if the snapshot has changed.")
    print(f"  {total:,} live companies, {companies.status.nunique()} statuses")

    print("\nEXCLUDED LEGAL FORMS")
    eligible, excluded = regime_filter(companies)
    del companies
    excl = exclusion_table(excluded, total)
    print(excl)
    if len(eligible) != EXPECTED_ELIGIBLE:
        raise SystemExit(f"{len(eligible):,} eligible companies after the legal-form filter, expected "
                         f"{EXPECTED_ELIGIBLE:,}. A category string has changed or the file has; "
                         "that is a change to the frozen definition, so stop and record it.")
    print(f"  {len(eligible):,} eligible companies\n")

    print(f"SAMPLE ({args.n:,}, stratified by status, seed {args.seed})")
    sample = stratified_sample(eligible, args.n, args.seed)
    assert len(sample) == args.n and sample.company_number.is_unique
    assert not sample.category.isin(EXCLUDED_CATEGORIES).any()
    table = strata_table(eligible.status, sample.status)
    print(table, "\n")

    scope = sorted(sample.company_number)
    (SCOPE / "scoped_company_numbers.txt").write_text("\n".join(scope) + "\n", encoding="utf-8")
    shuffled = list(scope)
    random.Random(args.seed).shuffle(shuffled)
    (SCOPE / "scoped_shuffled.txt").write_text("\n".join(shuffled) + "\n", encoding="utf-8")

    stamp = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    (SCOPE / "scope_strata.md").write_text(
        f"# Scope strata\n\nDrawn {stamp} by scripts/build_scope.py: n = {args.n:,}, "
        f"seed = {args.seed}, stratified by status, from {src.name} "
        f"({total:,} rows, modified {dt.datetime.fromtimestamp(src.stat().st_mtime):%Y-%m-%d}), "
        f"after removing the legal forms outside the PSC regime, leaving "
        f"{len(eligible):,} eligible companies.\n"
        f"No seeds, no expansion, no selection on signal.\n\n{excl}\n\n{table}\n",
        encoding="utf-8")

    if not args.no_address_table:
        address_table(sample).to_parquet(SCOPE / "address_candidates.parquet", index=False)

    # The scope manifest: what was produced here, when, by what. Later steps (the officers pull,
    # the ingest, the injector, the answer key) append their own rows.
    man = SCOPE / "MANIFEST.md"
    if not man.exists():
        man.write_text("# data/scope manifest\n\nOne row per step that writes here. Append; never rewrite.\n\n"
                       "| when | step | detail | by |\n|---|---|---|---|\n", encoding="utf-8")
    with open(man, "a", encoding="utf-8") as fh:
        fh.write(f"| {stamp} | scope draw | n = {args.n:,}, seed = {args.seed}, stratified by status, "
                 f"from {src.name} ({total:,} rows; {int(excluded.sum()):,} excluded, "
                 f"{len(eligible):,} eligible) | scripts/build_scope.py |\n")

    print(f"\nWrote {len(OUTPUTS) - int(args.no_address_table)} files to {SCOPE}")
    print("      scoped_shuffled.txt   <- feed THIS to pull_officers.py")
    print(f"\nOfficers pull estimate at 0.60 s/company: ~{args.n * 0.60 / 3600:.1f} h")
    print("The draw is recorded in data/scope/MANIFEST.md; append the officers pull start and end there.")


if __name__ == "__main__":
    main()
