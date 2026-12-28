"""
The hub-host pre-check: which real in-sample addresses may host a hub plant.

Written 7 September 2026, once the last rule parameter was fixed. It could not have been written
earlier: two of the three conditions below are defined in terms of the rules, and until the
thresholds were fixed the band edges and the flag sets were both undetermined.

WHY HUB PLANTS ARE THE ONE FAMILY PLACED INSIDE THE SAMPLE.

Every other synthetic company takes a real address from OUTSIDE the drawn 49,500, so that no real
in-graph company gains a synthetic neighbour. Hub plants cannot: their signal IS the address.
The rules read the register-wide occupancy stamp, but the embeddings see only the co-occupants that
are actually in the graph, so a hub plant at an out-of-sample address would be a hub to one arm and
a sole occupant to the other. It therefore goes to a real in-sample factory address, one plant per
address, adding one company among hundreds.

THE THREE CONDITIONS, and what each is for.

  (a) OCCUPANCY INSIDE THE PLANT'S BAND. Four bands, ~10 plants each:
        40-60        below the rule-1 threshold. No real occupant is flagged by rule 1 at all, so
                     this band is a different experiment: can an arm find a hub the rule cannot?
                     It is labelled as such in the answer key.
        150-300      comfortably above 100
        300-700      stops short of 700
        1,400-5,000  starts past 1,400
      The gaps, 60-140 and 700-1,400, are deliberate: a plant adds one company, and a host sitting
      within a plant's width of a threshold could tip a real company's flag status.

  (b) NO REAL OCCUPANT FLAGGED BY ANY RULE OTHER THAN RULE 1. A plant must not be dropped beside a
      real chain, a real outlier controller or a real mass nominee, or the top of that address's
      ranking is contested by something the answer key does not know about. Rule 1 is exempt
      because at these occupancies every occupant is flagged by it -- that is what makes the
      address a host.

  (c) OCCUPANCY AT OR BELOW 5,000 (and this condition was wrong once). It read "not among the
      100 largest addresses", which excluded everything above 1,272 and therefore the whole
      1,400-5,000 band: 68 addresses, all in-sample, all inside the top 100, zero eligible hosts.
      A ceiling cannot contradict the band's own upper bound, it excludes exactly the 19 mega-hubs
      above 5,000 that the rule exists to keep out, and unlike a rank it does not move with the
      snapshot.

Occupants are counted as the SAMPLED occupants: they are the ones that will be in the graph, and
the only ones any rule can fire on. An out-of-sample company at the same address is not a node.

    python scripts/select_hub_hosts.py            # measure and write data/scope/hub_hosts.parquet
    python scripts/select_hub_hosts.py --dry-run  # measure only, write nothing

Writes nothing else. The injector reads the output at step 5 and draws one host per plant.
"""
import argparse
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd

import rules
from paths import SCOPE, assert_not_shared

# (label, low, high, plants wanted) -- inclusive bounds
BANDS = [
    ("below-threshold", 40, 60, 10),
    ("150-300", 150, 300, 10),
    ("300-700", 300, 700, 10),
    ("1400-5000", 1400, 5000, 10),
]
CEILING = 5000  # condition (c)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--dry-run", action="store_true", help="measure only, write nothing")
    args = ap.parse_args()

    scope = rules.load_scope()
    print(f"scope: {len(scope):,} companies\n")

    print("clustering the register (~3 min)...")
    key_by_company, occupancy = rules.hub_address_map(scope)
    resolved = sum(1 for k in key_by_company.values() if k)
    print(f"  {resolved:,} of {len(scope):,} sampled companies resolve to an address")

    # --- the flag sets condition (b) reads. Rule 1 is deliberately not among them.
    print("\nrules 2, 3 and 4 on the sample, at their fixed thresholds:")
    layering, _ = rules.flag_layering(scope)
    pairs, counts = rules.control_counts()
    controller, n_controllers = rules.flag_controller(scope, pairs, counts)
    off, per_officer = rules.officer_appointments()
    officer, n_officers = rules.flag_officer(off, per_officer)
    disqualifying = layering | controller | officer
    print(f"  rule 2 layering   {len(layering):,}")
    print(f"  rule 3 controller {len(controller):,}  from {n_controllers:,} controllers")
    print(f"  rule 4 officer    {len(officer):,}  from {n_officers:,} officers")
    print(f"  union, any occupant of which disqualifies a host: {len(disqualifying):,}")

    # --- sampled occupants per address
    occupants = {}
    for company, key in key_by_company.items():
        if key:
            occupants.setdefault(key, []).append(company)

    rows = []
    print(f"\n{'band':<18}{'in-sample hosts':>17}{'pass (b)':>10}{'wanted':>8}{'margin':>9}")
    for label, low, high, wanted in BANDS:
        in_band = [(k, v) for k, v in occupants.items()
                   if low <= occupancy.get(k, 0) <= min(high, CEILING)]
        eligible = [(k, v) for k, v in in_band if not (set(v) & disqualifying)]
        margin = "-" if not wanted else f"{len(eligible) / wanted:.0f}x"
        print(f"{label:<18}{len(in_band):>17,}{len(eligible):>10,}{wanted:>8}{margin:>9}")
        for k, v in eligible:
            rows.append({"address_key": k,
                         "occupancy": int(occupancy.get(k, 0)),
                         "band": label,
                         "n_in_sample": len(v),
                         "flagged_occupants": 0,
                         "plants_wanted_in_band": wanted})

    df = pd.DataFrame(rows).sort_values(["band", "occupancy", "address_key"]).reset_index(drop=True)
    print(f"\neligible hosts in all: {len(df):,}")
    if df.empty:
        raise SystemExit("no eligible hosts -- the bands or the conditions are wrong, do not proceed")
    short = [b for b, _, _, w in BANDS
             if len(df[df.band == b]) < w]
    if short:
        print(f"⚠ bands short of the plants they need: {', '.join(short)}")

    print("\nsampled occupants per host, by band (the injector adds one company to each):")
    print(df.groupby("band").n_in_sample.describe()[["count", "50%", "max"]].to_string())

    if args.dry_run:
        print("\n--dry-run: nothing written")
        return

    out = assert_not_shared(SCOPE / "hub_hosts.parquet")
    df.to_parquet(out, index=False)
    print(f"\nwrote {out}  ({len(df):,} rows)")

    manifest = SCOPE / "MANIFEST.md"
    with manifest.open("a", encoding="utf-8") as fh:
        fh.write(f"| {datetime.now():%Y-%m-%d %H:%M} | hub-host pre-check | "
                 f"hub-host conditions at the fixed rule thresholds: {len(df):,} eligible in-sample hosts "
                 f"to hub_hosts.parquet "
                 f"({', '.join(f'{b} {len(df[df.band == b]):,}' for b, _, _, _ in BANDS)}); "
                 f"disqualifying flag set (rules 2, 3, 4) {len(disqualifying):,} companies "
                 f"| scripts/select_hub_hosts.py |\n")
    print(f"appended a row to {manifest}")


if __name__ == "__main__":
    main()
