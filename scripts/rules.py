"""
The four structural rules: their thresholds, their Cypher, and a reference implementation.

New in this build (7 September 2026), written once every parameter had been fixed.
Nothing here is tuned on the plants: the thresholds come from Global Witness (2018) where they
published one, and the injector of step 5 sizes its plants around these numbers rather than the
other way round.

WHY THIS FILE HOLDS TWO IMPLEMENTATIONS OF THE SAME FOUR RULES.

The rules run as Cypher against Neo4j at step 8, and that is the arm the report scores. But two
things need the same rules BEFORE the graph exists:

  - the hub-host pre-check (scripts/select_hub_hosts.py), which must know which real companies
    a rule already flags before a plant may be placed beside them, and which runs at step 4-5;
  - the injector's sizing, which places plant intensities around the thresholds.

So the rules are defined once, as thresholds plus two renderings: CYPHER, executed at step 8, and
the flag functions below, computed from the parquet tables with the same graph_rules identity
functions the builders use. The second is a PREDICTION of the first, not a substitute for it, and
where the two ever disagree the graph is the authority and the difference is a defect to be
explained. On the drawn sample the prediction has already been calibrated twice: the register-wide
edge count reproduces 935,467 exactly (scripts/measure_chain_depth.py) and rules 1 and 2 reproduce
the figures documented during the exploratory analysis.

THE THRESHOLDS, AND WHERE EACH COMES FROM.

  rule 1  address hub          occupancy > 100          Global Witness (2018)
  rule 2  ownership layering   chain depth >= 2         FATF Annex E §8; one-hop owner expansion
  rule 3  outlier controller   controlCount > 100       Global Witness (2018) flag 3a
  rule 4  outlier officer      appointments > 100       Global Witness (2018) flag 3b

⚠ THE THREE COUNT THRESHOLDS ARE STRICTLY GREATER THAN, and that is a correction made when this
file was written. (Rule 2 is the exception and is not a count: it fires at chain depth >= 2, and
`LAYER_DEPTH = 2` below is inclusive. This line read "all four" until 8 Sep, which over-claimed;
the code was always right and only the sentence was wrong. The distinction matters to the injector,
which has to plant a controller on 101 companies rather than 100 -- injector_rules.md R37.)
Global Witness's own code (companies_we_keep_analysis.ipynb, in their published repository) filters
with `groups[groups > 100]`, so their published "over 100 companies" is strictly greater. The
earlier probes used `>= 100` for rule 3, which is why the count printed here is slightly
below the 269 recorded then; both numbers are correct for their own cut and the difference is the
cut, not the register. This project adopts their thresholds, so strictly greater it is.

CEASED FILINGS AND RESIGNED APPOINTMENTS COUNT, in all four rules. Every function takes
`current_only` so the other reading can be reported beside it, which §3.7.4 requires, but the
FLAGS the count is built from use the full reading. Rule 4 does not exist under the other one: no
officer in the sample currently holds more than 75 appointments.

THE RED-FLAG COUNT runs 0 to 4 over these four rules. The PSC statement is not a fifth indicator
and is not summed into the count; it stays a company property, evidence for the blind judge,
and a reported row in the prevalence table.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd
import pyarrow.dataset as pds

import graph_rules
from graph_rules import address_key, ch_number, register_address_clusters
from paths import PROC, SCOPE

# --------------------------------------------------------------------------- thresholds
HUB_OCCUPANCY = 100          # Strictly greater. Sweep reported at HUB_SWEEP.
HUB_SWEEP = (100, 1000, 5000)
LAYER_DEPTH = 2              # Cycles count as flagged; a cycle has no longest path.
CONTROL_COMPANIES = 100      # Read from the controlCount stamp, not from in-graph degree.
CONTROL_SWEEP = (25, 50, 75, 100, 150, 200, 500)
OFFICER_APPOINTMENTS = 100   # Read from in-graph degree; no stamp is needed or used.
OFFICER_SWEEP = (20, 50, 100)

RULES = ("hub", "layering", "controller", "officer")

# --------------------------------------------------------------------------- the Cypher
#
# Executed at step 8 against the live database, after the build and the equivalence check and
# before Neo4j is stopped for the walk. Relationship names are the ones verify_equivalence.py
# pairs (REL_MAP): HAS_/HAD_BENEFICIAL_OWNER, HAS_/HAD_OFFICER, REGISTERED_AT.
#
# Each query returns one row per flagged company with the quantity it was flagged on, ordered so
# that the export is already the ranked list layer 1 pools from. $threshold is passed as a
# parameter rather than written into the text, so the sweep of §3.7.4 is a re-run rather than an
# edit, and so the thresholds above are the single source of truth.

CYPHER = {
    "hub": """
        // Rule 1, address hub. Occupancy is the register-wide company count stamped on the
        // Address node by the loader from ONE cluster map (graph_rules.register_address_clusters).
        // The rule RANKS by occupancy and flags above $threshold; both are reported, because at
        // the published cut it flags roughly a third of the sample and measures concentration
        // rather than suspicion (draft §3.5).
        MATCH (c:Company)-[:REGISTERED_AT]->(a:Address)
        WHERE coalesce(a.occupancy, 0) > $threshold
        RETURN c.number AS company, a.key AS address, a.occupancy AS occupancy
        ORDER BY occupancy DESC, company
    """,
    "layering": """
        // Rule 2, ownership layering. Two or more company-to-company beneficial-ownership hops,
        // current and ceased alike, cycles included. Depth is measured on the graph as built,
        // which reads a corporate owner's own filing one hop further out, so a
        // two-hop chain is visible wherever the register holds one.
        //
        // Cycles are matched separately because a cycle has no longest path: a company inside one
        // is flagged on the same footing as a depth-2 chain, which is what "cycles included"
        // means, and it is counted once.
        //
        // The upper bound is not decoration. The register holds ownership cycles (3,795
        // companies register-wide), and an unbounded variable-length match inside a cyclic
        // component enumerates paths rather than nodes. Relationship uniqueness stops it
        // terminating badly, but 28 is the deepest chain measured register-wide
        // (measure_chain_depth.py), so nothing is lost and the query stays predictable.
        MATCH path = (c:Company)-[:HAS_BENEFICIAL_OWNER|HAD_BENEFICIAL_OWNER*2..28]->(o:Company)
        WHERE all(n IN nodes(path) WHERE n:Company)
        WITH c, max(length(path)) AS depth
        RETURN c.number AS company, depth
        ORDER BY depth DESC, company
    """,
    "layering_cycles": """
        // The cycle half of rule 2, run separately and unioned. A company that owns itself, or
        // that sits in a loop of any length, is flagged and carries no depth.
        MATCH (c:Company)-[:HAS_BENEFICIAL_OWNER|HAD_BENEFICIAL_OWNER*1..]->(c)
        RETURN DISTINCT c.number AS company, null AS depth
    """,
    "controller": """
        // Rule 3, outlier controller. Reads the REGISTER-WIDE stamp, never in-graph degree: the
        // busiest owner inside the graph controls 24 companies against a register maximum of
        // 2,220, so degree cannot reach the published threshold (draft §3.2.3). control_count
        // counts all filings; control_count_current counts current ones, and swapping the
        // property is how the current-filings reading is reported.
        //
        // The Neo4j property is snake_case, as verify_equivalence.PROP_MAP pairs it with the
        // ABox's controlCount / controlCountCurrent. Neo4j property names are case-sensitive and
        // a misspelt one returns zero rows with no error; this read `a.controlCount` until 8 Sep.
        //
        // ONE ROW PER COMPANY. A company with two flagged controllers matches twice, and this
        // export IS the ranked list layer 1 pools from -- a duplicate there would be judged
        // twice and counted twice in precision@k. Aggregate to the busiest controller.
        MATCH (c:Company)-[:HAS_BENEFICIAL_OWNER|HAD_BENEFICIAL_OWNER]->(a)
        WHERE coalesce(a.control_count, 0) > $threshold
        // coalesce(key, number): a corporate controller is a Company node, keyed on `number`,
        // and `a.key` alone returned null for it (found writing run_rules.py, 8 Sep).
        WITH c, max(a.control_count) AS controls, collect(coalesce(a.key, a.number))[0] AS controller
        RETURN c.number AS company, controller, controls
        ORDER BY controls DESC, company
    """,
    "officer": """
        // Rule 4, outlier officer. Unlike rule 3 this is the node's OWN degree in the graph: the
        // officers pull covered every sampled company, so an officer's appointment count inside
        // the graph is real. Resigned appointments count; on current appointments alone
        // the busiest officer in the sample holds 75 and this rule flags nothing at all.
        //
        // Count the officer's DISTINCT companies first, keep the officers above the cut, then
        // fan back out to the companies they touch and collapse to one row per company -- a
        // company with two flagged officers would otherwise appear twice in the ranked list.
        MATCH (c:Company)-[:HAS_OFFICER|HAD_OFFICER]->(a)
        WITH a, count(DISTINCT c) AS appointments
        WHERE appointments > $threshold
        MATCH (c2:Company)-[:HAS_OFFICER|HAD_OFFICER]->(a)
        WITH c2, max(appointments) AS appointments, collect(a.key)[0] AS officer
        RETURN c2.number AS company, officer, appointments
        ORDER BY appointments DESC, company
    """,
}

# --------------------------------------------------------------------------- the sample


def load_scope(path=None):
    """The drawn sample, as a set of company numbers."""
    path = Path(path or SCOPE / "scoped_company_numbers.txt")
    return {ln.strip() for ln in path.read_text().splitlines() if ln.strip()}


def _stream(parquet, columns, keep=None):
    """Read a parquet in batches, optionally keeping only rows whose company_number is in `keep`."""
    out = []
    for batch in pds.dataset(parquet).to_batches(columns=columns, batch_size=500_000):
        df = batch.to_pandas()
        if keep is not None:
            df = df[df.company_number.isin(keep)]
        if len(df):
            out.append(df)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=columns)


def _is_current(series):
    """The register writes 'no end date' as an empty string in some tables and NaN in others."""
    return series.isna() | (series.astype(str).str.strip() == "")


# --------------------------------------------------------------------------- rule 1


def hub_address_map(scope):
    """(company_number -> clustered address key, and the register-wide occupancy of every key).

    Separated from hub_occupancy() because the hub-host pre-check needs the KEY as well as the count:
    it groups sampled companies by premises to ask which hosts carry a flagged occupant.
    """
    clusters, occupancy, *_ = register_address_clusters(PROC)
    comp = _stream(PROC / "companies.parquet",
                   ["company_number", "address_line1_norm", "postcode_norm"], scope)
    keys = [address_key(clusters, l, p)[0]
            for l, p in zip(comp.address_line1_norm, comp.postcode_norm)]
    return dict(zip(comp.company_number, keys)), occupancy


def hub_occupancy(scope):
    """company_number -> register-wide clustered occupancy of its registered address.

    The clustering runs over the WHOLE register and is the same map the loader keys Address nodes
    from, which is the defect the first build paid for: two maps meant a lookup into a different
    key space and 26.4% of scoped companies silently read occupancy 0 (graph_rules docstring).
    """
    keys, occupancy = hub_address_map(scope)
    return {c: occupancy.get(k, 0) for c, k in keys.items()}


def flag_hub(occ_by_company, threshold=HUB_OCCUPANCY):
    return {c for c, o in occ_by_company.items() if o > threshold}


# --------------------------------------------------------------------------- rule 2


def _ownership_edges(current_only=False):
    """(child, parent) company-to-company beneficial-ownership edges, register-wide."""
    companies = pd.read_parquet(PROC / "companies.parquet", columns=["company_number"])
    graph_rules.load_register(companies["company_number"])
    del companies
    psc = pd.read_parquet(PROC / "psc.parquet",
                          columns=["company_number", "psc_type", "reg_number", "ceased_on"])
    corporate = psc[psc.psc_type == "corporate"]
    resolved = corporate.assign(owner=corporate.reg_number.map(ch_number)).dropna(subset=["owner"])
    if current_only:
        resolved = resolved[_is_current(resolved.ceased_on)]
    return list(zip(resolved.company_number.astype(str), resolved.owner.astype(str)))


def flag_layering(scope, current_only=False, depth=LAYER_DEPTH):
    """Companies at chain depth >= `depth`, cycles included, under the one-hop owner expansion.

    The graph holds a sampled company's corporate owner AND that owner's own ownership filing, so
    the edge set the rule sees is every edge whose child is sampled or is an owner of a sampled
    company. That is what P2 means and it is why this function does not simply run over the whole
    register: the ceiling would flatter the rule by counting chains the graph does not contain.
    """
    import measure_chain_depth as mcd

    up_all = mcd.build(_ownership_edges(current_only))
    owners = {p for c in scope for p in up_all.get(c, ())}
    keep = scope | owners
    up = {c: ps for c, ps in up_all.items() if c in keep}
    _, multi, self_loops = mcd.find_cycles(up)
    cyclic = {n for comp in multi for n in comp} | set(self_loops)
    memo, reaches = mcd.depths(up, cyclic)
    deep = {c for c, d in memo.items() if d >= depth} | cyclic | reaches
    return deep & scope, memo


# --------------------------------------------------------------------------- rule 3


def controller_key(psc_type, name_norm, dob_year, reg_number, reg_country):
    """The identity key rule 3 counts on. See draft §3.5 for why it is the key §3.1.3 rejected.

    Individuals: normalised name + birth year. The PSC register carries no person identifier, so
    there is no alternative; measured against `person_number` on this build's officer data the key
    merges about 2.3% of identities, and the direction of that error is to inflate degree.
    Corporates: the resolved company number where the filing gives one, else name + registered
    country.
    """
    if psc_type == "individual":
        return f"I|{name_norm}|{dob_year}"
    resolved = ch_number(reg_number)
    return f"C|{resolved}" if resolved else f"C|{name_norm}|{reg_country}"


def control_counts(current_only=False):
    """controller key -> number of DISTINCT companies controlled, register-wide.

    This is what the builders stamp as `controlCount` (all filings) and `controlCountCurrent`.
    Computed register-wide because the graph holds 0.86% of the register and in-graph degree
    reaches 24 against a register maximum of 2,220.
    """
    pairs = []
    for batch in pds.dataset(PROC / "psc.parquet").to_batches(
            columns=["company_number", "psc_type", "name_norm", "dob_year",
                     "reg_number", "reg_country", "ceased_on"], batch_size=1_000_000):
        d = batch.to_pandas()
        if current_only:
            d = d[_is_current(d.ceased_on)]
        individual = d.psc_type == "individual"
        key = pd.Series(index=d.index, dtype=object)
        key[individual] = ("I|" + d.name_norm[individual].astype(str)
                           + "|" + d.dob_year[individual].astype(str))
        corp = ~individual
        resolved = d.reg_number[corp].map(ch_number)
        key[corp] = "C|" + resolved.fillna(d.name_norm[corp].astype(str)
                                           + "|" + d.reg_country[corp].astype(str))
        # A row with NO key material -- the 534 `super-secure` filings (psc_type's fourth value,
        # nameless by law) and a handful of blank-named rows -- is not an owner anyone can count.
        # Until 8 Sep they all shared the key "C||", a phantom "controller" of 344 companies that
        # cleared the cut and flagged one sampled company; the graph builder skips such rows, so
        # the prediction and the graph disagreed by exactly that company (found by diffing them).
        name_blank = d.name_norm.fillna("").astype(str).str.strip() == ""
        keyless = name_blank & (resolved.reindex(d.index).isna())
        pairs.append(d.assign(k=key)[~keyless][["k", "company_number"]].drop_duplicates())
    pairs = pd.concat(pairs, ignore_index=True).drop_duplicates()
    return pairs, pairs.groupby("k").company_number.size()


def flag_controller(scope, pairs, counts, threshold=CONTROL_COMPANIES):
    big = counts[counts > threshold].index
    hit = pairs[pairs.k.isin(big) & pairs.company_number.isin(scope)]
    return set(hit.company_number), len(big)


# --------------------------------------------------------------------------- rule 4


def officer_appointments(current_only=False):
    """officer_key -> number of distinct sampled companies. In-graph degree, and that is the point.

    The officers pull covered every sampled company, so this count is real inside the graph and
    needs no stamp — the one rule whose identity comes from the register itself, since
    `person_number` is assigned by Companies House and, measured on this data, never maps to more
    than one name.
    """
    off = pd.read_parquet(SCOPE / "officers.parquet",
                          columns=["company_number", "officer_key", "resigned_on"])
    off = off[off.officer_key.astype(str).str.strip() != ""]
    if current_only:
        off = off[_is_current(off.resigned_on)]
    return off, off.groupby("officer_key").company_number.nunique()


def flag_officer(off, per_officer, threshold=OFFICER_APPOINTMENTS):
    big = per_officer[per_officer > threshold].index
    return set(off[off.officer_key.isin(big)].company_number), len(big)


# --------------------------------------------------------------------------- the count


def red_flag_count(scope, flags):
    """companies -> how many of the four rules fire on each. 0 to 4 (no fifth indicator)."""
    count = pd.Series(0, index=sorted(scope), dtype=int)
    for flagged in flags.values():
        hit = sorted(set(flagged) & scope)
        if hit:
            count.loc[hit] += 1
    return count


# --------------------------------------------------------------------------- CLI


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--scope", default=None, help="company-number list (default: the drawn sample)")
    ap.add_argument("--current-only", action="store_true",
                    help="report the other reading: current filings and appointments only")
    ap.add_argument("--sweeps", action="store_true", help="also print the threshold sweeps")
    args = ap.parse_args()

    scope = load_scope(args.scope)
    n = len(scope)
    cur = args.current_only
    print(f"scope: {n:,} companies   reading: "
          f"{'CURRENT FILINGS ONLY' if cur else 'current + ceased (the rule as fixed)'}\n")

    def pct(k):
        return f"{k:,} ({100 * k / n:.2f}%)"

    print("clustering the register for rule 1 (~3 min)...")
    occ = hub_occupancy(scope)
    hub = flag_hub(occ)
    print(f"rule 1  address hub        occupancy > {HUB_OCCUPANCY}          {pct(len(hub))}")

    layering, _ = flag_layering(scope, current_only=cur)
    print(f"rule 2  ownership layering depth >= {LAYER_DEPTH}, cycles      {pct(len(layering))}")

    pairs, counts = control_counts(current_only=cur)
    controller, n_controllers = flag_controller(scope, pairs, counts)
    print(f"rule 3  outlier controller > {CONTROL_COMPANIES} companies      {pct(len(controller))}"
          f"   from {n_controllers:,} controllers")

    off, per_officer = officer_appointments(current_only=cur)
    officer, n_officers = flag_officer(off, per_officer)
    print(f"rule 4  outlier officer    > {OFFICER_APPOINTMENTS} appointments   {pct(len(officer))}"
          f"   from {n_officers:,} officers")

    flags = {"hub": hub, "layering": layering, "controller": controller, "officer": officer}
    count = red_flag_count(scope, flags)
    print("\nred-flag count, 0 to 4")
    for k in range(5):
        print(f"  {k} flags  {pct(int((count == k).sum()))}")
    print(f"  3 or more {pct(int((count >= 3).sum()))}   <- Global Witness's headline band")

    print("\npairwise co-occurrence")
    names = list(flags)
    print("            " + "".join(f"{m:>12}" for m in names))
    for a in names:
        print(f"{a:>11} " + "".join(f"{len(flags[a] & flags[b]):>12,}" for b in names))

    if args.sweeps:
        print("\nthreshold sweeps (§3.7.4 reports these beside the fixed cut)")
        for t in HUB_SWEEP:
            print(f"  rule 1  > {t:>5} occupancy    {pct(len(flag_hub(occ, t)))}")
        for t in CONTROL_SWEEP:
            hit, k = flag_controller(scope, pairs, counts, t)
            print(f"  rule 3  > {t:>5} companies    {pct(len(hit))}   from {k:,} controllers")
        for t in OFFICER_SWEEP:
            hit, k = flag_officer(off, per_officer, t)
            print(f"  rule 4  > {t:>5} appointments {pct(len(hit))}   from {k:,} officers")
        for d in (2, 3, 4, 5):
            hit, _ = flag_layering(scope, current_only=cur, depth=d)
            print(f"  rule 2  depth >= {d}          {pct(len(hit))}")

    print("\nThese predict what the Cypher returns at step 8; the graph is the authority.")


if __name__ == "__main__":
    main()
