#!/usr/bin/env python3
# New in this build (8 Sep 2026, plan step 8). Reads and writes only through scripts/paths.py.
"""
Step 8: execute the four rules on the live property graph, produce the red-flag count and the weak
labels, and export every ranked list. Then Neo4j is stopped by hand for the walk (step 9).

WHAT RUNS. The Cypher in scripts/rules.py, unchanged, on database env.neo4j_database() -- once
counting ceased filings and ended appointments (the headline reading) and once on current
ones only. The patterns match every Company node, so every result is restricted afterwards to the
50,000 in-scope companies (49,500 sampled + 500 synthetic; the loader stamps `in_scope`): without
that, rule 3 returns the expansion companies and rule 4 counts ICIJ officers (776 and 105 busy agents
instead of 617 and 9 on the 8 Sep audit). The restriction is by the company's own number, which is
exactly what rules.py's parquet prediction restricts on, so the two are comparable row for row.

WHAT IS WRITTEN, all under out/rules/ (gitignored):
    rule_<hub|layering|controller|officer>_<all|current>.parquet
                          THE FULL RANKING: one row per in-scope company (50,000), ordered on the
                          rule's own quantity (occupancy, chain depth, stamped control count,
                          appointments), rank 1 the strongest, `flagged` marking the rows above the
                          cut, and the triggering evidence -- the address key, the chain of company
                          numbers from the company upward, the controller's id, the officer's id.
                          The whole ranking is what layer 2's plant metrics read (draft 3.7.3); the
                          flagged rows alone are what the rule returns. The flagged set is asserted
                          equal to what rules.py's own Cypher returns, so the ranking query cannot
                          drift from the rule's definition.
    red_flag_count.parquet
                          every in-scope company: the four flags on the headline reading, red_flags
                          0-4, occupancy (the tie-breaker), and whether a "no PSC" statement is filed
                          (a company property, NEVER summed into the count)
    weak_label_table.parquet   the random forest's training input (draft 3.6.5): company, the four
                          flags, red_flags, label = red_flags > 0. No synthetic marker: the answer
                          key stays outside
    judging_rules.parquet the rules arm's ONE list for blind judging (judging_protocol.md 2.1):
                          companies ordered by red_flags desc, occupancy desc, number; synthetic
                          companies dropped AS THEY APPEAR, stopping at the 100th real one
    rules_run.json        counts, timings, the sweeps (flagged-set size per rule at every sweep
                          threshold, Table 4.9), the plant share of each raw top 100 (R35), the check

THE CHECK (--check, on by default). rules.py PREDICTS what the Cypher returns from the parquet files.
The live result must equal the prediction on the 49,500 real companies except where a held-out edge
(data/scope/heldout_edges.parquet, hidden from both representations at step 7) removed what the rule
reads. Anything the graph flags that the prediction does not, or anything predicted that no held-out
edge explains, is a defect and the run exits 1. On 8 Sep the diff was 167 hub, 13 layering and 2
controller companies, every one a held-out edge, and nothing else; on the 12 Sep run of record it was
250, 125 and 19, likewise all held-out edges.

RANKING CONVENTIONS. Rule 2's cycle members have no depth ("a cycle has no longest path"); they are
flagged on the same footing as a depth-2 chain and ranked as depth 2 with `cycle = True`. Rule 4's
`appointments` is the officer's distinct companies in the graph, which for a sampled officer are
sampled companies only, so the count is the same quantity rules.py counts.

Usage:
    python scripts/run_rules.py               # both readings, sweeps, check, exports
    python scripts/run_rules.py --no-check    # skip the 4-minute parquet prediction
"""
import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import console_utf8                                                     # noqa: E402
console_utf8.enable()
from paths import OUT, SCOPE, assert_not_shared                         # noqa: E402
import rules                                                            # noqa: E402

OUT_DIR = OUT / "rules"
READINGS = ("all", "current")
THRESHOLD = {"hub": rules.HUB_OCCUPANCY, "layering": rules.LAYER_DEPTH,
             "controller": rules.CONTROL_COMPANIES, "officer": rules.OFFICER_APPOINTMENTS}
SWEEP = {"hub": rules.HUB_SWEEP, "layering": (2, 3, 4), "controller": rules.CONTROL_SWEEP,
         "officer": rules.OFFICER_SWEEP}
MEASURE = {"hub": "occupancy", "layering": "depth", "controller": "controls", "officer": "appointments"}


def cypher(name, reading):
    """The pattern from rules.py, on current filings only when reading == 'current'."""
    q = rules.CYPHER[name]
    if reading == "current":
        q = (q.replace("HAS_BENEFICIAL_OWNER|HAD_BENEFICIAL_OWNER", "HAS_BENEFICIAL_OWNER")
              .replace("HAS_OFFICER|HAD_OFFICER", "HAS_OFFICER")
              .replace("control_count", "control_count_current"))
    return q


def _rel(reading):
    """Ownership and officer relationship alternatives for a reading."""
    if reading == "current":
        return "HAS_BENEFICIAL_OWNER", "HAS_OFFICER", "control_count_current"
    return "HAS_BENEFICIAL_OWNER|HAD_BENEFICIAL_OWNER", "HAS_OFFICER|HAD_OFFICER", "control_count"


def full_ranking(session, name, reading, scope):
    """Every in-scope company with the rule's own quantity and its triggering evidence, unranked.

    These are NOT the rule definitions -- rules.py's CYPHER is -- they are the same quantities read
    for every company so the ranking runs below the cut; main() asserts that the rows above the cut
    here are exactly the companies the rule's own Cypher returns.
    """
    own, off, stamp = _rel(reading)
    if name == "hub":
        q = ("MATCH (c:Company) WHERE c.in_scope OPTIONAL MATCH (c)-[:REGISTERED_AT]->(a:Address) "
             "RETURN c.number AS company, a.key AS address, coalesce(a.occupancy, 0) AS occupancy")
    elif name == "controller":
        q = (f"MATCH (c:Company) WHERE c.in_scope OPTIONAL MATCH (c)-[:{own}]->(a) "
             f"WITH c, a ORDER BY coalesce(a.{stamp}, 0) DESC "
             f"WITH c, collect(a)[0] AS top "
             f"RETURN c.number AS company, coalesce(top.key, top.number) AS controller, "
             f"       coalesce(top.{stamp}, 0) AS controls")
    elif name == "officer":
        # an officer's appointments are counted over the WHOLE graph, as the rule counts them,
        # then each in-scope company takes its busiest officer
        q = (f"MATCH (c:Company)-[:{off}]->(a) WITH a, count(DISTINCT c) AS n "
             f"MATCH (c2:Company)-[:{off}]->(a) WHERE c2.in_scope "
             f"WITH c2, a, n ORDER BY n DESC WITH c2, collect(a.key)[0] AS officer, max(n) AS appointments "
             f"RETURN c2.number AS company, officer, appointments")
    else:
        # the longest company-to-company chain upward from each company, with its nodes; a
        # company with no corporate owner gets depth 0 and an empty chain
        q = (f"MATCH (c:Company) WHERE c.in_scope "
             f"OPTIONAL MATCH p = (c)-[:{own}*1..28]->(o:Company) WHERE all(n IN nodes(p) WHERE n:Company) "
             f"WITH c, p ORDER BY length(p) DESC WITH c, collect(p)[0] AS longest "
             f"RETURN c.number AS company, coalesce(length(longest), 0) AS depth, "
             f"       [n IN coalesce(nodes(longest), []) | n.number] AS chain")
    df = pd.DataFrame([r.data() for r in session.run(q)])
    df["company"] = df.company.astype(str)
    if name == "officer":
        # 655 sampled companies (and 3 synthetic ones) have no officer on file; they rank at zero appointments
        missing = sorted(scope - set(df.company))
        df = pd.concat([df, pd.DataFrame({"company": missing, "officer": "", "appointments": 0})], ignore_index=True)
    if name == "layering":
        cyc = pd.DataFrame([r.data() for r in session.run(cypher("layering_cycles", reading))], columns=["company", "depth"])
        df["cycle"] = df.company.isin(set(cyc.company.astype(str)))
        df["chain"] = df.chain.map(lambda xs: ";".join(map(str, xs)) if isinstance(xs, (list, tuple)) else "")
    return df


def rank(df, name, threshold):
    """Order on the rule's quantity, rank 1 the strongest, and mark the rows above the cut."""
    m = MEASURE[name]
    if name == "layering":
        flagged = (df.depth >= threshold) | df.cycle
        key = df.depth.where(~df.cycle | (df.depth >= threshold), threshold)   # a cycle ranks as depth 2
        df = df.assign(_key=key)
        df = df.sort_values(["_key", "company"], ascending=[False, True]).drop(columns="_key")
    else:
        flagged = df[m] > threshold
        df = df.sort_values([m, "company"], ascending=[False, True])
    df = df.assign(flagged=flagged.loc[df.index]).reset_index(drop=True)
    df.insert(0, "rank", range(1, len(df) + 1))
    return df


def run_rule(session, name, reading, threshold, scope):
    """The rule's OWN Cypher (rules.py), in-scope rows only: the definition the ranking is checked against."""
    t0 = time.perf_counter()
    if name == "layering":
        q = cypher("layering", reading).replace("*2..28", f"*{threshold}..28")
        rows = [r.data() for r in session.run(q)]
        df = pd.DataFrame(rows, columns=["company", "depth"])
        df["cycle"] = False
        cyc = [r.data() for r in session.run(cypher("layering_cycles", reading))]
        dc = pd.DataFrame(cyc, columns=["company", "depth"])
        dc["depth"] = rules.LAYER_DEPTH       # flagged on the footing of a depth-2 chain
        dc["cycle"] = True
        df = pd.concat([df, dc], ignore_index=True)
        # a company both deep and cyclic keeps its depth and its cycle flag
        df = (df.sort_values(["company", "cycle"], ascending=[True, False])
                .groupby("company", as_index=False).agg(depth=("depth", "max"), cycle=("cycle", "max")))
    else:
        rows = [r.data() for r in session.run(cypher(name, reading), threshold=threshold)]
        df = pd.DataFrame(rows)
    if df.empty:
        df = pd.DataFrame(columns=["company", MEASURE[name]])
    df["company"] = df.company.astype(str)
    all_rows = len(df)
    df = df[df.company.isin(scope)].copy()
    df = df.sort_values([MEASURE[name], "company"], ascending=[False, True]).reset_index(drop=True)
    df.insert(0, "rank", range(1, len(df) + 1))
    return df, all_rows, time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--out", default=str(OUT_DIR))
    ap.add_argument("--no-check", action="store_true", help="skip the parquet-prediction check")
    ap.add_argument("--no-sweeps", action="store_true")
    args = ap.parse_args()
    out = assert_not_shared(Path(args.out))
    out.mkdir(parents=True, exist_ok=True)

    from neo4j import GraphDatabase
    from env import neo4j_credentials, neo4j_database
    uri, user, pwd = neo4j_credentials()
    database = neo4j_database()
    driver = GraphDatabase.driver(uri, auth=(user, pwd))
    try:
        driver.verify_connectivity()
    except Exception as exc:
        sys.exit(f"ERROR: cannot reach Neo4j at {uri}: {type(exc).__name__}. Start it in Neo4j Desktop.")

    report = {"database": database, "started": time.strftime("%Y-%m-%d %H:%M"), "thresholds": THRESHOLD,
              "rules": {}, "sweeps": {}, "plant_share_raw_top100": {}, "check": None}
    t_all = time.perf_counter()
    with driver.session(database=database) as s:
        # ---- the scope, from the graph itself, and the tie-breaker and the statement property
        base = pd.DataFrame([r.data() for r in s.run(
            "MATCH (c:Company) WHERE c.in_scope "
            "OPTIONAL MATCH (c)-[:REGISTERED_AT]->(a:Address) "
            "RETURN c.number AS company, coalesce(a.occupancy, 0) AS occupancy, "
            "       coalesce(c.psc_statement, '') CONTAINS 'no-individual-or-entity-with-signficant-control' AS no_psc_statement")])
        base["company"] = base.company.astype(str)
        scope = set(base.company)
        if len(scope) != 50_000:
            sys.exit(f"expected 50,000 in-scope companies, found {len(scope):,}")
        _key = pd.read_parquet(SCOPE / "answer_key.parquet", columns=["company_number", "kind"])
        _key["company_number"] = _key.company_number.astype(str)
        synthetic = set(_key.company_number)                       # plants AND twins: all stripped
        # R35 asks for the PLANT share of each raw top 100; twins are reported separately as a
        # false-positive rate at every k (draft 3.7.3). Counting every synthetic company under a
        # key named `plant_share_raw_top100` was corrected on 18 Sep 2026, in the same pass as the
        # identical slip in score.py. No recorded figure moves -- no twin sits in any raw top 100
        # on any of the nine lists -- but the label and the quantity now agree.
        plants = set(_key.loc[_key.kind == "plant", "company_number"])
        real = scope - synthetic
        print(f"Database `{database}`: {len(scope):,} in-scope companies ({len(real):,} real, {len(synthetic):,} synthetic)")

        # ---- the four rules, two readings: the rule's own Cypher, then the full ranking, asserted equal
        frames, rankings = {}, {}
        for reading in READINGS:
            for name in rules.RULES:
                df, all_rows, secs = run_rule(s, name, reading, THRESHOLD[name], scope)
                frames[(name, reading)] = df
                t1 = time.perf_counter()
                full = rank(full_ranking(s, name, reading, scope), name, THRESHOLD[name])
                if len(full) != len(scope) or set(full.company) != scope:
                    sys.exit(f"{name}/{reading}: the full ranking has {len(full):,} rows, not one per in-scope company")
                hits = set(full[full.flagged].company)
                if hits != set(df.company):
                    sys.exit(f"{name}/{reading}: the ranking's flagged set ({len(hits):,}) differs from the rule's own "
                             f"Cypher ({len(df):,}): {sorted(hits ^ set(df.company))[:10]}")
                rankings[(name, reading)] = full
                full.to_parquet(out / f"rule_{name}_{reading}.parquet", index=False)
                n_synth = int(df.company.isin(synthetic).sum())
                report["rules"][f"{name}_{reading}"] = {
                    "flagged_in_scope": int(len(df)), "real": int(len(df)) - n_synth, "synthetic": n_synth,
                    "rows_before_scope_filter": int(all_rows), "ranking_rows": int(len(full)),
                    "seconds": round(secs + time.perf_counter() - t1, 1)}
                top100 = full.head(100)
                report["plant_share_raw_top100"][f"{name}_{reading}"] = int(top100.company.isin(plants).sum())
                print(f"  rule {name:<10} {reading:<8} {len(df):>7,} flagged of {len(full):,} ranked "
                      f"({len(df) - n_synth:,} real + {n_synth} synthetic; {all_rows:,} before the scope filter; "
                      f"{secs + time.perf_counter() - t1:.0f}s)")

        # ---- the red-flag count on the headline reading, and the weak labels
        rf = base.copy()
        for name in rules.RULES:
            rf[name] = rf.company.isin(set(frames[(name, "all")].company))
        rf["red_flags"] = rf[list(rules.RULES)].sum(axis=1).astype(int)
        rf = rf.sort_values(["red_flags", "occupancy", "company"], ascending=[False, False, True]).reset_index(drop=True)
        rf.to_parquet(out / "red_flag_count.parquet", index=False)
        dist = rf.red_flags.value_counts().sort_index()
        report["red_flag_distribution"] = {int(k): int(v) for k, v in dist.items()}
        report["red_flag_distribution_real_only"] = {int(k): int(v) for k, v in
                                                     rf[rf.company.isin(real)].red_flags.value_counts().sort_index().items()}
        print("  red-flag count (all in scope): " + ", ".join(f"{k} flags {v:,}" for k, v in dist.items()))
        rf[["company", *rules.RULES, "red_flags"]].assign(label=rf.red_flags > 0).to_parquet(
            out / "weak_label_table.parquet", index=False)

        # ---- the judging list: top 100 REAL, synthetic dropped as they appear (protocol 2.1)
        raw100 = rf.head(100)
        report["plant_share_raw_top100"]["red_flag_count"] = int(raw100.company.isin(plants).sum())
        judged = rf[~rf.company.isin(synthetic)].head(100).copy()
        judged.insert(0, "rank", range(1, len(judged) + 1))
        judged["stripped_rank"] = judged.index + 1     # position in the full ranking before stripping
        judged.to_parquet(out / "judging_rules.parquet", index=False)
        print(f"  judging list: 100 real companies; the raw top 100 held {report['plant_share_raw_top100']['red_flag_count']} plants")

        # ---- sweeps (Table 4.9), read off the full rankings rather than re-queried
        if not args.no_sweeps:
            for name in rules.RULES:
                full = rankings[(name, "all")]
                at_cut = set(full[full.flagged].company)
                for th in SWEEP[name]:
                    got = set(rank(full.drop(columns=["rank", "flagged"]), name, th).query("flagged").company)
                    report["sweeps"][f"{name}@{th}"] = {"flagged": len(got), "overlap_with_published_cut": len(got & at_cut)}
            print("  sweeps: " + ", ".join(f"{k} {v['flagged']:,}" for k, v in report["sweeps"].items()))
    driver.close()

    # ---- the check against rules.py's prediction on the 49,500 real companies
    if not args.no_check:
        print("Checking the live result against rules.py's parquet prediction (~4 min) ...")
        held = pd.read_parquet(SCOPE / "heldout_edges.parquet") if (SCOPE / "heldout_edges.parquet").exists() else None
        held_by = {rel: set(held[held.rel == rel]["from"].astype(str)) for rel in held.rel.unique()} if held is not None else {}
        sample = rules.load_scope()
        pred = {}
        pred["hub"] = rules.flag_hub(rules.hub_occupancy(sample))
        pred["layering"], _ = rules.flag_layering(sample)
        pairs, counts = rules.control_counts()
        pred["controller"], _ = rules.flag_controller(sample, pairs, counts)
        off, per = rules.officer_appointments()
        pred["officer"], _ = rules.flag_officer(off, per)
        explains = {"hub": held_by.get("REGISTERED_AT", set()),
                    "layering": held_by.get("HAS_BENEFICIAL_OWNER", set()),
                    "controller": held_by.get("HAS_BENEFICIAL_OWNER", set()), "officer": set()}
        check, bad = {}, 0
        for name in rules.RULES:
            live = set(frames[(name, "all")].company) & real
            p = set(pred[name]) & sample
            only_live, only_pred = live - p, p - live
            unexplained = only_pred - explains[name]
            check[name] = {"live_real": len(live), "predicted": len(p), "only_live": len(only_live),
                           "only_predicted": len(only_pred), "only_predicted_unexplained": sorted(unexplained)[:20]}
            bad += len(only_live) + len(unexplained)
            print(f"  {name:<10} live {len(live):>6,}  predicted {len(p):>6,}  only-live {len(only_live)}  "
                  f"only-predicted {len(only_pred)} (held-out edges explain {len(only_pred) - len(unexplained)})")
        report["check"] = {"passed": bad == 0, "rules": check}
        if bad:
            print("*** the live result and the prediction DISAGREE beyond the held-out edges; see rules_run.json")

    report["minutes"] = round((time.perf_counter() - t_all) / 60, 1)
    (out / "rules_run.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Written under {out} in {report['minutes']} min. Next: stop Neo4j in Desktop, then transfer\\launch_full.ps1")
    if report["check"] and not report["check"]["passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
