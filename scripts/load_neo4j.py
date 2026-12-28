#!/usr/bin/env python3
# New in this build (8 Sep 2026, plan step 7): rewritten, not copied, from the first build's
# scripts/load_neo4j.py (archive_first_build/, commit 43a5d4a), which is reference only.
"""
Write the one graph model to Neo4j: the property graph the four Cypher rules run on (step 8).

The graph is built ONCE by scripts/build_graph.py; this script only writes it. scripts/build_abox.py
writes the same model as the populated ontology, and scripts/verify_equivalence.py then counts the two
artefacts independently and compares them.

Schema (verify_equivalence.PROP_MAP and NEO4J_BOOKKEEPING are the contract):
    (:Company      {number, name, name_norm, status, incorporation_date, sic_codes, psc_statement,
                    control_count, control_count_current, in_register, in_scope, source})
    (:Person       {key, name, name_norm, nationality, dob_year, control_count,
                    control_count_current, source})
    (:Organisation {key, name, name_norm, control_count, control_count_current, source})
    (:Address      {key, address_text, postcode, occupancy, source})
    (:Jurisdiction {key, name})
    (:Company)-[:HAS_BENEFICIAL_OWNER|HAD_BENEFICIAL_OWNER {natures_of_control, ownership_band,
                                                           notified_on, ceased_on}]->(agent)
    (:Company)-[:HAS_OFFICER|HAD_OFFICER {role, appointed_on, resigned_on}]->(agent)
    (:Company)-[:REGISTERED_AT]->(:Address)      (:Organisation|:Company)-[:INCORPORATED_IN]->(:Jurisdiction)
    ICIJ: (agent)-[:LOCATED_AT]->(:Address), (agent)-[:LINKED_TO]->(agent), (agent)-[:INTERMEDIARY_FOR]->(:Company),
          each carrying {source: 'icij', status, start_date, end_date}

Absence is written as the EMPTY STRING for string properties (the ABox omits the property; the two
agree it is absent -- verify_equivalence._coverage_query explains why that matters) and as a missing
property for integers (dob_year None is not written).

`in_scope` marks the 50,000 companies the rules rank: the 49,500 sampled and the 500 synthetic. The
P2 expansion companies and the ICIJ entities are in the graph as context and are NOT in scope; the
step-8 executor filters on it, as rules.py's parquet-side prediction restricts itself to the sample.

Credentials come from .env through scripts/env.py (NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD), and the
target database from NEO4J_DATABASE (default `fraudgraph3`, created on first load). The DBMS's
default `neo4j` database is never written from here: it held the first build's pilot graph when
step 7 first ran, and the student emptied it later the same evening.

Usage:
    python scripts/load_neo4j.py --dry-run     # load the model and report; no connection
    python scripts/load_neo4j.py --wipe        # DESTRUCTIVE: clears the database first
    python scripts/load_neo4j.py
"""
import argparse
import pickle
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import console_utf8                                                     # noqa: E402
console_utf8.enable()
from build_graph import MODEL_PATH, KEY_FIELD, NODE_LABELS, EDGE_TYPES  # noqa: E402

BATCH = 10_000

CONSTRAINTS = [
    "CREATE CONSTRAINT company_number IF NOT EXISTS FOR (n:Company) REQUIRE n.number IS UNIQUE",
    "CREATE CONSTRAINT person_key IF NOT EXISTS FOR (n:Person) REQUIRE n.key IS UNIQUE",
    "CREATE CONSTRAINT org_key IF NOT EXISTS FOR (n:Organisation) REQUIRE n.key IS UNIQUE",
    "CREATE CONSTRAINT address_key IF NOT EXISTS FOR (n:Address) REQUIRE n.key IS UNIQUE",
    "CREATE CONSTRAINT juris_key IF NOT EXISTS FOR (n:Jurisdiction) REQUIRE n.key IS UNIQUE",
]
EDGE_ONLY = {"from_label", "from", "to_label", "to"}


def chunks(seq, n=BATCH):
    for i in range(0, len(seq), n):
        yield seq[i:i + n]


def node_rows(label, items):
    """Properties as Neo4j will hold them: None dropped (integer absence), strings kept."""
    rows = []
    for node in items.values():
        rows.append({k: v for k, v in node.items() if v is not None})
    return rows


def edge_rows(rows):
    out = []
    for e in rows:
        props = {k: (v if v is not None else "") for k, v in e.items() if k not in EDGE_ONLY}
        out.append({"from": e["from"], "to": e["to"], "props": props})
    return out


def write(model, uri, user, pwd, database, wipe, log=print):
    from neo4j import GraphDatabase
    driver = GraphDatabase.driver(uri, auth=(user, pwd))
    t0 = time.perf_counter()
    # This build's own database, created on first use. The DBMS's default `neo4j` is never touched
    # from here (it held the first build's 458,007-node pilot graph until 8 Sep; empty since).
    with driver.session(database="system") as s:
        s.run(f"CREATE DATABASE `{database}` IF NOT EXISTS")
        # CREATE DATABASE is asynchronous; a session opened before it is online fails with
        # 'Unable to retrieve routing information' (seen on the first load, 8 Sep).
        for _ in range(60):
            row = s.run(f"SHOW DATABASE `{database}` YIELD currentStatus RETURN currentStatus").single()
            if row and row["currentStatus"] == "online":
                break
            time.sleep(1)
        else:
            sys.exit(f"database `{database}` did not come online within 60 s")
    log(f"Database `{database}` online")
    with driver.session(database=database) as s:
        existing = s.run("MATCH (n) RETURN count(n) AS c").single()["c"]
        if existing and not wipe:
            sys.exit(f"ERROR: the database already holds {existing:,} nodes. Inspect it before loading; "
                     f"re-run with --wipe to clear it first (DESTRUCTIVE).")
        if wipe and existing:
            log(f"Wiping {existing:,} existing nodes ...")
            while True:
                n = s.run("MATCH (n) WITH n LIMIT 50000 DETACH DELETE n RETURN count(n) AS c").single()["c"]
                if not n:
                    break
        for c in CONSTRAINTS:
            s.run(c)

        for label in NODE_LABELS:
            rows = node_rows(label, model.nodes[label])
            kf = KEY_FIELD[label]
            for batch in chunks(rows):
                s.run(f"UNWIND $rows AS r MERGE (n:{label} {{{kf}: r.{kf}}}) SET n += r", rows=batch)
            log(f"  {label:<13} {len(rows):>9,} nodes")

        for rel in EDGE_TYPES:
            rows = model.edges[rel]
            if not rows:
                continue
            groups = {}
            for e in rows:
                groups.setdefault((e["from_label"], e["to_label"]), []).append(e)
            for (fl, tl), sub in groups.items():
                for batch in chunks(edge_rows(sub)):
                    s.run(f"UNWIND $rows AS r MATCH (a:{fl} {{{KEY_FIELD[fl]}: r.from}}) "
                          f"MATCH (b:{tl} {{{KEY_FIELD[tl]}: r.to}}) "
                          f"MERGE (a)-[e:{rel}]->(b) SET e += r.props", rows=batch)
            log(f"  {rel:<22} {len(rows):>9,} edges"
                + (f"   [{', '.join(f'{a}->{b}' for a, b in groups)}]" if len(groups) > 1 else ""))

        log("\nVerifying against the database:")
        bad = 0
        for label in NODE_LABELS:
            n = s.run(f"MATCH (n:{label}) RETURN count(n) AS c").single()["c"]
            ok = n == len(model.nodes[label])
            bad += not ok
            log(f"  {'OK ' if ok else '*** MISMATCH'} {label:<13} db={n:,} expected={len(model.nodes[label]):,}")
        for rel in EDGE_TYPES:
            n = s.run(f"MATCH ()-[e:{rel}]->() RETURN count(e) AS c").single()["c"]
            ok = n == len(model.edges[rel])
            bad += not ok
            log(f"  {'OK ' if ok else '*** MISMATCH'} {rel:<22} db={n:,} expected={len(model.edges[rel]):,}")
    driver.close()
    log(f"Loaded in {(time.perf_counter() - t0) / 60:.1f} min")
    if bad:
        sys.exit(f"*** {bad} count(s) differ between the model and the database")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=str(MODEL_PATH))
    ap.add_argument("--dry-run", action="store_true", help="load the model and report; do not connect")
    ap.add_argument("--wipe", action="store_true", help="DESTRUCTIVE: clear the database first")
    args = ap.parse_args()

    uri = user = pwd = database = None
    if not args.dry_run:
        # FAIL FAST, before anything is loaded from disk: a stopped instance should cost seconds.
        from neo4j import GraphDatabase
        from env import neo4j_credentials, neo4j_database
        uri, user, pwd = neo4j_credentials()
        database = neo4j_database()
        try:
            probe = GraphDatabase.driver(uri, auth=(user, pwd))
            probe.verify_connectivity()
            probe.close()
        except Exception as exc:
            sys.exit("\n".join([
                f"ERROR: cannot reach the database at {uri}. Nothing was loaded.",
                f"  {type(exc).__name__}: {str(exc)[:200]}",
                "  - Start the instance in Neo4j Desktop and LEAVE DESKTOP OPEN; confirm http://localhost:7474.",
                "  - A stopped instance reports ServiceUnavailable, which looks like a bad password.",
                "  - If it IS running, try bolt:// rather than neo4j:// in .env."]))
        print(f"Database reachable at {uri}.")

    if not Path(args.model).exists():
        sys.exit(f"{args.model} not found: run scripts/build_graph.py first")
    with open(args.model, "rb") as fh:
        model = pickle.load(fh)
    n, e = model.counts()
    print(f"Model loaded from {args.model} (built {model.report.get('built', '?')}): "
          f"{sum(n.values()):,} nodes, {sum(e.values()):,} edges")
    for k, v in n.items():
        print(f"  {k:<22} {v:>9,}")
    for k, v in e.items():
        print(f"  {k:<22} {v:>9,}")
    if args.dry_run:
        print("\n--dry-run: nothing written.")
        return
    write(model, uri, user, pwd, database, args.wipe)


if __name__ == "__main__":
    main()
