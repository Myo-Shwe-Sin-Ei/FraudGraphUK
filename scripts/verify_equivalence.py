#!/usr/bin/env python3
# Carried over from the first build (its scripts/verify_equivalence.py, commit 43a5d4a) with the changes
# listed in scripts/PROVENANCE.md. Reads and writes only through scripts/paths.py.
"""
Verify that the populated OWL ABox and the Neo4j property graph are the SAME GRAPH.

WHY THIS EXISTS. "The two representations were verified equivalent across fourteen node and edge
classes" is a claim the Methods chapter (§3.3.1) makes. In the first build, until 2 Sep, it was established by running Cypher by hand and comparing the output to
`build_abox.py`'s printout by eye -- which is not a check that survives a rebuild, and there
have been four rebuilds. Every one of them re-opened the question and none of them re-answered
it in a form anyone could re-run. This makes the claim reproducible with one command.

WHAT EQUIVALENCE MEANS HERE. Both artefacts are built from `scripts/graph_rules.py`, so node
identity cannot drift by construction. What CAN drift is the loading: an edge type dropped, a
node minted in one builder and not the other, a merge that silently did nothing (which is
exactly the class of defect the unhashed-key bug of 2 Sep was). So the counts are taken
INDEPENDENTLY from each artefact -- the ABox by parsing the OWL file, Neo4j by querying the
live database -- and compared. Neither side is derived from the other, and neither is taken
from a builder's own report of what it thinks it wrote.

The fourteen classes: five node classes (Company, Person, Organisation, Address, Jurisdiction)
and nine object properties (hasOfficer, hadOfficer, hasBeneficialOwner, hadBeneficialOwner,
registeredAt, locatedAt, linkedTo, intermediaryFor, incorporatedIn). The two had* properties
are additions of the FraudGraph3 TBox.

WHAT COUNTS COULD NOT SEE, AND WHY THERE IS NOW A THIRD SECTION (added 3 Sep, first build).
Counting nodes and edges says the two graphs have the same SHAPE. It says nothing about what
the nodes CARRY, and on 3 Sep that gap turned out to be real: `birthYear` has zero assertions
in the ABox while every Neo4j Person carries `dob_year`, and `incorporationDate` has three --
the proof-of-concept individuals -- while every Neo4j Company carries `incorporation_date`.
Both had been true since the first build and every "equivalence holds" run had passed.
The first build's §12b had already noticed the same blind spot from the other direction, when officers were
re-ingested with eleven changed `name_norm` values and this script could not have flagged it.

That matters because the rules run on Neo4j and the embeddings train on the ABox: a rule
reading a property the ABox does not carry gives the rules arm information the embeddings never
saw. So PROPERTY COVERAGE is now compared per class, against an explicit map. The first build
encoded its two asymmetries as accepted; FraudGraph3 asserts both properties in the ABox
and declares NONE, so any asymmetry fails until it is declared here with its expected count. The
check also fails if a declared one silently disappears from the map, because a map that no
longer matches the graph is how this class of defect returns.

⚠ The ABox side of that section is a STREAMING iterparse pass (~10 s, flat memory), not the
rdflib parse, so it runs even under `--skip-abox`. It is deliberately independent of the
triple-level parse above: if the two ever disagreed about a node count, that is itself a finding.

Beyond equivalence it re-runs the two substantive checks that a rebuild can move, because
they are the ones that were wrong before and were caught only by looking:
  - cross-layer edges and the companies that share an Address with an ICIJ entity (the ICIJ
    layer is in the graph only while this is non-zero; it was zero until 2 Sep)
  - the occupancy zero-rate (a 26.4% defect hid here, and the shared-address rule keys off it)

FraudGraph3, added at step 7 (8 Sep): every held-out edge (data/scope/heldout_edges.parquet,
written by build_graph.py for layer 3's link-prediction check) must be ABSENT on both sides, and
every synthetic company in the answer key must be PRESENT on both -- see step7_checks(). (The
register-wide controller count was the third item and is DONE: it is named `controlCount` /
`controlCountCurrent` and PROP_MAP pairs it below.) PROP_MAP below already describes the rebuilt graph
(birthYear and incorporationDate asserted, pscStatement added, leiCode removed), so it
FAILS against a first-build ABox by design.

Usage:
    python scripts/verify_equivalence.py
    python scripts/verify_equivalence.py --skip-abox     # Neo4j-side checks only (fast)
"""
import argparse
import sys
import time
from collections import Counter
from pathlib import Path

import console_utf8            # UTF-8 stdout/stderr on Windows; one definition, see that module
console_utf8.enable()

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import ONTOLOGY          # noqa: E402

ABOX = ONTOLOGY / "fraudgraphuk_populated.owl"
FG = "http://fraudgraphuk.org/onto#"    # schema (TBox), and the 8 hand-built PoC individuals
ID = "http://fraudgraphuk.org/id/"      # ABox individuals minted from the data

# ⚠ THE TWO NAMESPACES ARE NOT INTERCHANGEABLE, and conflating them fakes a mismatch.
# The TBox carries EIGHT hand-built proof-of-concept individuals (companies 06155926 /
# 09543043 / 12054741 and their addresses, persons and jurisdiction) which live in `onto#`,
# were chosen from the whole register rather than the sampled scope, and therefore have no
# Neo4j counterpart -- correctly so. Counting every individual of a class
# would report Company short by 3, Person by 2, Address by 2 and Jurisdiction by 1 against a
# graph that is in fact equivalent. Equivalence is asserted over the `id/` namespace only, and
# the PoC individuals are reported separately so the exclusion is visible rather than silent.

# OWL class -> Neo4j label
NODE_CLASSES = [
    ("Company", "Company"),
    ("Person", "Person"),
    ("Organisation", "Organisation"),
    ("Address", "Address"),
    ("Jurisdiction", "Jurisdiction"),
]

# OWL object property -> Neo4j relationship type
EDGE_PROPS = [
    ("hasOfficer", "HAS_OFFICER"),
    ("hadOfficer", "HAD_OFFICER"),
    ("hasBeneficialOwner", "HAS_BENEFICIAL_OWNER"),
    ("hadBeneficialOwner", "HAD_BENEFICIAL_OWNER"),
    ("registeredAt", "REGISTERED_AT"),
    ("locatedAt", "LOCATED_AT"),
    ("linkedTo", "LINKED_TO"),
    ("intermediaryFor", "INTERMEDIARY_FOR"),
    ("incorporatedIn", "INCORPORATED_IN"),
]

# ---------------------------------------------------------------------------------------------
# PROPERTY COVERAGE MAP -- what each class is supposed to CARRY on each side.
#
# (owl_class, abox_property, neo4j_label, neo4j_property, status)
#
#   "paired"      both sides carry it; the per-class counts must be EQUAL or it is a failure.
#   "label-only"  the ABox carries it as `rdfs:label` and not as a data property. The name is
#                 still in the embedding input -- rdfs:label is the lexical channel OWL2Vec*
#                 reads -- so this is a modelling difference, not an information loss. Compared
#                 as label coverage against the Neo4j property.
#   "abox-absent" an ACCEPTED asymmetry with its expected ABox count. The first build carried
#                 two (birthYear, incorporationDate). FraudGraph3 asserts
#                 both in the ABox, so the list is EMPTY and must stay empty: a rule
#                 reading a property the ABox lacks gives the rules arm information the
#                 embeddings never saw. The status is kept so a future asymmetry has to be
#                 declared here, with a number, rather than discovered.
#   "neo4j-only"  deliberately Neo4j-side only, with the reason recorded where it was decided.
#
# ⚠ If a run reports a property the ABox carries that is NOT in this map, that is the drift this
# section exists to catch -- add it here deliberately, having decided which status it has.
PROP_MAP = [
    ("Company",      "companyName",       "Company",      "name",              "paired"),
    ("Company",      "companyNumber",     "Company",      "number",            "paired"),
    ("Company",      "companyStatus",     "Company",      "status",            "paired"),
    ("Company",      "sicCode",           "Company",      "sic_codes",         "paired"),
    ("Company",      "incorporationDate", "Company",      "incorporation_date", "paired"),
    ("Company",      "pscStatement",      "Company",      "psc_statement",     "paired"),
    ("Person",       "personName",        "Person",       "name",              "paired"),
    ("Person",       "nationality",       "Person",       "nationality",       "paired"),
    ("Person",       "birthYear",         "Person",       "dob_year",          "paired"),
    # 7 Sep 2026: the register-wide controller stamp rule 3 thresholds on. TWO properties,
    # so that whether ceased control counts stays a query parameter rather than a build-time
    # commitment. Declared on Agent in the TBox, so both subclasses carry them.
    ("Person",       "controlCount",        "Person",       "control_count",         "paired"),
    ("Person",       "controlCountCurrent", "Person",       "control_count_current", "paired"),
    ("Organisation", "controlCount",        "Organisation", "control_count",         "paired"),
    ("Organisation", "controlCountCurrent", "Organisation", "control_count_current", "paired"),
    # Step 7 (8 Sep): a corporate owner that resolves to a Companies House number is a Company node,
    # and rule 3 counts corporate controllers too (126 at >=100), so the stamp sits on
    # Company as well. Company is a subclass of Organisation, of Agent, so the TBox already allows it.
    ("Company",      "controlCount",        "Company",      "control_count",         "paired"),
    ("Company",      "controlCountCurrent", "Company",      "control_count_current", "paired"),
    ("Organisation", None,                "Organisation", "name",              "label-only"),
    ("Address",      "addressText",       "Address",      "address_text",      "paired"),
    ("Address",      "postcode",          "Address",      "postcode",          "paired"),
    ("Address",      None,                "Address",      "occupancy",         "neo4j-only"),
    ("Jurisdiction", "jurisdictionName",  "Jurisdiction", "name",              "paired"),
]

# Expected ABox coverage for accepted asymmetries. EMPTY in FraudGraph3 (see above). A row
# added here must also be added to PROP_MAP with status "abox-absent", and vice versa.
# ✔ Done 7 Sep 2026: the register-wide controller count is stamped in BOTH representations
# as controlCount / controlCountCurrent (Neo4j: control_count / control_count_current) and is
# paired in PROP_MAP above. It is the only quantity a rule thresholds on that the embedding arms
# cannot recover from structure -- no walk reaches companies that are not in the graph, and a data
# property is invisible to TransE (draft 3.6.2) -- which is stated in draft 3.5 and 6.2.2 beside
# the rule rather than left to be discovered in the results.
# A jurisdiction's secrecy score is deliberately NOT a graph property (6 Sep). It is a dated
# third-party assessment rather than a registry fact; it would not have equalised the two embedding
# arms, since TransE trains on object properties alone (draft 3.6.2); and the same question was
# already settled this way for address occupancy. The rule that read those scores was itself
# dropped on 6 Sep -- "rule 4" now means the outlier-officer rule -- so nothing reads a
# score, nothing is paired here, and nothing is stamped on either side.
ABOX_ABSENT_EXPECTED = {}

# Neo4j-side bookkeeping that has no ABox counterpart BY DESIGN, listed so it is visible rather
# than looking like an omission. `occupancy` is in PROP_MAP because a Cypher rule is defined on
# it and it therefore needs the argument in Methods §3.3; the other four are pure loader plumbing.
NEO4J_BOOKKEEPING = {
    "name_norm":   "normalised name, a matching artefact -- the ABox keeps the raw name",
    "in_register": "whether the company was in the register file or minted from PSC alone",
    "in_scope":    "the 50,000 companies the rules rank (49,500 sampled + 500 synthetic); the P2 "
                   "expansion companies and ICIJ entities are context, not scope (step 7, 8 Sep)",
    "source":      "which feed a node arrived on; a FAMILY of values, see substantive_checks",
    "key":         "the hash the node is keyed on; the ABox carries it inside the IRI instead",
    "occupancy":   "companies at an address, computed register-wide (decided 26 Aug; see the "
                   "first build's load_neo4j.py docstring). Rule 1 is defined on it -- the defence is that "
                   "the embeddings can learn it from Address degree, which the walks traverse",
}


def abox_counts(path, keep=None):
    """Count individuals per class and asserted triples per object property, from the OWL file.
    `keep`, if a list, receives the parsed graph so step7_checks() can query it."""
    import rdflib
    from rdflib.namespace import RDF

    print(f"Parsing the ABox ({path.stat().st_size / 1e6:.0f} MB) -- this takes a few minutes ...")
    t0 = time.perf_counter()
    g = rdflib.Graph()
    g.parse(str(path))
    print(f"  {len(g):,} triples parsed in {time.perf_counter() - t0:.0f}s")
    if keep is not None:
        keep.append(g)

    nodes, poc = Counter(), Counter()
    for cls, _ in NODE_CLASSES:
        for s in g.subjects(RDF.type, rdflib.URIRef(FG + cls)):
            if str(s).startswith(ID):
                nodes[cls] += 1
            else:
                poc[cls] += 1

    edges = Counter()
    for prop, _ in EDGE_PROPS:
        edges[prop] = sum(1 for s, _, o in g.triples((None, rdflib.URIRef(FG + prop), None))
                          if str(s).startswith(ID) and str(o).startswith(ID))
    return nodes, edges, poc


def abox_property_coverage(path):
    """Per class: how many `id/` individuals carry each data property, and how many are labelled.

    STREAMING, by design. `xml.etree.ElementTree.iterparse` holds one top-level individual's
    subtree at a time, so this costs ~10 s and flat memory on the first build's 207 MB file where the rdflib
    parse above costs minutes and several GB. That matters: this has to be runnable beside a
    live embedding run, which is exactly when someone will want to check a rebuild.

    ⚠ DIRECT CHILDREN ONLY. The RDF/XML nests -- a Company's `registeredAt` contains the whole
    `<fg:Address>` element -- so walking descendants would credit the Address's `postcode` to the
    Company. Nested individuals are still counted in their own right, because iterparse fires an
    end event for them too.
    """
    import xml.etree.ElementTree as ET

    FGT = "{" + FG + "}"
    LABEL = "{http://www.w3.org/2000/01/rdf-schema#}label"
    ABOUT = "{http://www.w3.org/1999/02/22-rdf-syntax-ns#}about"
    classes = {c for c, _ in NODE_CLASSES}

    cov = {c: Counter() for c in classes}
    n = Counter()
    labelled = Counter()
    multi_labelled = Counter()

    t0 = time.perf_counter()
    for _, el in ET.iterparse(str(path), events=("end",)):
        if not el.tag.startswith(FGT):
            continue
        cls = el.tag[len(FGT):]
        if cls not in classes:
            continue
        if not (el.get(ABOUT) or "").startswith(ID):
            continue            # `onto#` proof-of-concept individuals, excluded as everywhere else
        n[cls] += 1
        props, labels = set(), 0
        for ch in el:
            if ch.tag == LABEL:
                labels += 1
            elif ch.tag.startswith(FGT) and len(ch) == 0 and ch.text is not None:
                props.add(ch.tag[len(FGT):])     # a data property: a leaf with a literal value
        for p in props:
            cov[cls][p] += 1
        if labels:
            labelled[cls] += 1
        if labels > 1:
            multi_labelled[cls] += 1
    print(f"  ABox property census: {sum(n.values()):,} individuals "
          f"in {time.perf_counter() - t0:.0f}s")
    return cov, n, labelled, multi_labelled


def _coverage_query(label, prop):
    """Cypher for "how many :label nodes carry a NON-EMPTY `prop`".

    🔴 DO NOT SIMPLIFY THIS TO `count(n.prop)`. It is the obvious form and it is wrong here,
    because the two builders disagree about how to say "no value" (line references are to the
    first build's builders; this build's must keep the convention or update this note):

        build_abox.py:134   `if getattr(r, "status", ""):`  -- an empty value OMITS the property
        load_neo4j.py:108   `.fillna("")` then writes it unconditionally -- an empty value
                            becomes the EMPTY STRING, which Neo4j stores as a real property

    `count(n.status)` therefore counts the empty strings and answers a different question from
    the ABox side. With the naive form, seven of the first build's nine paired rows mismatched on a graph that
    is entirely correct -- companyStatus 107,191 vs 132,524, sicCode 48,182 vs 132,524,
    nationality 199,276 vs 249,032 -- and a check that cries wolf on its first real run is a
    check nobody reads again. Found 3 Sep by reading both builders, before the first run.

    `coalesce(toString(...), '')` is type-safe as well as null-safe: `dob_year` is an integer
    (or genuinely null -- the loader converts blanks with `int(...) if ... else None`), and
    comparing an integer to '' in Cypher yields null, which would silently exclude every row.

    ⚠ The empty-string convention itself is NOT a defect and is not worth a rebuild: both
    representations agree the value is absent, they just encode absence differently. It is one
    sentence for Methods, not a fix.
    """
    return (f"MATCH (n:`{label}`) "
            f"WHERE coalesce(toString(n.`{prop}`), '') <> '' "
            f"RETURN count(n) AS c")


def neo4j_property_coverage(session):
    """Per label: how many nodes carry each mapped property, plus every property actually present.

    "Carry" means a non-empty value, matching what the ABox side counts. See _coverage_query --
    the difference is not cosmetic and the obvious query is the wrong one.
    """
    cov = {}
    for cls, _, label, prop, status in PROP_MAP:
        if prop is None:
            continue
        cov[(label, prop)] = session.run(_coverage_query(label, prop)).single()["c"]

    # Everything the nodes actually carry, so a property added to the loader and to nothing else
    # shows up here instead of going unnoticed. Cheap: one scan per label over ~460k nodes.
    present = {}
    for _, label in NODE_CLASSES:
        q = f"MATCH (n:{label}) UNWIND keys(n) AS k RETURN DISTINCT k ORDER BY k"
        present[label] = [r["k"] for r in session.run(q)]
    return cov, present


def compare_properties(ab_cov, ab_n, ab_lab, ab_multi, neo_cov, neo_present):
    """Compare what each class CARRIES. Returns (failures, reviews)."""
    print("\n" + "=" * 74)
    print("PROPERTY COVERAGE -- what the nodes carry, not just how many there are")
    print("=" * 74)
    print("  Counts are individuals/nodes carrying the property at all, not value counts.")
    print(f"  {'class.property':<34} {'ABox':>10} {'Neo4j':>10}  {'':<6}")

    failures = reviews = 0
    for cls, ap, label, np_, status in PROP_MAP:
        if status == "paired":
            a, b = ab_cov[cls][ap], neo_cov[(label, np_)]
            ok = a == b
            failures += not ok
            print(f"  {cls + '.' + ap:<34} {a:>10,} {b:>10,}  {'OK' if ok else '*** MISMATCH'}")
        elif status == "label-only":
            a, b = ab_lab[cls], neo_cov[(label, np_)]
            ok = a == b
            failures += not ok
            print(f"  {cls + '.<rdfs:label>':<34} {a:>10,} {b:>10,}  "
                  f"{'OK' if ok else '*** MISMATCH':<6} (vs Neo4j .{np_})")
        elif status == "abox-absent":
            a = ab_cov[cls][ap]
            b = neo_cov[(label, np_)] if np_ else 0
            expected = ABOX_ABSENT_EXPECTED[(cls, ap)]
            changed = a != expected
            reviews += changed
            note = "KNOWN (accepted)" if not changed else f"*** CHANGED, expected {expected}"
            print(f"  {cls + '.' + ap:<34} {a:>10,} {b:>10,}  {note}")
        elif status == "neo4j-only":
            b = neo_cov[(label, np_)]
            print(f"  {label + '.' + np_:<34} {'--':>10} {b:>10,}  Neo4j-only, by design")

    # rdfs:label is the lexical channel OWL2Vec* consumes, and the builder's own invariant is
    # 0 unlabelled / 0 multiply-labelled. Double labelling is not hypothetical: merging minted a
    # second label on 133 individuals on 2 Sep and the two representations would have DISAGREED.
    print(f"\n  {'rdfs:label invariant':<34} {'labelled':>10} {'multi':>10}")
    for cls, _ in NODE_CLASSES:
        miss, mult = ab_n[cls] - ab_lab[cls], ab_multi[cls]
        ok = miss == 0 and mult == 0
        failures += not ok
        print(f"  {cls:<34} {ab_lab[cls]:>10,} {mult:>10,}  "
              f"{'OK' if ok else f'*** {miss:,} unlabelled'}")

    # Drift detection, both directions. A property in the graph and not in the map means the map
    # is stale -- and a stale map is how this whole class of defect came back the first time.
    mapped_ab = {(c, p) for c, p, _, _, _ in PROP_MAP if p}
    unmapped = [(c, p, v) for c in sorted(ab_cov) for p, v in sorted(ab_cov[c].items())
                if (c, p) not in mapped_ab]
    if unmapped:
        failures += len(unmapped)
        print("\n  *** ABox properties NOT IN PROP_MAP -- the map is stale:")
        for c, p, v in unmapped:
            print(f"      {c}.{p}  ({v:,} individuals)")

    mapped_neo = {(l, p) for _, _, l, p, _ in PROP_MAP if p}
    extra = [(l, k) for l, ks in sorted(neo_present.items()) for k in ks
             if (l, k) not in mapped_neo and k not in NEO4J_BOOKKEEPING]
    if extra:
        failures += len(extra)
        print("\n  *** Neo4j properties NOT IN PROP_MAP and not known bookkeeping:")
        for l, k in extra:
            print(f"      {l}.{k}")
        print("      Decide what each is: paired with an ABox property, an accepted asymmetry,")
        print("      or loader bookkeeping -- then add it to PROP_MAP or NEO4J_BOOKKEEPING.")
        print("      🔴 If a Cypher rule reads it and the ABox has no counterpart, the rules arm")
        print("         sees information the embedding arms never saw (Methods §3.5).")
    return failures, reviews


def step7_checks(g, session):
    """Held-out edges absent on both sides; synthetic companies present on both. Returns failures.

    `g` is the parsed rdflib graph, or None under --skip-abox (then only Neo4j is checked). Both
    files live outside the graph directory: the held-out list is layer 3's answer and the answer key
    is layer 2's, and neither is readable from either representation.
    """
    import pandas as pd
    from paths import SCOPE
    failures = 0
    print()
    print("=" * 74)
    print("STEP 7 INVARIANTS -- held-out edges absent, synthetic companies present")
    print("=" * 74)
    held_path, key_path = SCOPE / "heldout_edges.parquet", SCOPE / "answer_key.parquet"
    if held_path.exists():
        held = pd.read_parquet(held_path)
        neo_present = 0
        for r in held.to_dict("records"):       # not itertuples: pandas renames a column called `from`
            q = (f"MATCH (a:{r['from_label']} {{{'number' if r['from_label'] == 'Company' else 'key'}: $a}})"
                 f"-[e:{r['rel']}]->(b:{r['to_label']} {{{'number' if r['to_label'] == 'Company' else 'key'}: $b}}) "
                 f"RETURN count(e) AS c")
            neo_present += session.run(q, a=r["from"], b=r["to"]).single()["c"]
        line = f"  held-out edges present in Neo4j       : {neo_present:,} of {len(held):,}"
        print(line + ("  OK" if neo_present == 0 else "  *** MUST BE 0"))
        failures += neo_present > 0
        if g is not None:
            import rdflib
            ab_present = sum(1 for r in held.to_dict("records")
                             if (rdflib.URIRef(ID + r["from_iri"]), rdflib.URIRef(FG + r["property"]),
                                 rdflib.URIRef(ID + r["to_iri"])) in g)
            print(f"  held-out edges present in the ABox    : {ab_present:,} of {len(held):,}"
                  + ("  OK" if ab_present == 0 else "  *** MUST BE 0"))
            failures += ab_present > 0
    else:
        # A full graph with no held-out list is a graph layer 3 cannot be run on. It FAILS rather than
        # skips: a rehearsal graph passes --no-step7 explicitly, so silence here would only ever hide
        # a full build that forgot the hold-out (audit of 8 Sep).
        failures += 1
        print(f"  *** no held-out list at {held_path}: build_graph.py writes it; a full graph without one FAILS")
    if key_path.exists():
        numbers = [str(n) for n in pd.read_parquet(key_path, columns=["company_number"]).company_number]
        neo_n = session.run("UNWIND $ns AS n MATCH (c:Company {number: n}) RETURN count(c) AS c",
                            ns=numbers).single()["c"]
        print(f"  synthetic companies in Neo4j          : {neo_n:,} of {len(numbers):,}"
              + ("  OK" if neo_n == len(numbers) else "  *** MISSING"))
        failures += neo_n != len(numbers)
        if g is not None:
            import rdflib
            from rdflib.namespace import RDF
            ab_n = sum(1 for n in numbers
                       if (rdflib.URIRef(ID + "company_" + n), RDF.type, rdflib.URIRef(FG + "Company")) in g)
            print(f"  synthetic companies in the ABox       : {ab_n:,} of {len(numbers):,}"
                  + ("  OK" if ab_n == len(numbers) else "  *** MISSING"))
            failures += ab_n != len(numbers)
    else:
        print(f"  no answer key at {key_path}: skipped")
    return failures


def neo4j_counts(session):
    nodes = Counter()
    for _, label in NODE_CLASSES:
        nodes[label] = session.run(f"MATCH (n:{label}) RETURN count(n) AS c").single()["c"]
    edges = Counter()
    for _, rel in EDGE_PROPS:
        edges[rel] = session.run(f"MATCH ()-[r:{rel}]->() RETURN count(r) AS c").single()["c"]
    return nodes, edges


def substantive_checks(session):
    """The two things a rebuild can move, each of which was wrong at some point."""
    print("\n" + "=" * 74)
    print("SUBSTANTIVE CHECKS (these move when the graph is rebuilt)")
    print("=" * 74)

    # ⚠ `source` IS A FAMILY OF VALUES, NOT A FLAG. This cost two wrong answers on 2 Sep.
    # The vocabulary is: 'icij' (entities and addresses), 'icij_officer', 'icij_intermediary',
    # 'psc', 'ch_officer', and ABSENT on Companies House addresses and on Jurisdictions.
    # Testing `source = 'icij'` silently dropped (first build) 36,479 ICIJ persons, 7,073 ICIJ organisations
    # and 1,611 more -- about 45,000 nodes -- and reported the cross-layer linkage as 16
    # companies when it is 178. Always match with STARTS WITH 'icij'.
    #
    # ⚠ And "an edge whose endpoints differ in source" is the wrong SHAPE of query regardless:
    # a merged Address keeps the CH node (the CH pass mints it first, the ICIJ pass uses
    # setdefault), so merged addresses carry no `source` at all, and neither do Jurisdictions.
    # That query counts every ICIJ entity's INCORPORATED_IN edge to a shared Jurisdiction and
    # returned 254,825 "cross-layer" edges (first build), essentially none of which join the layers in any
    # sense that matters.
    #
    # The only mechanism that genuinely connects the layers is CO-LOCATION at a shared premises,
    # which is what `icij_address_key` builds and all it claims. So the measure is the shared
    # Address node, counted three ways.
    q = ("MATCH (a:Address) "
         "WHERE EXISTS { MATCH (c:Company)-[:REGISTERED_AT]->(a) "
         "               WHERE NOT coalesce(c.source,'') STARTS WITH 'icij' } "
         "  AND EXISTS { MATCH (n)-->(a) WHERE coalesce(n.source,'') STARTS WITH 'icij' } "
         "RETURN count(a) AS c")
    premises = session.run(q).single()["c"]

    q = ("MATCH (c:Company)-[:REGISTERED_AT]->(a:Address) "
         "WHERE NOT coalesce(c.source,'') STARTS WITH 'icij' "
         "  AND EXISTS { MATCH (n)-->(a) WHERE coalesce(n.source,'') STARTS WITH 'icij' } "
         "RETURN count(DISTINCT c) AS c")
    shared = session.run(q).single()["c"]

    q = ("MATCH (n)-->(a:Address) WHERE coalesce(n.source,'') STARTS WITH 'icij' "
         "  AND EXISTS { MATCH (c:Company)-[:REGISTERED_AT]->(a) "
         "               WHERE NOT coalesce(c.source,'') STARTS WITH 'icij' } "
         "RETURN count(DISTINCT n) AS c")
    icij_side = session.run(q).single()["c"]

    print(f"  shared premises (CH company + ICIJ node)       : {premises:,}")
    print(f"  in-scope companies at those premises           : {shared:,}")
    print(f"  ICIJ nodes at those premises                   : {icij_side:,}")
    print("    The ICIJ layer enters the graph only through these. Compare against the last")
    print("    measurement before changing address identity, and treat any large move as a")
    print("    finding to explain rather than a number to record (first build, §12a, §12h).")

    # Occupancy: the shared-address typology keys off this field, and 26.4% of scoped companies
    # silently read 0 until the two-cluster-map defect was fixed on 2 Sep.
    q = ("MATCH (c:Company)-[:REGISTERED_AT]->(ad:Address) "
         "WHERE c.in_register "
         "RETURN count(*) AS total, "
         "       sum(CASE WHEN coalesce(ad.occupancy,0) = 0 THEN 1 ELSE 0 END) AS zero, "
         "       max(ad.occupancy) AS busiest")
    r = session.run(q).single()
    total, zero, busiest = r["total"], r["zero"], r["busiest"]
    pct = (zero / total * 100) if total else 0.0
    flag = "OK" if zero == 0 else "⚠ DEFECT"
    print(f"\n  scoped companies with a registered Address    : {total:,}")
    print(f"  of those reading occupancy 0                  : {zero:,} ({pct:.1f}%)  {flag}")
    print(f"  busiest premises                              : {busiest:,}")

    return premises, shared, zero


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--abox", default=str(ABOX))
    ap.add_argument("--skip-abox", action="store_true",
                    help="skip the multi-minute rdflib triple parse. The property-coverage "
                         "section still runs -- it is a ~10s streaming pass, and it is the "
                         "check that node and edge counts cannot make.")
    ap.add_argument("--no-step7", action="store_true",
                    help="skip the held-out / synthetic-presence invariants: for a rehearsal graph "
                         "(build_graph.py --sample-*), which holds neither the full held-out list's "
                         "companies nor all 500 synthetic ones")
    args = ap.parse_args()

    from neo4j import GraphDatabase
    from env import neo4j_credentials as credentials, neo4j_database

    uri, user, pwd = credentials()
    database = neo4j_database()
    driver = GraphDatabase.driver(uri, auth=(user, pwd))
    try:
        driver.verify_connectivity()
    except Exception as exc:
        sys.exit(f"ERROR: cannot reach Neo4j at {uri}.\n  {type(exc).__name__}: {exc}\n"
                 "  Start the instance in Neo4j Desktop and leave Desktop open.")

    failures = 0
    reviews = 0
    parsed = []
    with driver.session(database=database) as session:
        print(f"Neo4j database `{database}`")
        n_neo, e_neo = neo4j_counts(session)

        if args.skip_abox:
            print("--skip-abox: node/edge equivalence NOT checked, only the Neo4j side reported.")
            print("             Property coverage below still runs.\n")
            for _, label in NODE_CLASSES:
                print(f"  {label:<22} {n_neo[label]:>10,}")
            for _, rel in EDGE_PROPS:
                print(f"  {rel:<22} {e_neo[rel]:>10,}")
        else:
            parsed = []
            n_ab, e_ab, poc = abox_counts(Path(args.abox), keep=parsed)
            print("\n" + "=" * 74)
            print("EQUIVALENCE -- fourteen node and edge classes")
            print("=" * 74)
            print(f"  {'class / property':<24} {'ABox':>12} {'Neo4j':>12}  {'':<6}")
            for cls, label in NODE_CLASSES:
                a, b = n_ab[cls], n_neo[label]
                ok = a == b
                failures += not ok
                print(f"  {cls:<24} {a:>12,} {b:>12,}  {'OK' if ok else '*** MISMATCH':<6}")
            for prop, rel in EDGE_PROPS:
                a, b = e_ab[prop], e_neo[rel]
                ok = a == b
                failures += not ok
                print(f"  {prop:<24} {a:>12,} {b:>12,}  {'OK' if ok else '*** MISMATCH':<6}")
            tn_a = sum(n_ab[c] for c, _ in NODE_CLASSES)
            tn_b = sum(n_neo[l] for _, l in NODE_CLASSES)
            te_a = sum(e_ab[p] for p, _ in EDGE_PROPS)
            te_b = sum(e_neo[r] for _, r in EDGE_PROPS)
            print(f"  {'TOTAL nodes':<24} {tn_a:>12,} {tn_b:>12,}"
                  f"  {'OK' if tn_a == tn_b else '*** MISMATCH':<6}")
            print(f"  {'TOTAL edges':<24} {te_a:>12,} {te_b:>12,}"
                  f"  {'OK' if te_a == te_b else '*** MISMATCH':<6}")

            # The excluded PoC individuals, named rather than silently dropped.
            n_poc = sum(poc.values())
            detail = ", ".join(f"{c} {poc[c]}" for c, _ in NODE_CLASSES if poc[c])
            print(f"\n  excluded from the comparison: {n_poc} proof-of-concept individuals in the")
            print(f"  `onto#` namespace ({detail}). They are hand-built in the TBox, drawn from")
            print("  outside the sampled scope, and correctly have no Neo4j counterpart.")
            expected_poc = 8
            if n_poc != expected_poc:
                failures += 1
                print(f"  *** expected {expected_poc} (first build). The TBox has changed —")
                print("      re-check before trusting the reconciliation above.")

        # Property coverage runs either way: it is the cheap half and it is the half that node
        # and edge counts are blind to.
        try:
            ab_cov, ab_n, ab_lab, ab_multi = abox_property_coverage(Path(args.abox))
            neo_cov, neo_present = neo4j_property_coverage(session)
            f, r = compare_properties(ab_cov, ab_n, ab_lab, ab_multi, neo_cov, neo_present)
            failures += f
            reviews += r
        except FileNotFoundError:
            print(f"\n  property coverage skipped: no ABox at {args.abox}")

        substantive_checks(session)
        if args.no_step7:
            print()
            print("--no-step7: held-out and synthetic-presence invariants NOT checked (rehearsal graph).")
        else:
            failures += step7_checks(parsed[0] if not args.skip_abox and parsed else None, session)
    driver.close()

    print("\n" + "=" * 74)
    if reviews:
        print(f"NOTE: {reviews} accepted asymmetry/ies no longer match ABOX_ABSENT_EXPECTED.")
        print("      Not a failure — a property may have been populated, which is good news —")
        print("      but this file now describes a graph that has moved.")
        print("      Update both, and re-check the Cypher constraint in Methods §3.5.")
    if failures:
        print(f"*** {failures} CHECK(S) DISAGREE. The two representations are NOT equivalent.")
        print("    Do not evaluate on this graph: the comparison is of methods on ONE graph, and this")
        print("    is two different graphs. Rebuild both from the same graph_rules.py.")
        print("    A property mismatch is as disqualifying as a count mismatch — it means one")
        print("    arm can read something the other cannot.")
        sys.exit(1)
    if args.skip_abox:
        print("Property coverage checked. Node/edge equivalence NOT verified (--skip-abox).")
    else:
        print("EQUIVALENT across all fourteen node and edge classes, and across property coverage.")
    print("=" * 74)


if __name__ == "__main__":
    main()
