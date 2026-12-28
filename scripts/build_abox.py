#!/usr/bin/env python3
# New in this build (8 Sep 2026, plan step 7): rewritten, not copied, from the first build's
# scripts/build_abox.py (archive_first_build/, commit 43a5d4a), which is reference only.
"""
Write the populated OWL ontology (the ABox) from the one graph model, for OWL2Vec* and TransE.

The graph is built ONCE by scripts/build_graph.py; this script only serialises it. Every keying
decision, every edge and every stamp is therefore identical to what scripts/load_neo4j.py writes to
Neo4j, and scripts/verify_equivalence.py checks the two artefacts independently afterwards.

HOW THE FILE IS WRITTEN. The hand-built TBox (ontology/fraudgraphuk.owl, Methods 3.2.5) is copied
into the output UNCHANGED up to its closing </rdf:RDF>, so its axioms and eight proof-of-concept
individuals are exactly the file Protégé saved; the individuals are then streamed after it as
RDF/XML elements under the TBox's own namespace prefixes, and the root is closed. Streaming keeps
memory flat -- the first build loaded three million triples into rdflib and peaked near 6 GB -- and it
produces the flat element-per-individual shape that verify_equivalence.abox_property_coverage's
iterparse pass assumes (data properties are leaf children of the individual, object properties are
rdf:resource references, never nested individuals).

WHAT EACH INDIVIDUAL CARRIES (verify_equivalence.PROP_MAP is the contract):
    Company       companyNumber, companyName, companyStatus, sicCode (one per code),
                  incorporationDate (xsd:date), pscStatement (one per statement),
                  controlCount / controlCountCurrent (xsd:nonNegativeInteger) where it is an owner
    Person        personName, nationality, birthYear (xsd:gYear), the two stamps where an owner
    Organisation  the two stamps where an owner; its name is the rdfs:label only
    Address       addressText, postcode
    Jurisdiction  jurisdictionName
Every individual carries EXACTLY ONE rdfs:label, the lexical channel OWL2Vec* reads. Where the
source gives no name the label is a deterministic non-numeric fallback: an
unlabelled individual would fall through the walker's URI_parse and put a company number into the
literal corpus. Neo4j-side bookkeeping (name_norm, in_register, in_scope, source, key, occupancy)
is not asserted; occupancy is Neo4j-only by design (PROP_MAP).

Only the forward direction of each inverse pair is asserted (hasOfficer, never officerOf); the TBox
declares the inverses and the walker's projection materialises them.

The TransE arm reads the same object-property triples, so they are also written as a TSV of IRIs
(head, relation, tail) beside the ABox when --triples is given.

Usage:
    python scripts/build_abox.py                         # from data/scope/graph_model.pkl
    python scripts/build_abox.py --model <pkl> --out <owl> --triples <tsv>
    python scripts/build_abox.py --build                 # build the model first (full graph)
"""
import argparse
import pickle
import sys
import time
from pathlib import Path
from xml.sax.saxutils import escape, quoteattr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import console_utf8                                                     # noqa: E402
console_utf8.enable()
from paths import ONTOLOGY, OUT, assert_not_shared                      # noqa: E402
from build_graph import (MODEL_PATH, EDGE_TYPES, NODE_LABELS,   # noqa: E402
                         fallback_label)

TBOX = ONTOLOGY / "fraudgraphuk.owl"
ABOX = ONTOLOGY / "fraudgraphuk_populated.owl"
TRIPLES = OUT / "transe" / "triples.tsv"
ID = "http://fraudgraphuk.org/id/"
OWL_INDIVIDUAL = "http://www.w3.org/2002/07/owl#NamedIndividual"
XSD = "http://www.w3.org/2001/XMLSchema#"

# Neo4j property -> (OWL data property, xsd datatype or None, split on ';'?)
DATA_PROPS = {
    "Company": [("number", "companyNumber", None, False), ("name", "companyName", None, False),
                ("status", "companyStatus", None, False), ("sic_codes", "sicCode", None, True),
                ("incorporation_date", "incorporationDate", "date", False),
                ("psc_statement", "pscStatement", None, True),
                ("control_count", "controlCount", "nonNegativeInteger", False),
                ("control_count_current", "controlCountCurrent", "nonNegativeInteger", False)],
    "Person": [("name", "personName", None, False), ("nationality", "nationality", None, False),
               ("dob_year", "birthYear", "gYear", False),
               ("control_count", "controlCount", "nonNegativeInteger", False),
               ("control_count_current", "controlCountCurrent", "nonNegativeInteger", False)],
    "Organisation": [("control_count", "controlCount", "nonNegativeInteger", False),
                     ("control_count_current", "controlCountCurrent", "nonNegativeInteger", False)],
    "Address": [("address_text", "addressText", None, False), ("postcode", "postcode", None, False)],
    "Jurisdiction": [("name", "jurisdictionName", None, False)],
}


def _present(value):
    """The ABox omits a property whose value is absent (empty string or None); Neo4j writes ''."""
    return value is not None and str(value).strip() != ""


def label_of(label, node):
    return node.get("name") or (node.get("address_text") if label == "Address" else "") \
        or fallback_label(label, node.get("number") or node.get("key"))


def write_abox(model, out_path, triples_path=None, log=print):
    """Stream the model to RDF/XML after the TBox. Returns (individuals, labels, triples)."""
    tbox = TBOX.read_text(encoding="utf-8")
    close = tbox.rstrip().rfind("</rdf:RDF>")
    if close < 0:
        raise SystemExit(f"{TBOX} has no closing </rdf:RDF>; is it Protégé RDF/XML?")
    head = tbox[:close].rstrip() + "\n\n"
    n_ind = n_triples = 0
    t0 = time.perf_counter()
    iri = {}
    for lb in NODE_LABELS:
        for k in model.nodes[lb]:
            iri[(lb, k)] = ID + model.local_name(lb, k)
    # edges grouped by subject, so each individual's element carries its own object properties
    by_subject = {}
    for rel, rows in model.edges.items():
        prop = EDGE_TYPES[rel]
        for e in rows:
            by_subject.setdefault((e["from_label"], e["from"]), []).append((prop, e["to_label"], e["to"]))

    tsv = open(triples_path, "w", encoding="utf-8", newline="\n") if triples_path else None
    with open(out_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(head)
        fh.write("    <!-- ABox: individuals minted by scripts/build_abox.py from scripts/build_graph.py -->\n")
        for lb in NODE_LABELS:
            for k, node in model.nodes[lb].items():
                s = iri[(lb, k)]
                parts = [f"    <onto:{lb} rdf:about={quoteattr(s)}>\n",
                         f"        <rdf:type rdf:resource=\"{OWL_INDIVIDUAL}\"/>\n",
                         f"        <rdfs:label xml:lang=\"en\">{escape(label_of(lb, node))}</rdfs:label>\n"]
                n_triples += 3
                for field, prop, dtype, split in DATA_PROPS[lb]:
                    v = node.get(field)
                    if not _present(v):
                        continue
                    values = [x for x in str(v).split(";") if x] if split else [str(v)]
                    for x in values:
                        if dtype:
                            parts.append(f"        <onto:{prop} rdf:datatype=\"{XSD}{dtype}\">{escape(x)}</onto:{prop}>\n")
                        else:
                            parts.append(f"        <onto:{prop}>{escape(x)}</onto:{prop}>\n")
                        n_triples += 1
                for prop, tl, tk in by_subject.get((lb, k), ()):
                    o = iri.get((tl, tk))
                    if o is None:
                        raise SystemExit(f"edge {prop} from {s} points at a missing {tl} {tk}")
                    parts.append(f"        <onto:{prop} rdf:resource={quoteattr(o)}/>\n")
                    n_triples += 1
                    if tsv:
                        tsv.write(f"{s}\t{prop}\t{o}\n")
                parts.append(f"    </onto:{lb}>\n")
                fh.write("".join(parts))
                n_ind += 1
        fh.write("</rdf:RDF>\n")
    if tsv:
        tsv.close()
    log(f"  {n_ind:,} individuals, {n_triples:,} ABox triples written in {time.perf_counter() - t0:.0f}s")
    return n_ind, n_triples


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=str(MODEL_PATH), help="pickled GraphModel from build_graph.py")
    ap.add_argument("--out", default=str(ABOX))
    ap.add_argument("--triples", default=str(TRIPLES), help="TSV of object-property triples for TransE; '' to skip")
    ap.add_argument("--build", action="store_true", help="build the full model first and cache it")
    args = ap.parse_args()

    out = Path(args.out)
    try:
        clobbers = out.exists() and out.samefile(TBOX)
    except OSError:
        clobbers = False
    if clobbers or out.resolve() == TBOX.resolve():
        sys.exit(f"ERROR: --out is the hand-built TBox ({TBOX}); it is the deliverable and not regenerable.")
    out = assert_not_shared(out)

    if args.build or not Path(args.model).exists():
        import build_graph
        print("Building the graph model ...")
        model, held = build_graph.build()
        Path(args.model).parent.mkdir(parents=True, exist_ok=True)
        with open(assert_not_shared(Path(args.model)), "wb") as fh:
            pickle.dump(model, fh, protocol=pickle.HIGHEST_PROTOCOL)
        if held is not None:
            held.to_parquet(assert_not_shared(build_graph.HELDOUT_PATH), index=False)
            print(f"  held-out edges: {build_graph.HELDOUT_PATH} ({len(held):,})")
    else:
        with open(args.model, "rb") as fh:
            model = pickle.load(fh)
        print(f"Model loaded from {args.model} (built {model.report.get('built', '?')})")

    triples = Path(args.triples) if args.triples else None
    if triples:
        triples = assert_not_shared(triples)
        triples.parent.mkdir(parents=True, exist_ok=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    print(f"Writing {out} ...")
    n_ind, n_triples = write_abox(model, out, triples)
    n, e = model.counts()
    print(f"  nodes {sum(n.values()):,}  edges {sum(e.values()):,}  file {out.stat().st_size / 1e6:.0f} MB")
    if triples:
        print(f"  TransE triples: {triples} ({sum(e.values()):,} rows)")
    print(f"Written: {out}")


if __name__ == "__main__":
    main()
