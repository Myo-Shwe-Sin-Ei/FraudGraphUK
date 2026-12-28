#!/usr/bin/env python
"""
Apply (or check) the FraudGraphUK patches to the vendored OWL2Vec-Star checkout.

OWL2Vec-Star/ is its own git repository and is gitignored by FraudGraphUK, so the patched
files would vanish on a fresh clone. The tracked copies live under patches/OWL2Vec-Star/
mirroring the vendored layout; this script copies them into place.

    python patches/apply_owl2vec_patches.py            # copy, report what changed
    python patches/apply_owl2vec_patches.py --check    # exit 1 if any target differs

The five files and what each patch does:
  OWL2Vec_Standalone.py             two-phase run (--projection_only / --from_cache), streaming
                                    corpus, walk cap, PYTHONHASHSEED guard, UTF-8 everywhere,
                                    nltk punkt_tab, upstream in-memory path kept for tests
  owl2vec_star/lib/Streaming.py     NEW: checkpointed walk writer, on-disk shuffle
  owl2vec_star/lib/RDF2Vec_Embed.py walks_per_graph parameter (the cap), default unchanged
  owl2vec_star/rdf2vec/walkers/random.py  extract_root(): per-root canonical walks, sorted
  owl2vec_star/rdf2vec/graph.py     the 31 Aug defaultdict leak fix (.get(vertex, set()))
                                    -- also applied to the site-packages twin, which any
                                    script importing owl2vec_star from outside OWL2Vec-Star/ uses
"""
import argparse
import filecmp
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "patches" / "OWL2Vec-Star"
DST = ROOT / "OWL2Vec-Star"
FILES = [
    "OWL2Vec_Standalone.py",
    "owl2vec_star/lib/Streaming.py",
    "owl2vec_star/lib/RDF2Vec_Embed.py",
    "owl2vec_star/rdf2vec/walkers/random.py",
    "owl2vec_star/rdf2vec/graph.py",
]


def site_twin():
    try:
        import owl2vec_star
        return Path(owl2vec_star.__file__).resolve().parent
    except ImportError:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="report differences, copy nothing")
    a = ap.parse_args()
    if not DST.exists():
        sys.exit("%s not found: clone https://github.com/KRR-Oxford/OWL2Vec-Star there first" % DST)
    targets = [(SRC / f, DST / f) for f in FILES]
    twin = site_twin()
    if twin and twin != (DST / "owl2vec_star").resolve():
        targets.append((SRC / "owl2vec_star/rdf2vec/graph.py", twin / "rdf2vec" / "graph.py"))
    differ = 0
    for src, dst in targets:
        same = dst.exists() and filecmp.cmp(src, dst, shallow=False)
        if same:
            print("  same     %s" % dst)
            continue
        differ += 1
        if a.check:
            print("  DIFFERS  %s" % dst)
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
            print("  applied  %s" % dst)
    if a.check:
        print("%d file(s) differ" % differ)
        sys.exit(1 if differ else 0)


if __name__ == "__main__":
    main()
