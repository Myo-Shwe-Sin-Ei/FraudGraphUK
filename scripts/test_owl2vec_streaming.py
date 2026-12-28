#!/usr/bin/env python
# Carried over from the first build (its scripts/test_owl2vec_streaming.py, commit 43a5d4a) with the
# changes listed in scripts/PROVENANCE.md: this build's paths, and two cases for the 7 Sep patch fixes.
"""
Verify the streaming OWL2Vec* standalone against the upstream in-memory path BEFORE the ~32-hour
run. Writes only under --work (scratch); touches nothing in the repo.

FraudGraph3 (plan step 7): run it on a small POST-INJECTION sample ABox built around one mid-band
hub host and one officer above rule 4's cut, so the walk cap is actually exercised:
    python scripts/build_graph.py --sample-random 40 --out out/sample/graph_model_tiny.pkl     # for case 1
    python scripts/build_abox.py --model out/sample/graph_model_tiny.pkl --out out/sample/fraudgraphuk_populated_tiny.owl --triples ""
    python scripts/build_graph.py --sample-around 300 --out out/sample/graph_model_sample.pkl  # for cases 2-6
    python scripts/build_abox.py --model out/sample/graph_model_sample.pkl --out out/sample/fraudgraphuk_populated_sample.owl --triples ""
    python scripts/test_owl2vec_streaming.py --work <scratch> --big-owl out/sample/fraudgraphuk_populated_sample.owl
The claims made for the streaming patch rest on this test and were inherited unverified until it ran here.

Three questions, each answered by a byte or multiset comparison rather than by inspection:

  1. EQUIVALENCE. On a small ontology with no cap, the streamed corpus must be the SAME
     MULTISET of sentences as the upstream path's `all_doc` (URI walks, axioms, literal
     sentences). Same walks, same label substitution, nothing added or lost.
  2. RESUME. A capped run killed between checkpoints and restarted must produce a walk file
     and a corpus identical to an uninterrupted run (the RNG state is checkpointed).
  3. DETERMINISM and the cap. Two uninterrupted runs must be identical; no root may
     exceed the cap; a completed walk file must be reused rather than regenerated; the
     saved model must load with every root in its vocabulary.

Usage (from the repo root, env fraudgraph):
    python scripts/test_owl2vec_streaming.py --work <scratch dir> --big-owl <sample300.owl>
"""
import argparse
import os
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import ROOT   # noqa: E402  -- the only definition of where this build lives
O2V = ROOT / "OWL2Vec-Star"          # THIS build's clone, patched by patches/apply_owl2vec_patches.py
TINY = ROOT / "out" / "sample" / "fraudgraphuk_populated_tiny.owl"   # build_graph.py --sample-random 40:
# the UNCAPPED in-memory run is upstream's own path and cannot be capped: at 150 companies it passed 8 GB
# (the shared jurisdiction node fans every walk out to every company), at 40 it is small


def run(cfg, flags, log_path, env_extra=None, expect_fail=False):
    env = dict(os.environ, PYTHONHASHSEED="42", PYTHONUNBUFFERED="1")
    env.update(env_extra or {})
    cmd = [sys.executable, "OWL2Vec_Standalone.py", "--config_file", str(cfg)] + flags
    t0 = time.time()
    with open(log_path, "a", encoding="utf-8") as log:
        log.write("\n$ %s\n" % " ".join(cmd))
        rc = subprocess.call(cmd, cwd=str(O2V), env=env, stdout=log, stderr=subprocess.STDOUT)
    status = "ok" if (rc != 0) == expect_fail else "UNEXPECTED rc=%d" % rc
    print("  %-70s %6.1fs  %s" % (" ".join([cfg.name] + flags), time.time() - t0, status), flush=True)
    if (rc != 0) != expect_fail:
        print(open(log_path, encoding="utf-8").read()[-3000:])
        sys.exit("run failed: see %s" % log_path)


def write_cfg(path, onto, cache, emb, **doc):
    d = dict(ontology_projection="yes", projection_only_taxonomy="no", multiple_labels="yes",
             avoid_owl_constructs="no", save_document="yes", axiom_reasoner="none", walker="random",
             walk_depth="6", URI_Doc="yes", Lit_Doc="yes", Mix_Doc="no", Mix_Type="random",
             walk_cap="inf", stream_walks="yes", checkpoint_every="50", log_every="50",
             shuffle_buckets="8")
    d.update(doc)
    lines = ["[BASIC]", "ontology_file = %s" % onto.as_posix(), "embedding_dir = %s/" % emb.as_posix(),
             "embedding_file = embedding", "", "[DOCUMENT]", "cache_dir = %s/" % cache.as_posix()]
    lines += ["%s = %s" % kv for kv in d.items()]
    lines += ["", "[MODEL]", "embed_size = 100", "iteration = 5", "window = 5", "min_count = 1",
              "negative = 25", "seed = 42"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    cache.mkdir(parents=True, exist_ok=True)
    emb.mkdir(parents=True, exist_ok=True)


def lines_of(path):
    return [ln.rstrip("\r\n") for ln in open(path, encoding="utf-8") if ln.strip()]


def check(cond, msg):
    print("  [%s] %s" % ("PASS" if cond else "FAIL", msg), flush=True)
    if not cond:
        sys.exit(1)


def load_vocab(model_path):
    import gensim
    return gensim.models.Word2Vec.load(str(model_path)).wv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--big-owl", required=True)
    ap.add_argument("--roots", type=int, default=400)
    ap.add_argument("--skip-tiny", action="store_true")
    ap.add_argument("--tiny", default=str(TINY), help="small ontology for the uncapped equivalence run")
    a = ap.parse_args()
    tiny = Path(a.tiny)
    if not O2V.exists():
        sys.exit("%s does not exist: clone OWL2Vec-Star there and apply patches/ first" % O2V)
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    log = work / "test_runs.log"

    # ---------------------------------------------------------------- 1. equivalence (tiny)
    if not a.skip_tiny:
        print("\n1. Equivalence on %s (no cap)" % tiny.name)
        mem_cfg, str_cfg = work / "tiny_mem.cfg", work / "tiny_stream.cfg"
        # Depth 4 here, not the run's 6. The projection materialises typeOf from every class back to
        # its individuals, so an UNCAPPED depth-6 walk goes individual -> class -> any individual ->
        # class -> any individual: measured 8 Sep at 8 GB and 2.7 GB of document.txt on 40 companies.
        # This case verifies the streaming MECHANICS (same multiset, same labels); depth is not what it
        # tests, and the capped cases below run at the real depth.
        write_cfg(mem_cfg, tiny, work / "tiny_mem" / "cache", work / "tiny_mem" / "out", stream_walks="no",
                  walk_depth="4")
        write_cfg(str_cfg, tiny, work / "tiny_stream" / "cache", work / "tiny_stream" / "out", walk_depth="4")
        run(mem_cfg, [], log)
        run(str_cfg, ["--projection_only"], log)
        run(str_cfg, ["--from_cache"], log)
        doc = Counter(lines_of(work / "tiny_mem" / "cache" / "document.txt"))
        corpus = Counter(lines_of(work / "tiny_stream" / "cache" / "corpus.txt"))
        print("  in-memory sentences %d | streamed sentences %d" % (sum(doc.values()), sum(corpus.values())))
        if doc != corpus:
            only_mem = list((doc - corpus).elements())[:5]
            only_str = list((corpus - doc).elements())[:5]
            print("  only in-memory:", only_mem)
            print("  only streamed :", only_str)
        check(doc == corpus, "streamed corpus == upstream all_doc as a multiset")
        vm = load_vocab(work / "tiny_mem" / "out" / "embedding")
        vs = load_vocab(work / "tiny_stream" / "out" / "embedding")
        # The projection includes literal nodes, so a walk can end on a whole label string; the
        # upstream path feeds that to word2vec as ONE token containing spaces, which a
        # LineSentence file cannot hold. safe_token maps each such token to one file token,
        # so the vocabularies must agree exactly under that mapping.
        sys.path.insert(0, str(O2V))
        from owl2vec_star.lib.Streaming import safe_token
        mapped = {safe_token(t) for t in vm.index_to_key}
        check(mapped == set(vs.index_to_key) and len(mapped) == len(vm),
              "identical vocabularies modulo whitespace escaping (%d tokens)" % len(vm))
        check(vm.vector_size == 100 and vs.vector_size == 100, "vector size 100 in both models")

    # ---------------------------------------------------------------- 2./3. capped, resumed, deterministic
    big = Path(a.big_owl).resolve()      # the standalone runs inside OWL2Vec-Star; a relative path fails there
    print("\n2. Phase 1 (projection) on %s" % big.name)
    base = work / "big_phase1"
    cfg1 = work / "big_phase1.cfg"
    write_cfg(cfg1, big, base / "cache", base / "out")
    if not (base / "cache" / "annotations_pre.txt").exists():
        run(cfg1, ["--projection_only"], log)
    ents = lines_of(base / "cache" / "entities.txt")
    print("  entities in the projection: %d" % len(ents))
    # a deterministic restricted root list: every class, every Jurisdiction (the hubs), and a
    # seeded sample of the rest up to --roots
    import random
    rng = random.Random(42)
    hubs = [e for e in ents if "/jurisdiction/" in e.lower() or "#" in e][:40]
    rest = [e for e in ents if e not in set(hubs)]
    roots = sorted(set(hubs + rng.sample(rest, max(0, a.roots - len(hubs)))))
    print("  restricted roots: %d (incl. %d hubs/classes)" % (len(roots), len(hubs)))

    def fresh(name):
        d = work / name
        if d.exists():
            shutil.rmtree(d)
        (d / "cache").mkdir(parents=True)
        (d / "out").mkdir(parents=True)
        for fn in ("projection.ttl", "axioms.txt", "annotations_pre.txt"):
            shutil.copy(base / "cache" / fn, d / "cache" / fn)
        (d / "cache" / "entities.txt").write_text("\n".join(roots) + "\n", encoding="utf-8")
        cfg = work / (name + ".cfg")
        write_cfg(cfg, big, d / "cache", d / "out", walk_cap="100")
        return d, cfg

    print("\n3. Run A: capped 100, uninterrupted")
    dA, cA = fresh("big_A")
    run(cA, ["--from_cache"], log)
    walksA = (dA / "cache" / "walks_uri.txt").read_bytes()
    corpusA = (dA / "cache" / "corpus.txt").read_bytes()
    per_root = Counter(ln.split(" ", 1)[0] for ln in walksA.decode("utf-8").splitlines() if ln)
    print("  walks: %d lines, %d roots with walks, max per root %d"
          % (sum(per_root.values()), len(per_root), max(per_root.values())))
    check(max(per_root.values()) <= 100, "no root exceeds the cap of 100")
    check(set(per_root) <= set(roots), "every walk starts at one of the requested roots")
    wv = load_vocab(dA / "out" / "embedding")
    missing = [r for r in per_root if r not in wv.key_to_index]
    check(not missing, "every root with a walk is in the model vocabulary (%d tokens)" % len(wv))

    print("\n4. Run B: killed after 130 roots (checkpoint at 100), then resumed")
    dB, cB = fresh("big_B")
    run(cB, ["--from_cache"], log, env_extra={"OWL2VEC_TEST_ABORT_AFTER_ROOTS": "130"}, expect_fail=True)
    size_after_kill = (dB / "cache" / "walks_uri.txt").stat().st_size
    run(cB, ["--from_cache"], log)
    text = open(log, encoding="utf-8").read()
    check("Resuming walks at root 100 of" in text, "resume started from the last checkpoint (root 100)")
    walksB = (dB / "cache" / "walks_uri.txt").read_bytes()
    check(walksB == walksA, "resumed walk file identical to the uninterrupted run "
                            "(%d bytes; %d bytes existed at the kill)" % (len(walksA), size_after_kill))
    check((dB / "cache" / "corpus.txt").read_bytes() == corpusA, "resumed corpus identical")

    print("\n5. Run C: repeat of A (determinism), then A again (reuse of the complete walk file)")
    dC, cC = fresh("big_C")
    run(cC, ["--from_cache"], log)
    check((dC / "cache" / "walks_uri.txt").read_bytes() == walksA, "second uninterrupted run: walks identical")
    check((dC / "cache" / "corpus.txt").read_bytes() == corpusA, "second uninterrupted run: corpus identical")
    mtime = (dA / "cache" / "walks_uri.txt").stat().st_mtime
    run(cA, ["--from_cache"], log)
    check((dA / "cache" / "walks_uri.txt").stat().st_mtime == mtime, "complete walk file reused, not rewritten")
    check("not regenerated, graph not loaded" in open(log, encoding="utf-8").read(),
          "re-run skipped the graph load")
    check((dA / "cache" / "corpus.txt").read_bytes() == corpusA, "corpus rebuilt identically from the reused walks")

    # ---------------------------------------------------------------- 6. root_types (the 7 Sep fixes)
    print("\n6. root_types: the root filter is READ, and a type matching no entity fails loudly")
    dD, cD = fresh("big_D")
    write_cfg(cD, big, dD / "cache", dD / "out", walk_cap="100",
              root_types="company,organisation,address,jurisdiction")
    run(cD, ["--from_cache"], log)
    rootsD = Counter(ln.split(" ", 1)[0] for ln in
                     (dD / "cache" / "walks_uri.txt").read_text(encoding="utf-8").splitlines() if ln)
    persons = [r for r in rootsD if "/id/person_" in r]
    check(not persons, "no person is a walk root under root_types (%d roots)" % len(rootsD))
    check(len(rootsD) < len(per_root), "fewer roots than the unfiltered run (%d < %d)" % (len(rootsD), len(per_root)))
    dE, cE = fresh("big_E")
    write_cfg(cE, big, dE / "cache", dE / "out", walk_cap="100", root_types="company,nosuchtype")
    run(cE, ["--from_cache"], log, expect_fail=True)
    check("matched no entity" in open(log, encoding="utf-8").read(),
          "a root_types entry that matches no entity exits non-zero and says so")
    print("\nALL CHECKS PASSED")


if __name__ == "__main__":
    main()
