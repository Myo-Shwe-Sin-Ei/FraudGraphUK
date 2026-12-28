#!/usr/bin/env python3
"""
Does the REPRESENTATION separate synthetic companies from real ones for a non-structural reason?

`leak_check.py` asks that question of the paperwork -- names, dates, categories, officer counts --
and it asks it before anything is built. This asks the same question of the corpus and of the
vectors, and it can only be asked after the walk. The two do not overlap: a generator fingerprint
in the paperwork and an artefact of how often a company was trained on are different failures with
different causes, and the tabular check is blind to the second by construction.

THE MECHANISM THIS EXISTS TO CATCH. A company's vector is learned from the walks it appears in. A
company appearing in fewer walks gets a vector closer to its random initialisation, and word2vec
vector NORM tracks token frequency, so an isolation forest can flag "unusual vector" without any
structure being involved. If the synthetic companies were systematically walked less than real
ones, every arm would rank them highly for a reason that has nothing to do with laundering.

WHAT IS ALREADY KNOWN, so that a result here can be read against a prior. The obvious cause would
be that non-hub plants sit alone at their addresses. Measured on 8 Sep, that is not unusual:
**67.6% of real sampled companies also have zero in-graph co-occupants**, because at a 0.86% sample
even a busy address rarely contributes two sampled companies. The median real company has none.
Uniform-zero against a 68/32 split is worth about 0.66 AUC as a single feature in isolation, which
is the ceiling of this effect and not a prediction.

WHY IT CANNOT SIMPLY BE DESIGNED AWAY. The only way to give a non-hub plant real co-occupants is to
put it at an in-sample address, which is precisely what the address policy forbids: no real company may gain a
synthetic neighbour. So this is measured and reported rather than fixed, and the twin
false-positive rate of R35 is the control that quantifies whatever remains.

Usage:
    python scripts/check_representation.py --self-test
    python scripts/check_representation.py --corpus  out/full/cache/walks_uri.txt
    python scripts/check_representation.py --vectors out/full/embedding
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as pds

sys.path.insert(0, str(Path(__file__).resolve().parent))

import console_utf8                                                     # noqa: E402
console_utf8.enable()
from inject_plants import sic_section, status_band                      # noqa: E402
from leak_check import PASS_AUC, MATCH_RATIO, SEED, auc, matched_real   # noqa: E402
from paths import PROC, SCOPE                                           # noqa: E402

from sklearn.ensemble import GradientBoostingClassifier                 # noqa: E402
from sklearn.linear_model import LogisticRegression                     # noqa: E402
from sklearn.pipeline import make_pipeline                              # noqa: E402
from sklearn.preprocessing import StandardScaler                        # noqa: E402

IRI_PREFIX = "http://fraudgraphuk.org/id/company_"


def load_sets():
    """(synthetic answer key, real sampled companies with their cohort)."""
    # The key carries a typology SET, not a family; `typologies` is read so a per-typology
    # breakdown can be added, and only `kind` is used today. This asked for `family` until 8 Sep,
    # which no longer existed, so the check would have raised the minute the walk ended.
    key = pd.read_parquet(SCOPE / "answer_key.parquet",
                          columns=["company_number", "kind", "typologies"])
    synth = pd.read_parquet(SCOPE / "plants_companies.parquet",
                            columns=["company_number", "sic1", "status"])
    synth = synth.merge(key, on="company_number", how="left")
    synth["_cohort"] = synth.sic1.map(sic_section) + "/" + synth.status.map(status_band)

    scope = {ln.strip() for ln in (SCOPE / "scoped_company_numbers.txt").read_text().splitlines()
             if ln.strip()}
    parts = []
    for b in pds.dataset(PROC / "companies.parquet").to_batches(
            columns=["company_number", "sic1", "status"], batch_size=500_000):
        d = b.to_pandas()
        d = d[d.company_number.isin(scope)]
        if len(d):
            parts.append(d)
    real = pd.concat(parts, ignore_index=True)
    real["_cohort"] = real.sic1.map(sic_section) + "/" + real.status.map(status_band)
    return synth, real


def single_feature_auc(pos, neg):
    """AUC of one continuous feature, ties counted as half. No model, no folds."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if not len(pos) or not len(neg):
        return float("nan")
    order = np.argsort(np.r_[neg, pos], kind="mergesort")
    ranks = np.empty(len(order), float)
    ranks[order] = np.arange(1, len(order) + 1)
    # average ranks over ties so a feature that is constant scores 0.5 rather than 1.0
    vals = np.r_[neg, pos]
    for v in np.unique(vals):
        m = vals == v
        if m.sum() > 1:
            ranks[m] = ranks[m].mean()
    rp = ranks[len(neg):].sum()
    return float((rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def corpus_counts(path, wanted):
    """How many times each company IRI appears in the walk file. One streaming pass."""
    hits = Counter()
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            for tok in line.split():
                if tok.startswith(IRI_PREFIX):
                    num = tok[len(IRI_PREFIX):]
                    if num in wanted:
                        hits[num] += 1
    return hits


def report_corpus(path, synth, real, rng, out):
    wanted = set(synth.company_number) | set(real.company_number)
    print("Counting company appearances in %s ..." % path, flush=True)
    hits = corpus_counts(path, wanted)
    matched = matched_real(real, synth["_cohort"], rng, MATCH_RATIO)
    s = np.array([hits.get(c, 0) for c in synth.company_number], float)
    r = np.array([hits.get(c, 0) for c in matched.company_number], float)
    a = single_feature_auc(s, r)
    print("\nwalk appearances per company")
    print("  synthetic  n=%-5d  median %8.0f  mean %10.1f  zero %d"
          % (len(s), np.median(s), s.mean(), int((s == 0).sum())))
    print("  real       n=%-5d  median %8.0f  mean %10.1f  zero %d"
          % (len(r), np.median(r), r.mean(), int((r == 0).sum())))
    print("  single-feature AUC %.3f   %s" % (a, "PASS" if a <= PASS_AUC else "FAIL"))
    out["corpus"] = {"synthetic_median": float(np.median(s)), "real_median": float(np.median(r)),
                     "synthetic_mean": float(s.mean()), "real_mean": float(r.mean()),
                     "auc": round(a, 4), "pass": bool(a <= PASS_AUC)}
    if a > PASS_AUC:
        print("\n  The synthetic companies are walked differently from real ones. That is a")
        print("  representation artefact, not a paperwork one, so leak_check.py will not see it.")
        print("  Report it with the twin false-positive rate (R35) rather than tuning it away.")


def vector_frame(model_path, numbers):
    import gensim
    model = gensim.models.Word2Vec.load(str(model_path))
    wv = model.wv
    rows, keep = [], []
    for c in numbers:
        iri = IRI_PREFIX + c
        if iri in wv:
            rows.append(wv[iri])
            keep.append(c)
    return np.array(rows, float), keep


def report_vectors(model_path, synth, real, rng, out):
    print("Loading vectors from %s ..." % model_path, flush=True)
    matched = matched_real(real, synth["_cohort"], rng, MATCH_RATIO)
    twins = synth[synth.kind == "twin"]
    matched_t = matched_real(real, twins["_cohort"], rng, MATCH_RATIO)

    for label, a_df, b_df in (("all 500 synthetic", synth, matched),
                              ("200 twins alone", twins, matched_t)):
        A, ka = vector_frame(model_path, a_df.company_number)
        B, kb = vector_frame(model_path, b_df.company_number)
        if not len(A) or not len(B):
            print("  %s: no vectors found -- is the model built on this graph?" % label)
            continue
        print("\n%s: %d synthetic vs %d real vectors (%d dims)"
              % (label, len(A), len(B), A.shape[1]))
        for norm in (False, True):
            X = np.r_[A, B]
            if norm:
                X = X / np.clip(np.linalg.norm(X, axis=1, keepdims=True), 1e-9, None)
            y = np.r_[np.ones(len(A)), np.zeros(len(B))]
            tag = "L2-normalised" if norm else "raw vectors  "
            for mname, model in (("gradient boosting",
                                  GradientBoostingClassifier(random_state=SEED)),
                                 ("logistic regression",
                                  make_pipeline(StandardScaler(),
                                                LogisticRegression(max_iter=2000)))):
                m, lo, hi = auc(model, pd.DataFrame(X), y)
                print("  %-14s %-20s AUC %.3f  [%.3f, %.3f]   %s"
                      % (tag, mname, m, lo, hi, "PASS" if m <= PASS_AUC else "FAIL"))
                out.setdefault("vectors", []).append(
                    {"reading": label, "features": tag.strip(), "model": mname,
                     "auc": round(m, 4), "pass": bool(m <= PASS_AUC)})
        # the norm itself, which is the channel token frequency travels down
        na, nb = np.linalg.norm(A, axis=1), np.linalg.norm(B, axis=1)
        an = single_feature_auc(na, nb)
        print("  vector norm alone: synthetic median %.2f, real median %.2f, AUC %.3f   %s"
              % (np.median(na), np.median(nb), an, "PASS" if an <= PASS_AUC else "FAIL"))
        out.setdefault("norm", []).append({"reading": label, "auc": round(an, 4)})


# --------------------------------------------------------------------- the name channel (D53b)
# Criteria, fixed here and before any run.
#
# PRE-WALK. A synthetic surname may carry at most this multiple of the people a real surname
# carries. The register puts 3.6 people on a surname; the second build put 75.0, because it drew
# from a hand-written list of twenty-two. Nothing about the walk is needed to see that, so this
# half runs in the regenerate-and-recheck loop.
NAME_LOAD_MAX_RATIO = 1.5
# POST-WALK. The synthetic surnames, as tokens in the trained model, must not sit closer to one
# another than random draws of real surnames do. Measured against the 95th percentile of a null
# built from the real vocabulary, which is the test that caught the second build at 0.613 against
# a null of 0.363.
NAME_NULL_DRAWS = 200
NAME_NULL_PCT = 95
# The self-test's calibration bounds for names_verdict (18 Sep 2026). A closed vocabulary must
# fire EVERY time; an open one is a draw from the null and so trips the 95th-percentile cut about
# 5% of the time by construction, which is why it is asserted as a rate over trials and not once.
# 45 of 60 is roughly four standard deviations below the observed pass rate, so the bound catches
# a rule that fires on everything without failing on ordinary sampling noise.
NAME_RULE_TRIALS = 60
NAME_RULE_MIN_OPEN = 45


def _surname(v):
    v = str(v or "").strip()
    if "," in v:
        return v.split(",", 1)[0].strip()
    p = v.split()
    return p[-1] if p else ""


def names_verdict(group, pool, rng):
    """The decision the name channel makes, on vectors alone, so it can be tested without a model.

    `group` is the synthetic surnames' vectors, `pool` the real ones' to draw a null from.
    Returns (mean cosine of the group, the null cut, whether it passes). A closed vocabulary sits
    tighter than the null; an open one sits inside it.
    """
    import numpy as np

    def tightness(X):
        X = np.asarray(X, dtype=np.float32)
        X = X / np.linalg.norm(X, axis=1, keepdims=True)
        S = X @ X.T
        iu = np.triu_indices(len(X), 1)
        return float(S[iu].mean())

    got = tightness(group)
    k = min(len(group), len(pool))
    replace = len(pool) < len(group)
    null = [tightness([pool[i] for i in rng.choice(len(pool), size=k, replace=replace)])
            for _ in range(NAME_NULL_DRAWS)]
    cut = float(np.percentile(null, NAME_NULL_PCT))
    return got, cut, got <= cut


def report_names(model_path, rng, out):
    """Both halves. `model_path` may be None, in which case only the pre-walk half runs."""
    import pandas as pd
    so = pd.read_parquet(SCOPE / "plants_officers.parquet", columns=["name_raw", "officer_key"])
    ro = pd.read_parquet(SCOPE / "officers.parquet", columns=["name_raw", "officer_key"])
    s_people = so.drop_duplicates("officer_key").name_raw.map(_surname)
    r_people = ro.drop_duplicates("officer_key").name_raw.map(_surname)
    s_sur = Counter(v for v in s_people if v)
    r_sur = Counter(v for v in r_people if v)
    s_load = sum(s_sur.values()) / max(len(s_sur), 1)
    r_load = sum(r_sur.values()) / max(len(r_sur), 1)
    ratio = s_load / r_load if r_load else 0.0
    ok = ratio <= NAME_LOAD_MAX_RATIO
    print("\nNAME CHANNEL, pre-walk (needs no model)")
    print("  synthetic %d surnames over %d people = %.2f each; real %d over %d = %.2f each"
          % (len(s_sur), sum(s_sur.values()), s_load, len(r_sur), sum(r_sur.values()), r_load))
    print("  load ratio %.2f against a ceiling of %.2f   %s"
          % (ratio, NAME_LOAD_MAX_RATIO, "PASS" if ok else "FAIL"))
    out.setdefault("names", []).append({"half": "pre-walk", "synthetic_surnames": len(s_sur),
                                        "people_per_surname": round(s_load, 3),
                                        "real_people_per_surname": round(r_load, 3),
                                        "ratio": round(ratio, 3), "pass": bool(ok)})
    if model_path is None:
        return ok

    import gensim          # imported here, as vector_frame does: the module is heavy and the
    import numpy as np    # pre-walk half must run without it
    wv = gensim.models.Word2Vec.load(str(model_path)).wv

    def token(t):
        for cand in (t.lower(), t, t.capitalize()):
            if cand in wv:
                return cand
        return None

    syn = [token(t) for t in sorted(s_sur)]
    syn = [t for t in syn if t]
    if len(syn) < 5:
        print("  post-walk: only %d synthetic surnames are in the vocabulary; not measured"
              % len(syn))
        return ok

    def tightness(toks):
        X = np.array([wv[t] for t in toks], np.float32)
        X /= np.linalg.norm(X, axis=1, keepdims=True)
        S = X @ X.T
        iu = np.triu_indices(len(toks), 1)
        return float(S[iu].mean())

    freqs = [wv.get_vecattr(t, "count") for t in syn]
    target = float(np.median(freqs))
    pool = []
    for sur, _ in r_sur.most_common():
        t = token(sur)
        if t and t not in set(syn):
            pool.append((t, wv.get_vecattr(t, "count")))
        if len(pool) > 6000:
            break
    pool.sort(key=lambda x: abs(x[1] - target))
    matched = [t for t, _ in pool[:len(syn)]]
    names_pool = [t for t, _ in pool]
    # ONE implementation of the rule, shared with the self-test. An inline copy here was
    # what let the self-test pass while the shipped path stayed untested.
    got, cut, ok2 = names_verdict([wv[t] for t in syn],
                                  [wv[t] for t in names_pool], rng)
    ctrl = tightness(matched) if len(matched) >= 5 else float("nan")
    print("NAME CHANNEL, post-walk (the measurement that found the second build's)")
    print("  %d synthetic surname tokens, median corpus frequency %d" % (len(syn), int(target)))
    print("  mean pairwise cosine %.4f; frequency-matched real %.4f; null %dth percentile %.4f"
          % (got, ctrl, NAME_NULL_PCT, cut))
    print("  %s" % ("PASS -- inside the range real surnames occupy" if ok2 else
                    "FAIL -- tighter than %d%% of real draws, which is what a closed vocabulary "
                    "looks like" % NAME_NULL_PCT))
    out.setdefault("names", []).append({"half": "post-walk", "n_tokens": len(syn),
                                        "mean_cosine": round(got, 4),
                                        "frequency_matched_real": round(ctrl, 4),
                                        "null_pct": NAME_NULL_PCT, "null_cut": round(cut, 4),
                                        "pass": bool(ok2)})
    return ok and ok2


def rng_sample(seq, k, rng, replace=False):
    idx = rng.choice(len(seq), size=k, replace=replace)
    return [seq[i] for i in idx]


def so_surnames():
    """(synthetic, real) surnames, lower case. The toy model in the self-test must carry BOTH:
    the synthetic ones so the channel finds something to measure, and enough real ones that the
    null has a pool to draw from. A toy model with only synthetic surnames made the test pass
    for the wrong reason and then crash for the right one."""
    import pandas as pd

    def sur(v):
        v = str(v)
        return (v.split(",", 1)[0].strip() if "," in v
                else (v.split()[-1] if v.split() else "")).lower()
    out = []
    for f, n in (("plants_officers.parquet", 4000), ("officers.parquet", 4000)):
        try:
            d = pd.read_parquet(SCOPE / f, columns=["name_raw"]).head(n)
            out.append(sorted({sur(v) for v in d.name_raw if sur(v)}))
        except Exception:                              # noqa: BLE001
            out.append([])
    return out[0], out[1]


def self_test():
    """Verify the harness on inputs whose answer is known, before it is trusted on real ones.

    ⚠ IT COUNTS ITS OWN FAILURES AND EXITS NON-ZERO (18 Sep 2026). Until then it printed FAIL on
    a failing case, closed with a line saying it had not invented one, and returned 0 -- which is
    the "a check that looks like it ran" defect this project has hit three times already
    (`root_types` enforced by nothing, `transe_env.ps1` printing expected versions after its
    measurement had died, check 8b watching a path that never existed). Every sibling self-test
    under scripts/ ends `return 1 if fail else 0`; this one was the only one that did not.
    """
    results = []

    def v(cond, note=""):
        """Record a verdict and return the word to print, so no check can pass silently."""
        results.append(bool(cond))
        return ("ok" if cond else "FAIL") + (("  " + note) if note and not cond else "")

    print("SELF-TEST")
    rng = np.random.RandomState(SEED)
    # 1. a constant feature must score 0.5, not 1.0 -- the tie handling
    a = single_feature_auc(np.zeros(100), np.zeros(500))
    print("  constant feature            AUC %.3f   %s" % (a, v(abs(a - 0.5) < 1e-9)))
    # 2. an identical distribution must score about 0.5
    b = single_feature_auc(rng.normal(size=500), rng.normal(size=2500))
    print("  same distribution           AUC %.3f   %s" % (b, v(abs(b - 0.5) < 0.05)))
    # 3. a planted shift must be found
    c = single_feature_auc(rng.normal(3, 1, 500), rng.normal(0, 1, 2500))
    print("  planted shift of 3 sigma    AUC %.3f   %s" % (c, v(c > 0.95)))
    # 4. corpus counting finds the right tokens
    tmp = Path(SCOPE) / "_selftest_walks.txt"
    tmp.write_text("\n".join([
        "%s00000001 registeredAt %s00000002" % (IRI_PREFIX, IRI_PREFIX),
        "%s00000001 hasOfficer x" % IRI_PREFIX,
    ]), encoding="utf-8")
    hits = corpus_counts(tmp, {"00000001", "00000002"})
    tmp.unlink()
    ok = hits["00000001"] == 2 and hits["00000002"] == 1
    print("  corpus counting             %s   %s" % (dict(hits), v(ok)))
    # 5. norm-based separation is removed by L2 normalisation
    A = rng.normal(size=(200, 20)) * 0.2          # short vectors, as a rarely-trained token has
    B = rng.normal(size=(1000, 20)) * 1.0
    raw = single_feature_auc(np.linalg.norm(A, axis=1), np.linalg.norm(B, axis=1))
    An = A / np.linalg.norm(A, axis=1, keepdims=True)
    Bn = B / np.linalg.norm(B, axis=1, keepdims=True)
    normed = single_feature_auc(np.linalg.norm(An, axis=1), np.linalg.norm(Bn, axis=1))
    print("  norm separates raw          AUC %.3f   %s" % (raw, v(raw < 0.05)))
    # Not exactly 0.5: after normalisation every norm is 1.0 only to floating-point precision, so
    # the tie handling in single_feature_auc (which compares exactly) sees 1.0000000000000002 and
    # 0.9999999999999999 as different values. The signal is gone; the residue is float noise. The
    # first version of this test asserted equality to 1e-9 and failed on that, which is what a
    # self-test is for -- it was the assertion that was wrong, not the normalisation.
    print("  L2 normalisation removes it AUC %.3f   %s" % (normed, v(abs(normed - 0.5) < 0.05)))
    # 6. the name channel's POST-WALK half actually runs. It needs a model, and until the walk
    #    exists there is none, so one is trained here on a handful of sentences. The half being
    #    exercised is the one that used `gensim` where `gensim` was imported only inside
    #    vector_frame: it raised NameError, and it would have raised it after the walk.
    import tempfile
    import gensim as _g
    with tempfile.TemporaryDirectory() as d:
        import random as _r
        syn_t, real_t = so_surnames()
        syn_t = (syn_t or ["haversham", "abernethy"])[:40]
        # The generator now MINTS from the register's own surnames, so a synthetic surname is a
        # real one. The comparison group has to exclude them or the planted cluster is measured
        # against itself, which is what the first version of this test did.
        real_t = [t for t in (real_t or ["smith", "jones", "khan"]) if t not in set(syn_t)][:400]
        ctx = ["director%d" % i for i in range(300)]     # a real surname keeps varied company
        rr = _r.Random(SEED)

        def varied(tokens, n=6):
            return [[t] + rr.sample(ctx, 3) for t in tokens for _ in range(n)]
        sents = varied(syn_t + real_t)
        m = _g.models.Word2Vec(sents, vector_size=8, window=2, min_count=1, workers=1, epochs=3)
        mp = Path(d) / "toy"
        m.save(str(mp))
        probe = {}
        try:
            report_names(str(mp), rng, probe)
            ran = any(e.get("half") == "post-walk" for e in probe.get("names", []))
            err = ""
        except Exception as exc:                       # noqa: BLE001 -- the point is to see it
            ran, err = False, "%s: %s" % (type(exc).__name__, exc)
        print("  name channel, post-walk    %s   %s"
              % ("ran" if ran else "DID NOT RUN", v(ran, err)))
        passed_clean = ran and all(e.get("pass") for e in probe.get("names", [])
                                   if e.get("half") == "post-walk")

        # ... and that it FIRES. Running is not detecting: check 8b ran for four days against a
        # path that did not exist and reported nothing, which looks identical to a pass. So plant
        # the defect this channel exists for -- a closed vocabulary whose members only ever appear
        # together -- and fail unless the check says so.
    # ... and that the DECISION fires. Running is not detecting: check 8b ran for four days
    # against a path that did not exist and reported nothing, which looks exactly like a pass.
    # Tested on vectors directly rather than through a toy model, because the generator now mints
    # surnames from the register's own, so synthetic and real overlap and no small corpus can
    # separate them cleanly. What is under test is the rule, not the lookup.
    #
    # ⚠ BOTH DIRECTIONS ARE TESTED OVER MANY TRIALS, NOT ONCE (18 Sep 2026). The open-vocabulary
    # case used to draw ONE group and assert it passed. But an open vocabulary IS a draw from the
    # null, and the cut is that null's 95th percentile, so a single draw exceeds it about 5% of
    # the time BY CONSTRUCTION -- the assertion was a coin flip with a one-in-twenty failure rate,
    # and it duly failed (measured: 4 failures in 40 fresh seeds). It also inherited the rng
    # position left by report_names() above, which reads the real parquet files, so which side of
    # the cut it landed on depended on the synthetic set on disk rather than on the code.
    #
    # What the rule actually promises is calibration: fire on a closed vocabulary every time, and
    # fire on an open one about 5% of the time. That is what is asserted, on a DEDICATED rng so
    # nothing upstream can move it.
    trng = np.random.RandomState(20260918)
    fired_closed, passed_open = 0, 0
    for _ in range(NAME_RULE_TRIALS):
        openv = trng.normal(size=(400, 24))                    # scattered: a real vocabulary
        base = trng.normal(size=(1, 24))
        closed = base + trng.normal(scale=0.05, size=(30, 24))  # one direction: a closed pool
        g1, c1, p1 = names_verdict(closed, openv, trng)
        g2, c2, p2 = names_verdict(trng.normal(size=(30, 24)), openv, trng)
        fired_closed += (not p1)
        passed_open += bool(p2)
    print("  name rule: fires on a closed vocabulary   %d/%d   %s"
          % (fired_closed, NAME_RULE_TRIALS, v(fired_closed == NAME_RULE_TRIALS,
                                               "it missed a closed pool")))
    print("  name rule: silent on an open one          %d/%d   %s"
          % (passed_open, NAME_RULE_TRIALS,
             v(passed_open >= NAME_RULE_MIN_OPEN,
               "it fires on nothing more often than the %dth-percentile cut allows"
               % NAME_NULL_PCT)))
    print("  name channel passes a clean model                %s"
          % (v(passed_clean)))

    # 7. the record REPLACES a channel rather than appending to it. The first version of that fix
    #    popped `vectors` and not `norm`, while the comment beside it said both were handled.
    rec = {}
    for _ in range(2):
        for k in ("vectors", "norm"):
            rec.pop(k, None)
        rec.setdefault("vectors", []).append({"reading": "x", "auc": 0.5})
        rec.setdefault("norm", []).append({"reading": "x", "auc": 0.5})
    clean = len(rec["vectors"]) == 1 and len(rec["norm"]) == 1
    print("  record replaces, not appends  vectors %d, norm %d   %s"
          % (len(rec["vectors"]), len(rec["norm"]), v(clean)))

    failed = results.count(False)
    if failed:
        print("\n%d/%d passed -- THE HARNESS IS NOT TRUSTWORTHY UNTIL THESE ARE FIXED."
              % (len(results) - failed, len(results)))
    else:
        print("\n%d/%d passed. The harness finds a planted difference and does not invent one "
              "where there is none." % (len(results), len(results)))
    return 1 if failed else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--corpus", help="walks_uri.txt from the completed walk")
    ap.add_argument("--vectors", help="the trained gensim model")
    ap.add_argument("--names", nargs="?", const="", default=None,
                    help="the name channel; give the trained model for the post-walk half, "
                         "or pass it bare to run only the half that needs no model")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        return self_test()          # non-zero on failure; the caller's exit code depends on it
    if not args.corpus and not args.vectors and args.names is None:
        raise SystemExit("give --corpus, --vectors, --names, or --self-test")

    rng = np.random.RandomState(SEED)
    synth, real = load_sets()
    print("%d synthetic and %d real sampled companies\n" % (len(synth), len(real)))
    # Step 9b runs this TWICE: --corpus the minute the walk ends, --vectors when training finishes.
    # The record is therefore MERGED into the existing file, not rewritten, or the second run would
    # erase the first's result (found 9 Sep 2026 by running both on the rehearsal walk). Each half
    # also records the input it was given, so a result produced from a rehearsal or a sample cannot
    # be mistaken for the full graph's.
    record = SCOPE / "representation_check.json"
    out = {}
    if record.exists():
        try:
            out.update(json.loads(record.read_text(encoding="utf-8")))
        except ValueError:
            pass
    out["pass_criterion"], out["seed"] = PASS_AUC, SEED
    # Each channel REPLACES its own entries. Until 12 Sep this file only ever appended, so a
    # second run left the first run's readings beside the new ones under the same key and the
    # record silently described two different sets of vectors at once.
    for flag, keys in ((args.corpus, ("corpus",)),
                       (args.vectors, ("vectors", "norm")),   # report_vectors writes BOTH
                       (args.names is not None, ("names",))):
        if flag:
            for k in keys:
                out.pop(k, None)
    if args.corpus:
        report_corpus(args.corpus, synth, real, rng, out)
        out["corpus_input"] = str(Path(args.corpus).resolve())
    if args.vectors:
        report_vectors(args.vectors, synth, real, rng, out)
        out["vectors_input"] = str(Path(args.vectors).resolve())
    if args.names is not None:
        report_names(args.names or None, rng, out)
        if args.names:
            out["names_input"] = str(Path(args.names).resolve())
    record.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\nWrote data/scope/representation_check.json (merged; inputs recorded)")


if __name__ == "__main__":
    sys.exit(main())
