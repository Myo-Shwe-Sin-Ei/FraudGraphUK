#!/usr/bin/env python3
# New in this build (14 Sep 2026, plan step 10). Reads and writes only through scripts/paths.py.
"""
Step 10: turn vectors and ranked lists into the three evaluation layers of draft 3.7.

WHAT THIS IS. Every arm returns the same object -- a ranked list of the 50,000 in-scope
companies -- and three questions are asked of those lists, none of which needs different data:

    layer 1   is what it flags suspicious?      blind precision@k, judged by a person
    layer 2   can it find a KNOWN structure?    recall of the planted typologies, and the
                                                false-positive rate on their twins
    layer 3   is it measuring anything at all?  gates, rule recovery, complementarity

This script produces every ranked list the embedding arms contribute, scores layers 2 and 3,
and BUILDS the layer-1 pool. It does not judge: layer 1's verdicts come from a person under
`docs/judging_protocol.md`, and `--layer1-score` reads them back (see Usage).

THE ANSWER KEY IS SCORED AGAINST HERE AND NOWHERE ELSE. `data/scope/answer_key.parquet` is
layer 4 of the master table and is deliberately not in `master.parquet`; no rule, no embedding
and no feature set reads it as an input, and its typologies are first used as labels at
layer 2, which is the whole reason layer 2 means anything. Other scripts read it only to tell
synthetic companies from real ones or which typology each carries (the injector writes it; the
leak check, the synthetic audit, the representation and equivalence checks, the rules run's
plant counts and the small test-graph sampler read it). This script also reads that membership
before layer 2, to keep synthetic companies out of the detectors' training sample.

FIVE DESIGN CONSTRAINTS THIS FILE HAS TO HONOUR, each decided before any result existed:

  --   L2-NORMALISE BEFORE THE ISOLATION FOREST. word2vec vector norm tracks how often a token
       was trained, so an entity walked less carries a shorter vector whatever its position in
       the graph, and an isolation forest reading raw vectors can flag it for having been
       trained on less. Cosine is scale-invariant already; the forest is not. One line, and it
       closes the channel the planted companies are most exposed to.
  --   the detectors consume the IRI VECTOR alone. The word vector of a company is the mean of
       its name tokens, so consuming it would rank companies by name similarity.
  --   the NEAREST-NEIGHBOUR CHECK IS A GATE, not a sanity check: it runs BEFORE the cosine
       detector and decides whether that detector reads the IRI vector, reads the
       concatenation, or is dropped. Chen et al. (2021) 4.5 measured IRI vectors putting a
       related pair FARTHER apart than a random one, and cosine is the one detector that
       assumes otherwise.
  --   NO DETECTOR IS EVER FITTED ON PLANT LABELS. The supervised arm trains on rule hits as
       weak labels, and the synthetic companies are removed from the training sample so that no
       plant is ever a training example. What it is FOR is whether it generalises past the
       rules' exact thresholds, which the below-threshold plants measure.
  --   NO COMPANY IS SCORED BY A MODEL THAT SAW ITS OWN LABEL (15 Sep, the fifth ruler
       defect). The real companies are scored out of fold; the synthetic ones by the fit on all
       real ones. Without this, layer 3's rule recovery measured the forest's memory of its
       training labels (AUC 1.000 against the red-flag count) and called it recovery.
  --   the layer-1 pool is the top 100 REAL companies, counted AFTER synthetic ones are dropped
       as they appear (judging_protocol 2.1). Top 100 then strip would give the arms different
       denominators for the same k, and would judge the arm that ranks the most plants highly --
       the arm doing best on layer 2 -- on the fewest companies.
  --   FOUR REPORTING ADDITIONS (15 Sep, from the evaluation-method reading; none changes a
       ranking or a detector): rank-biased overlap beside Spearman in complementarity (Webber
       et al. 2010), precision at n with its chance adjustment in layer 2 (Campos et al. 2016),
       a seeded random baseline scored like an arm in every table (Emmott et al. 2015), and a
       DeLong 95% interval on every layer-2 AUC (DeLong et al. 1988). Self-test check 8.
  --   ONE JUDGED LIST PER ARM, three in all (judging_protocol 2.1, fixed 7 Sep before any
       ranking existed; the student's ruling 15 Sep when the first version of this file was found
       pooling all eleven lists as draft 3.7.2 then described): the rules arm's red-flag count
       in its EXPORTED order (ties by occupancy, then number -- the protocol's order, not the
       random tie-break layers 2 and 3 use), and each embedding arm's isolation forest. The
       other detectors are compared in layer 3, not judged. The plant share of every raw top
       100 is still recorded for all lists (R35).

WHAT LAYER 2 SCORES AGAINST WHAT. Positives are the 300 shell plants. Negatives are the 49,500
real companies, which are UNLABELLED rather than known-benign -- a method that ranks a real
formation agent above a plant loses nothing for it, and that is stated in the draft rather than
corrected for. The 200 twins are in NEITHER: they are the control, scored separately as a
false-positive rate, because the gap between plant recall and twin rate is the structural
signal isolated from syntheticness.

Usage:
    python scripts/score.py --self-test
    python scripts/score.py --arm transe                 # detectors + layer 3 + layer 2
    python scripts/score.py --arm owl2vec --vectors out/full/embedding
    python scripts/score.py --arm both --layer1-pool     # build the judging sheet
    python scripts/score.py --layer1-score               # read the verdicts back: Tables 4.7-4.8
    python scripts/score.py --layer1-score --allow-partial   # while judging is incomplete

THE VERDICT STAGE (`--layer1-score`, written 15 Sep before any verdict existed, exercised on a
random-verdict sheet so the path has run). It reads out/judging/verdicts.csv and
repeat_verdicts.csv, opens the arm map for the first time, re-derives each protocol list's
first 100 real companies, and writes layer1.json and layer1_tables.md: precision at 25 / 50 /
100 per arm with Wilson 95% intervals and C excluded from the denominator, the C rate per arm,
the base rate on the 50 random companies, McNemar between each pair of arms on the companies
exactly one of them ranked (b = A-verdicts ranked by the first only, c = by the second only;
exact binomial p; the discordant count printed beside every p and flagged below ten), Cohen's
kappa on the repeat rows, and the plant share of every raw top 100 from the pool record.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import console_utf8                                                     # noqa: E402
console_utf8.enable()
from paths import OUT, SCOPE, assert_not_shared                         # noqa: E402

from sklearn.ensemble import IsolationForest, RandomForestClassifier    # noqa: E402
from sklearn.linear_model import LogisticRegression                     # noqa: E402
from sklearn.metrics import average_precision_score, roc_auc_score      # noqa: E402
from sklearn.model_selection import StratifiedKFold, cross_val_predict  # noqa: E402
from sklearn.pipeline import make_pipeline                              # noqa: E402
from sklearn.preprocessing import StandardScaler                        # noqa: E402

SEED = 42
ID_NS = "http://fraudgraphuk.org/id/"          # the ABox namespace; every individual lives here
ID = ID_NS + "company_"
OUT_DIR = OUT / "scores"
RULES_DIR = OUT / "rules"
CONTAMINATION = 0.01          # 1% of the pool, fixed before any result and never from the plants
LAYER2_K = (100, 300, 500)    # the depth a person reads, the number of plants, 1% of scope
LAYER1_K = (25, 50, 100)      # fixed before any ranking existed
BASE_RATE_N = 50              # judging_protocol 2.3
REPEAT_SHARE = 0.20           # judging_protocol 2.4
RULES = ("hub", "layering", "controller", "officer")
NN_PROBE_COMPANIES = 50       # "a few dozen"
NN_TOP = 10


# --------------------------------------------------------------------------- inputs

def rule_rankings(reading="all", rng=None):
    """The rules arm's five ranked lists, with the rule's own QUANTITY carried as the score.

    ⚠ THE EXPORTED RANK CANNOT BE USED AS A SCORE, and this is a ruler defect of the same
    shape as the two the structural probe had. `run_rules.py` orders each list on the rule's
    quantity and breaks ties by company number ascending -- which is a reasonable, reproducible
    choice for the JUDGING list, where the top 100 carries no large tied block. But R18 mints
    every synthetic company number ABOVE the register's maximum, so inside any tied block every
    plant sorts last. Measured on the layering export: 45,464 companies sit at depth 0, and the
    431 synthetic ones among them average rank 45,950 against 27,090 for a real one -- pushed
    nineteen thousand places down by the tie-break and nothing else. Scored on `-rank` the
    layering rule reads AUC 0.281 on the plants, BELOW chance, which is the tie-break and not
    the rule.

    So layer 2 and layer 3 score on the quantity, where tied companies are genuinely tied and
    roc_auc_score gives ties their half credit, and the ORDER used for top-k is re-broken at
    random under the seed. The exported rank is left alone and is still what layer 1 pools from.
    """
    rng = rng if rng is not None else np.random.RandomState(SEED)
    quantity = {"hub": "occupancy", "layering": "depth",
                "controller": "controls", "officer": "appointments"}
    out = {}
    for rule in RULES:
        f = RULES_DIR / ("rule_%s_%s.parquet" % (rule, reading))
        if not f.exists():
            raise SystemExit("%s missing: run scripts/run_rules.py first" % f)
        d = pd.read_parquet(f)
        d["company"] = d.company.astype(str)
        if rule == "layering":
            # the exporter's own expression: a cycle has no longest path and ranks on the
            # footing of a depth-2 chain (run_rules.rank)
            score = d.depth.where(~d.cycle | (d.depth >= 2), 2)
        else:
            score = d[quantity[rule]]
        out["rules:" + rule] = _with_random_ties(d.company, score, d.flagged, rng)
    rf = pd.read_parquet(RULES_DIR / "red_flag_count.parquet")
    rf["company"] = rf.company.astype(str)
    # the arm's graded list: flags first, occupancy as the tie-breaker, as the export orders it
    score = rf.red_flags.astype(float) + rf.occupancy.astype(float) / (rf.occupancy.max() + 1.0)
    out["rules:red_flag_count"] = _with_random_ties(rf.company, score, rf.red_flags > 0, rng)
    return out


def _with_random_ties(company, score, flagged, rng):
    """Order on the score, breaking ties at RANDOM under the seed rather than by company number.

    Any deterministic tie-break that correlates with syntheticness biases every whole-ranking
    metric, and company number correlates with it perfectly (R18). A random break is unbiased
    and reproducible, and it is the order used for top-k only -- AUC and average precision read
    the score itself, so they see the ties as ties.
    """
    d = pd.DataFrame({"company": np.asarray(company, dtype=object),
                      "score": np.asarray(score, dtype=float),
                      "flagged": np.asarray(flagged, dtype=bool)})
    d["_jitter"] = rng.rand(len(d))
    d = d.sort_values(["score", "_jitter"], ascending=[False, True]).reset_index(drop=True)
    d["rank"] = np.arange(1, len(d) + 1)
    return d[["company", "rank", "score", "flagged"]]


def scope_numbers():
    """The 50,000 companies every arm ranks, taken from the rules export so that all eleven
    lists cover exactly the same set by construction."""
    d = pd.read_parquet(RULES_DIR / "rule_hub_all.parquet", columns=["company"])
    return d.company.astype(str).tolist()


def company_vectors(arm, path, numbers):
    """(numbers kept, matrix) for the in-scope companies that have a vector.

    MEMORY. The TransE embedding is 467,261 x 100 and only 50,000 of those rows are wanted, so
    the file is memory-mapped and indexed rather than read -- this has to be runnable beside a
    live walk holding 9 GB.
    """
    if arm == "transe":
        base = Path(path or (OUT / "transe"))
        ent = [ln.strip() for ln in (base / "entities.txt").read_text(encoding="utf-8").splitlines()]
        row = {iri: i for i, iri in enumerate(ent)}
        emb = np.load(base / "embedding.npy", mmap_mode="r")
        idx, keep = [], []
        for n in numbers:
            r = row.get(ID + n)
            if r is not None:
                idx.append(r)
                keep.append(n)
        X = np.asarray(emb[idx], dtype=np.float32)
        return keep, X
    # OWL2Vec*: the IRI vector alone. The word vectors exist in the same model and are
    # deliberately not consumed; the lexical document stays in the corpus regardless, because
    # Chen et al. show it improves the IRI vectors even when the word vector is not read.
    import gensim
    path = path or (OUT / "full" / "embedding")     # where launch_full.ps1 writes the model
    if not Path(path).exists():
        raise FileNotFoundError(path)
    wv = gensim.models.Word2Vec.load(str(path)).wv
    keep = [n for n in numbers if ID + n in wv]
    X = np.asarray([wv[ID + n] for n in keep], dtype=np.float32)
    return keep, X


def l2(X):
    """The one line that stops 'walked less' reading as 'looks anomalous'."""
    return X / np.clip(np.linalg.norm(X, axis=1, keepdims=True), 1e-9, None)


# --------------------------------------------------------------------------- detectors

def ranked(numbers, score):
    """A ranked list in the exporter's own shape: rank 1 is the strongest, ties broken at random under the seed."""
    rng = np.random.RandomState(SEED)
    d = pd.DataFrame({"company": numbers, "score": np.asarray(score, dtype=float),
                      "_jitter": rng.rand(len(numbers))})
    d = d.sort_values(["score", "_jitter"], ascending=[False, True]).reset_index(drop=True)
    d["rank"] = np.arange(1, len(d) + 1)
    return d[["company", "rank", "score"]]


def detectors(arm, numbers, X, weak, synthetic, cosine_vectors=None):
    """The three detectors of draft 3.6.5, applied to one embedding set.

    `cosine_vectors` is what the nearest-neighbour gate decided the cosine detector should read; None means the
    gate dropped it, and the list is then absent rather than silently computed on a geometry the
    paper says does not hold.
    """
    out = {}
    Xn = l2(X)

    forest = IsolationForest(contamination=CONTAMINATION, random_state=SEED)
    forest.fit(Xn)
    # decision_function is high for inliers, so negate: high score = unusual
    out["%s:isolation_forest" % arm] = ranked(numbers, -forest.decision_function(Xn))

    # Weak labels: rule hits as noisy positives. The synthetic companies are removed from the
    # TRAINING sample so no plant is ever a training example; they are still SCORED, which is
    # what layer 2 then reads.
    #
    # ⚠ THE FIFTH RULER DEFECT (found 14 Sep, fixed 15 Sep). The first version fitted each
    # classifier once on every real company and then scored every company with that same fit.
    # Layer 3's rule recovery then asked the forest to find the rule flags it had just been
    # trained on, and a 300-tree forest reproduces its own training labels: it read AUC 1.000
    # and precision@100 1.00 against the red-flag count, and 0.970 against the hub rule. That
    # is memorisation measured as recovery. So the real companies are now scored OUT OF FOLD --
    # five stratified folds, each company scored by a model that never saw its label -- and only
    # the synthetic companies, which are in no fold, are scored by the fit on all real ones.
    # Layer 2 is unchanged in principle by this (plants were never training examples), but the
    # plants' scores now come from the full fit and the reals' from a fold, which is the same
    # fit-on-others rule applied to both. The self-test plants the defect (check 6).
    w = weak.set_index("company").label
    y = np.array([bool(w.get(n, False)) for n in numbers])
    train = np.array([n not in synthetic for n in numbers])
    for name, make in (("random_forest",
                        lambda: RandomForestClassifier(n_estimators=300, random_state=SEED,
                                                       class_weight="balanced_subsample")),
                       ("logistic_regression",
                        lambda: make_pipeline(StandardScaler(),
                                              LogisticRegression(max_iter=2000,
                                                                 class_weight="balanced")))):
        out["%s:%s" % (arm, name)] = ranked(numbers, _fit_on_others(make, Xn, y, train))

    if cosine_vectors is not None:
        # The centroid is the mean of the REAL rule-flagged companies: the synthetic flagged
        # ones are left out for the same reason they are left out of the classifiers' training
        # sample, so that no plant helps define what the detector is looking for.
        C = l2(cosine_vectors)
        centroid = C[y & train].mean(axis=0)
        centroid /= max(np.linalg.norm(centroid), 1e-9)
        out["%s:cosine" % arm] = ranked(numbers, C @ centroid)
    return out


def _fit_on_others(make, X, y, train, n_splits=5):
    """Score every row with a model that did not see that row's label.

    Rows in `train` (the real companies) are scored out of fold under a stratified split;
    rows outside it (the synthetic companies) are scored by one model fitted on all of `train`.
    `make` builds a fresh, unfitted estimator each time it is called, so no fold inherits
    another's state.
    """
    score = np.empty(len(y), dtype=float)
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    score[train] = cross_val_predict(make(), X[train], y[train], cv=cv,
                                     method="predict_proba")[:, 1]
    if (~train).any():
        score[~train] = make().fit(X[train], y[train]).predict_proba(X[~train])[:, 1]
    return score


# --------------------------------------------------------------------------- layer 3, the gates

def nn_chance(others, k, top):
    """P(a uniformly random `top` of `others` companies includes at least one of `k` partners)."""
    if k <= 0:
        return 0.0
    p_none = 1.0
    for i in range(top):                     # C(others - k, top) / C(others, top), term by term
        p_none *= (others - k - i) / (others - i)
    return 1.0 - p_none


def nn_gate(numbers, X, rng, top=NN_TOP, probe=NN_PROBE_COMPANIES):
    """Are graph-related companies actually near each other in this space?

    The relation used is co-location: companies sharing a clustered address, which the hub
    export already carries per company, so this needs no graph load. Reported as the share of
    probe companies with a co-located company among their `top` nearest, against the base rate
    the same probe would give by chance. The VERDICT is the caller's; this returns the numbers.
    """
    hub = pd.read_parquet(RULES_DIR / "rule_hub_all.parquet", columns=["company", "address"])
    hub["company"] = hub.company.astype(str)
    hub = hub[hub.address.notna() & (hub.address.astype(str) != "")]
    by_addr = hub.groupby("address").company.apply(list)
    # small premises only: at a factory every company shares an address and the test says nothing
    pairs = {a: c for a, c in by_addr.items() if 2 <= len(c) <= 10}
    pos = {n: i for i, n in enumerate(numbers)}
    cands = [c for cs in pairs.values() for c in cs if c in pos]
    if len(cands) < probe:
        return {"probe": len(cands), "note": "too few co-located companies in scope to gate"}
    picked = [cands[i] for i in rng.choice(len(cands), size=probe, replace=False)]
    Xn = l2(X)
    hits, chance_sum = 0, 0.0
    for c in picked:
        partners = {o for a, cs in pairs.items() if c in cs for o in cs if o != c and o in pos}
        if not partners:
            continue
        chance_sum += nn_chance(len(numbers) - 1, len(partners), top)
        sims = Xn @ Xn[pos[c]]
        sims[pos[c]] = -np.inf
        near = {numbers[i] for i in np.argpartition(-sims, top)[:top]}
        hits += bool(near & partners)
    # Chance is the probability that a random `top` of the other companies holds ANY of the probe's
    # partners, averaged over the probes. Until 24 Sep this was top / (N - 1), the chance for ONE
    # partner, while a hit counts any partner; with about three partners per probe that understated
    # chance about threefold and overstated the lift to match.
    base = chance_sum / probe
    return {"probe": probe, "top": top, "hit_rate": round(hits / probe, 4),
            "chance": round(base, 8), "lift": round((hits / probe) / base, 1) if base else None}


LP_CANDIDATES = 100     # random same-type candidates per hidden edge
LP_SEED = 42


def _lp_entity_space(arm, path):
    """(iri -> row, matrix-like) over EVERY entity the arm embedded, not just the companies.

    The held-out edges point at Addresses, Persons, Organisations and Companies, so the gate
    needs the whole space; `company_vectors` deliberately returns only the 50,000 in scope.
    """
    if arm == "transe":
        base = Path(path or (OUT / "transe"))
        iris = [ln.strip() for ln in (base / "entities.txt").read_text(encoding="utf-8").splitlines()
                if ln.strip()]
        E = np.load(base / "embedding.npy", mmap_mode="r")
        rel_labels = [ln.strip() for ln in (base / "relations.txt").read_text(encoding="utf-8").splitlines()
                      if ln.strip()]
        R = np.load(base / "relations.npy")
        return ({iri: i for i, iri in enumerate(iris)}, E,
                {lb: i for i, lb in enumerate(rel_labels)}, R)
    import gensim
    wv = gensim.models.Word2Vec.load(str(path or (OUT / "full" / "embedding"))).wv
    iris = [k for k in wv.index_to_key if k.startswith(ID_NS)]
    index = {iri: i for i, iri in enumerate(iris)}
    E = np.asarray([wv[iri] for iri in iris], dtype=np.float32)
    return index, E, None, None


def _training_entities():
    """Every entity with at least one training edge: the heads and tails of the object-property
    triples both arms were built from (`out/transe/triples.tsv`, the ABox's object properties).

    This is the candidate universe for link prediction, and it is the same for both arms. The
    arms' own vocabularies are not: the walk arm also embeds the nine nodes of the populated
    ontology that have no edge left once the held-out edges are removed (they are reached
    through their class and label), and TransE, which reads only the triples, does not. Drawing
    candidates from each arm's own vocabulary therefore gave the two arms different candidate
    sets (found 23 Sep 2026: 0 of 1,000 identical, 7.7 of 100 shared on average)."""
    ents = set()
    with open(OUT / "transe" / "triples.tsv", encoding="utf-8") as f:
        for line in f:
            h, _, t = line.rstrip("\n").split("\t")
            ents.add(h)
            ents.add(t)
    return ents


def link_prediction(arm, path, rng_seed=LP_SEED, n_candidates=LP_CANDIDATES, log=print,
                    held=None, space=None, universe=None):
    """The gate of draft 3.7.4: can the vectors reconstruct edges they never saw?

    The 1,000 edges hidden at step 7 (`data/scope/heldout_edges.parquet`) were removed from the
    model BEFORE either writer ran, so neither arm has ever seen them. For each one the true tail
    is ranked against `n_candidates` random candidates and the mean reciprocal rank is reported
    against chance. Vectors that cannot reconstruct a hidden edge carry no structure, and §3.7.4
    makes this a GATE on interpreting any detector over them.

    SCORED AS EACH ARM'S GEOMETRY DEFINES IT, which is the point of having two arms:
      TransE      -||h + r - t||_1, the model's own scoring function at the frozen L1 norm, so
                  the relation vector is used rather than ignored
      OWL2Vec*    cosine(h, t); the walk arm has no relation vector, and the detectors are fixed
                  on the IRI vector

    THE CANDIDATES ARE TYPE-MATCHED, and that is the conservative choice. A candidate drawn from
    the whole entity space would let a model score by knowing that a `registeredAt` tail is an
    Address rather than which address it is, and both arms would read high for a reason that is
    class information rather than link information. Candidates are therefore drawn from the
    entities sharing the true tail's IRI prefix, excluding the true tail, and ONLY from the
    entities with a training edge (`_training_entities`), which both arms embed. The pools are
    sorted and drawn under a fixed seed, so THE TWO ARMS SEE IDENTICAL CANDIDATE SETS and the
    comparison is between geometries and nothing else. (Until 23 Sep 2026 the pools were each
    arm's own vocabulary, which differ by nine edgeless nodes, so the draws differed; on shared
    candidates TransE's figures are unchanged and the walk arm's MRR moved from 0.1148 to 0.1136.)
    `universe` overrides the candidate set; the self-test passes its own spaces and none.

    Ties take the mid-rank, as `delong_ci` does, so a model that gives every candidate the same
    score reads chance rather than a win.
    """
    held = pd.read_parquet(SCOPE / "heldout_edges.parquet") if held is None else held
    index, E, rel_index, R = _lp_entity_space(arm, path) if space is None else space
    if universe is None and space is None:
        universe = _training_entities()

    pools = {}
    for iri in index:
        if universe is not None and iri not in universe:
            continue
        pools.setdefault(iri[len(ID_NS):].split("_")[0], []).append(iri)
    for k in pools:
        pools[k].sort()

    rng = np.random.RandomState(rng_seed)
    recip, hits1, hits10, per_prop, skipped = [], 0, 0, {}, 0
    for r in held.itertuples(index=False):
        h_iri, t_iri = ID_NS + r.from_iri, ID_NS + r.to_iri
        if h_iri not in index or t_iri not in index:
            skipped += 1
            continue
        kind = r.to_iri.split("_")[0]
        pool = pools.get(kind, [])
        if len(pool) <= n_candidates:
            skipped += 1
            continue
        pick = rng.choice(len(pool), size=n_candidates + 1, replace=False)
        cands = [pool[i] for i in pick if pool[i] != t_iri][:n_candidates]
        rows = [index[t_iri]] + [index[c] for c in cands]
        V = np.asarray(E[rows], dtype=np.float32)
        hv = np.asarray(E[index[h_iri]], dtype=np.float32)
        if arm == "transe":
            s = -np.abs((hv + R[rel_index[r.property]]) - V).sum(axis=1)       # -L1(h + r - t)
        else:
            s = (V @ hv) / (np.linalg.norm(V, axis=1) * np.linalg.norm(hv) + 1e-12)
        true, others = s[0], s[1:]
        rank = 1 + int((others > true).sum()) + int((others == true).sum()) / 2.0
        recip.append(1.0 / rank)
        hits1 += rank <= 1
        hits10 += rank <= 10
        p = per_prop.setdefault(r.property, [])
        p.append(1.0 / rank)

    n = len(recip)
    if not n:
        return {"scored": 0, "reason": "no hidden edge had both endpoints in this arm's vocabulary"}
    # chance for one true among n_candidates others is the harmonic mean over the n+1 positions
    chance = float(sum(1.0 / k for k in range(1, n_candidates + 2)) / (n_candidates + 1))
    mrr = float(np.mean(recip))
    out = {"scored": n, "skipped": int(skipped), "candidates": n_candidates,
           "mrr": round(mrr, 4), "chance_mrr": round(chance, 4),
           "lift": round(mrr / chance, 1) if chance else None,
           "hits_at_1": round(hits1 / n, 4), "hits_at_10": round(hits10 / n, 4),
           "by_property": {k: {"n": len(v), "mrr": round(float(np.mean(v)), 4)}
                           for k, v in sorted(per_prop.items())}}
    log("  link prediction (%s): %d hidden edges, MRR %.4f against chance %.4f (x%.1f), "
        "hits@1 %.3f, hits@10 %.3f"
        % (arm, n, mrr, chance, out["lift"] or 0, out["hits_at_1"], out["hits_at_10"]))
    return out


# --------------------------------------------------------------------------- layer 3, the rest

def rule_recovery(rankings, rules):
    """Each rule's flagged set as a target: does the embedding encode that typology from
    structure alone? AUC and precision@100 per detector per rule."""
    rows = []
    for name, r in rankings.items():
        if name.startswith("rules:"):
            continue                      # the baseline stays in: it is the floor of this table too
        order = r.set_index("company")["score"]
        s = order.to_numpy(dtype=float)
        for rule, flags in rules.items():
            target = set(flags.loc[flags.flagged, "company"])
            y = np.array([c in target for c in order.index])
            if y.sum() == 0 or y.all():
                continue
            top100 = set(r.nsmallest(100, "rank").company)
            rows.append({"detector": name, "target": rule,
                         "auc": round(float(roc_auc_score(y, s)), 4),
                         "p_at_100": round(len(top100 & target) / 100.0, 4)})
    return rows


RBO_P = 0.98          # Webber et al. 2010: p = 0.98 puts ~86% of the weight on the top 100
RBO_DEPTH = 1000      # the prefix compared; RBO is extrapolated past it


def rbo(a, b, p=RBO_P, depth=RBO_DEPTH):
    """Rank-biased overlap, extrapolated (Webber, Moffat & Zobel 2010, ACM TOIS, eq. 30-32).

    Two ranked lists compared from the top down: at each depth d the fraction of the top-d
    they share, weighted geometrically so shallow depths dominate. 0 = nothing in common at
    the top, 1 = identical. Top-weighted where Spearman over 50,000 companies is dominated by
    the 49,700 ordinary ones both lists put somewhere in the middle -- which is why every
    walk-vs-TransE pair read near zero on Spearman (15 Sep) while Table 4.5 asks whether the
    arms surface the SAME COMPANIES for a reader, who sees the top.
    """
    a, b = list(a)[:depth], list(b)[:depth]
    d = min(len(a), len(b))
    seen_a, seen_b, overlap, acc = set(), set(), 0, 0.0
    for i in range(1, d + 1):
        x, y = a[i - 1], b[i - 1]
        if x == y:
            overlap += 1
        else:
            overlap += (x in seen_b) + (y in seen_a)
        seen_a.add(x)
        seen_b.add(y)
        acc += (overlap / i) * p ** i
    return (overlap / d) * p ** d + (1 - p) / p * acc


def complementarity(rankings, k=100):
    """Top-k overlap, rank-biased overlap and Spearman between every pair of lists -- the
    direct answer to 'complementary' in the research question. RBO (15 Sep) is the figure to
    read; Spearman is kept for the record and the reason it misleads is in rbo()'s docstring."""
    from scipy.stats import spearmanr
    names = sorted(rankings)
    tops = {n: set(r.nsmallest(k, "rank").company) for n, r in rankings.items()}
    ordered = {n: r.sort_values("rank").company.tolist() for n, r in rankings.items()}
    series = {n: r.set_index("company")["rank"] for n, r in rankings.items()}
    rows = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            common = series[a].index.intersection(series[b].index)
            rho = spearmanr(series[a].loc[common], series[b].loc[common]).statistic
            rows.append({"a": a, "b": b, "top%d_overlap" % k: len(tops[a] & tops[b]),
                         "rbo": round(float(rbo(ordered[a], ordered[b])), 4),
                         "spearman": round(float(rho), 4)})
    return rows


def delong_ci(y, s, z=1.959964):
    """AUC with its 95% interval by DeLong, DeLong & Clarke-Pearson (1988, Biometrics 44),
    computed from midranks (Sun & Xu 2014), so tied scores -- the rules lists are mostly ties
    -- get half credit exactly as roc_auc_score gives them.

    The empirical AUC is a Mann-Whitney U statistic; its variance is var(V10)/m + var(V01)/n
    where V10 is each positive's placement among the negatives and V01 each negative's among
    the positives. With 300 positives the interval is about +/- 0.03, which is wider than
    several of the gaps between detectors, and that is the point of printing it.
    """
    from scipy.stats import rankdata
    y = np.asarray(y, dtype=bool)
    s = np.asarray(s, dtype=float)
    pos, neg = s[y], s[~y]
    m, n = len(pos), len(neg)
    all_r = rankdata(np.r_[pos, neg])
    v10 = (all_r[:m] - rankdata(pos)) / n
    v01 = 1.0 - (all_r[m:] - rankdata(neg)) / m
    auc = float(v10.mean())
    se = float(np.sqrt(v10.var(ddof=1) / m + v01.var(ddof=1) / n))
    return auc, max(0.0, auc - z * se), min(1.0, auc + z * se)


def random_baseline(numbers, rng):
    """A seeded random ordering of the same companies, scored like every arm (Emmott et al.
    2015): the floor every layer-2 and layer-3 figure is read against. AUC 0.5, recall at k of
    k/50,000, precision at n of 0.006 is what 'measures nothing' looks like."""
    return ranked(numbers, rng.rand(len(numbers)))


# --------------------------------------------------------------------------- layer 2

def layer2(rankings, key):
    """Recovery of the planted typologies, and the twins' false-positive rate.

    Positives are the 300 plants; negatives are the 49,500 real companies; the 200 twins are in
    neither and are reported separately. Every figure is over the WHOLE ranking, which is why
    run_rules.py exports all 50,000 rows per rule rather than the flagged set.
    """
    plants = set(key.loc[key.kind == "plant", "company_number"].astype(str))
    twins = set(key.loc[key.kind == "twin", "company_number"].astype(str))
    overlay = set(key.loc[key.officer_overlay.fillna("") != "", "company_number"].astype(str))
    fam = {t: set(key.loc[key.typologies.fillna("").str.contains(t), "company_number"].astype(str))
           for t in ("hub", "chain", "controller")}
    fam["officer_overlay"] = overlay
    # company -> structure id, per typology. The answer key records a structure id beside the typology set
    # precisely so layer 2 can report per COMPANY, which is what all three arms rank, and per
    # STRUCTURE, which is what an investigator would ask, from one file.
    struct = {}
    for t, col in (("hub", "hub_id"), ("chain", "chain_id"), ("controller", "controller_id")):
        sub = key.loc[key[col].fillna("") != "", ["company_number", col]]
        struct[t] = pd.Series(sub[col].to_numpy(), index=sub.company_number.astype(str))

    out = {}
    for name, r in rankings.items():
        order = r.set_index("company")["rank"]
        val = r.set_index("company")["score"]
        real_or_plant = [c for c in order.index if c not in twins]
        y = np.array([c in plants for c in real_or_plant])
        s = val.loc[real_or_plant].to_numpy(dtype=float)
        auc, lo, hi = delong_ci(y, s)
        assert abs(auc - roc_auc_score(y, s)) < 1e-9      # the midrank AUC IS sklearn's AUC
        # Campos et al. 2016: precision at n adjusted for chance, (P@n - q) / (1 - q) where q is
        # the positive rate, so 0 is a random ordering and 1 is perfect. At q = 0.006 a raw
        # P@300 of 0.05 is an eightfold lift and reads as a failure without this.
        q = float(y.mean())
        rec = {"auc": round(auc, 4), "auc_ci95": [round(lo, 4), round(hi, 4)],
               "average_precision": round(float(average_precision_score(y, s)), 4),
               "positive_rate": round(q, 5),
               "median_rank_plants": int(order.loc[sorted(plants & set(order.index))].median()),
               "median_rank_twins": int(order.loc[sorted(twins & set(order.index))].median()),
               "recall_at": {}, "precision_at": {}, "precision_at_adjusted": {},
               "twin_fpr_at": {}, "by_family": {}, "by_structure": {}}
        for k in LAYER2_K:
            topk = set(r.nsmallest(k, "rank").company)
            hits = len(topk & plants)
            rec["recall_at"][k] = round(hits / len(plants), 4)
            rec["precision_at"][k] = round(hits / k, 4)
            rec["precision_at_adjusted"][k] = round((hits / k - q) / (1 - q), 4)
            rec["twin_fpr_at"][k] = round(len(topk & twins) / len(twins), 4)
        for t, members in fam.items():
            members = members & set(order.index)
            if not members:
                continue
            rec["by_family"][t] = {
                "n": len(members),
                "median_rank": int(order.loc[sorted(members)].median()),
                "recall_at": {k: round(len(set(r.nsmallest(k, "rank").company) & members) / len(members), 4)
                              for k in LAYER2_K},
                # Report every per-family figure with and without the nominee carriers, so a
                # divergence between the two is visible rather than buried
                "recall_at_100_without_overlay": (
                    round(len(set(r.nsmallest(100, "rank").company) & (members - overlay))
                          / max(len(members - overlay), 1), 4))}
        for t, ids in struct.items():
            found = {}
            for k in LAYER2_K:
                topk = set(r.nsmallest(k, "rank").company)
                hit = {sid for c, sid in ids.items() if c in topk}
                found[k] = round(len(hit) / ids.nunique(), 4)
            rec["by_structure"][t] = {"structures": int(ids.nunique()), "recall_at": found}
        out[name] = rec
    return out


# --------------------------------------------------------------------------- layer 1

PROTOCOL_LISTS = (("rules", "red_flag_count"),
                  ("owl2vec", "owl2vec:isolation_forest"),
                  ("transe", "transe:isolation_forest"))


def _rules_judging_order(rf):
    """The protocol's order for the rules arm: red-flag count descending, ties by address
    occupancy descending, then company number -- the order run_rules.py exports and the one
    judging_protocol 2.1 names. NOT the random tie-break of rule_rankings(), which exists for
    whole-ranking metrics and would put a different 100 in front of the judge on every seed."""
    return rf.sort_values(["red_flags", "occupancy", "company"],
                          ascending=[False, False, True]).company.astype(str).tolist()


def protocol_lists(rankings):
    """The three judged lists, one per arm, as ordered company lists. Refuses to build a pool
    from fewer than three, because a pool missing an arm is not the protocol's pool."""
    lists = {"rules": _rules_judging_order(pd.read_parquet(RULES_DIR / "red_flag_count.parquet"))}
    for arm, name in PROTOCOL_LISTS[1:]:
        if name not in rankings:
            raise SystemExit("--layer1-pool needs the %s arm's isolation forest; run with "
                             "--arm both so both embedding arms are scored" % arm)
        lists[arm] = rankings[name].sort_values("rank").company.tolist()
    return lists


def layer1_pool(rankings, key, rng, lists=None):
    """Build the judging sheet. The verdicts are a person's; this only prepares them.

    `lists` is {arm: ordered companies} for the THREE protocol lists (protocol_lists() by
    default; injectable for the self-test). `rankings` is every list, and is read here only
    for the plant share of each RAW top 100 (R35), recorded first and reported in 4.5, because
    'how much of this arm's top 100 was synthetic' is itself a result and must not be silently
    deleted by the stripping below.
    """
    lists = lists if lists is not None else protocol_lists(rankings)
    if set(lists) != {arm for arm, _ in PROTOCOL_LISTS}:
        raise ValueError("the pool is built from exactly the three protocol lists, got %s"
                         % sorted(lists))
    synthetic = set(key.company_number.astype(str))   # plants AND twins: every one is stripped
    # R35 asks for the PLANT share of each raw top 100 specifically, because twins are reported
    # separately as a false-positive rate at every k (draft 3.7.3). Until 18 Sep 2026 this counted
    # every SYNTHETIC company and called the result a plant share. It changed no published figure
    # -- the twin false-positive rate is 0.000 at k = 100 on every list, so no twin has ever sat
    # inside a raw top 100 -- but the label and the quantity disagreed, which is the defect class
    # this project keeps finding. Stripping below is unchanged and still removes every synthetic
    # company; only the COUNT is narrowed.
    plants = (set(key.loc[key.kind == "plant", "company_number"].astype(str))
              if "kind" in key else synthetic)
    raw_share = {}
    for name, r in rankings.items():
        ordered = r.sort_values("rank").company.tolist()
        raw_share[name] = sum(1 for c in ordered[:100] if c in plants)
    per_arm = {arm: [c for c in ordered if c not in synthetic][:100]
               for arm, ordered in lists.items()}

    pooled = sorted({c for lst in per_arm.values() for c in lst})
    ranked_by = {c: sorted(n for n, lst in per_arm.items() if c in lst) for c in pooled}

    all_real = [c for c in rankings[next(iter(rankings))].company if c not in synthetic]
    outside = sorted(set(all_real) - set(pooled))
    base = [outside[i] for i in rng.choice(len(outside), size=BASE_RATE_N, replace=False)]

    rows = [{"company": c, "in_pool": True} for c in pooled] + \
           [{"company": c, "in_pool": False} for c in base]
    sheet = pd.DataFrame(rows)
    sheet = sheet.iloc[rng.permutation(len(sheet))].reset_index(drop=True)
    sheet.insert(0, "row", np.arange(1, len(sheet) + 1))
    repeat = sorted(rng.choice(sheet.row.to_numpy(), size=int(len(sheet) * REPEAT_SHARE),
                               replace=False).tolist())
    # what the judge sees: a row number and a company. No arm, no rank, no flag count, no kind.
    judge = sheet[["row", "company"]]
    # what the judge does NOT open, kept beside it
    amap = sheet.assign(ranked_by=sheet.company.map(lambda c: ";".join(ranked_by.get(c, []))))
    return judge, amap, {"lists": {arm: name for arm, name in PROTOCOL_LISTS},
                         "per_arm_real_100": {arm: len(v) for arm, v in per_arm.items()},
                         "pooled": len(pooled), "base_rate": len(base),
                         "repeat_rows": repeat, "plant_share_raw_top100": raw_share}


# --------------------------------------------------------------------------- layer 1, the verdicts

JUDGING_DIR = OUT / "judging"
VERDICTS = ("A", "B", "C")


def wilson(k, n, z=1.959964):
    """Wilson score interval for k successes in n; (0, 0, 0) when n is 0."""
    if n == 0:
        return 0.0, 0.0, 0.0
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return p, max(0.0, centre - half), min(1.0, centre + half)


def mcnemar_exact(b, c):
    """Two-sided exact McNemar on the discordant pairs (b, c): the binomial test of b against
    Binomial(b + c, 1/2). With b + c below ten the test has almost no power, and the caller
    reports that rather than the p-value."""
    from scipy.stats import binom
    n = b + c
    if n == 0:
        return 1.0
    return float(min(1.0, 2 * binom.cdf(min(b, c), n, 0.5)))


def fisher_ab(x, y):
    """Two-sided Fisher's exact test on two judged lists' A and B counts (C excluded, as in
    precision). The lists barely overlap, so McNemar's pairing carries little information and the
    comparison is in effect one of two independent proportions, which is what Fisher tests."""
    from scipy.stats import fisher_exact
    return float(fisher_exact([[x["A"], x["B"]], [y["A"], y["B"]]])[1])


def cohen_kappa(first, second):
    """Cohen's kappa over the verdict labels, computed directly so the self-test can check it."""
    first, second = list(first), list(second)
    n = len(first)
    if n == 0:
        return float("nan")
    po = sum(a == b for a, b in zip(first, second)) / n
    pe = sum((first.count(v) / n) * (second.count(v) / n) for v in VERDICTS)
    return 1.0 if pe == 1.0 else (po - pe) / (1 - pe)


def read_verdicts(path, required_rows=None, allow_partial=False):
    """The judge's sheet: row, company, verdict in {A, B, C}, reason. Refuses a sheet with an
    unjudged or malformed row unless partial scoring was asked for explicitly."""
    v = pd.read_csv(path, dtype={"company": str, "verdict": str, "reason": str}).fillna("")
    v["verdict"] = v.verdict.astype(str).str.strip().str.upper()
    bad = v[~v.verdict.isin(VERDICTS)]
    if len(bad) and not allow_partial:
        raise SystemExit("%s: %d rows are unjudged or not A/B/C (first: row %s); judge them or pass "
                         "--allow-partial" % (path, len(bad), bad.row.iloc[0]))
    if required_rows is not None:
        missing = set(required_rows) - set(v.row)
        if missing and not allow_partial:
            raise SystemExit("%s: %d pooled rows are absent from the sheet" % (path, len(missing)))
    judged = v[v.verdict.isin(VERDICTS)].copy()
    return judged, len(bad)


def protocol_top100_real(key):
    """Each protocol list's first 100 REAL companies, in list order, re-derived from the saved
    rankings the way layer1_pool built them, so the precision-at-k cut points are the list's own
    order and not the shuffled sheet's."""
    synthetic = set(key.company_number.astype(str))
    rankings = {}
    for arm, name in PROTOCOL_LISTS[1:]:
        rankings[name] = pd.read_parquet(OUT_DIR / ("rank_%s.parquet" % name.replace(":", "_")))
        rankings[name]["company"] = rankings[name].company.astype(str)
    lists = protocol_lists(rankings)
    return {arm: [c for c in ordered if c not in synthetic][:100] for arm, ordered in lists.items()}


def layer1_score(verdicts_path, repeat_path, arm_map_path, key, out, allow_partial=False):
    """Tables 4.7 and 4.8 from the judged sheets. The arm map is opened HERE for the first time."""
    amap = pd.read_parquet(arm_map_path)
    amap["company"] = amap.company.astype(str)
    judged, unjudged = read_verdicts(verdicts_path, required_rows=amap.row, allow_partial=allow_partial)
    verdict = dict(zip(judged.company, judged.verdict))
    top = protocol_top100_real(key)
    for arm, lst in top.items():
        pooled = set(amap.loc[amap.in_pool, "company"])
        if not set(lst) <= pooled:
            raise SystemExit("the %s list's top 100 is not the pooled set the sheet was built from; "
                             "the rankings have changed since --layer1-pool ran" % arm)

    def prec(companies):
        vs = [verdict[c] for c in companies if c in verdict]
        a, b, c = vs.count("A"), vs.count("B"), vs.count("C")
        p, lo, hi = wilson(a, a + b)
        return {"judged": len(vs), "A": a, "B": b, "C": c,
                "precision": round(p, 4), "wilson95": [round(lo, 4), round(hi, 4)],
                "c_rate": round(c / len(vs), 4) if vs else None}

    report = {"judged_rows": int(len(judged)), "unjudged_rows": int(unjudged),
              "partial": bool(unjudged), "arms": {}, "base_rate": None, "mcnemar": [], "kappa": None}
    for arm, lst in top.items():
        report["arms"][arm] = {"list": dict(PROTOCOL_LISTS)[arm],
                               "at": {k: prec(lst[:k]) for k in LAYER1_K}}
    base = amap.loc[~amap.in_pool, "company"].tolist()
    report["base_rate"] = prec(base)

    arms = list(top)
    for i, x in enumerate(arms):
        for y in arms[i + 1:]:
            sx, sy = set(top[x]), set(top[y])
            b = sum(1 for c in sx - sy if verdict.get(c) == "A")
            c_ = sum(1 for c in sy - sx if verdict.get(c) == "A")
            report["mcnemar"].append({"a": x, "b": y, "shared_top100": len(sx & sy),
                                      "A_ranked_by_a_only": b, "A_ranked_by_b_only": c_,
                                      "discordant": b + c_, "p_exact": float("%.3g" % mcnemar_exact(b, c_)),
                                      "p_fisher": float("%.3g" % fisher_ab(report["arms"][x]["at"][100],
                                                                           report["arms"][y]["at"][100])),
                                      "underpowered": (b + c_) < 10})
    # each arm's hundred against the random sample's base rate, by the same test
    report["fisher_vs_base"] = {arm: float("%.3g" % fisher_ab(report["arms"][arm]["at"][100], report["base_rate"]))
                                for arm in arms}

    if Path(repeat_path).exists():
        rep, rep_unjudged = read_verdicts(repeat_path, allow_partial=True)
        pairs = [(verdict[c], v) for c, v in zip(rep.company, rep.verdict) if c in verdict]
        if pairs:
            k = cohen_kappa([p[0] for p in pairs], [p[1] for p in pairs])
            report["kappa"] = {"n": len(pairs), "agreement": round(sum(a == b for a, b in pairs) / len(pairs), 4),
                               "cohen_kappa": round(float(k), 4), "unjudged_repeat_rows": int(rep_unjudged)}
    try:
        report["plant_share_raw_top100"] = json.loads((out / "scores.json").read_text(encoding="utf-8"))["layer1_pool"]["plant_share_raw_top100"]
    except (FileNotFoundError, KeyError):
        report["plant_share_raw_top100"] = None

    (out / "layer1.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out / "layer1_tables.md").write_text(layer1_tables(report), encoding="utf-8")
    return report


def layer1_tables(rep):
    """Tables 4.7 and 4.8 as Markdown, ready to paste; the text says what the numbers rest on."""
    L = ["**Table 4.7** — Precision at 25 / 50 / 100 per judged list, Wilson 95%% intervals, C excluded from "
         "the denominator; the base rate on 50 random companies outside every top 100; the C rate at 100.%s"
         % ("  ⚠ PARTIAL: %d rows unjudged." % rep["unjudged_rows"] if rep["partial"] else ""), "",
         "| arm, the judged list | @25 | @50 | @100 | C rate @100 | plant share of raw top 100 |",
         "|---|---|---|---|---|---|"]
    share = rep.get("plant_share_raw_top100") or {}
    for arm, a in rep["arms"].items():
        cells = []
        for k in LAYER1_K:
            r = a["at"][k]
            cells.append("%.2f [%.2f, %.2f] (n=%d)" % (r["precision"], r["wilson95"][0], r["wilson95"][1], r["A"] + r["B"]))
        c100 = a["at"][100]["c_rate"]
        L.append("| %s: %s | %s | %s | %s |" % (arm, a["list"], " | ".join(cells),
                                               "—" if c100 is None else "%.2f" % c100,
                                               share.get(a["list"], share.get("rules:" + a["list"], "—"))))
    b = rep["base_rate"]
    L.append("| *base rate (random sample)* | — | — | %.2f [%.2f, %.2f] (n=%d) | %s | — |"
             % (b["precision"], b["wilson95"][0], b["wilson95"][1], b["A"] + b["B"],
                "—" if b["c_rate"] is None else "%.2f" % b["c_rate"]))
    L += ["", "**Table 4.8** — McNemar's exact test between each pair of arms on the companies exactly one of them "
          "ranked in its top 100: b = A verdicts ranked by the first arm only, c = by the second only. The "
          "discordant count is printed beside every p; below ten the test is underpowered and no conclusion is drawn. "
          "Fisher's exact test on each arm's A and B counts at 100 is printed beside it.", "",
          "| arms | shared in top 100 | b | c | discordant | p (exact) | p (Fisher) | |", "|---|---|---|---|---|---|---|---|"]
    for m in rep["mcnemar"]:
        L.append("| %s vs %s | %d | %d | %d | %d | %.3g | %.3g | %s |" % (
            m["a"], m["b"], m["shared_top100"], m["A_ranked_by_a_only"], m["A_ranked_by_b_only"],
            m["discordant"], m["p_exact"], m["p_fisher"], "underpowered, no conclusion" if m["underpowered"] else ""))
    L += ["", "**Against the base rate** (Fisher's exact test, each arm's A and B at 100 against the random sample's): "
          + "; ".join("%s p = %.3g" % (arm, p) for arm, p in rep.get("fisher_vs_base", {}).items()) + "."]
    kp = rep.get("kappa")
    L += ["", "**Repeat judgement.** " + ("%d rows re-judged: agreement %.2f, Cohen's kappa %.2f."
                                          % (kp["n"], kp["agreement"], kp["cohen_kappa"]) if kp
                                          else "Not yet re-judged.")]
    return "\n".join(L) + "\n"


# --------------------------------------------------------------------------- self-test

def self_test():
    ok, fail = [], []

    def check(name, cond, note=""):
        (ok if cond else fail).append(name)
        print("  %-4s %s%s" % ("ok" if cond else "FAIL", name, ("   " + note) if note else ""))

    print("score.py self-test\n")
    rng = np.random.RandomState(SEED)

    # 1. a planted separation must be found, and pure noise must read chance
    n = 2000
    numbers = ["%08d" % i for i in range(n)]
    X = rng.normal(size=(n, 20)).astype(np.float32)
    plants = set(numbers[:100])
    X[:100] += 4.0
    r = ranked(numbers, (X @ np.ones(20)) / 20)
    order = r.set_index("company")["rank"]
    y = np.array([c in plants for c in order.index])
    auc = roc_auc_score(y, -order.to_numpy(dtype=float))
    check("a planted separation is found", auc > 0.95, "AUC %.3f" % auc)
    r2 = ranked(numbers, rng.normal(size=n))
    o2 = r2.set_index("company")["rank"]
    a2 = roc_auc_score(np.array([c in plants for c in o2.index]), -o2.to_numpy(dtype=float))
    check("noise reads chance", abs(a2 - 0.5) < 0.08, "AUC %.3f" % a2)

    # 2. L2 normalisation removes a norm-only signal. Short vectors for the "plants".
    A = rng.normal(size=(100, 20)) * 0.2
    B = rng.normal(size=(900, 20)) * 1.0
    raw = roc_auc_score(np.r_[np.ones(100), np.zeros(900)],
                        -np.linalg.norm(np.r_[A, B], axis=1))
    nrm = roc_auc_score(np.r_[np.ones(100), np.zeros(900)],
                        -np.linalg.norm(l2(np.r_[A, B]), axis=1))
    check("norm alone separates raw vectors", raw > 0.95, "AUC %.3f" % raw)
    check("L2 normalisation removes it", abs(nrm - 0.5) < 0.05, "AUC %.3f" % nrm)

    # 3. the layer-1 stripping rule: 100 REAL after dropping synthetic as they appear, NOT the
    #    real remainder of the top 100. This is the one that gives the arms different
    #    denominators if it is got wrong.
    ordered = ["s%d" % i if i % 3 == 0 else "r%d" % i for i in range(400)]
    synthetic = {c for c in ordered if c.startswith("s")}
    real = [c for c in ordered if c not in synthetic][:100]
    check("the judging pool is 100 real companies", len(real) == 100)
    check("stripping runs deeper than rank 100",
          ordered.index(real[-1]) + 1 > 100, "last real at rank %d" % (ordered.index(real[-1]) + 1))

    # 4. THE DEFECT THIS FILE WAS BUILT WRONG FOR ONCE, and the check that would have caught it.
    #    A deterministic tie-break on company number is unbiased only if the number carries no
    #    information. R18 makes it carry the most important information there is: every synthetic
    #    number is above every real one, so in a tied block the plants always sort last.
    tied_n = ["%08d" % i for i in range(1000)] + ["9%07d" % i for i in range(50)]  # last 50 "synthetic"
    synth_n = set(tied_n[-50:])
    flat = np.zeros(len(tied_n))                       # everything tied: no signal at all
    by_number = pd.DataFrame({"company": tied_n}).assign(rank=np.arange(1, len(tied_n) + 1))
    mean_syn = by_number[by_number.company.isin(synth_n)]["rank"].mean()
    mean_real = by_number[~by_number.company.isin(synth_n)]["rank"].mean()
    check("a company-number tie-break buries the plants", mean_syn > mean_real * 1.5,
          "synthetic mean rank %.0f vs real %.0f on a completely tied list" % (mean_syn, mean_real))
    rt = _with_random_ties(pd.Series(tied_n), pd.Series(flat), pd.Series(flat > 0),
                           np.random.RandomState(SEED))
    ms = rt[rt.company.isin(synth_n)]["rank"].mean()
    mr = rt[~rt.company.isin(synth_n)]["rank"].mean()
    check("a random tie-break does not", abs(ms - mr) < len(tied_n) * 0.15,
          "synthetic mean rank %.0f vs real %.0f" % (ms, mr))
    again = _with_random_ties(pd.Series(tied_n), pd.Series(flat), pd.Series(flat > 0),
                              np.random.RandomState(SEED))
    check("and is reproducible under the seed", rt.company.tolist() == again.company.tolist())
    # ... and AUC on the SCORE must read chance on a fully tied list, whatever the order is
    y = np.array([c in synth_n for c in rt.company])
    check("AUC on a tied score reads exactly chance",
          abs(roc_auc_score(y, rt.score.to_numpy()) - 0.5) < 1e-9)

    # 5. recall@k arithmetic on a case whose answer is known by construction
    rr = ranked(numbers, -order.to_numpy(dtype=float) * 0 + rng.normal(size=n))
    topk = set(rr.nsmallest(500, "rank").company)
    exp = len(topk & plants) / len(plants)
    check("recall@k counts the intersection", 0.0 <= exp <= 1.0, "%.3f" % exp)

    # 6. THE FIFTH RULER DEFECT: a supervised detector scored on the companies it was trained
    #    on "recovers" its own training label. On pure noise -- vectors that carry NO
    #    information about the label -- an in-sample forest still reads near-perfect recovery,
    #    and the out-of-fold path must read chance. If someone reverts detectors() to a single
    #    fit-and-score, the second check fails.
    Xn6 = rng.normal(size=(1500, 12)).astype(np.float32)
    y6 = rng.rand(1500) < 0.3
    train6 = np.ones(1500, dtype=bool)
    make6 = lambda: RandomForestClassifier(n_estimators=100, random_state=SEED)  # noqa: E731
    in_sample = make6().fit(Xn6, y6).predict_proba(Xn6)[:, 1]
    a_in = roc_auc_score(y6, in_sample)
    check("an in-sample forest recovers its own label from noise", a_in > 0.95, "AUC %.3f" % a_in)
    oof = _fit_on_others(make6, Xn6, y6, train6)
    a_oof = roc_auc_score(y6, oof)
    check("scored out of fold, the same forest reads chance", abs(a_oof - 0.5) < 0.08,
          "AUC %.3f" % a_oof)
    # ... and the rows outside `train` are scored by the full fit, not left empty
    train7 = np.r_[np.ones(1400, dtype=bool), np.zeros(100, dtype=bool)]
    mixed = _fit_on_others(make6, Xn6, y6, train7)
    check("rows outside the training sample are scored too", np.isfinite(mixed).all())

    # 7. THE POOL IS THE PROTOCOL'S THREE LISTS, not every list (judging_protocol 2.1; the first
    #    version pooled all eleven). Five rankings, each with its own distinct top block; only
    #    the three named lists may reach the pool, and the rules list keeps the exported order.
    names7 = ["rules:hub", "red_flag_count", "owl2vec:isolation_forest",
              "transe:isolation_forest", "transe:cosine"]
    blocks = {n: ["%s_%03d" % (n.split(":")[0][:3] + str(i7), j) for j in range(150)]
              for i7, n in enumerate(names7)}
    rank7 = {n: pd.DataFrame({"company": blocks[n], "rank": np.arange(1, 151),
                              "score": -np.arange(150, dtype=float)}) for n in names7}
    key7 = pd.DataFrame({"company_number": ["zz"]})           # no synthetic in these blocks
    lists7 = {"rules": blocks["red_flag_count"], "owl2vec": blocks["owl2vec:isolation_forest"],
              "transe": blocks["transe:isolation_forest"]}
    judge7, amap7, meta7 = layer1_pool(rank7, key7, np.random.RandomState(SEED), lists=lists7)
    allowed = set(blocks["red_flag_count"][:100] + blocks["owl2vec:isolation_forest"][:100]
                  + blocks["transe:isolation_forest"][:100])
    check("the pool is built from exactly three lists", sorted(meta7["lists"]) == ["owl2vec", "rules", "transe"])
    check("no company from a non-protocol list reaches the pool",
          set(amap7[amap7.in_pool].company) <= allowed, "%d pooled" % meta7["pooled"])
    check("the plant share is still recorded for every list", len(meta7["plant_share_raw_top100"]) == 5)
    try:
        layer1_pool(rank7, key7, np.random.RandomState(SEED), lists=dict(lists7, cosine=blocks["transe:cosine"]))
        four_ok = False
    except ValueError:
        four_ok = True
    check("a fourth list is refused", four_ok)
    rf7 = pd.DataFrame({"company": ["00000003", "00000001", "00000002"],
                        "occupancy": [5, 50, 500], "red_flags": [3, 3, 2]})
    check("the rules list breaks ties by occupancy, not by number",
          _rules_judging_order(rf7) == ["00000001", "00000003", "00000002"])

    # 8. THE FOUR REPORTING ADDITIONS OF 15 Sep (Webber 2010, Campos 2016, Emmott 2015, DeLong
    #    1988), each checked on a case whose answer is known.
    L = ["c%d" % i for i in range(1000)]
    check("RBO of identical lists is 1", abs(rbo(L, L) - 1.0) < 1e-9)
    check("RBO of disjoint lists is 0", rbo(L, ["d%d" % i for i in range(1000)]) < 1e-9)
    top_swap = L[:100][::-1] + L[100:]                 # same top-100 set, different order
    bottom_swap = L[:900] + L[900:][::-1]              # same everything, bottom reordered
    far = L[500:] + L[:500]                            # top-500 moved to the bottom
    check("RBO is top-weighted: a reordered bottom barely moves it, a swapped top does",
          rbo(L, bottom_swap) > 0.99 and rbo(L, far) < 0.5 and rbo(L, top_swap) > rbo(L, far),
          "bottom %.3f  top-100 reversed %.3f  halves swapped %.3f"
          % (rbo(L, bottom_swap), rbo(L, top_swap), rbo(L, far)))
    # adjusted precision: a random ordering reads ~0, a perfect one reads 1
    q8 = 0.006
    hits_rand = int(round(q8 * 300))
    adj_rand = (hits_rand / 300 - q8) / (1 - q8)
    adj_perf = (1.0 - q8) / (1 - q8)
    check("adjusted P@n reads ~0 at chance and 1 when perfect",
          abs(adj_rand) < 0.01 and abs(adj_perf - 1.0) < 1e-9)
    # the random baseline is scored like an arm and reads chance
    base8 = random_baseline(numbers, np.random.RandomState(7))
    o8 = base8.set_index("company")["score"]
    a8 = roc_auc_score(np.array([c in plants for c in o8.index]), o8.to_numpy())
    check("the random baseline reads chance on the planted case", abs(a8 - 0.5) < 0.08,
          "AUC %.3f" % a8)
    # DeLong: equals sklearn's AUC on a heavily tied score, and its interval covers the truth
    y8 = np.r_[np.ones(300, dtype=bool), np.zeros(4700, dtype=bool)]
    s8 = np.r_[rng.choice(5, 300, p=[.1, .1, .2, .3, .3]), rng.choice(5, 4700)].astype(float)
    a_dl, lo8, hi8 = delong_ci(y8, s8)
    check("DeLong's AUC equals sklearn's on tied scores",
          abs(a_dl - roc_auc_score(y8, s8)) < 1e-9, "%.4f" % a_dl)
    check("DeLong's interval is finite, ordered and about +/-0.03 at 300 positives",
          lo8 < a_dl < hi8 and 0.01 < (hi8 - lo8) / 2 < 0.06,
          "[%.3f, %.3f]" % (lo8, hi8))

    # 9. THE VERDICT STAGE, on cases whose answers are known before any real verdict exists.
    p9, lo9, hi9 = wilson(50, 100)
    check("Wilson interval for 50/100 is [0.404, 0.596]", abs(lo9 - 0.4038) < 1e-3 and abs(hi9 - 0.5962) < 1e-3,
          "[%.4f, %.4f]" % (lo9, hi9))
    check("Wilson at n=0 is empty, not an error", wilson(0, 0) == (0.0, 0.0, 0.0))
    check("McNemar exact: b=8, c=2 gives p=0.109; b=c gives 1", abs(mcnemar_exact(8, 2) - 0.1094) < 1e-3
          and mcnemar_exact(5, 5) == 1.0)
    check("kappa is 1 on identical verdicts and 0 on independent ones",
          cohen_kappa(list("AABBCC"), list("AABBCC")) == 1.0
          and abs(cohen_kappa(list("AAAABBBB"), list("ABABABAB"))) < 1e-9)
    # an end-to-end sheet: arm X's top 100 all A, arm Y's all B, base rate half A; C excluded
    import tempfile
    tmp = Path(tempfile.mkdtemp())
    top9 = {"rules": ["r%03d" % i for i in range(100)], "owl2vec": ["o%03d" % i for i in range(100)],
            "transe": ["t%03d" % i for i in range(100)]}
    top9["transe"][:5] = top9["rules"][:5]                      # five shared with the rules list
    pooled9 = sorted({c for v in top9.values() for c in v})
    base9 = ["z%02d" % i for i in range(50)]
    rows9 = pooled9 + base9
    amap9 = pd.DataFrame({"row": range(1, len(rows9) + 1), "company": rows9,
                          "in_pool": [c in set(pooled9) for c in rows9]})
    amap9.to_parquet(tmp / "amap.parquet", index=False)
    def v9(c):
        if c in top9["rules"]:
            return "A"
        if c in top9["owl2vec"]:
            return "C" if c.endswith("0") else "B"                 # 10 of 100 are C
        if c in top9["transe"]:
            return "A" if c.startswith("r") else "B"
        return "A" if int(c[1:]) < 25 else "B"
    pd.DataFrame({"row": amap9.row, "company": amap9.company,
                  "verdict": [v9(c) for c in amap9.company], "reason": "test"}).to_csv(tmp / "v.csv", index=False)
    rep9 = amap9.head(20).assign(verdict=lambda d: [v9(c) for c in d.company], reason="test")
    rep9.to_csv(tmp / "rep.csv", index=False)
    key9 = pd.DataFrame({"company_number": ["zz"]})
    # monkeypatch the list derivation so the test needs no rank files on disk
    _orig = globals()["protocol_top100_real"]
    globals()["protocol_top100_real"] = lambda key: top9
    try:
        r9 = layer1_score(tmp / "v.csv", tmp / "rep.csv", tmp / "amap.parquet", key9, tmp)
    finally:
        globals()["protocol_top100_real"] = _orig
    check("precision@100 is 1.0 for the all-A list and 0.0 for the all-B list",
          r9["arms"]["rules"]["at"][100]["precision"] == 1.0 and r9["arms"]["owl2vec"]["at"][100]["precision"] == 0.0)
    check("C is excluded from the denominator and reported as a rate",
          r9["arms"]["owl2vec"]["at"][100]["A"] + r9["arms"]["owl2vec"]["at"][100]["B"] == 90
          and r9["arms"]["owl2vec"]["at"][100]["c_rate"] == 0.1)
    check("precision@25 reads the list's own top 25", r9["arms"]["transe"]["at"][25]["A"] == 5)
    check("the base rate is 0.5 on 50 random companies", r9["base_rate"]["precision"] == 0.5 and r9["base_rate"]["judged"] == 50)
    mn = {(m["a"], m["b"]): m for m in r9["mcnemar"]}
    check("McNemar counts A verdicts among companies exactly one arm ranked, and the shared five are excluded",
          mn[("rules", "transe")]["shared_top100"] == 5 and mn[("rules", "transe")]["A_ranked_by_a_only"] == 95
          and mn[("rules", "transe")]["A_ranked_by_b_only"] == 0)
    check("a discordant count below ten is flagged underpowered",
          mn[("owl2vec", "transe")]["discordant"] == 5 and mn[("owl2vec", "transe")]["underpowered"])
    check("Fisher reads the arms' own A and B counts: all-A against all-B is decisive, a list against itself is 1",
          mn[("rules", "owl2vec")]["p_fisher"] < 1e-6
          and fisher_ab({"A": 1, "B": 99}, {"A": 1, "B": 99}) == 1.0
          and abs(fisher_ab({"A": 20, "B": 80}, {"A": 1, "B": 99}) - 8.05e-6) < 1e-7,
          "rules vs owl2vec p %.3g" % mn[("rules", "owl2vec")]["p_fisher"])
    check("kappa on a perfect repeat is 1", r9["kappa"]["cohen_kappa"] == 1.0 and r9["kappa"]["n"] == 20)
    check("the tables file is written with both tables", "Table 4.7" in (tmp / "layer1_tables.md").read_text(encoding="utf-8")
          and "Table 4.8" in (tmp / "layer1_tables.md").read_text(encoding="utf-8"))
    # 10. THE LINK-PREDICTION GATE (18 Sep 2026). Two cases whose answer is known by construction,
    #     on injected vectors so no model is loaded: a space in which h + r = t EXACTLY must read
    #     MRR 1, and one of pure noise must read chance. The second is the one that matters --
    #     the gate is a claim that the vectors carry structure, so a gate that cannot read chance
    #     on structureless vectors would certify anything. On the real vectors the same
    #     falsification was run by shuffling the heads: TransE fell from 0.224 to 0.067 (18 Sep, before the relation
    #     labels were corrected; the gate now reads 0.260).
    n10, dim = 400, 16
    r10 = np.random.RandomState(3)
    heads = ["company_%04d" % i for i in range(n10)]
    tails = ["address_%04d" % i for i in range(n10 * 3)]     # a pool to draw candidates from
    held10 = pd.DataFrame({"rel": "REGISTERED_AT", "property": "registeredAt",
                           "from_label": "Company", "from": heads, "to_label": "Address",
                           "to": tails[:n10], "from_iri": heads, "to_iri": tails[:n10]})
    iris = [ID_NS + x for x in heads + tails]
    idx10 = {iri: i for i, iri in enumerate(iris)}
    rel10 = r10.normal(size=dim).astype(np.float32)
    H = r10.normal(size=(n10, dim)).astype(np.float32)
    T = r10.normal(size=(len(tails), dim)).astype(np.float32)
    T[:n10] = H + rel10                                      # the true tail is exactly h + r
    exact = (idx10, np.vstack([H, T]), {"registeredAt": 0}, rel10[None, :])
    got = link_prediction("transe", None, log=lambda *a: None, held=held10, space=exact)
    check("link prediction reads MRR 1 when h + r = t exactly", got["mrr"] > 0.999,
          "MRR %.4f on %d edges" % (got["mrr"], got["scored"]))
    noise = (idx10, r10.normal(size=(len(iris), dim)).astype(np.float32),
             {"registeredAt": 0}, r10.normal(size=(1, dim)).astype(np.float32))
    got_n = link_prediction("transe", None, log=lambda *a: None, held=held10, space=noise)
    check("and reads chance on vectors with no structure",
          abs(got_n["mrr"] - got_n["chance_mrr"]) < 0.03,
          "MRR %.4f against chance %.4f" % (got_n["mrr"], got_n["chance_mrr"]))
    got_c = link_prediction("owl2vec", None, log=lambda *a: None, held=held10, space=noise)
    check("the walk arm's cosine path also reads chance on noise",
          abs(got_c["mrr"] - got_c["chance_mrr"]) < 0.03,
          "MRR %.4f against chance %.4f" % (got_c["mrr"], got_c["chance_mrr"]))
    # an arm that embeds extra edgeless nodes must draw the SAME candidates as one that does not
    # (the 23 Sep defect: nine such nodes in the walk arm changed every draw after the first)
    extra = [ID_NS + "address_zz%02d" % i for i in range(9)]
    idx_x = dict(idx10, **{iri: len(iris) + i for i, iri in enumerate(extra)})
    noisy = r10.normal(size=(len(iris) + len(extra), dim)).astype(np.float32)
    a = link_prediction("owl2vec", None, log=lambda *a: None, held=held10,
                        space=(idx10, noisy[:len(iris)], None, None), universe=set(iris))
    b = link_prediction("owl2vec", None, log=lambda *a: None, held=held10,
                        space=(idx_x, noisy, None, None), universe=set(iris))
    check("extra nodes outside the shared universe change no candidate draw", a == b,
          "MRR %.4f against %.4f" % (a["mrr"], b["mrr"]))
    # the NN gate's chance counts ANY partner, as a hit does: one partner gives top / (N - 1), more
    # partners give more (the 24 Sep defect used the one-partner figure for every probe)
    one, three = nn_chance(49_999, 1, 10), nn_chance(49_999, 3, 10)
    check("NN chance is top / (N - 1) for one partner and grows with the partner count",
          abs(one - 10 / 49_999) < 1e-12 and 2.9 < three / one < 3.0 and nn_chance(12, 3, 10) == 1.0,
          "one %.6f, three %.6f" % (one, three))

    bad9 = pd.read_csv(tmp / "v.csv"); bad9.loc[3, "verdict"] = ""; bad9.to_csv(tmp / "bad.csv", index=False)
    try:
        read_verdicts(tmp / "bad.csv")
        refused = False
    except SystemExit:
        refused = True
    check("an unjudged row is refused unless --allow-partial", refused)

    print("\n%d/%d passed" % (len(ok), len(ok) + len(fail)))
    return 1 if fail else 0


# --------------------------------------------------------------------------- CLI

def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", choices=("transe", "owl2vec", "both"), default="transe")
    ap.add_argument("--vectors", help="the embedding: out/transe for TransE, the gensim model for OWL2Vec*")
    ap.add_argument("--layer1-pool", action="store_true", help="build the blind-judging sheet")
    ap.add_argument("--layer1-score", action="store_true",
                    help="read the judged sheets back and write layer1.json and layer1_tables.md")
    ap.add_argument("--allow-partial", action="store_true", help="score the judged rows only, and say so")
    ap.add_argument("--verdicts", default=str(JUDGING_DIR / "verdicts.csv"))
    ap.add_argument("--repeat", default=str(JUDGING_DIR / "repeat_verdicts.csv"))
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--out", default=str(OUT_DIR))
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    if args.layer1_score:
        out = assert_not_shared(Path(args.out))
        key = pd.read_parquet(SCOPE / "answer_key.parquet")
        key["company_number"] = key.company_number.astype(str)
        rep = layer1_score(Path(args.verdicts), Path(args.repeat), out / "judging_arm_map.parquet",
                           key, out, allow_partial=args.allow_partial)
        print("layer 1: %d judged rows%s" % (rep["judged_rows"],
                                             (", %d UNJUDGED (partial)" % rep["unjudged_rows"]) if rep["partial"] else ""))
        for arm, a in rep["arms"].items():
            r = a["at"][100]
            print("  %-8s P@100 %.2f [%.2f, %.2f]  C rate %s" % (arm, r["precision"], *r["wilson95"],
                                                                 "—" if r["c_rate"] is None else "%.2f" % r["c_rate"]))
        b = rep["base_rate"]
        print("  base     P     %.2f [%.2f, %.2f]" % (b["precision"], *b["wilson95"]))
        for m in rep["mcnemar"]:
            print("  %s vs %s: b=%d c=%d p=%.3g, Fisher p=%.3g%s" % (m["a"], m["b"], m["A_ranked_by_a_only"], m["A_ranked_by_b_only"],
                                                                     m["p_exact"], m["p_fisher"],
                                                                     "  (underpowered)" if m["underpowered"] else ""))
        print("  vs base rate, Fisher: " + ", ".join("%s p=%.3g" % (a, p) for a, p in rep["fisher_vs_base"].items()))
        if rep["kappa"]:
            print("  repeat: n=%d agreement %.2f kappa %.2f" % (rep["kappa"]["n"], rep["kappa"]["agreement"], rep["kappa"]["cohen_kappa"]))
        print("Wrote %s and layer1_tables.md" % (out / "layer1.json"))
        return 0

    out = assert_not_shared(Path(args.out))
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.RandomState(SEED)

    numbers = scope_numbers()
    key = pd.read_parquet(SCOPE / "answer_key.parquet")
    key["company_number"] = key.company_number.astype(str)
    synthetic = set(key.company_number)
    weak = pd.read_parquet(RULES_DIR / "weak_label_table.parquet")
    weak["company"] = weak.company.astype(str)
    rankings = rule_rankings(rng=rng)
    rankings["baseline:random"] = random_baseline(numbers, rng)
    print("scope %s companies; %s already ranked by the rules arm, plus the random baseline"
          % (f"{len(numbers):,}", len(rankings) - 1))

    report = {"seed": SEED, "scope": len(numbers), "arms": {}}
    arms = ("transe", "owl2vec") if args.arm == "both" else (args.arm,)
    for arm in arms:
        path = args.vectors if args.arm != "both" else None
        try:
            kept, X = company_vectors(arm, path, numbers)
        except FileNotFoundError as exc:
            print("  %s: no vectors yet (%s) -- skipped" % (arm, exc))
            continue
        print("\n%s: %s of %s in-scope companies have a vector, %d dimensions"
              % (arm, f"{len(kept):,}", f"{len(numbers):,}", X.shape[1]))

        gate = nn_gate(kept, X, rng)
        print("  NN gate: %s" % gate)
        # The gate decides the cosine detector. Only the IRI vector exists for TransE, so a
        # failed gate drops cosine rather than switching it to a concatenation that has no
        # meaning here.
        use_cosine = gate.get("lift") is not None and gate["lift"] > 1.0
        if not use_cosine:
            print("  cosine DROPPED by the gate -- Chen et al. 4.5 reproduced on registry data")
        d = detectors(arm, kept, X, weak, synthetic, cosine_vectors=X if use_cosine else None)
        rankings.update(d)
        for name, r in d.items():
            r.to_parquet(out / ("rank_%s.parquet" % name.replace(":", "_")), index=False)
        report["arms"][arm] = {"vectors": len(kept), "dim": int(X.shape[1]), "nn_gate": gate,
                               "cosine": bool(use_cosine),
                               "link_prediction": link_prediction(arm, path)}

    print("\nlayer 3: rule recovery and complementarity over %d ranked lists" % len(rankings))
    flags = {r.split(":")[1]: rankings[r] for r in rankings if r.startswith("rules:")}
    report["layer3"] = {"rule_recovery": rule_recovery(rankings, flags),
                        "complementarity": complementarity(rankings)}

    print("layer 2: scoring against the answer key")
    report["layer2"] = layer2(rankings, key)
    for name, rec in sorted(report["layer2"].items()):
        print("  %-34s AUC %.3f  AP %.3f  recall@300 %.3f  twin FPR@300 %.3f"
              % (name, rec["auc"], rec["average_precision"],
                 rec["recall_at"][300], rec["twin_fpr_at"][300]))

    if args.layer1_pool:
        judge, amap, meta = layer1_pool(rankings, key, rng)
        judge.to_parquet(out / "judging_pool.parquet", index=False)
        amap.to_parquet(out / "judging_arm_map.parquet", index=False)
        report["layer1_pool"] = meta
        print("\nlayer 1: %d pooled + %d base rate = %d rows to judge; the arm map is beside it "
              "and must not be opened" % (meta["pooled"], meta["base_rate"], len(judge)))

    (out / "scores.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print("\nWrote %s" % (out / "scores.json"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
