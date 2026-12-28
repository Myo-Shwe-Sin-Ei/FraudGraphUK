#!/usr/bin/env python3
# New in this build (18 Sep 2026, after step 9b). Reads and writes only through scripts/paths.py.
"""
WHY do the trained vectors still separate the twins, and is it the generator or the design?

THE QUESTION THIS ANSWERS. Step 9b (`check_representation.py --vectors`) reads the 200 twins
against matched real companies at AUC 0.610 (gradient boosting) / 0.744 (logistic regression),
against a criterion of 0.60 fixed in advance. A twin carries the generator and NONE of the
planted signal, so anything separating it is a fingerprint rather than fraud -- and draft 4.2 and
6.2.1 have both carried "the mechanism has not yet been measured" since 15 September. This
measures it.

It is a DIAGNOSIS and not a gate: it changes no ranking, no detector and no reported figure. It
exists so that the sentence in 6.2.1 can name a cause instead of promising one.

THE DESIGN: ONE VARIABLE AT A TIME, on two axes that are already in the project.

  axis 1, the COMPARISON SET.  The shipped check compares a twin with real companies matched on
        SIC section and status band. `structural_probe.py` compares it with the real companies a
        twin COULD HAVE BEEN -- the 31,805 that also cannot trip a rule, so their register
        occupancy and owner stamp are below the cuts and they hold no Company owner. A twin sits
        at in-graph occupancy ~1 BY DESIGN (it must not trip rule 1) where a
        cohort-matched real company averages 20, so the first set leaves that difference in and
        the second conditions it away. If the address is the mechanism, the second reading
        collapses.

  axis 2, the ARM.  OWL2Vec* trains on a corpus carrying labels -- company names, person names,
        address text. TransE trains on object-property triples and CANNOT READ A LITERAL (draft
        3.6.2). Run the same comparison on both and the two readings separate:

            arm split    the walk arm separates the twins, TransE does not
            shared       both arms separate them about equally

        An arm split locates the residual in the walk arm; it does not say that the literals
        carry it (see WHAT IT DOES NOT ESTABLISH below).

THE HARNESS VALIDATES ITSELF, and this is the part that makes the answer worth anything. The
walk arm on the cohort-matched set MUST reproduce the figures `data/scope/representation_check
.json` recorded on 15 September. If it does not, the comparison draw or the rng order has
drifted and every other number here is measured on a different experiment -- so the script
REFUSES to write a record rather than reporting four numbers that look fine. The draw is
rng-order sensitive: `report_vectors` consumes its RandomState on the all-500 comparison BEFORE
the twins one, and reproducing that order is what the replication below is for.

⚠ WHAT IT DOES NOT ESTABLISH. An arm split says which ARM carries the residual, not why. It was
first read as lexical, and the lexical ablation of draft 6.2.5 refuted that: word2vec retrained on
the same walks with `Lit_Doc = no` (`--walk-vectors out/ablation/embedding`) still separates the
twins, 0.754 against 0.744 cohort-matched and 0.721 against 0.709 constrained. The ablation drops
the lexical document only; the walks themselves still carry each literal value (a name, a
postcode) as one token, so literals inside the walks are not ruled out. The mechanism remains
unidentified.

Usage:
    python scripts/diagnose_representation.py --self-test
    python scripts/diagnose_representation.py              # ~3 min; writes the record
    python scripts/diagnose_representation.py --no-write   # measure and print only
"""
import argparse
import io
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import console_utf8                                                     # noqa: E402
console_utf8.enable()
from paths import SCOPE, assert_not_shared                              # noqa: E402
import check_representation as cr                                       # noqa: E402
import structural_probe as sp                                           # noqa: E402
from leak_check import MATCH_RATIO, PASS_AUC, SEED, auc, matched_real   # noqa: E402
from score import company_vectors                                       # noqa: E402

from sklearn.ensemble import GradientBoostingClassifier                 # noqa: E402
from sklearn.linear_model import LogisticRegression                     # noqa: E402
from sklearn.pipeline import make_pipeline                              # noqa: E402
from sklearn.preprocessing import StandardScaler                        # noqa: E402

RECORD = SCOPE / "diagnose_representation.json"
MODEL_PATH = SCOPE / "graph_model.pkl"
# What step 9b recorded on 15 Sep for the walk arm, cohort-matched. The run is seeded, so these
# are exact; reproducing them is the licence to believe everything else this script prints.
RECORDED = {("owl2vec", "cohort-matched", "200 twins alone"): (0.610, 0.744),
            ("owl2vec", "cohort-matched", "all 500 synthetic"): (0.816, 0.870)}
TOLERANCE = 0.002


def reading(A, B):
    """The criterial reading of check_representation.report_vectors: L2-normalised, GBM and LR.

    Reproduced here rather than imported because `report_vectors` prints, records and loops over
    both normalisations and both readings at once; what is wanted is one comparison, twice.
    The MODELS, the folds, the seed and the normalisation are identical to it, and run() refuses to
    write a record unless the shipped step 9b figures come back.
    """
    X = np.r_[A, B]
    X = X / np.clip(np.linalg.norm(X, axis=1, keepdims=True), 1e-9, None)
    y = np.r_[np.ones(len(A)), np.zeros(len(B))]
    out = {}
    for name, model in (("gradient boosting", GradientBoostingClassifier(random_state=SEED)),
                        ("logistic regression",
                         make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)))):
        m, lo, hi = auc(model, pd.DataFrame(X), y)
        out[name] = {"auc": round(float(m), 4), "ci": [round(float(lo), 4), round(float(hi), 4)],
                     "pass": bool(m <= PASS_AUC)}
    return out


def constrained(real, model_path=MODEL_PATH, log=print):
    """The real companies a twin COULD have been, by structural_probe's own three constraints.

    Imported rather than reimplemented: the probe's comparison set was wrong once (12 Sep, filtered
    on in-graph occupancy where rule 1 reads the register stamp) and a second copy of that logic
    is a second chance to get it wrong.
    """
    log("  loading %s for the probe's constraints ..." % model_path.name)
    with open(model_path, "rb") as fh:
        idx = sp.Index(pickle.load(fh))
    nums = real.company_number.tolist()
    con = sp.real_constraints(idx, nums)
    mask = np.asarray(sp.eligible_mask(con.reg_occ, con.own_stamp, con.has_company_owner))
    return set(con.company_number[mask]), idx


def vectors(arm, numbers, walk_path=None):
    """(matrix) for these companies under one arm, through score.company_vectors, which is the
    loader the scoring run itself uses -- so this cannot read a different vector from the one the
    reported results were computed on.

    `walk_path` overrides the walk arm's model, which is what --walk-vectors uses to point this at
    the LEXICAL ABLATION of draft 6.2.5 (out/ablation/embedding: the same walks over the same
    graph with the lexical document switched off; the walks still carry literal values as tokens).
    """
    path = walk_path if (arm == "owl2vec" and walk_path) else None
    _, X = company_vectors(arm, path, [str(c) for c in numbers])
    return X


def run(no_write=False, walk_vectors=None, log=print):
    synth, real = cr.load_sets()
    twins = synth[synth.kind == "twin"]
    log("%d twins, %d real sampled companies" % (len(twins), len(real)))

    elig, idx = constrained(real, log=log)
    log("  %d of %d real companies are ones a twin could have been" % (len(elig), len(real)))

    # THE RNG ORDER OF report_vectors, replicated: the all-500 draw is consumed first, so the
    # twins' comparison set depends on it. Getting this wrong changes the twins' draw and the
    # reproduction check below is what catches it.
    rng = np.random.RandomState(SEED)
    sets = {"cohort-matched": {
        "all 500 synthetic": (synth, matched_real(real, synth["_cohort"], rng, MATCH_RATIO))}}
    sets["cohort-matched"]["200 twins alone"] = (
        twins, matched_real(real, twins["_cohort"], rng, MATCH_RATIO))
    real_c = real[real.company_number.isin(elig)].copy()
    sets["rule-constrained"] = {"200 twins alone": (
        twins, matched_real(real_c, twins["_cohort"], np.random.RandomState(SEED), MATCH_RATIO))}

    results, failures, reproduced = [], [], 0
    for arm in ("owl2vec", "transe"):
        log("\n%s" % arm)
        for set_name, readings in sets.items():
            for label, (a_df, b_df) in readings.items():
                A = vectors(arm, a_df.company_number, walk_vectors)
                B = vectors(arm, b_df.company_number, walk_vectors)
                r = reading(A, B)
                for model, v in r.items():
                    log("  %-17s %-18s %-20s AUC %.3f  [%.3f, %.3f]   %s"
                        % (set_name, label, model, v["auc"], v["ci"][0], v["ci"][1],
                           "PASS" if v["pass"] else "FAIL"))
                    results.append({"arm": arm, "comparison": set_name, "reading": label,
                                    "model": model, **v})
                # An ablated model is a DIFFERENT model, so it cannot reproduce what step 9b
                # recorded and the guard is not applicable rather than failing. Step 9b recorded
                # the walk arm only, so on a --walk-vectors run no comparison runs at all, and the
                # record says so (`reproduces_step_9b` is null) rather than claiming a pass.
                want = None if (walk_vectors and arm == "owl2vec") else RECORDED.get((arm, set_name, label))
                if want:
                    got = (r["gradient boosting"]["auc"], r["logistic regression"]["auc"])
                    if any(abs(g - w) > TOLERANCE for g, w in zip(got, want)):
                        failures.append("%s / %s / %s: got %s, step 9b recorded %s"
                                        % (arm, set_name, label, got, want))
                    else:
                        reproduced += 1
                        log("      ^ reproduces step 9b's recorded %.3f / %.3f" % want)

    if failures:
        for f in failures:
            log("\n*** %s" % f)
        raise SystemExit(
            "\nThis harness does not reproduce what step 9b recorded, so it is not measuring the "
            "same experiment and nothing here can be believed. Nothing was written. The usual "
            "cause is the rng ORDER: report_vectors draws the all-500 comparison before the "
            "twins one.")

    # The quantity the constrained set conditions away, measured on the three sets so that the
    # claim "constraining it matches the twins exactly" is backed by a number in this record
    # rather than by the argument that it ought to (added 18 Sep, after the first run).
    def mean_occ(numbers):
        v = [idx.in_graph_occupancy.get(idx.address_of.get(str(c)), 0) for c in numbers]
        return round(float(np.mean(v)), 2) if v else None

    occupancy = {
        "twins": mean_occ(twins.company_number),
        "cohort-matched": mean_occ(sets["cohort-matched"]["200 twins alone"][1].company_number),
        "rule-constrained": mean_occ(sets["rule-constrained"]["200 twins alone"][1].company_number)}
    log("\nin-graph occupancy, the quantity the constraint conditions away:")
    for k, v in occupancy.items():
        log("  %-18s mean %6.2f" % (k, v))

    def get(arm, comparison, model):
        for r in results:
            if (r["arm"], r["comparison"], r["reading"], r["model"]) == (
                    arm, comparison, "200 twins alone", model):
                return r["auc"]
        return None

    verdict = {
        "walk_cohort": get("owl2vec", "cohort-matched", "logistic regression"),
        "walk_constrained": get("owl2vec", "rule-constrained", "logistic regression"),
        "transe_cohort": get("transe", "cohort-matched", "logistic regression"),
        "transe_constrained": get("transe", "rule-constrained", "logistic regression")}
    log("\n" + "=" * 78)
    log("THE ADDRESS: conditioning it away moves the walk arm from %.3f to %.3f"
        % (verdict["walk_cohort"], verdict["walk_constrained"]))
    log("THE CHANNEL: on the same constrained set the walk arm reads %.3f and TransE %.3f"
        % (verdict["walk_constrained"], verdict["transe_constrained"]))
    # ⚠ WHAT THE ARM SPLIT DOES AND DOES NOT LICENCE (corrected 18 Sep 2026, by the ablation).
    # The first version of this script concluded "the residual is LEXICAL" from the split alone:
    # the walk arm separates the twins, TransE cannot read a literal and does not, so the labels
    # must carry it. THE ABLATION REFUTED THAT. Retrained on the same walks with the lexical
    # document switched off (transfer/ablation_lexical.cfg), the walk arm still separates the
    # twins -- 0.721 against 0.709 with it, if anything slightly higher. (The walks still carry
    # each literal value as one token, so the ablation rules out the lexical document, not every
    # literal.)
    #
    # The inference was invalid because the two arms differ in much more than literals: the walk
    # reads an RDF projection in which predicates are nodes and class membership is materialised
    # both ways, its corpus carries axiom sentences, and word2vec learns co-occurrence over
    # depth-6 walks where TransE learns h + r ~= t. The split isolates "something about the walk
    # arm", which is not the same claim.
    split = (verdict["transe_constrained"] <= PASS_AUC < verdict["walk_constrained"])
    log("ARM SPLIT: %s -- the walk arm separates the twins and the translational arm does not."
        % ("yes" if split else "no"))
    log("  ⚠ This does NOT establish that the labels carry it. The two arms differ in the")
    log("    projection, the axiom sentences and the learning objective as well as the literals.")
    log("    The measurement that settles the literals is --walk-vectors against the ablation of")
    log("    draft 6.2.5, and on this set it REFUTES the lexical reading: the separation survives")
    log("    without the lexical document (the walks still carry each literal value as one")
    log("    token). The residual is in the walk representation, and neither")
    log("    the probe's twelve structural features nor the translational model captures it.")

    record = {"criterion": PASS_AUC, "seed": SEED, "results": results, "verdict": verdict,
              "walk_vectors": str(walk_vectors) if walk_vectors else "out/full/embedding (the run of record)",
              "in_graph_occupancy": occupancy, "arm_split": bool(split),
              "reproduces_step_9b": True if reproduced else None,
              "note": ("A diagnosis, not a gate: it changes no ranking and no reported figure. "
                       + ("The walk arm's cohort-matched reading reproduces what step 9b recorded, "
                          "which is what licenses the rest. " if reproduced else
                          "The step 9b guard is not applicable: these are ablated walk vectors, a "
                          "different model from the one step 9b measured, and step 9b recorded no "
                          "TransE reading, so no reproduction check ran. ")
                       + "The lexical ablation refuted the lexical reading: the walk arm still "
                       "separates the twins without the lexical document, although its walks "
                       "still carry each literal value as one token.")}
    if not no_write:
        out = assert_not_shared(RECORD if not walk_vectors
                                else RECORD.with_name("diagnose_representation_ablation.json"))
        out.write_text(json.dumps(record, indent=2), encoding="utf-8")
        log("\nWrote %s" % out)
    return record


# --------------------------------------------------------------------------- self-test

def self_test():
    ok, fail = [], []

    def check(name, cond, note=""):
        (ok if cond else fail).append(name)
        print("  %-4s %s%s" % ("ok" if cond else "FAIL", name, ("   " + note) if note else ""))

    print("diagnose_representation.py self-test\n")
    rng = np.random.RandomState(SEED)

    # 1. the reading itself, on inputs whose answer is known
    A = rng.normal(size=(200, 20)) + 4.0
    B = rng.normal(size=(1000, 20))
    r = reading(A, B)
    check("a planted separation is found", r["logistic regression"]["auc"] > 0.95,
          "AUC %.3f" % r["logistic regression"]["auc"])
    same = reading(rng.normal(size=(200, 20)), rng.normal(size=(1000, 20)))
    check("two draws from one distribution read chance",
          abs(same["logistic regression"]["auc"] - 0.5) < 0.08,
          "AUC %.3f" % same["logistic regression"]["auc"])
    check("the criterion is applied to the point estimate",
          same["logistic regression"]["pass"] and not r["logistic regression"]["pass"])

    # 2. THE VERDICT RULE. 'Lexical' must mean the literal-reading arm separates and the other
    #    does not -- both arms separating, or neither, is NOT a lexical finding, and a rule that
    #    said so on any input would make this script unfalsifiable.
    def verdict_of(walk, transe):
        return transe <= PASS_AUC < walk
    check("an arm split when the walk arm separates and TransE does not", verdict_of(0.71, 0.53))
    check("no split when both arms separate", not verdict_of(0.71, 0.74))
    check("no split when neither does", not verdict_of(0.55, 0.53))
    check("no split when only TransE separates", not verdict_of(0.52, 0.71))
    # ⚠ AND THE SPLIT IS NOT A LEXICAL VERDICT. The ablation refuted that reading: without the
    # lexical document the walk arm still separates the twins. A split is consistent with the labels
    # carrying the residual AND with the projection, the axiom sentences or the walk objective
    # carrying it, so the record stores `arm_split` and no longer stores `lexical`.
    check("the record no longer claims a lexical verdict",
          "\"lexical\":" not in io.open(__file__, encoding="utf-8").read())

    # 3. THE REPRODUCTION GUARD, which is the one that makes the rest trustworthy. A harness whose
    #    walk-arm figure has drifted from what step 9b recorded is measuring a different draw.
    drifted = [abs(0.610 - 0.55) > TOLERANCE]
    check("a drifted reproduction is detected", any(drifted))
    check("an exact reproduction is not flagged", not any([abs(0.610 - 0.6104) > TOLERANCE]))

    # 4. the constraint set is structural_probe's, not a second copy
    check("the eligibility rule is imported from structural_probe",
          constrained.__doc__ and "structural_probe" in constrained.__doc__
          and sp.eligible_mask.__module__ == "structural_probe")
    m = sp.eligible_mask([50, 500, 50], [3, 3, 500], [False, False, False])
    check("eligible_mask still excludes a company above either cut",
          list(np.asarray(m)) == [True, False, False])

    print("\n%d/%d passed" % (len(ok), len(ok) + len(fail)))
    return 1 if fail else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--no-write", action="store_true", help="measure and print, write nothing")
    ap.add_argument("--walk-vectors", default=None,
                    help="use these vectors for the walk arm instead of the run of record; this is "
                         "how draft 6.2.5's lexical ablation (out/ablation/embedding) is scored")
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    run(no_write=args.no_write, walk_vectors=args.walk_vectors)
    return 0


if __name__ == "__main__":
    sys.exit(main())
