# -*- coding: utf-8 -*-
"""
THE STRUCTURAL PROBE. Can a classifier tell a benign TWIN from a real company using only the
shape of its neighbourhood in the graph?

A twin carries the generator and none of the planted signal, so anything the probe finds is the
generator's fingerprint rather than fraud. AUC 0.5 means the twins are indistinguishable; higher
means the synthetic set is recognisable as synthetic, which would let an embedding arm score the
plants for the wrong reason. Three figures in the draft rest on this number.

THE COMPARISON SET IS THE HALF THAT IS EASY TO GET WRONG, and it was got wrong once (12 Sep 2026).
A twin is built so it cannot trip a rule. So it must be compared against real companies that also
do not trip that rule -- otherwise the probe measures the design, not the generator.

    WARNING  Rule 1 flags on the REGISTER-WIDE stamp, Address.occupancy.
    WARNING  The `addr` FEATURE below counts the company's in-graph REGISTERED_AT neighbours.
    WARNING  They are different quantities. The eligibility filter must use the register stamp.

Filtering eligibility on the in-graph count instead put 30.4% rule-1-flaggable companies into the
comparison set and reported the address as a gap of 1.09 against 4.19. On the correct set the same
feature reads 1.09 against 1.05: no gap at all. See --self-test, which guards exactly this.

Usage:
    python scripts/structural_probe.py              # both comparison sets, null, importance
    python scripts/structural_probe.py --quick      # AUC only, no null and no importance
    python scripts/structural_probe.py --self-test
"""
import argparse
import json
import pickle
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import console_utf8                                                    # noqa: E402
console_utf8.enable()
from check_representation import load_sets                             # noqa: E402
from leak_check import MATCH_RATIO, SEED, auc, matched_real            # noqa: E402
from paths import SCOPE                                                # noqa: E402
from rules import CONTROL_COMPANIES, HUB_OCCUPANCY                     # noqa: E402
from sklearn.linear_model import LogisticRegression                    # noqa: E402
from sklearn.model_selection import StratifiedKFold, cross_val_predict  # noqa: E402
from sklearn.pipeline import make_pipeline                             # noqa: E402
from sklearn.preprocessing import StandardScaler                       # noqa: E402

NULL_SHUFFLES = 30
IMPORTANCE_REPEATS = 5
AGENT_NODE_TYPES = ("Person", "Organisation", "Company")

# One row per feature: the name, and what it means. Structural only: this probe is ABOUT the
# structure, which is what separates it from leak_check.py (R28), where structure is excluded.
FEATURES = [
    ("addr",       "companies sharing its address IN THE GRAPH"),
    ("n_off",      "officers"),
    ("off_shared", "officers who also serve another company"),
    ("off_dob",    "share of officers with a birth year"),
    ("off_brit",   "share of officers recorded British"),
    ("off_corp",   "share of officers that are an Organisation"),
    ("n_own",      "beneficial owners"),
    ("own_shared", "owners who also own another company"),
    ("own_stamp",  "largest controlCount among its owners"),
    ("own_corp",   "share of owners that are not a Person"),
    ("own_dob",    "share of owners with a birth year"),
    ("stmt",       "has a PSC statement"),
]
COLS = [name for name, _ in FEATURES]


def model():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))


def distinct_company_degree(edges):
    """How many DISTINCT companies each agent is attached to.

    NOT the number of edges. A company that files both a current and a ceased interest in the
    same person produces two edges, HAS_ and HAD_, to one company, and _collapse keeps one edge
    per (type, from, to) so both survive. Counting edges therefore made 1,146 real owner-company
    pairs look like sharing: the real own_shared read 0.051 where the quantity the feature is
    NAMED for -- owners who also own another company -- is 0.017. A twin has neither, so the
    error inflated a gap threefold and would have had the generator chase it.
    """
    degree = Counter()
    for agent, _company in set((e["to"], e["from"]) for e in edges):
        degree[agent] += 1
    return degree


class Index(object):
    """Every lookup the feature function needs, built once from the graph model."""

    def __init__(self, m):
        self.companies = m.nodes["Company"]
        self.agents = dict((lb, m.nodes[lb]) for lb in AGENT_NODE_TYPES)
        self.addresses = m.nodes["Address"]
        self.address_of = dict((e["from"], e["to"]) for e in m.edges["REGISTERED_AT"])
        self.in_graph_occupancy = Counter(self.address_of.values())
        off = m.edges["HAS_OFFICER"] + m.edges["HAD_OFFICER"]
        own = m.edges["HAS_BENEFICIAL_OWNER"] + m.edges["HAD_BENEFICIAL_OWNER"]
        self.officer_degree = distinct_company_degree(off)
        self.owner_degree = distinct_company_degree(own)
        self.officers_of = defaultdict(list)
        self.owners_of = defaultdict(list)
        for e in off:
            self.officers_of[e["from"]].append(e)
        for e in own:
            self.owners_of[e["from"]].append(e)

    def node(self, edge):
        return self.agents[edge["to_label"]].get(edge["to"], {})

    def register_occupancy(self, company):
        """What RULE 1 reads. NOT the same as in_graph_occupancy -- see the module docstring."""
        return self.addresses.get(self.address_of.get(company), {}).get("occupancy", 0)


def _mean(values):
    return float(np.mean(values)) if len(values) else 0.0


def company_features(idx, company):
    off = idx.officers_of.get(company, [])
    own = idx.owners_of.get(company, [])
    off_nodes = [idx.node(e) for e in off]
    own_nodes = [idx.node(e) for e in own]
    return [
        idx.in_graph_occupancy.get(idx.address_of.get(company), 0),
        len(off),
        sum(1 for e in off if idx.officer_degree[e["to"]] > 1),
        _mean([1 if n.get("dob_year") else 0 for n in off_nodes]),
        _mean([1 if str(n.get("nationality", "")).lower() == "british" else 0 for n in off_nodes]),
        _mean([1 if e["to_label"] == "Organisation" else 0 for e in off]),
        len(own),
        sum(1 for e in own if idx.owner_degree[e["to"]] > 1),
        max([n.get("control_count") or 0 for n in own_nodes] or [0]),
        _mean([1 if e["to_label"] != "Person" else 0 for e in own]),
        _mean([1 if n.get("dob_year") else 0 for n in own_nodes]),
        1 if idx.companies.get(company, {}).get("psc_statement") else 0,
    ]


def frame(idx, numbers):
    return pd.DataFrame([company_features(idx, c) for c in numbers], columns=COLS)


def eligible_mask(reg_occ, own_stamp, has_company_owner):
    """Which real companies a twin could have been, given what a twin may not do.

    Each constraint is expressed in the quantity ITS OWN RULE reads:
      rule 1  address hub   -> the REGISTER-WIDE stamp (NOT the in-graph neighbour count)
      rule 3  controller    -> the stamped controlCount
      design                -> a twin cannot hold a Company owner without becoming a chain
    """
    reg_occ = np.asarray(reg_occ)
    own_stamp = np.asarray(own_stamp)
    has_company_owner = np.asarray(has_company_owner, dtype=bool)
    return ((reg_occ <= HUB_OCCUPANCY)
            & (own_stamp <= CONTROL_COMPANIES)
            & (~has_company_owner))


def real_constraints(idx, numbers):
    """The three quantities eligible_mask filters on, one row per real company."""
    rows = []
    for c in numbers:
        own = idx.owners_of.get(c, [])
        rows.append((c,
                     idx.register_occupancy(c),
                     max([idx.node(e).get("control_count") or 0 for e in own] or [0]),
                     any(e["to_label"] == "Company" for e in own)))
    return pd.DataFrame(rows, columns=["company_number", "reg_occ", "own_stamp",
                                       "has_company_owner"])


def compare(idx, twins, real_pool, seed=SEED):
    """Twins against a cohort-matched draw from real_pool. Returns (X, y, twins, real)."""
    picked = matched_real(real_pool, twins["_cohort"], np.random.RandomState(seed), MATCH_RATIO)
    A = frame(idx, twins.company_number)
    B = frame(idx, picked.company_number)
    X = pd.concat([A, B], ignore_index=True)
    y = np.r_[np.ones(len(A)), np.zeros(len(B))]
    return X, y, A, B


def permutation_null(X, y, shuffles=NULL_SHUFFLES, seed=SEED):
    """AUC when the labels mean nothing. Says what chance is AT THIS SAMPLE SIZE."""
    rng = np.random.RandomState(seed)
    return np.array([auc(model(), X, rng.permutation(y))[0] for _ in range(shuffles)])


def permutation_importance(X, y, base, repeats=IMPORTANCE_REPEATS):
    """Drop in AUC when one column is shuffled. Names which feature carries the separation."""
    out = []
    for col in X.columns:
        drops = []
        for s in range(repeats):
            Z = X.copy()
            Z[col] = np.random.RandomState(s).permutation(Z[col].values)
            drops.append(base - auc(model(), Z, y)[0])
        out.append((float(np.mean(drops)), col))
    return sorted(out, reverse=True)


def top_k_lift(X, y, ks=(25, 50, 100, 200, 500)):
    """An AUC averages over thresholds nobody uses. This is the top of a ranked list."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    p = cross_val_predict(model(), X, y, cv=cv, method="predict_proba")[:, 1]
    order = np.argsort(-p)
    base = y.mean()
    return [(k, float(y[order[:k]].mean()), float(y[order[:k]].mean() / base),
             int(y[order[:k]].sum())) for k in ks]


def run(args):
    with open(SCOPE / "graph_model.pkl", "rb") as fh:
        m = pickle.load(fh)
    idx = Index(m)
    synth, real = load_sets()
    twins = synth[synth["kind"] == "twin"]
    print("twins: %s   real in scope: %s" % (f"{len(twins):,}", f"{len(real):,}"))

    con = real_constraints(idx, real.company_number)
    keep = eligible_mask(con.reg_occ, con.own_stamp, con.has_company_owner)
    corrected = real[real.company_number.isin(set(con.company_number[keep]))]
    print("real companies a twin could have been: %s of %s (%.1f%%)"
          % (f"{len(corrected):,}", f"{len(con):,}", 100.0 * keep.mean()))
    print("  of the excluded, %s trip rule 1 on the REGISTER stamp"
          % f"{int((con.reg_occ > HUB_OCCUPANCY).sum()):,}")

    record = {"twins": int(len(twins)), "eligible_real": int(len(corrected))}
    held = {}
    for name, pool in (("unconstrained", real), ("corrected", corrected)):
        X, y, A, B = compare(idx, twins, pool)
        mean, lo, hi = auc(model(), X, y)
        print("\n%s comparison: AUC %.3f [%.3f, %.3f]" % (name.upper(), mean, lo, hi))
        record[name] = {"auc": round(mean, 4), "ci": [round(lo, 4), round(hi, 4)]}
        held[name] = (X, y, A, B, mean)

    X, y, A, B, base = held["corrected"]
    print("\nFEATURE MEANS on the corrected comparison")
    print("  %-12s %9s %9s   %s" % ("feature", "twins", "real", "meaning"))
    for col, meaning in FEATURES:
        print("  %-12s %9.3f %9.3f   %s" % (col, A[col].mean(), B[col].mean(), meaning))
    record["corrected"]["means"] = dict(
        (c, {"twin": round(float(A[c].mean()), 4), "real": round(float(B[c].mean()), 4)})
        for c in COLS)

    if not args.quick:
        null = permutation_null(X, y)
        verdict = "above the null" if base > null.max() else "INSIDE the null band"
        print("\nPERMUTATION NULL, %d shuffles: mean %.3f, max %.3f  ->  %.3f is %s"
              % (NULL_SHUFFLES, null.mean(), null.max(), base, verdict))
        record["null"] = {"shuffles": NULL_SHUFFLES, "mean": round(float(null.mean()), 4),
                          "max": round(float(null.max()), 4), "verdict": verdict}

        print("\nPERMUTATION IMPORTANCE on the corrected comparison")
        imp = permutation_importance(X, y, base)
        for drop, col in imp:
            if abs(drop) >= 0.001:
                print("  %-12s %+.4f   twins %8.3f   real %8.3f"
                      % (col, drop, A[col].mean(), B[col].mean()))
        record["corrected"]["importance"] = dict((c, round(d, 4)) for d, c in imp)

        print("\nAT THE OPERATING POINT, corrected comparison (base %.1f%% twins)"
              % (100 * y.mean()))
        record["corrected"]["top_k"] = {}
        for k, share, lift, caught in top_k_lift(X, y):
            print("  top %3d: %4.1f%% twins, lift x%.2f (%d of %d)"
                  % (k, 100 * share, lift, caught, int(y.sum())))
            record["corrected"]["top_k"][k] = {"twin_share": round(share, 4),
                                               "lift": round(lift, 3), "caught": caught}

    out = SCOPE / "structural_probe.json"
    out.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print("\nWrote %s" % out)
    return 0


def self_test():
    ok, fail = [], []

    def check(name, cond, note=""):
        (ok if cond else fail).append(name)
        print("  %-4s %s%s" % ("ok" if cond else "FAIL", name, ("   " + note) if note else ""))

    print("self-test")

    # THE ONE THAT MATTERS. The 12 Sep error was filtering eligibility on the in-graph neighbour
    # count. A company can sit at a quiet REGISTERED address and still have many in-graph
    # neighbours, and the other way round; only the register stamp decides rule 1.
    check("a company at a quiet REGISTERED address is eligible, whatever its in-graph degree",
          bool(eligible_mask([5], [1], [False])[0]))
    check("a company above rule 1's cut on the REGISTER stamp is excluded",
          not bool(eligible_mask([HUB_OCCUPANCY + 1], [1], [False])[0]))
    check("rule 1's cut is read from rules.py, not written here",
          HUB_OCCUPANCY == 100, "HUB_OCCUPANCY=%d" % HUB_OCCUPANCY)
    check("an owner above rule 3's cut excludes the company",
          not bool(eligible_mask([5], [CONTROL_COMPANIES + 1], [False])[0]))
    check("a Company owner excludes the company", not bool(eligible_mask([5], [1], [True])[0]))
    check("the mask is elementwise over many companies",
          list(eligible_mask([5, 5000, 5], [1, 1, 1], [False, False, True]))
          == [True, False, False])
    check("every feature is documented", len(FEATURES) == len(COLS) == 12)

    # The second ruler defect of the day: a current AND a ceased edge to the same company is one
    # company, not two. Counting edges tripled the real own_shared.
    both_edges = [{"to": "p1", "from": "c1"}, {"to": "p1", "from": "c1"}]
    two_companies = [{"to": "p1", "from": "c1"}, {"to": "p1", "from": "c2"}]
    check("a current and a ceased edge to ONE company count as one company",
          distinct_company_degree(both_edges)["p1"] == 1)
    check("edges to two companies count as two",
          distinct_company_degree(two_companies)["p1"] == 2)

    # AUC behaves: separable data near 1, pure noise near chance.
    rng = np.random.RandomState(0)
    n = 200
    y = np.r_[np.ones(n), np.zeros(n)]
    X = pd.DataFrame(rng.normal(size=(2 * n, 2)), columns=["a", "b"])
    X.loc[: n - 1, "a"] += 6
    check("auc separates separable data", auc(model(), X, y)[0] > 0.99)
    X2 = pd.DataFrame(rng.normal(size=(2 * n, 2)), columns=["a", "b"])
    check("auc is near chance on noise", abs(auc(model(), X2, y)[0] - 0.5) < 0.12)

    print("\n%d/%d passed" % (len(ok), len(ok) + len(fail)))
    return 1 if fail else 0


def main():
    ap = argparse.ArgumentParser(description="the structural probe on the twins")
    ap.add_argument("--quick", action="store_true",
                    help="AUC only: skip the permutation null and the importance")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    return self_test() if args.self_test else run(args)


if __name__ == "__main__":
    sys.exit(main())
