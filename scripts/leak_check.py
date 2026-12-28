#!/usr/bin/env python3
"""
Can a classifier tell a synthetic company from a real one WITHOUT looking at its structure?

Plan step 5, R27-R29. Written 8 September 2026, run immediately after `inject_plants.py` and
BEFORE either representation is built, because that is where a failure is cheap: R27 puts the cost
at a regeneration here, the whole build after step 7, and two days of walking after step 9.

THE QUESTION, AND WHY IT IS NOT THE SAME AS "ARE THE PLANTS DETECTABLE". The plants are supposed to
be detectable -- they carry the structures the rules and the embeddings are being compared on. What
they must NOT carry is a generator fingerprint: a name style, a number range, an unusual level of
completeness, a mean officer count a whole officer short of the register's. If such a regularity
exists, every arm can score every plant highly for a reason that has nothing to do with laundering
typologies, and the whole layer-2 comparison measures the generator instead of the methods.

FEATURES ARE NON-STRUCTURAL ONLY (R28). Everything the rules read is excluded by name: address
occupancy, owner and officer degree, chain membership, owner jurisdiction, and the `controlCount`
stamp. What is left is the paperwork -- how the company is written down, not who it is
connected to. Incorporation year and accounts category are mandatory members of the list because
the EDA found them the two most skewed fields in the register.

THREE READINGS (R29 as amended on 12 Sep). All 500 synthetic companies against a 5:1 real sample
matched on SIC section and status band; the 200 twins alone against theirs; and the 339 companies
carrying no officer nominee against theirs. The second is the sharper
test: a twin carries the generator and none of the signal, so if twins separate from real companies
the separation IS the fingerprint, with nothing else it could be.

PASS IS FIXED IN ADVANCE AT AUC <= 0.60, on both models. It applies to the two readings
with no typology in them, the twins and the 339; the all-500 reading carries the officer overlay,
which is the typology itself, and is reported without the criterion (see verdict()).

Usage:
    python scripts/leak_check.py
    python scripts/leak_check.py --explain      # permutation importance even on a pass
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as pds

sys.path.insert(0, str(Path(__file__).resolve().parent))

import console_utf8                                                     # noqa: E402
console_utf8.enable()
from inject_plants import sic_section, status_band                      # noqa: E402
from paths import PROC, SCOPE                                           # noqa: E402

from sklearn.ensemble import GradientBoostingClassifier                 # noqa: E402
from sklearn.inspection import permutation_importance                   # noqa: E402
from sklearn.linear_model import LogisticRegression                     # noqa: E402
from sklearn.model_selection import StratifiedKFold, cross_val_score    # noqa: E402
from sklearn.pipeline import make_pipeline                              # noqa: E402
from sklearn.preprocessing import StandardScaler                        # noqa: E402

PASS_AUC = 0.60          # R29, fixed before the run
MATCH_RATIO = 5          # R29, 5:1 real to synthetic
SEED = 42

_COLS = ["company_number", "name_raw", "category", "status", "incorporation_date",
         "accounts_account_category", "sic1", "previous_names", "reg_country", "postcode_norm",
         "reg_address_address_line2"]


def features(df, officers):   # noqa: C901  -- one function, one list, deliberately flat
    """R28's list, and nothing that the rules read.

    THE COMPANY NUMBER IS EXCLUDED IN EVERY ENCODING (corrected 8 Sep 2026; the code
    comment before `return` says why testing its form was tried and failed). R28 originally
    listed a "company-number bucket", and that feature returned AUC 1.000 whatever the generator
    did: R18 requires the synthetic numbers to be minted above the register's maximum, so the
    bucket separates the two sets by construction. Two reasons it had to go. It measures a channel
    no method has -- the rules threshold on occupancy, depth, `controlCount` and officer degree;
    TransE excludes data properties by design (§3.6.2) so it cannot read the number at all;
    OWL2Vec\* sees the IRI as one opaque token in the URI document and the company's NAME in the
    literal document; and the detectors read vectors rather than attributes. And keeping it made
    the check unfalsifiable, which is worse than useless: a metric pinned at 1.000 cannot report a
    real leak because it is already saturated. What R28 wanted -- that the numbers do not look
    invented -- cannot be tested by any encoding that is safe under R18, so it is not tested here.
    """
    f = pd.DataFrame(index=df.index)
    name = df.name_raw.fillna("").astype(str)
    f["name_tokens"] = name.str.split().str.len()
    f["name_len"] = name.str.len()
    f["name_digits"] = name.str.count(r"\d") / name.str.len().clip(lower=1)
    f["name_suffix_ltd"] = name.str.endswith(("LTD", "LTD.")).astype(int)
    f["name_suffix_limited"] = name.str.endswith("LIMITED").astype(int)

    inc = pd.to_datetime(df.incorporation_date, format="%d/%m/%Y", errors="coerce")
    f["inc_year"] = inc.dt.year.fillna(0)                    # mandatory (R28)
    f["inc_weekday"] = inc.dt.weekday.fillna(-1)             # mandatory (R28)
    f["inc_month"] = inc.dt.month.fillna(0)

    for col, name_ in (("category", "cat"), ("status", "status"),
                       ("accounts_account_category", "accounts")):
        codes = df[col].fillna("").astype(str).astype("category").cat.codes
        f["%s_code" % name_] = codes
    f["accounts_missing"] = (df.accounts_account_category.fillna("") == "").astype(int)

    f["sic_section_code"] = df.sic1.map(sic_section).astype("category").cat.codes
    f["sic_missing"] = (df.sic1.fillna("").astype(str).str.startswith("None")).astype(int)
    f["has_previous_name"] = (df.previous_names.fillna("").astype(str).str.strip() != "").astype(int)

    f["line2_present"] = (df.reg_address_address_line2.fillna("").astype(str).str.strip() != "").astype(int)
    pc = df.postcode_norm.fillna("").astype(str)
    f["postcode_area"] = pc.str.extract(r"^([A-Z]{1,2})", expand=False).fillna("").astype("category").cat.codes
    f["postcode_missing"] = (pc.str.strip() == "").astype(int)
    f["country_spelling"] = df.reg_country.fillna("").astype(str).astype("category").cat.codes

    n = officers.groupby("company_number").size()
    res = officers.assign(r=officers.resigned_on.fillna("").astype(str).str.strip() != "") \
                  .groupby("company_number").r.mean()
    f["officer_count"] = df.company_number.map(n).fillna(0)
    f["officer_resigned_share"] = df.company_number.map(res).fillna(0)
    # "has no officers at all" is kept: it is a missingness flag, which R28 requires for
    # every field, and the overlay never turns it on because a nominee is added to a
    # company that already has officers.
    f["officer_none"] = (df.company_number.map(n).fillna(0) == 0).astype(int)

    # R28's ATTACHED-PERSON attributes, implemented 12 September 2026. The specification listed
    # them from the start and the code never had them, which is half the reason the second build's
    # officers -- uniformly British, uniformly dated, never corporate, always directors -- passed
    # this check at 0.53 while the trained vectors separated the same companies at 0.82.
    #
    # These are attributes, not structure. What a person IS does not tell a rule anything: rule 4
    # counts appointments, rule 3 counts controlled companies, and neither reads a nationality or
    # a birth year. The counts and degrees stay excluded.
    o = officers.copy()
    o["_brit"] = o.nationality.fillna("").astype(str).str.strip().str.lower() == "british"
    o["_natblank"] = o.nationality.fillna("").astype(str).str.strip() == ""
    o["_dob"] = o.dob_year.notna()
    o["_corp"] = o.is_corporate.fillna(False).astype(bool)
    o["_dir"] = o.officer_role.fillna("").astype(str).str.strip().str.lower() == "director"
    o["_decade"] = (o.dob_year.fillna(0) // 10) * 10
    g = o.groupby("company_number")
    for col, name_ in (("_brit", "officer_british_share"),
                       ("_natblank", "officer_nationality_blank_share"),
                       ("_dob", "officer_dob_present_share"),
                       ("_corp", "officer_corporate_share"),
                       ("_dir", "officer_director_share")):
        f[name_] = df.company_number.map(g[col].mean()).fillna(-1.0)
    # the mean birth DECADE, with -1 where the company has no dated officer at all
    dec = o[o._dob].groupby("company_number")._decade.mean()
    f["officer_birth_decade"] = df.company_number.map(dec).fillna(-1.0)
    f["officer_role_variety"] = df.company_number.map(
        g.officer_role.nunique()).fillna(0)

    # THE COMPANY NUMBER IS ABSENT FROM THIS FEATURE SET, in every encoding.
    # Testing its FORM instead of its value was tried and measured on 8 Sep, and it fails for the
    # same reason the value does: 27.2% of real sampled companies carry a leading zero and 8.7% a
    # letter prefix, while the plants carry neither -- and a leading zero means a value below
    # 10,000,000, which is INSIDE the range R18 forbids minting into. The form is a deterministic
    # function of the value, so there is no encoding of the number that is both safe under R18 and
    # uninformative to a classifier. It is excluded outright, on the ground that was always the
    # real one: no arm can read it.
    return f.fillna(0)


def auc(model, X, y, seed=SEED):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    s = cross_val_score(model, X, y, cv=cv, scoring="roc_auc")
    # 95% interval across the five folds; the folds are the replicates, and the spread between them
    # is what a single AUC hides.
    return float(s.mean()), float(s.mean() - 1.96 * s.std(ddof=1) / np.sqrt(len(s))), \
        float(s.mean() + 1.96 * s.std(ddof=1) / np.sqrt(len(s)))


def matched_real(real, synth_cohorts, rng, ratio=MATCH_RATIO):
    """A real comparison set with the same SIC-section x status-band mix as the synthetic one."""
    want = synth_cohorts.value_counts() * ratio
    picks = []
    for cohort, k in want.items():
        pool = real.index[real["_cohort"] == cohort]
        if len(pool) == 0:
            continue
        picks.extend(rng.choice(pool, size=min(int(k), len(pool)), replace=False))
    return real.loc[picks]


def run(label, synth, real, officers, args, results):
    # ONE feature frame over BOTH sets. Building them separately and concatenating was the first
    # version of this function and it was wrong in a way worth recording: every categorical column
    # is encoded with `.cat.codes`, which numbers the categories PER FRAME, so "Private Limited
    # Company" could be 3 among the synthetic rows and 7 among the real ones. The classifier then
    # separated the two sets perfectly on an artefact of the encoder -- AUC 1.000 on both readings,
    # with permutation importance naming `cat_code` -- and the generator was never involved.
    # A leak check that can fail for a reason inside itself is worse than none, because its whole
    # job is to be believed. Caught 8 Sep 2026 by reading the importances rather than the verdict.
    both = pd.concat([synth, real], ignore_index=True)
    X = features(both, officers)
    y = np.r_[np.ones(len(synth)), np.zeros(len(real))]
    print("\n%s: %d synthetic vs %d real, %d features" % (label, len(synth), len(real), X.shape[1]))

    cols = list(X.columns)
    for mname, model in (("gradient boosting", GradientBoostingClassifier(random_state=SEED)),
                         ("logistic regression",
                          make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)))):
        m, lo, hi = auc(model, X[cols], y)
        verdict = "PASS" if m <= PASS_AUC else "FAIL"
        print("  %-20s AUC %.3f  [%.3f, %.3f]   %s" % (mname, m, lo, hi, verdict))
        results.append({"reading": label, "model": mname, "auc": round(m, 4),
                        "ci_low": round(lo, 4), "ci_high": round(hi, 4),
                        "pass": bool(m <= PASS_AUC)})
        if m > PASS_AUC or args.explain:
            model.fit(X[cols], y)
            imp = permutation_importance(model, X[cols], y, n_repeats=5, random_state=SEED,
                                         scoring="roc_auc")
            top = sorted(zip(cols, imp.importances_mean), key=lambda kv: -kv[1])[:6]
            print("       permutation importance: "
                  + ", ".join("%s %.3f" % (k, v) for k, v in top if v > 0.001))


def _toy(n, rng, seed_offset=0, weekday_leak=False, categories=None):
    """A small companies frame with the columns features() reads. No file is touched."""
    cats = categories or ["Private Limited Company", "PLC", "LLP"]
    base = pd.Timestamp("2015-03-02")          # a Monday
    rows = []
    for i in range(n):
        # a leaky set is incorporated on the same weekday every time; a clean one is spread
        day = 0 if weekday_leak else int(rng.randint(0, 7))
        inc = base + pd.Timedelta(days=7 * int(rng.randint(0, 200)) + day)
        rows.append({
            "company_number": "%08d" % (seed_offset + i),
            # FIXED WIDTH, deliberately. The first version wrote "TOY %d LIMITED" % i, so a set of
            # 120 had shorter names than a set of 600 and `name_len` separated them at AUC 0.83 --
            # the fixture had exactly the defect the check exists to find, and the self-test caught
            # it. A toy generator is a generator.
            "name_raw": "TOY %05d LIMITED" % int(rng.randint(0, 99999)),
            "category": cats[int(rng.randint(0, len(cats)))],
            "status": ["Active", "Liquidation"][int(rng.randint(0, 2))],
            "incorporation_date": inc.strftime("%d/%m/%Y"),
            "accounts_account_category": ["MICRO ENTITY", "DORMANT", ""][int(rng.randint(0, 3))],
            "sic1": ["62010 - Computer programming", "70229 - Management consultancy"][int(rng.randint(0, 2))],
            "previous_names": "" if rng.rand() < 0.8 else "OLD NAME LTD",
            "reg_country": "United Kingdom",
            "postcode_norm": ["SW1A 1AA", "M1 1AE", ""][int(rng.randint(0, 3))],
            "reg_address_address_line2": "" if rng.rand() < 0.5 else "FLOOR 2",
        })
    return pd.DataFrame(rows)


def _toy_officers(df, rng):
    rows = []
    for c in df.company_number:
        for _ in range(int(rng.randint(1, 4))):
            rows.append({"company_number": c,
                         "resigned_on": "" if rng.rand() < 0.6 else "2020-01-01",
                         "nationality": ["British", "Polish", ""][int(rng.randint(0, 3))],
                         "dob_year": None if rng.rand() < 0.2 else int(rng.randint(1950, 1995)),
                         "is_corporate": bool(rng.rand() < 0.1),
                         "officer_role": ["director", "secretary"][int(rng.randint(0, 2))]})
    return pd.DataFrame(rows)


def self_test():
    """Verify the harness on inputs whose answer is known, before it is trusted on a real set.

    NEW 18 Sep 2026. This was the only analysis script in scripts/ without one, and it is the
    check the supervisor set as the condition for accepting synthetic ground truth (draft 3.4.3),
    so it was the one most in need of being checkable. It writes nothing: no parquet is read and
    `data/scope/leak_check.json` is never opened.

    What is planted is what has actually gone wrong here, not a generic smoke test:
      * the PER-FRAME CATEGORICAL ENCODING that read AUC 1.000 on 8 Sep for a reason inside the
        checker rather than in the generator;
      * the COMPANY NUMBER reaching the feature set in any encoding, which pins the metric
        at 1.000 where it can no longer report a real leak;
      * a criterion applied to a reading that contains the typology.
    """
    ok, fail = [], []

    def check(name, cond, note=""):
        (ok if cond else fail).append(name)
        print("  %-4s %s%s" % ("ok" if cond else "FAIL", name, ("   " + note) if note else ""))

    print("leak_check.py self-test\n")
    rng = np.random.RandomState(SEED)

    # 1. the AUC helper: a perfectly separating feature, and one that carries nothing
    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    y = np.r_[np.ones(100), np.zeros(500)]
    sep = pd.DataFrame({"f": np.r_[np.ones(100) * 5, np.zeros(500)]})
    m_sep, _, _ = auc(lr, sep, y)
    check("a perfectly separating feature reads ~1", m_sep > 0.99, "AUC %.3f" % m_sep)
    noise = pd.DataFrame({"f": rng.normal(size=600)})
    m_noise, _, _ = auc(lr, noise, y)
    check("a feature carrying nothing reads ~chance", abs(m_noise - 0.5) < 0.12,
          "AUC %.3f" % m_noise)

    # 2. THE DEFECT OF 8 Sep: categoricals encoded PER FRAME. The same string must not receive
    #    different codes on the two sides. First show the defect is real, then that the shipped
    #    path -- one frame over both sets, as run() builds it -- does not have it.
    # The two frames must hold different category SETS, not merely different orders: `cat.codes`
    # numbers categories in SORTED order, so a reordered list gets identical codes and the defect
    # would not reproduce. A synthetic set missing one of the register's categories is also the
    # realistic case -- it is how the defect arose on 8 Sep.
    a = _toy(60, np.random.RandomState(1), 0, categories=["PLC", "Private Limited Company", "LLP"])
    b = _toy(60, np.random.RandomState(2), 1000, categories=["Private Limited Company", "LLP"])
    sep_a = a.category.astype("category").cat.codes
    sep_b = b.category.astype("category").cat.codes
    map_a = dict(zip(a.category, sep_a))
    map_b = dict(zip(b.category, sep_b))
    shared = set(map_a) & set(map_b)
    check("encoding each frame separately really does disagree (the planted defect)",
          any(map_a[s] != map_b[s] for s in shared),
          "%d shared values" % len(shared))
    both = pd.concat([a, b], ignore_index=True)
    X_both = features(both, _toy_officers(both, np.random.RandomState(3)))
    codes = dict(zip(both.category, X_both["cat_code"]))
    consistent = all((X_both.loc[both.category == s, "cat_code"].nunique() == 1) for s in codes)
    check("features() over ONE frame gives a string one code on both sides", consistent)

    # 3. The company number must not be readable, in any encoding. Change every number and
    #    assert the feature matrix does not move.
    off = _toy_officers(both, np.random.RandomState(4))
    renumbered = both.copy()
    renumbered["company_number"] = ["9%07d" % i for i in range(len(both))]
    off2 = off.copy()
    off2["company_number"] = off2.company_number.map(
        dict(zip(both.company_number, renumbered.company_number)))
    X1 = features(both, off)
    X2 = features(renumbered, off2)
    check("the company number is absent from the feature set in every encoding",
          X1.equals(X2), "%d features compared" % X1.shape[1])

    # 4. matched_real draws `ratio` real companies per synthetic one, from the same cohort
    real = _toy(400, np.random.RandomState(5), 5000)
    real["_cohort"] = real.sic1.map(sic_section) + "/" + real.status.map(status_band)
    real = real.reset_index(drop=True)
    synth_cohorts = pd.Series(real["_cohort"].iloc[:20].tolist())
    picked = matched_real(real, synth_cohorts, np.random.RandomState(6), ratio=MATCH_RATIO)
    check("matched_real draws the ratio per synthetic company",
          len(picked) == MATCH_RATIO * len(synth_cohorts),
          "%d for %d synthetic at %d:1" % (len(picked), len(synth_cohorts), MATCH_RATIO))
    check("matched_real draws only from the requested cohorts",
          set(picked["_cohort"]) <= set(synth_cohorts))

    # 5. a planted PAPERWORK leak is found, and a clean set is not invented
    leaky = _toy(120, np.random.RandomState(7), 0, weekday_leak=True)
    clean_real = _toy(600, np.random.RandomState(8), 2000)
    pair = pd.concat([leaky, clean_real], ignore_index=True)
    Xl = features(pair, _toy_officers(pair, np.random.RandomState(9)))
    yl = np.r_[np.ones(len(leaky)), np.zeros(len(clean_real))]
    m_leak, _, _ = auc(lr, Xl, yl)
    check("a set incorporated on one weekday is caught", m_leak > 0.90, "AUC %.3f" % m_leak)
    s_clean = _toy(120, np.random.RandomState(10), 0)
    pair2 = pd.concat([s_clean, clean_real], ignore_index=True)
    X2c = features(pair2, _toy_officers(pair2, np.random.RandomState(11)))
    y2c = np.r_[np.ones(len(s_clean)), np.zeros(len(clean_real))]
    m_clean, _, _ = auc(lr, X2c, y2c)
    check("a set drawn the same way as the comparison reads near chance",
          m_clean <= PASS_AUC, "AUC %.3f against the %.2f criterion" % (m_clean, PASS_AUC))

    # 6. The criterion is applied to the readings with no typology in them
    res = [{"reading": "all 500 synthetic", "pass": False},
           {"reading": "200 twins alone", "pass": True},
           {"reading": "339 companies carrying no officer nominee", "pass": True}]
    crit, rep, headline = verdict(res)
    check("a failing FULL reading does not fail the check",
          headline and len(crit) == 2 and len(rep) == 1)
    res_bad = [dict(r, **{"pass": False}) if r["reading"] == "200 twins alone" else r for r in res]
    _, _, headline_bad = verdict(res_bad)
    check("a failing criterial reading DOES fail the check", not headline_bad)
    try:
        verdict([{"reading": "all 500 synthetic", "pass": True}])
        raised = False
    except AssertionError:
        raised = True
    check("a run with no criterial reading refuses to return a verdict", raised)

    print("\n%d/%d passed" % (len(ok), len(ok) + len(fail)))
    return 1 if fail else 0


CRITERIAL = ("200 twins alone", "carrying no officer nominee")


def verdict(results, markers=CRITERIAL):
    """Split the readings into criterial and reported-only, and return the headline verdict.

    (criterial, reported, headline_pass). The criterion applies to the readings with NO typology
    in them; the full reading is computed and reported and is not a pass criterion, for the reason
    set out at the call site.

    EXTRACTED FROM main() ON 18 Sep 2026 so the self-test exercises the SHIPPED rule instead of a
    copy of it. That is the trap `names_verdict` was extracted for in check_representation.py: an
    inline copy lets a self-test pass while the path that actually runs stays untested.
    """
    criterial = [r for r in results if any(c in r["reading"] for c in markers)]
    reported = [r for r in results if r not in criterial]
    if not criterial:
        raise AssertionError("no criterial reading ran; there is nothing to return a verdict on")
    return criterial, reported, all(r["pass"] for r in criterial)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--explain", action="store_true", help="permutation importance even on a pass")
    ap.add_argument("--self-test", action="store_true",
                    help="verify the harness on inputs whose answer is known; writes nothing")
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    rng = np.random.RandomState(SEED)

    synth = pd.read_parquet(SCOPE / "plants_companies.parquet")
    key = pd.read_parquet(SCOPE / "answer_key.parquet",
                          columns=["company_number", "kind", "officer_overlay"])
    synth = synth.merge(key, on="company_number", how="left")
    _OFF = ["company_number", "resigned_on", "nationality", "dob_year", "is_corporate",
            "officer_role"]
    off_s = pd.read_parquet(SCOPE / "plants_officers.parquet", columns=_OFF)

    scope = {ln.strip() for ln in (SCOPE / "scoped_company_numbers.txt").read_text().splitlines()
             if ln.strip()}
    parts = []
    for b in pds.dataset(PROC / "companies.parquet").to_batches(columns=_COLS, batch_size=500_000):
        d = b.to_pandas()
        d = d[d.company_number.isin(scope)]
        if len(d):
            parts.append(d)
    real = pd.concat(parts, ignore_index=True)
    real["_cohort"] = real.sic1.map(sic_section) + "/" + real.status.map(status_band)
    off_r = pd.read_parquet(SCOPE / "officers.parquet", columns=_OFF)
    print("loaded %d synthetic and %d real sampled companies" % (len(synth), len(real)))

    synth["_cohort"] = synth.sic1.map(sic_section) + "/" + synth.status.map(status_band)
    results = []
    officers = pd.concat([off_s, off_r], ignore_index=True)
    run("all 500 synthetic", synth, matched_real(real, synth["_cohort"], rng), officers,
        args, results)
    twins = synth[synth.kind == "twin"]
    run("200 twins alone", twins, matched_real(real, twins["_cohort"], rng), officers,
        args, results)

    # Third reading, added 12 September 2026 with R28's attached-person features.
    #
    # Implementing those features made a contamination visible that had been in the full reading
    # all along. The officer typology is an OVERLAY: two nominees appointed across
    # 161 plants. One person on 101 companies carries one nationality, one birth year and one
    # role, so whatever that person is marks all 101 at once, and a per-company aggregate of an
    # officer attribute therefore encodes the typology on those companies. Measured: the British
    # share separates the overlay plants at 0.367 and the plants without the overlay at 0.488,
    # which is chance; the officer count separates them at 0.682 and 0.495.
    #
    # The answer is not to delete the features. A check that drops whatever it detects cannot
    # report a leak. It is to read the set where the typology is absent. This reading and the
    # twins are the instrument; the full reading is reported with its cause, because a fingerprint
    # that only appears where a typology appears is the typology.
    no_overlay = synth[synth.officer_overlay.fillna("") == ""]
    run("%d companies carrying no officer nominee" % len(no_overlay), no_overlay,
        matched_real(real, no_overlay["_cohort"], rng), officers, args, results)

    # 12 Sep 2026. WHICH READINGS THE CRITERION APPLIES TO. This is a correction to
    # R28's list, not a threshold moved after seeing the data, and the distinction matters.
    #
    # R28 excludes occupancy, degree, chain membership and the stamped control count because they
    # are the structure under test: scoring a plant on the quantity its typology is built from
    # measures the typology, not the generator. That principle was always right and its LIST was
    # written before the officer typology was made an OVERLAY of appointments.
    # Since then, officer count and every attached-person aggregate belong on the excluded list for
    # the 161 plants carrying a nominee: one person on 101 companies has one nationality and one
    # birth year, so the per-company aggregate is that person's, on all 101 at once.
    #
    # Measured on this set, cohort-matched, single feature: British share 0.367 on the overlay
    # plants against 0.488 on the plants without one; officer count 0.682 against 0.495. The
    # second of each pair is chance. The separation lives exactly where the typology lives.
    #
    # So the criterion is applied to the readings with NO typology in them: the twins, which carry
    # the generator and none of the signal, and the companies carrying no nominee. The full
    # reading is still computed, printed and recorded, and its value is the size of the officer
    # typology's own footprint. The threshold is unchanged at 0.60 and no feature was removed.
    # A reading that cannot reach chance by construction cannot be a pass criterion.
    criterial, reported, ok = verdict(results)
    out = {"pass_criterion": PASS_AUC, "seed": SEED, "results": results,
           "headline_pass": ok,
           "criterial_readings": sorted({r["reading"] for r in criterial}),
           "reported_not_criterial": sorted({r["reading"] for r in reported}),
           "criterion_note": ("The criterion applies to the readings with no typology in them. The full "
                   "reading contains the officer overlay, which is expressed as an extra "
                   "appointment, so officer count and every attached-person aggregate encode the "
                   "typology on the 161 plants carrying a nominee: British share separates those "
                   "at 0.367 and the rest at 0.488, officer count at 0.682 and 0.495. It is "
                   "reported in full and is not a pass criterion, on the same ground R28 already "
                   "excludes occupancy and degree from the feature set."),
           "note": ("The company number is excluded from the feature set in every encoding, by "
                    "value and by form. R18 mints the synthetic numbers above the register's "
                    "maximum because 7,557,360 of the numbers inside its range are absent from "
                    "both files and are most likely real dissolved companies; a value feature "
                    "therefore separates the two sets by construction, measures a channel no arm "
                    "can read, and pins the metric at 1.000 where it can no longer report a real "
                    "leak.")}
    (SCOPE / "leak_check.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("\n" + "=" * 78)
    for r in reported:
        print("  reported, NOT a pass criterion: %-34s %-20s %.3f"
              % (r["reading"], r["model"], r["auc"]))
    if reported:
        print("  ^ the officer overlay is in these. One nominee on 101 companies carries one")
        print("    nationality and one birth year, so the aggregate is that person's on all 101.")
    print("LEAK CHECK: %s   (criterion AUC <= %.2f, on the readings with no typology in them)"
          % ("PASS" if ok else "FAIL", PASS_AUC))
    print("Wrote data/scope/leak_check.json")
    if not ok:
        print("\nR29: fix the generator, regenerate under the SAME seed, re-run, and log the")
        print("iteration. Do not move the threshold.")
        sys.exit(1)


if __name__ == "__main__":
    sys.exit(main())
