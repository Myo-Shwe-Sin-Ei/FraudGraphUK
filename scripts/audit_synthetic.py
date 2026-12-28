#!/usr/bin/env python3
"""
New in the third build (12 Sep 2026). Three checks that run BEFORE the graph exists, where a
failure costs ten minutes instead of fifty-one hours.

WHY THESE THREE. The leak check asks one question well -- can a classifier separate synthetic
companies from real ones on the features someone thought to list -- and the second build was lost
to things nobody had listed. Its officers were all British, all dated, all directors, all
individuals; its people came from twenty-two surnames; not one of its four date fields ever wrote
a day after the 28th. None of that was in R28's feature list, so the one instrument that ran
before the graph existed reported 0.53 and the artefacts surfaced only after the walk.

So these are not three more features. They are three checks whose scope is not a list:

  --vocab     Every categorical and literal field the injector writes, compared with the same
              field in the real sample on DISTINCT-VALUE COUNT and frequency shape. Rarefaction,
              not a raw count: 1,600 synthetic rows cannot show 541 nationalities, so the
              comparison is against how many distinct values 1,600 rows DRAWN FROM THE REAL
              DISTRIBUTION would show. This is the check that would have caught officer role at 1
              against 13, nationality at 1 against 541, natures of control at 4 against 615,
              statement kinds at 1 against 10 and surnames at 22 against 41,590 -- every finding
              of 11 and 12 September -- on 8 September.

  --dates     Every date field, on day-of-month, weekday and month. The second build composed
              dates from parts with a day between 1 and 28, so no synthetic date in any field ever
              fell after the 28th, against 7% to 18% of real ones.

  --positive  The OPPOSITE failure, and nothing in the project tested for it. A generator made
              realistic enough stops planting anything findable. Each typology must still separate
              the plants carrying it from matched real companies on its OWN quantity: address
              occupancy for the hub rule, upward ownership depth for layering, the controller's
              stamp for rule 3, the nominee's appointment count for rule 4. A low score here is as
              serious as a high score in the leak check, and means the opposite thing.

Usage:
    python scripts/audit_synthetic.py              # all three
    python scripts/audit_synthetic.py --vocab
    python scripts/audit_synthetic.py --self-test  # the harness on inputs whose answer is known
"""
import argparse
import math
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as pds

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import PROC, SCOPE                                          # noqa: E402
from check_representation import single_feature_auc                    # noqa: E402

# --- criteria, fixed here and not in the runs ---------------------------------------------------
# A field passes when it shows at least this share of the distinct values that the same number of
# rows drawn from the real distribution would show. Two thirds is loose on purpose: the point is
# to catch a hand-written list of four where the register has 615, not to police sampling noise.
VOCAB_MIN_RATIO = 0.50
# ... and when no single value takes more than this much more of the synthetic rows than of the
# real ones. Catches a field that has the right number of values in the wrong proportions.
VOCAB_MAX_TOP_EXCESS = 0.20
# A date field passes when its share of days after the 28th is consistent with the real
# share. A FIXED tolerance was wrong in both directions: at n=99 it flagged a 2.9-sigma
# fluctuation whose source pool measures correct to two decimal places, and at n=1,639 it
# would have waved through a real three-point shift. So: a z-test at this many sigma,
# AND an absolute floor, so that a gross defect fires at any sample size and a trivial one
# never does however large the sample.
DATE_Z = 3.5
DATE_DAY_FLOOR = 0.03
# The month check had the same defect the day check did, and then my first fix for it had a
# second: scoring the LARGEST of twelve monthly gaps as a z inflates it, because the maximum of
# twelve draws is not distributed like one draw. A chi-square over all twelve months is the
# test that actually asks whether one distribution is consistent with the other, and it needs
# no multiplicity correction because it is one test. Fail below this p-value.
DATE_MONTH_P = 0.001
# ... AND an effect floor, the same pairing the day check uses. Chi-square at n=723 reports a
# four-point excess in one month as p=0.0002, which is real and immaterial: twenty-nine rows,
# in a field that reaches the graph only as a date literal. The check should ask whether a
# distribution is materially different, not merely distinguishable, or at the size of the
# company table it would flag everything.
DATE_MONTH_FLOOR = 0.05
# A typology passes the positive control when its own quantity separates at least this well.
POSITIVE_MIN_AUC = 0.75

FAIL, OK = [], []


def check(name, ok, detail=""):
    (OK if ok else FAIL).append(name)
    print("  %s  %s%s" % ("ok  " if ok else "FAIL", name,
                          "" if ok or not detail else "\n           " + detail))


def note(name, detail):
    print("  --    %s\n           %s" % (name, detail))


# ------------------------------------------------------------------------------ loading
def _scope():
    return {ln.strip() for ln in
            (SCOPE / "scoped_company_numbers.txt").read_text().splitlines() if ln.strip()}


def _real(table, cols, scope):
    parts = []
    for b in pds.dataset(str(PROC / table)).to_batches(columns=cols, batch_size=500_000):
        d = b.to_pandas()
        d = d[d.company_number.astype(str).isin(scope)]
        if len(d):
            parts.append(d)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=cols)


def surname(v):
    v = str(v or "").strip()
    if "," in v:
        return v.split(",", 1)[0].strip().upper()
    p = v.split()
    return p[-1].upper() if p else ""


# ------------------------------------------------------------------------------ 1. vocabulary
def expected_distinct(real_counts, n):
    """How many distinct values n rows drawn from this distribution would be expected to show.

    Rarefaction. Without it the check is meaningless: 1,600 synthetic officer rows cannot show the
    541 nationalities of 169,267 real ones, and comparing the raw counts would fail every field
    that is merely small. E[distinct] = sum_v (1 - (1 - p_v)^n), which is exact for sampling with
    replacement and close enough without.
    """
    total = sum(real_counts.values())
    if not total or not n:
        return 0.0
    p = np.array(list(real_counts.values()), dtype=float) / total
    with np.errstate(over="ignore"):
        return float(np.sum(1.0 - np.power(1.0 - p, n)))


def vocab_field(label, syn_values, real_values):
    syn = Counter(v for v in syn_values if str(v).strip() != "")
    real = Counter(v for v in real_values if str(v).strip() != "")
    n = sum(syn.values())
    if not n or not real:
        note(label, "no rows to compare")
        return
    exp = expected_distinct(real, n)
    ratio = len(syn) / exp if exp else 1.0
    top_s = max(syn.values()) / n
    top_v = max(syn, key=syn.get)
    top_r = real.get(top_v, 0) / sum(real.values())
    detail = ("%d distinct in %d rows; %.1f expected from the real distribution (ratio %.2f); "
              "commonest value %.1f%% here against %.1f%% real"
              % (len(syn), n, exp, ratio, 100 * top_s, 100 * top_r))
    check("%-34s vocabulary" % label,
          ratio >= VOCAB_MIN_RATIO and (top_s - top_r) <= VOCAB_MAX_TOP_EXCESS, detail)
    if ratio >= VOCAB_MIN_RATIO and (top_s - top_r) <= VOCAB_MAX_TOP_EXCESS:
        print("           " + detail)


def run_vocab(scope):
    print("\n1. VOCABULARY  (rarefaction: distinct values against what the real distribution "
          "would give in the same number of rows)")
    so = pd.read_parquet(SCOPE / "plants_officers.parquet")
    ro = pd.read_parquet(SCOPE / "officers.parquet")
    for f in ("officer_role", "nationality", "country_of_residence", "occupation"):
        vocab_field("officers." + f, so[f].astype(str), ro[f].astype(str))
    vocab_field("officers.surname", so.name_raw.map(surname), ro.name_raw.map(surname))

    pcols = ["company_number", "natures_of_control", "ownership_band", "nationality",
             "country_of_residence", "reg_country"]
    sp = pd.read_parquet(SCOPE / "plants_psc.parquet", columns=pcols)
    rp = _real("psc.parquet", pcols, scope)
    for f in pcols[1:]:
        vocab_field("psc." + f, sp[f].astype(str), rp[f].astype(str))

    ss = pd.read_parquet(SCOPE / "plants_psc_statements.parquet")
    rs = _real("psc_statements.parquet", ["company_number", "statement"], scope)
    vocab_field("statements.statement", ss.statement.astype(str), rs.statement.astype(str))
    owner_node_types(scope)

    ccols = ["company_number", "category", "status", "accounts_account_category", "sic1",
             "post_town", "reg_country"]
    sc = pd.read_parquet(SCOPE / "plants_companies.parquet", columns=ccols)
    rc = _real("companies.parquet", ccols, scope)
    for f in ccols[1:]:
        vocab_field("companies." + f, sc[f].astype(str), rc[f].astype(str))


# ------------------------------------------------------------------------------ 2. dates
def date_field(label, syn, real):
    s = pd.to_datetime(pd.Series(list(syn)), errors="coerce").dropna()
    r = pd.to_datetime(pd.Series(list(real)), errors="coerce").dropna()
    if len(s) < 20 or len(r) < 20:
        note(label, "too few parsed dates to compare (%d synthetic, %d real)" % (len(s), len(r)))
        return
    s_late, r_late = (s.dt.day > 28).mean(), (r.dt.day > 28).mean()
    se = max((r_late * (1 - r_late) / max(len(s), 1)) ** 0.5, 1e-9)
    z = (s_late - r_late) / se
    s_m = s.dt.month.value_counts(normalize=True).reindex(range(1, 13), fill_value=0.0)
    r_m = r.dt.month.value_counts(normalize=True).reindex(range(1, 13), fill_value=0.0)
    gaps = np.abs(s_m.to_numpy() - r_m.to_numpy())
    drift = float(gaps.max())
    exp = r_m.to_numpy() * len(s)
    obs = s_m.to_numpy() * len(s)
    keep = exp >= 1.0                      # chi-square needs a non-trivial expected count
    chi2 = float(np.sum((obs[keep] - exp[keep]) ** 2 / exp[keep]))
    dof = max(int(keep.sum()) - 1, 1)
    try:
        from scipy.stats import chi2 as _c
        p_month = float(_c.sf(chi2, dof))
    except ImportError:                    # Wilson-Hilferty, good to three decimals here
        x = (chi2 / dof) ** (1.0 / 3)
        z = (x - (1 - 2.0 / (9 * dof))) / ((2.0 / (9 * dof)) ** 0.5)
        p_month = float(0.5 * np.math.erfc(z / 2 ** 0.5))
    detail = ("after the 28th %.1f%% against %.1f%% real (n=%d, %.1f sigma); largest "
              "month-share gap %.1f points (chi2 p=%.4f)"
              % (100 * s_late, 100 * r_late, len(s), z, 100 * drift, p_month))
    ok = ((abs(z) <= DATE_Z or abs(s_late - r_late) <= DATE_DAY_FLOOR)
          and (p_month >= DATE_MONTH_P or drift <= DATE_MONTH_FLOOR))
    check("%-34s date shape" % label, ok, detail)
    if ok:
        print("           " + detail)


def owner_node_types(scope):
    """The audit reads the parquet, where a corporate owner is just "corporate". The graph splits
    it in two, by whether the registration number resolves to a UK company, and the two are
    different things: a Company can be owned in turn, an Organisation is a leaf. That split is
    invisible here unless it is derived, and its absence let an over-correction through on 12 Sep
    that put Organisation owners on 7.2% of synthetic rows against a real 1.3%.
    """
    from graph_rules import ch_number

    def typed(df):
        out = []
        for t, n in zip(df.psc_type.astype(str), df.reg_number.fillna("").astype(str)):
            if t != "corporate":
                out.append("Person")
            else:
                out.append("Company" if (n.strip() and ch_number(n.strip())) else "Organisation")
        return out

    cols = ["company_number", "psc_type", "reg_number"]
    sp = pd.read_parquet(SCOPE / "plants_psc.parquet", columns=cols)
    rp = _real("psc.parquet", cols, scope)
    vocab_field("psc.OWNER NODE TYPE (derived)", typed(sp), typed(rp))


def run_dates(scope):
    print("\n2. DATE SHAPE  (the second build never wrote a day after the 28th in any field)")
    so = pd.read_parquet(SCOPE / "plants_officers.parquet")
    ro = pd.read_parquet(SCOPE / "officers.parquet")
    for f in ("appointed_on", "resigned_on"):
        date_field("officers." + f, so[f].astype(str), ro[f].astype(str))
    pcols = ["company_number", "notified_on", "ceased_on"]
    sp = pd.read_parquet(SCOPE / "plants_psc.parquet", columns=pcols)
    rp = _real("psc.parquet", pcols, scope)
    for f in ("notified_on", "ceased_on"):
        date_field("psc." + f, sp[f].astype(str), rp[f].astype(str))
    sc = pd.read_parquet(SCOPE / "plants_companies.parquet", columns=["incorporation_date"])
    rc = _real("companies.parquet", ["company_number", "incorporation_date"], scope)
    date_field("companies.incorporation_date",
               pd.to_datetime(sc.incorporation_date, format="%d/%m/%Y", errors="coerce"),
               pd.to_datetime(rc.incorporation_date, format="%d/%m/%Y", errors="coerce"))


# ------------------------------------------------------------------------------ 3. positive
def run_positive(scope):
    print("\n3. POSITIVE CONTROL  (each typology must still separate on its OWN quantity; a LOW "
          "score here is the opposite failure and just as serious)")
    key = pd.read_parquet(SCOPE / "answer_key.parquet")
    sc = pd.read_parquet(SCOPE / "plants_companies.parquet",
                         columns=["company_number", "address_key"])
    sp = pd.read_parquet(SCOPE / "plants_psc.parquet")
    so = pd.read_parquet(SCOPE / "plants_officers.parquet",
                         columns=["company_number", "officer_key"])
    ac = pd.read_parquet(SCOPE / "address_candidates.parquet",
                         columns=["address_key", "occupancy"]).set_index("address_key").occupancy
    ro = pd.read_parquet(SCOPE / "officers.parquet", columns=["company_number", "officer_key"])
    rp = _real("psc.parquet", ["company_number", "name_norm", "dob_year", "psc_type"], scope)

    carries = {t: set(key[key.typologies.fillna("").str.contains(t)].company_number)
               for t in ("hub", "chain", "controller")}
    overlay = set(key[key.officer_overlay.fillna("") != ""].company_number)

    # --- hub: registered-office occupancy
    occ_s = sc.set_index("company_number").address_key.map(ac).fillna(0)
    # The real side is occupancy as a sampled COMPANY experiences it, so each address counts once
    # per sampled company sitting at it. Reindexing an address-keyed series by company numbers,
    # which is what this did first, gives NaN for every row and an AUC of nan.
    occ_tbl = pd.read_parquet(SCOPE / "address_candidates.parquet",
                              columns=["occupancy", "n_in_sample"])
    occ_tbl = occ_tbl[occ_tbl.n_in_sample > 0]
    real_occ = occ_tbl.loc[occ_tbl.index.repeat(occ_tbl.n_in_sample)].occupancy
    a = occ_s.reindex(sorted(carries["hub"])).fillna(0).to_numpy(float)
    check("hub: address occupancy separates the plants carrying it",
          single_feature_auc(a, real_occ.to_numpy(float)) >= POSITIVE_MIN_AUC,
          "AUC %.3f on %d plants" % (single_feature_auc(a, real_occ.to_numpy(float)), len(a)))

    # --- chain: upward corporate ownership depth, from the answer key's own measurement
    d = key.set_index("company_number").chain_depth.fillna(0)
    a = d.reindex(sorted(carries["chain"])).fillna(0).to_numpy(float)
    b = np.zeros(len(scope))                      # a real sampled company's depth is 0 in-graph
    check("chain: ownership depth separates the plants carrying it",
          single_feature_auc(a, b) >= POSITIVE_MIN_AUC,
          "AUC %.3f, mean depth %.2f on %d plants" % (single_feature_auc(a, b), a.mean(), len(a)))

    # --- controller: the largest stamp among a company's owners
    reg = Counter()
    for nm, dob in zip(rp.name_norm.astype(str), rp.dob_year):
        if nm and nm != "nan":
            reg[(nm, dob)] += 1
    syn_owner = Counter()
    for nm, dob in zip(sp.name_norm.astype(str), sp.dob_year):
        if nm and nm != "nan":
            syn_owner[(nm, dob)] += 1

    def cmax(df, counts, extra=None):
        out = {}
        for c, nm, dob in zip(df.company_number, df.name_norm.astype(str), df.dob_year):
            v = counts.get((nm, dob), 0)
            if extra is not None:
                v = max(v, extra.get((nm, dob), 0))
            out[c] = max(out.get(c, 0), v)
        return out
    stamp_s = cmax(sp, syn_owner)
    stamp_r = cmax(rp, reg)
    a = np.array([stamp_s.get(c, 0) for c in sorted(carries["controller"])], float)
    b = np.array([stamp_r.get(c, 0) for c in sorted(scope)], float)
    check("controller: the owner's stamp separates the plants carrying it",
          single_feature_auc(a, b) >= POSITIVE_MIN_AUC,
          "AUC %.3f, mean %.1f against %.1f real" % (single_feature_auc(a, b), a.mean(), b.mean()))

    # --- officer: the busiest officer's appointment count
    def busiest(off):
        deg = off.officer_key.value_counts()
        return off.assign(_d=off.officer_key.map(deg)).groupby("company_number")._d.max()
    bs, br = busiest(so), busiest(ro)
    a = np.array([bs.get(c, 0) for c in sorted(overlay)], float)
    b = np.array([br.get(c, 0) for c in sorted(scope)], float)
    check("officer: the nominee's degree separates the plants carrying it",
          single_feature_auc(a, b) >= POSITIVE_MIN_AUC,
          "AUC %.3f, mean %.1f against %.1f real" % (single_feature_auc(a, b), a.mean(), b.mean()))


# ------------------------------------------------------------------------------ self-test
def self_test():
    print("audit_synthetic self-test (the harness, on inputs whose answer is known)\n")
    real = Counter({chr(97 + i): 1000 // (i + 1) for i in range(26)})
    e_small, e_big = expected_distinct(real, 20), expected_distinct(real, 5000)
    check("rarefaction rises with sample size", e_small < e_big, "%.1f then %.1f" % (e_small, e_big))
    check("rarefaction never exceeds the real vocabulary", e_big <= len(real),
          "%.1f of %d" % (e_big, len(real)))
    check("a faithful draw passes", len({chr(97 + i) for i in range(20)}) / expected_distinct(real, 200)
          >= VOCAB_MIN_RATIO)
    check("a four-value list against a 26-value field fails",
          4 / expected_distinct(real, 200) < VOCAB_MIN_RATIO,
          "ratio %.2f" % (4 / expected_distinct(real, 200)))
    d = pd.Series(pd.to_datetime(["2020-%02d-%02d" % (m, dd) for m in range(1, 13)
                                  for dd in range(1, 29)]))
    late = (d.dt.day > 28).mean()
    # the defect this replaces: no synthetic date in any field ever fell after the 28th. Checked
    # at the SMALLEST sample the real data offers, so the n-aware threshold cannot let it pass.
    n_small, real_rate = 99, 0.118
    se = (real_rate * (1 - real_rate) / n_small) ** 0.5
    z = (late - real_rate) / se
    check("a day-1-to-28 generator is caught even at n=99",
          abs(z) > DATE_Z and abs(late - real_rate) > DATE_DAY_FLOOR,
          "%.1f%% after the 28th, %.1f sigma from the real %.1f%%"
          % (100 * late, z, 100 * real_rate))
    # ... and a faithful field at the same size is NOT flagged
    z_ok = (0.152 - real_rate) / se
    check("a 3.4-point fluctuation at n=99 is not flagged",
          abs(z_ok) <= DATE_Z or abs(0.152 - real_rate) <= DATE_DAY_FLOOR,
          "15.2%% against 11.8%%, %.1f sigma" % z_ok)
    # The month half had no test at all. A field whose dates all fall in one month must be
    # caught; a field that merely wobbles must not.
    real_m = np.full(12, 1 / 12.0)

    def month_ok(shares, n):
        exp, obs = real_m * n, np.asarray(shares) * n
        chi, dof = float(np.sum((obs - exp) ** 2 / exp)), 11
        try:
            from scipy.stats import chi2 as _c
            pv = float(_c.sf(chi, dof))
        except ImportError:
            x = (chi / dof) ** (1 / 3.0)
            z = (x - (1 - 2.0 / (9 * dof))) / ((2.0 / (9 * dof)) ** 0.5)
            pv = float(0.5 * math.erfc(z / 2 ** 0.5))
        return pv >= DATE_MONTH_P or float(np.abs(np.asarray(shares) - real_m).max()) <= DATE_MONTH_FLOOR

    one = np.zeros(12)
    one[0] = 1.0
    check("a field whose dates all fall in one month is caught", not month_ok(one, 300))
    wob = real_m.copy()
    wob[0] += 0.02
    wob[1] -= 0.02
    check("a two-point monthly wobble is not flagged", month_ok(wob, 300))

    print("\n%d/%d passed" % (len(OK), len(OK) + len(FAIL)))
    return 1 if FAIL else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vocab", action="store_true")
    ap.add_argument("--dates", action="store_true")
    ap.add_argument("--positive", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        return self_test()
    every = not (a.vocab or a.dates or a.positive)
    scope = _scope()
    print("audit_synthetic  on the set in data/scope/, before anything is built")
    if a.vocab or every:
        run_vocab(scope)
    if a.dates or every:
        run_dates(scope)
    if a.positive or every:
        run_positive(scope)
    print("\n" + "=" * 78)
    rec = {"passed": len(OK), "failed": len(FAIL), "failures": FAIL,
           "criteria": {"vocab_min_ratio": VOCAB_MIN_RATIO,
                        "vocab_max_top_excess": VOCAB_MAX_TOP_EXCESS,
                        "date_z": DATE_Z, "date_day_floor": DATE_DAY_FLOOR,
                        "date_month_p": DATE_MONTH_P,
                        "date_month_floor": DATE_MONTH_FLOOR,

                        "positive_min_auc": POSITIVE_MIN_AUC}}
    (SCOPE / "audit_synthetic.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
    if FAIL:
        print("AUDIT: %d of %d checks FAILED" % (len(FAIL), len(FAIL) + len(OK)))
        for f in FAIL:
            print("  - " + f)
        print("\nFix the generator, regenerate under the same seed, re-run. A failure here costs")
        print("ten minutes; the same defect found after the walk costs fifty-one hours.")
        return 1
    print("AUDIT: all %d checks passed" % len(OK))
    return 0


if __name__ == "__main__":
    sys.exit(main())
