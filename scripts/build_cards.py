#!/usr/bin/env python3
# New in this build (15 Sep 2026, plan step 10, layer 1). Reads and writes only through scripts/paths.py.
"""
The evidence cards for blind judging (docs/judging_protocol.md 3.1), one per pooled company.

WHAT THE JUDGE SEES, AND NOTHING ELSE. The protocol fixes the fields: the company's own filings
as of the 1 July 2026 basic-data file and the 13 July 2026 PSC file (officers as returned by the
Companies House API on 5-6 Sep 2026, so an appointment dated after 1 July is not an error), its beneficial owners with
natures of control and dates, each corporate owner's registered country and its own owners
where the register holds them, any PSC statement, its officers with roles, dates, nationality,
residence and occupation, its previous names, the registered address with the number of
companies that share it REGISTER-WIDE, and whether any Offshore Leaks party shares the premises.
Since the amendment of 16 Sep 2026 (protocol 9) each beneficial owner also carries the number of
companies it controls REGISTER-WIDE, on all filings and on current filings, computed by
`rules.control_counts` on the same key rule 3 counts on. Without it the first shape of verdict A,
a controller spread across implausibly many companies, could not be seen on a card at all, because
the card lists the owners of ONE company. It is shown as the number it is, like occupancy.
Same day: each PSC statement carries its notified and ceased dates, read for the pooled companies
from the raw PSC snapshot of 13 Jul 2026 (the processed statements table keeps text only and is
hash-guarded, so it is not touched), and cross-checked against that table statement by statement.
Without the dates a statement could not be placed against the owner rows it sits beside.
Same day, last: the 500 companies whose registeredAt edge is HELD OUT of the graph for the
link-prediction gate (draft 3.7.4) have no address edge for the rules to read, so the master table
records occupancy 0 for them and six pooled cards printed "0" at a real office. The card now fills
those from `rules.hub_occupancy`, the same register-wide clustering the graph was keyed from, and a
company with no address on file says so instead of printing 0.

WHAT THE CARD NEVER SHOWS (protocol 3.2): which arm ranked the company or at what rank, the
red-flag count or which rules fired, whether it is a plant or a twin, or occupancy expressed as
a flag rather than a number. This script therefore reads `judging_pool.parquet` (row, company)
and the snapshot tables, and NOTHING under out/rules, out/scores/judging_arm_map.parquet or
data/scope/answer_key.parquet. The occupancy shown is the register-wide count the hub rule
thresholds on, shown as the number it is.

PERSON NAMES ARE ON THE CARD. Section 3.8 of the draft allows real people to be processed and
never displayed: the cards live under out/, which is gitignored, and no name reaches the report.
The verdict sheet beside the cards carries only row, company, verdict and reason.

LONG ROSTERS. A formation agent's company can carry hundreds of appointments. Every officer and
owner is COUNTED on the card, and the listing shows the most recent 40 appointments and every
owner; a longer roster is itself evidence and is stated as a count, which is what the judge
needs from it.

Outputs, under out/judging/:
    cards.md              every card, in the pool's shuffled row order
    verdicts.csv          row, company, verdict (A/B/C), reason -- for the first pass
    repeat_verdicts.csv   the 20% repeat rows only, same columns -- for the second pass, with
                          the first sheet closed

A VERDICT SHEET THAT HOLDS VERDICTS IS NEVER OVERWRITTEN. The cards can be rebuilt at any time;
the sheets are the judge's work. A rebuild writes a sheet only if it is absent or still blank,
and otherwise checks that its rows are the pool's and leaves it alone. (16 Sep 2026: a rebuild
during judging reached the write with 13 verdicts on the sheet and was stopped only by the file
being open in another program.)

Usage:
    python scripts/build_cards.py
    python scripts/build_cards.py --self-test
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds

sys.path.insert(0, str(Path(__file__).resolve().parent))
import console_utf8                                                     # noqa: E402
console_utf8.enable()
from graph_rules import ch_number                                       # noqa: E402
from jurisdiction_map import resolve as resolve_jurisdiction            # noqa: E402
from paths import OUT, PROC, RAW, SCOPE, assert_not_shared              # noqa: E402
from rules import control_counts, controller_key, hub_occupancy         # noqa: E402

POOL = OUT / "scores" / "judging_pool.parquet"
PSC_SNAPSHOT = RAW / "companies_house/persons-with-significant-control-snapshot-2026-07-13.txt"
STATEMENT_KIND = b'"kind":"persons-with-significant-control-statement"'
SCORES = OUT / "scores" / "scores.json"
OUT_DIR = OUT / "judging"
MAX_OFFICERS_LISTED = 40

# Words that must not appear as a LABEL on any card: each names something protocol 3.2 hides.
FORBIDDEN_LABELS = ("rank", "red flag", "red-flag", "flag", "rule", "arm", "plant", "twin",
                    "synthetic", "owl2vec", "transe", "score", "detector", "typology")

COMPANY_COLS = ["company_number", "name_raw", "category", "status", "incorporation_date",
                "accounts_account_category", "sic_codes", "sic1", "sic2", "sic3", "sic4", "reg_address_care_of",
                "reg_address_pobox", "reg_address_address_line1", "reg_address_address_line2",
                "post_town", "reg_address_county", "postcode_raw", "country_of_origin",
                "accounts_last_made_up_date", "accounts_next_due_date",
                "conf_stmt_last_made_up_date", "conf_stmt_next_due_date"] + \
               ["previous_name_%d_%s" % (i, f) for i in range(1, 11) for f in ("company_name", "condate")]


# --------------------------------------------------------------------------- reads

def read_pool():
    pool = pd.read_parquet(POOL)
    pool["company"] = pool.company.astype(str)
    repeat = set(json.loads(SCORES.read_text(encoding="utf-8"))["layer1_pool"]["repeat_rows"])
    return pool, repeat


def read_companies(numbers):
    t = ds.dataset(PROC / "companies.parquet").to_table(
        filter=pc.field("company_number").isin(list(numbers)), columns=COMPANY_COLS)
    return t.to_pandas().set_index("company_number")


def read_psc(numbers):
    t = ds.dataset(PROC / "psc.parquet").to_table(filter=pc.field("company_number").isin(list(numbers)))
    return t.to_pandas()


def read_statements(numbers):
    """The pooled companies' PSC statements WITH their notified and ceased dates.

    The processed table `psc_statements.parquet` holds company and statement text only (the
    cleaner dropped the dates) and is not re-cleaned, so the dates are read from the
    raw snapshot the table was cleaned from: one streamed pass over the 12.8 GB file, keeping the
    statement records of the pooled companies. The result is then cross-checked against the
    processed table -- the same multiset of (company, statement) -- so that the card's statements
    are still the verified table's, now dated."""
    st = pd.read_parquet(PROC / "psc_statements.parquet")
    st = st[st.company_number.astype(str).isin(numbers)]
    wanted = {('"company_number":"%s"' % n).encode() for n in numbers}
    rows = []
    with open(PSC_SNAPSHOT, "rb") as fh:
        for line in fh:
            if STATEMENT_KIND not in line:
                continue
            head = line[:40]
            if not any(w in head for w in wanted):
                continue
            r = json.loads(line)
            d = r.get("data", {})
            if r.get("company_number") in numbers and "statement" in d.get("kind", ""):
                rows.append({"company_number": r["company_number"], "statement": d.get("statement", ""),
                             "notified_on": d.get("notified_on", ""), "ceased_on": d.get("ceased_on", "")})
    dated = pd.DataFrame(rows, columns=["company_number", "statement", "notified_on", "ceased_on"])
    a = sorted(zip(st.company_number.astype(str), st.statement.astype(str)))
    b = sorted(zip(dated.company_number, dated.statement))
    if a != b:
        raise SystemExit("PSC statements read from the raw snapshot (%d) do not match the processed table (%d) "
                         "for the pooled companies" % (len(b), len(a)))
    return dated.sort_values(["company_number", "notified_on"])


def read_officers(numbers):
    of = pd.read_parquet(SCOPE / "officers.parquet")
    return of[of.company_number.astype(str).isin(numbers)]


def read_premises(numbers):
    """Register-wide occupancy (the number the hub rule thresholds on) and the count of Offshore
    Leaks parties at the same premises, from the master table's paperwork and structure layers.
    Only these two columns are read: the master table also carries the rule outcomes.

    The master table takes occupancy from the rules run on the graph, and a company whose
    registeredAt edge was held out for the link-prediction gate has no address edge there, so it
    reads 0. Those are filled from the register-wide clustering itself (`rules.hub_occupancy`, one
    pass over the register, ~3 min), which is the map the graph's Address nodes were keyed from."""
    m = pd.read_parquet(SCOPE / "master.parquet",
                        columns=["company_number", "occupancy", "address_icij_neighbours"])
    m["company_number"] = m.company_number.astype(str)
    m = m[m.company_number.isin(numbers)].set_index("company_number")
    return fill_held_out(m, hub_occupancy(set(numbers)))


def fill_held_out(premises, register_occ):
    """Where the master table says 0 and the register says otherwise, the company's address edge
    was held out of the graph: print the register's count. Where both say 0 the company has no
    address on file, and the card says that. Pure, so the self-test can exercise it."""
    premises = premises.copy()
    filled = 0
    for n in premises.index:
        if int(premises.at[n, "occupancy"] or 0) == 0 and int(register_occ.get(n, 0) or 0) > 0:
            premises.at[n, "occupancy"] = int(register_occ[n])
            filled += 1
    premises.attrs["held_out_filled"] = filled
    return premises


def owner_key(o):
    """The controller key of one PSC row, as rule 3 counts it. `controller_key` formats the
    scalar dob_year exactly as `control_counts` formats the column (`astype(str)`: 1988.0, nan),
    and `read_control_counts` proves it by requiring every named owner to be found."""
    return controller_key(o.psc_type, o.name_norm, o.dob_year, o.reg_number, o.reg_country)


def read_control_counts(psc):
    """controller key -> (companies controlled register-wide on all filings, on current filings),
    for the owners of the pooled companies. Two passes over the whole PSC file (~3 min each) through
    `rules.control_counts`, the function whose result the graph builders stamp as controlCount and
    controlCountCurrent, so the card shows the same number the graph holds."""
    keys = {owner_key(o) for o in psc.itertuples()}
    _, all_filings = control_counts()
    _, current = control_counts(current_only=True)
    counts = {k: (int(all_filings.get(k, 0)), int(current.get(k, 0))) for k in keys if k in all_filings.index}
    named = psc[(psc.name_norm.fillna("").astype(str).str.strip() != "")
                | psc.reg_number.map(lambda v: ch_number(v) if isinstance(v, str) else None).notna()]
    unmatched = [owner_key(o) for o in named.itertuples() if owner_key(o) not in counts]
    if unmatched:
        raise SystemExit("%d named owners have no register-wide count, so the card's key and the rule's "
                         "key disagree: %s" % (len(unmatched), unmatched[:3]))
    return counts


# --------------------------------------------------------------------------- one card

def _s(v):
    """A field as the register wrote it, or an em-dash for blank."""
    if v is None or (isinstance(v, float) and pd.isna(v)) or str(v).strip() in ("", "nan", "None", "<NA>"):
        return "—"
    return str(v).strip()


def _address(c):
    parts = [c.get("reg_address_care_of"), c.get("reg_address_pobox"),
             c.get("reg_address_address_line1"), c.get("reg_address_address_line2"),
             c.get("post_town"), c.get("reg_address_county"), c.get("postcode_raw")]
    parts = [str(p).strip() for p in parts
             if p is not None and str(p).strip() not in ("", "nan", "None") and str(p).strip().upper() != "NOT AVAILABLE"]
    return ", ".join(parts) if parts else "—"


def _sic(c):
    """The SIC codes with the text Companies House files beside each ('49410 - Freight transport
    by road'), from the snapshot's own sic1..sic4 columns; the bare codes if the text is absent.
    Added 16 Sep 2026 so the judge can read what the company claims to do (protocol 9)."""
    texts = [str(c.get("sic%d" % i)).strip() for i in range(1, 5)
             if c.get("sic%d" % i) is not None and str(c.get("sic%d" % i)).strip() not in ("", "nan", "None")]
    return "; ".join(texts) if texts else _s(c.get("sic_codes"))


def _previous_names(c):
    out = []
    for i in range(1, 11):
        n = c.get("previous_name_%d_company_name" % i)
        if n is None or str(n).strip() in ("", "nan", "None"):
            continue
        out.append("%s (until %s)" % (n, _s(c.get("previous_name_%d_condate" % i))))
    return out


def _owner_line(o, counts):
    kind = _s(o.psc_type)
    natures = _s(o.natures_of_control).replace(";", "; ")
    if kind == "individual":
        who = "%s — %s, resident %s, born %s" % (
            _s(o.name_raw), _s(o.nationality), _s(o.country_of_residence),
            _s(int(o.dob_year)) if pd.notna(o.dob_year) else "—")
    else:
        who = "%s — %s, registered in %s, no. %s" % (
            _s(o.name_raw), kind, _s(o.reg_country), _s(o.reg_number))
    when = "notified %s" % _s(o.notified_on)
    ceased = _s(o.ceased_on)
    if ceased != "—":
        when += ", CEASED %s" % ceased
    n = counts.get(owner_key(o))
    spread = ("controls %s register-wide, %s on current filings" % (
        "1 company" if n[0] == 1 else f"{n[0]:,} companies", f"{n[1]:,}")) if n else "controls — (no key)"
    return "- %s · %s · %s · %s" % (who, natures, when, spread)


def _statement_line(x):
    """'no-individual-or-entity-with-signficant-control (notified 2018-07-18)' or, if ceased,
    '... (notified 2016-04-06, CEASED 2017-11-09)'. A statement still in force has no ceased date."""
    when = "notified %s" % _s(getattr(x, "notified_on", None))
    ceased = _s(getattr(x, "ceased_on", None))
    if ceased != "—":
        when += ", CEASED %s" % ceased
    return "%s (%s)" % (_s(x.statement), when)


def _officer_line(f):
    who = _s(f.name_raw)
    if bool(f.is_corporate):
        who += " (corporate)"
    detail = ", ".join(x for x in (_s(f.nationality), _s(f.country_of_residence), _s(f.occupation),
                                  ("born %s" % int(f.dob_year)) if pd.notna(f.dob_year) else "")
                       if x and x != "—")
    when = "appointed %s" % _s(f.appointed_on)
    if _s(f.resigned_on) != "—":
        when += ", resigned %s" % _s(f.resigned_on)
    return "- %s · %s · %s%s" % (who, _s(f.officer_role), when, (" · " + detail) if detail else "")


def card(row, number, co, psc, owners_of_owner, statements, officers, premises, counts):
    c = co.loc[number].to_dict() if number in co.index else {}
    lines = ["## Card %d — %s (%s)" % (row, _s(c.get("name_raw")), number), ""]
    lines.append("**Status** %s · **Type** %s · **Incorporated** %s · **Jurisdiction of origin** %s" % (
        _s(c.get("status")), _s(c.get("category")), _s(c.get("incorporation_date")),
        _s(c.get("country_of_origin"))))
    lines.append("**Accounts** %s (last made up %s, next due %s) · **Confirmation statement** last %s, next due %s" % (
        _s(c.get("accounts_account_category")), _s(c.get("accounts_last_made_up_date")),
        _s(c.get("accounts_next_due_date")), _s(c.get("conf_stmt_last_made_up_date")),
        _s(c.get("conf_stmt_next_due_date"))))
    lines.append("**SIC** %s" % _sic(c))
    prev = _previous_names(c)
    lines.append("**Previous names** %s" % ("; ".join(prev) if prev else "none"))
    occ = premises.occupancy.get(number) if number in premises.index else None
    icij = premises.address_icij_neighbours.get(number) if number in premises.index else None
    address = _address(c)
    lines.append("**Registered address** %s" % ("no address on file" if address == "—" else address))
    lines.append("**Companies registered at this address, register-wide** %s" % (
        "—" if occ is None or pd.isna(occ) or (int(occ) == 0 and address == "—") else f"{int(occ):,}"))
    lines.append("**Offshore Leaks party at the same premises** %s" % (
        "—" if icij is None or pd.isna(icij) else ("yes, %d" % int(icij) if int(icij) else "no")))
    lines.append("")

    own = psc[psc.company_number == number].sort_values(["ceased_on", "notified_on"], na_position="first")
    current = own[own.ceased_on.isna() | (own.ceased_on.astype(str).str.strip() == "")]
    lines.append("**Beneficial owners (PSC register)** %d on file, %d current" % (len(own), len(current)))
    for o in own.itertuples():
        lines.append(_owner_line(o, counts))
        key = uk_owner_key(o.psc_type, o.reg_number, getattr(o, "reg_country", None))
        if key and key in owners_of_owner:
            sub = owners_of_owner[key]
            lines.append("    - its own owners on the register (%d): %s" % (
                len(sub), "; ".join("%s [%s]%s" % (_s(s.name_raw), _s(s.psc_type),
                                                   " ceased" if _s(s.ceased_on) != "—" else "")
                                    for s in sub.itertuples())))
    st = statements[statements.company_number == number]
    lines.append("**PSC statement filed** %s" % ("; ".join(_statement_line(x) for x in st.itertuples()) if len(st) else "none"))
    lines.append("")

    off = officers[officers.company_number == number].copy()
    resigned = off[off.resigned_on.astype(str).str.strip().replace("nan", "") != ""]
    lines.append("**Officers** %d on file, %d current, %d resigned, %d corporate" % (
        len(off), len(off) - len(resigned), len(resigned), int(off.is_corporate.fillna(False).astype(bool).sum())))
    off = off.sort_values("appointed_on", ascending=False, na_position="last")
    for f in off.head(MAX_OFFICERS_LISTED).itertuples():
        lines.append(_officer_line(f))
    if len(off) > MAX_OFFICERS_LISTED:
        lines.append("- … and %d more appointments not listed; the counts above cover all of them" % (
            len(off) - MAX_OFFICERS_LISTED))
    lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------------- build

def uk_owner_key(psc_type, reg_number, reg_country):
    """The Companies House number of a CORPORATE owner, or None where it must not be resolved.

    ⚠ A REGISTRATION NUMBER IS NOT A COMPANIES HOUSE NUMBER UNLESS THE OWNER IS UK-REGISTERED
    (fixed 18 Sep 2026). `ch_number` accepts any value matching the CH pattern, so a FOREIGN
    number collides with an unrelated UK company and the card then prints that company's owners
    as evidence. This is the same collision §3.1.6 measured when it refused identifier matching
    for the ICIJ layer: the register holds 5.7 M of the 100 M possible eight-digit numbers, so a
    random one matches a real company about 5.7% of the time.

    Measured on the judged pool: 216 corporate owners resolved to a UK number and four were not
    UK-registered -- Welltower Inc (United States, 6620888) printed the owners of UK company
    06620888 on card 156, and Brookfield Corporation (Canada) and Promontoria Holding 353 B.V.
    (Netherlands) did the same. The verdicts on those cards were unaffected.

    Resolved when the owner's registered country is a UK jurisdiction, or when the number is an
    Overseas Entities number, which IS a Companies House identifier whatever the country of
    registration -- Jersey's OE005875 on card 180 is a correct match. A blank country is unknown
    and is not resolved: showing a judge the filings of the wrong company is worse than none.

    ONE DEFINITION, used by both the loader below and the card writer, so the two cannot drift.
    """
    if _s(psc_type) == "individual":
        return None
    key = ch_number(reg_number) if isinstance(reg_number, str) else None
    if not key:
        return None
    if key.upper().startswith("OE"):
        return key
    country = "" if reg_country is None else str(reg_country).strip()
    if country and resolve_jurisdiction(country).kind == "UK":
        return key
    return None


def owners_of_corporate_owners(psc):
    """For each UK-registered corporate owner, that company's own PSC rows, so the judge can see
    one level up without leaving the snapshot. `uk_owner_key` decides what may be resolved."""
    keys = {uk_owner_key(r.psc_type, r.reg_number, getattr(r, "reg_country", None))
            for r in psc.itertuples()}
    keys.discard(None)
    if not keys:
        return {}
    up = read_psc(keys)
    return {k: g for k, g in up.groupby("company_number")}


def forbidden_labels_present(text):
    """Labels are the bold field names; a company or person name may contain any word."""
    labels = [ln for ln in text.splitlines() if ln.startswith("**")]
    hits = []
    for ln in labels:
        label = ln.split("**")[1].lower()
        for w in FORBIDDEN_LABELS:
            if w in label:
                hits.append((w, ln[:60]))
    return hits


def build():
    out = assert_not_shared(OUT_DIR)
    out.mkdir(parents=True, exist_ok=True)
    pool, repeat = read_pool()
    numbers = set(pool.company)
    co = read_companies(numbers)
    psc = read_psc(numbers)
    statements = read_statements(numbers)
    officers = read_officers(numbers)
    premises = read_premises(numbers)
    up = owners_of_corporate_owners(psc)
    counts = read_control_counts(psc)
    print("pool %d companies; companies table %d, PSC rows %d, statements %d, officer rows %d, "
          "corporate owners resolved one level up %d, owners with a register-wide control count %d, "
          "held-out address edges filled from the register %d"
          % (len(pool), len(co), len(psc), len(statements), len(officers), len(up), len(counts),
             premises.attrs.get("held_out_filled", 0)))
    missing = sorted(numbers - set(co.index))
    if missing:
        raise SystemExit("%d pooled companies are not in the companies table: %s" % (len(missing), missing[:5]))

    cards = [card(r.row, r.company, co, psc, up, statements, officers, premises, counts)
             for r in pool.sort_values("row").itertuples()]
    text = ("# Evidence cards for blind judging — %d companies\n\n"
            "Judge each card on this evidence only (docs/judging_protocol.md 3). Verdict A: structure "
            "consistent with concealment. B: ordinary. C: cannot tell. One line of reason each, in "
            "verdicts.csv. Do not look a company up on the live register, do not compute a rule, do not "
            "open the arm map or the answer key.\n\n---\n\n" % len(pool)) + "\n---\n\n".join(cards)
    hits = forbidden_labels_present(text)
    if hits:
        raise SystemExit("a card carries a label the protocol hides: %s" % hits[:3])
    (out / "cards.md").write_text(text, encoding="utf-8")

    sheet = pool.sort_values("row")[["row", "company"]].assign(verdict="", reason="")
    wrote = []
    for name, frame in (("verdicts.csv", sheet), ("repeat_verdicts.csv", sheet[sheet.row.isin(repeat)])):
        path = out / name
        judged = sheet_judged(path)
        if judged:
            existing = pd.read_csv(path, dtype=str).fillna("")
            if list(existing.row.astype(int)) != list(frame.row) or list(existing.company) != list(frame.company):
                raise SystemExit("%s holds %d verdicts but its rows are not the pool's; not touched, not rebuilt" % (name, judged))
            print("%s holds %d verdicts: left as it is" % (name, judged))
            continue
        frame.to_csv(path, index=False)
        wrote.append(name)
    print("wrote %s (%d cards, %.1f MB)%s" % (out / "cards.md", len(cards), len(text) / 1e6,
                                             (", " + ", ".join(wrote)) if wrote else ""))
    return 0


def sheet_judged(path):
    """How many rows of a verdict sheet carry a verdict; 0 if the sheet is absent or blank."""
    if not Path(path).exists():
        return 0
    v = pd.read_csv(path, dtype=str).fillna("")
    return int((v.verdict.astype(str).str.strip() != "").sum()) if "verdict" in v.columns else 0


# --------------------------------------------------------------------------- self-test

def self_test():
    ok, fail = [], []

    def check(name, cond, note=""):
        (ok if cond else fail).append(name)
        print("  %-4s %s%s" % ("ok" if cond else "FAIL", name, ("   " + note) if note else ""))

    print("build_cards.py self-test\n")
    co = pd.DataFrame([{"company_number": "00000001", "name_raw": "TEST RULE LTD", "category": "Private Limited Company",
                        "status": "Active", "incorporation_date": "01/01/2020", "accounts_account_category": "DORMANT",
                        "sic_codes": "99999", "sic1": "99999 - Test activity", "sic2": None,
                        "reg_address_address_line1": "1 HIGH ST", "post_town": "LONDON",
                        "postcode_raw": "N1 1AA", "previous_name_1_company_name": "OLD NAME LTD",
                        "previous_name_1_condate": "02/02/2021"}]).set_index("company_number")
    psc = pd.DataFrame([{"company_number": "00000001", "psc_type": "corporate", "name_raw": "HOLDCO LIMITED",
                         "name_norm": "holdco", "natures_of_control": "ownership-of-shares-75-to-100-percent", "reg_number": "00000002",
                         "reg_country": "England", "nationality": None, "country_of_residence": None,
                         "dob_year": float("nan"), "notified_on": "2020-01-01", "ceased_on": None},
                        {"company_number": "00000001", "psc_type": "individual", "name_raw": "Jane Plant",
                         "name_norm": "jane plant", "natures_of_control": "voting-rights-25-to-50-percent", "reg_number": None,
                         "reg_country": None, "nationality": "British", "country_of_residence": "England",
                         "dob_year": 1970.0, "notified_on": "2020-01-01", "ceased_on": "2021-01-01"}])
    up = {"00000002": pd.DataFrame([{"name_raw": "Top Owner", "psc_type": "individual", "ceased_on": None}])}
    st = pd.DataFrame([{"company_number": "00000001", "statement": "psc-exists-but-not-identified",
                        "notified_on": "2016-06-30", "ceased_on": "2017-11-09"},
                       {"company_number": "00000001", "statement": "no-individual-or-entity-with-signficant-control",
                        "notified_on": "2017-11-09", "ceased_on": ""}])
    off = pd.DataFrame([{"company_number": "00000001", "name_raw": "TWIN, Rank", "is_corporate": False,
                         "officer_role": "director", "appointed_on": "2020-01-0%d" % (i % 9 + 1), "resigned_on": "",
                         "nationality": "British", "country_of_residence": "England", "occupation": "Director",
                         "dob_year": 1980} for i in range(45)])
    prem = pd.DataFrame([{"company_number": "00000001", "occupancy": 1234, "address_icij_neighbours": 2}]).set_index("company_number")
    counts = {owner_key(o): n for o, n in zip(psc.itertuples(), [(2220, 2133), (1, 0)])}
    text = card(7, "00000001", co, psc, up, st, off, prem, counts)
    check("the card carries the company, its address and the register-wide count",
          "TEST RULE LTD" in text and "1 HIGH ST" in text and "1,234" in text)
    check("occupancy is a number, never a flag", "Companies registered at this address, register-wide** 1,234" in text)
    check("the corporate owner's own owners are shown one level up", "Top Owner" in text)
    check("a ceased owner is marked CEASED", "CEASED 2021-01-01" in text)
    check("the Offshore Leaks contact is shown as yes with a count", "yes, 2" in text)
    check("a long roster is counted in full and listed to the cap",
          "45 on file" in text and "and 5 more appointments" in text)
    check("previous names are listed with their end date", "OLD NAME LTD (until 02/02/2021)" in text)
    check("the SIC code is shown with the text the register files beside it", "**SIC** 99999 - Test activity" in text)
    held = pd.DataFrame([{"company_number": "00000001", "occupancy": 0, "address_icij_neighbours": 0},
                         {"company_number": "00000002", "occupancy": 0, "address_icij_neighbours": 0},
                         {"company_number": "00000003", "occupancy": 45, "address_icij_neighbours": 0}]).set_index("company_number")
    filled = fill_held_out(held, {"00000001": 48, "00000002": 0, "00000003": 44})
    check("a held-out address edge takes the register's count; a real 0 and a graph count are left alone",
          int(filled.at["00000001", "occupancy"]) == 48 and int(filled.at["00000002", "occupancy"]) == 0
          and int(filled.at["00000003", "occupancy"]) == 45 and filled.attrs["held_out_filled"] == 1)
    noaddr = co.copy(); noaddr.loc["00000001", ["reg_address_address_line1", "post_town", "postcode_raw"]] = None
    text_na = card(7, "00000001", noaddr, psc, up, st, off, held, counts)
    na2 = co.copy(); na2.loc["00000001", "reg_address_address_line1"] = "NOT AVAILABLE"
    na2.loc["00000001", ["post_town", "postcode_raw"]] = None
    check("the register's 'NOT AVAILABLE' placeholder is no address on file",
          "**Registered address** no address on file" in card(7, "00000001", na2, psc, up, st, off, held, counts))
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        blank = Path(tmp) / "verdicts.csv"; judged = Path(tmp) / "judged.csv"
        pd.DataFrame({"row": [1, 2], "company": ["1", "2"], "verdict": ["", ""], "reason": ["", ""]}).to_csv(blank, index=False)
        pd.DataFrame({"row": [1, 2], "company": ["1", "2"], "verdict": ["A", ""], "reason": ["x", ""]}).to_csv(judged, index=False)
        check("a blank sheet counts 0 verdicts and an absent one 0; a judged sheet counts its verdicts",
              sheet_judged(blank) == 0 and sheet_judged(Path(tmp) / "none.csv") == 0 and sheet_judged(judged) == 1)
    check("a company with no address on file says so and prints no count",
          "**Registered address** no address on file" in text_na
          and "register-wide** —" in text_na)
    check("each PSC statement carries its notified date, and its ceased date when it has one",
          "psc-exists-but-not-identified (notified 2016-06-30, CEASED 2017-11-09)" in text
          and "no-individual-or-entity-with-signficant-control (notified 2017-11-09)" in text)
    check("each owner carries its register-wide control count on both readings, as a number",
          "controls 2,220 companies register-wide, 2,133 on current filings" in text
          and "controls 1 company register-wide, 0 on current filings" in text)
    check("an owner without a count is shown as unkeyed, not as zero",
          "controls — (no key)" in card(7, "00000001", co, psc, up, st, off, prem, {}))
    check("no hidden quantity is a label, even when names contain the words",
          not forbidden_labels_present(text), str(forbidden_labels_present(text))[:80])
    planted = text + "\n**Red flags** 3\n"
    check("a planted forbidden label is caught", bool(forbidden_labels_present(planted)))
    print("\n%d/%d passed" % (len(ok), len(ok) + len(fail)))
    return 1 if fail else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    return self_test() if args.self_test else build()


if __name__ == "__main__":
    sys.exit(main())
