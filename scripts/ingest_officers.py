#!/usr/bin/env python3
# Carried over from the first build (its scripts/ingest_officers.py, commit 4d6847a) with the changes
# listed in scripts/PROVENANCE.md. Reads and writes only through scripts/paths.py.
"""
Turn the raw officers pull into a tabular edge list.

Input : data/scope/officers.jsonl    (the pull over the 49,500-company sample)
Output: data/scope/officers.parquet  (one row per appointment, carrying resigned_on; the builders
        turn an open appointment into hasOfficer and a resigned one into hadOfficer)

IDENTITY: OFFICERS ARE KEYED ON companies-house person_number, NOT ON NAME + BIRTH YEAR.
Measured in the FIRST BUILD over the 169,194 appointments of its 50,350-company pull (2 Sep
2026); the figures below are that pull's and are re-measured on this build's pull:

    distinct person_number                          150,698
    person_numbers mapping to more than one name          0   (perfectly consistent)
    person_numbers appearing on more than one company 10,029
    most appointments held by one person_number         500

    distinct (name_norm, dob_year)                  151,444   (a missing year is its own value)
    (name_norm, dob_year) mapping to >1 person_number 3,510   <-- conflates distinct people

    (Re-measured 2 Sep 2026 on the completed 169,194-row file, treating a missing year as its
    own value. The earlier 151,539 / 3,457 were recorded on 27 Aug by a method not written
    down; the small difference is not explained and does not matter. Excluding rows with no
    birth year the conflation is 2,424 — the conclusion does not depend on the choice.)

That last line is why. Keying on name and birth year would merge 3,510 groups of genuinely
different people into single nodes, manufacturing high-degree directors that do not exist —
in the one typology, outlier directorships, where high degree IS the signal. The result would
be false positives that look exactly like the thing being detected.

⚠ CONSEQUENCE, and it needs stating in Methods §3.3. PSC persons and CH officers are in
SEPARATE identity spaces: PSC has no person_number, so PSC persons are keyed on
(name_norm, dob_year) as before. The same human appearing as both a PSC and an officer is
therefore two nodes. Linking them is an entity-resolution task in its own right, and
(name_norm, dob_year) is the available join — with the same caveat that it conflates. The
columns needed for that join are carried here so it can be done later without re-parsing.

Usage:
    python scripts/ingest_officers.py
    python scripts/ingest_officers.py --src data/scope/officers.jsonl --out data/scope/officers.parquet
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "cleaning"))
from paths import SCOPE, assert_not_shared                            # noqa: E402
from normalize import (normalize_person_name, normalize_company_name,  # noqa: E402
                       normalize_postcode)

SRC = SCOPE / "officers.jsonl"
OUT = SCOPE / "officers.parquet"

import console_utf8            # UTF-8 stdout/stderr on Windows; one definition, see that module
console_utf8.enable()

# officer_role values containing this are bodies corporate, not natural persons.
CORPORATE = "corporate"


def norm_line(*parts):
    """The officer's street line, normalised exactly as clean_companies.address_line1_norm is.

    ⚠ FIXED 7 Sep 2026. This took `premises` ALONE, and premises is usually the house number:
    over the 169,267 appointments of this build's pull, 30% of the resulting keys were a bare
    numeral ("85", "218", "26") and 33.5% were a single token, against 0.004% purely numeric on
    the company side. The docstring claimed the two agreed; they did not, and the consequence
    was not cosmetic. address_clusters() merges on TOKEN SUBSET, so the line "85" is a subset of
    every line in its postcode containing the token "85" -- an officer would have been merged
    into unrelated premises, silently, the moment step 7 minted Address nodes for `locatedAt`.

    The company side joins address lines 1 and 2 for the same reason (clean_companies.py: line 2
    carries the bridging tokens that let one building recorded two ways resolve to one node), so
    the officer side now joins premises, address_line_1 and address_line_2. Same normalisation,
    comparable input.
    """
    import re
    joined = " ".join(str(p or "") for p in parts)
    return " ".join(re.sub(r"[^A-Z0-9 ]", " ", joined.upper()).split())


def build_row(company_number, o):
    role = str(o.get("officer_role") or "")
    is_corp = CORPORATE in role
    raw = str(o.get("name") or "").strip()
    # Corporate officers are companies; natural persons use the person normaliser, which also
    # reorders "SURNAME, Forename" — the format Companies House returns.
    norm = normalize_company_name(raw) if is_corp else normalize_person_name(raw)
    dob = o.get("date_of_birth") or {}
    addr = o.get("address") or {}
    ident = o.get("identification") or {}
    return {
        "company_number": str(company_number),
        "officer_key": str(o.get("person_number") or "").strip(),
        "name_raw": raw,
        "name_norm": norm,
        "is_corporate": is_corp,
        "officer_role": role,
        "appointed_on": str(o.get("appointed_on") or ""),
        "resigned_on": str(o.get("resigned_on") or ""),
        "nationality": str(o.get("nationality") or ""),
        "country_of_residence": str(o.get("country_of_residence") or ""),
        "occupation": str(o.get("occupation") or ""),
        # Year only. Companies House suppresses the day and publishes month+year; we keep the
        # year so it is directly comparable with PSC dob_year, which is also year-only.
        "dob_year": dob.get("year"),
        "address_line1_norm": norm_line(addr.get("premises"), addr.get("address_line_1"),
                                        addr.get("address_line_2")),
        # The same canonical 'OUTWARD INWARD' form the company, PSC and ICIJ cleaners write, or
        # blank where no UK postcode parses -- graph_rules.address_key looks (line, postcode) up
        # EXACTLY, so an officer postcode in any other form can never resolve to a register
        # address. Until 8 Sep this was strip().upper(): 205 valid postcodes were left unspaced
        # or double-spaced and 2,300 non-UK strings kept raw where the company side holds blank.
        "postcode_norm": normalize_postcode(addr.get("postal_code")) or "",
        "locality": str(addr.get("locality") or ""),
        # Registration number for corporate officers, where given.
        "reg_number": str(ident.get("registration_number") or "").strip(),
    }


def main():
    global SRC, OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(SRC))
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    SRC, OUT = Path(a.src), Path(a.out)
    assert_not_shared(OUT)
    if not SRC.exists():
        sys.exit(f"{SRC} not found — run scripts/pull_officers.py first")

    rows, stats, roles = [], Counter(), Counter()
    with SRC.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            stats["companies"] += 1
            if rec.get("status") != "ok":
                stats[f"status_{rec.get('status')}"] += 1
                continue
            officers = rec.get("officers") or []
            if not officers:
                stats["companies_with_no_officers"] += 1
            for o in officers:
                row = build_row(rec["company_number"], o)
                if not row["officer_key"]:
                    stats["missing_person_number"] += 1
                if not row["name_norm"]:
                    stats["blank_normalised_name"] += 1
                roles[row["officer_role"]] += 1
                rows.append(row)

    df = pd.DataFrame(rows)
    df["dob_year"] = pd.to_numeric(df["dob_year"], errors="coerce").astype("Int64")
    for c in df.columns:
        if c not in ("dob_year", "is_corporate"):
            df[c] = df[c].fillna("").astype(str)
    df.to_parquet(OUT, index=False)

    print("=== officers ingest ===")
    print(f"Companies read           : {stats['companies']:,}")
    for k in sorted(k for k in stats if k.startswith("status_")):
        print(f"  ⚠ {k:<22} : {stats[k]:,}  (no officer data — these were NOT ingested)")
    print(f"  with no officers filed : {stats['companies_with_no_officers']:,}")
    print(f"Appointments (edges)     : {len(df):,}")
    print(f"Distinct officers        : {df.officer_key.nunique():,}")
    print(f"  corporate officers     : {df.is_corporate.sum():,}")
    print(f"  missing person_number  : {stats['missing_person_number']:,}")
    print(f"  blank normalised name  : {stats['blank_normalised_name']:,}")
    print(f"  with a birth year      : {df.dob_year.notna().sum():,}")
    print(f"  with a postcode        : {(df.postcode_norm != '').sum():,}")

    print("\nOfficer roles:")
    for r, c in roles.most_common(8):
        print(f"  {c:>8,}  {r}")

    # The outlier-directorships typology (FATF pattern 4) lives in this distribution.
    deg = df[df.officer_key != ""].groupby("officer_key").company_number.nunique()
    print("\nAppointments per officer (distinct companies) — the pattern-4 signal:")
    for t in (1, 2, 5, 10, 20, 50, 100):
        print(f"  holding >={t:>3} directorships : {(deg >= t).sum():>7,}")
    print(f"  maximum held by one officer  : {deg.max():>7,}")

    print(f"\nWritten: {OUT}")
    print("NOTE: officers are keyed on person_number; PSC persons are keyed on "
          "(name_norm, dob_year). Linking the two is a separate ER step — see the docstring.")


if __name__ == "__main__":
    main()
