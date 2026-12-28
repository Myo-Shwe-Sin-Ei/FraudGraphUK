# Carried over from the first build (its scripts/cleaning/clean_psc.py, commit 0f667b3) with the changes
# listed in scripts/PROVENANCE.md. Reads and writes only through scripts/paths.py.
"""
Clean the PSC (Persons with Significant Control) snapshot into the beneficial-ownership table.

Input : <RAW>/companies_house/persons-with-significant-control-snapshot-2026-07-13.txt (JSONL, 12 GB)
Output: <PROC>/psc.parquet             (one row per real PSC = one ownership edge)
        <PROC>/psc_statements.parquet  (PSC *statements*, e.g. "no PSC identified")
        (paths.py: this build's data/processed)

Streams line-by-line (memory-safe). Splits corporate/individual/legal-person/super-secure via
`kind`; extracts ownership band, normalised name, postcode, and — for corporate PSCs — the
registration_number that links a PSC back to a Company node (enables ownership chains / cycles).

Statement records (kind contains "statement") are NOT ownership edges — they are a company's
declaration about its PSC status. They are routed to psc_statements.parquet because
"no-individual-or-entity-with-signficant-control" and similar are a direct FATF
"no human beneficial owner" red flag. Exemptions and the totals line are skipped.

⚠ NOTE THE SPELLING: "signficant", not "significant". That is Companies House's own typo in
the source enum, and the value is passed through unchanged rather than corrected, so the
parquet matches the register. Verified 30 Aug across all 21 distinct statement values: TWO
carry the typo and NONE uses the correct spelling, so a search for "significant-control" in
the statement column returns nothing at all.
    no-individual-or-entity-with-signficant-control              619,576 rows
    no-individual-or-entity-with-signficant-control-partnership    2,525 rows
                                                                 -------
                                                                 622,101
Quote 619,576 for the headline FATF red flag; the partnership variant is a separate
declaration and is usually counted separately.

Ethics (proposal): PSC individual data is a public register but is handled for aggregate
reporting only; date of birth is kept to YEAR only (matching the register's own suppression)
and used to key PSC persons (name + birth year) and asserted as `birthYear` in both representations.
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from normalize import normalize_company_name, normalize_person_name, normalize_postcode  # noqa: E402
from paths import RAW, PROC, assert_not_shared                                            # noqa: E402

SRC = RAW / "companies_house/persons-with-significant-control-snapshot-2026-07-13.txt"
OUT = PROC / "psc.parquet"
OUT_STMT = PROC / "psc_statements.parquet"
BATCH = 200_000

_BAND = re.compile(r"(\d+)-to-(\d+)-percent")
COLS = ["company_number", "psc_type", "is_beneficial_owner", "name_raw", "name_norm",
        "natures_of_control", "ownership_band", "postcode_norm", "reg_number",
        "reg_country", "nationality", "country_of_residence", "dob_year",
        "notified_on", "ceased_on"]

# PIN THE OUTPUT SCHEMA EXPLICITLY. pa.Table.from_pandas() infers types PER BATCH: a batch in
# which every dob_year is missing gets typed `double`, while one with no missing values gets
# typed `int64`. The ParquetWriter is created from the first batch and rejects the mismatch --
# partway through a 12 GB stream, after millions of rows. Pinning locks both types and column
# order so every batch is written identically. (clean_companies.py hit exactly this and was
# fixed the same way; the difference is only which column flips.)
SCHEMA = pa.schema([
    (c, pa.bool_() if c == "is_beneficial_owner"
        else pa.int64() if c == "dob_year"
        else pa.string())
    for c in COLS])
STMT_SCHEMA = pa.schema([("company_number", pa.string()), ("statement", pa.string())])


def ownership_band(noc):
    best, band = 0, ""
    for n in noc:
        m = _BAND.search(n)
        if m and int(m.group(2)) > best:
            best, band = int(m.group(2)), f"{m.group(1)}-{m.group(2)}"
    return band


def build_row(r):
    d = r.get("data", {})
    kind = d.get("kind", "")
    ptype = ("individual" if "individual" in kind else
             "corporate" if "corporate" in kind else
             "legal-person" if "legal-person" in kind else
             "super-secure" if "super-secure" in kind else "other")
    if ptype == "individual":
        ne = d.get("name_elements") or {}
        raw = " ".join(x for x in (ne.get("forename"), ne.get("middle_name"),
                                   ne.get("surname")) if x) or d.get("name", "")
        norm = normalize_person_name(raw)
    else:
        raw = d.get("name", "") or ""
        norm = normalize_company_name(raw)

    ident = d.get("identification") or {}
    addr = d.get("address") or {}
    noc = [x for x in (d.get("natures_of_control") or []) if isinstance(x, str)]
    dob = d.get("date_of_birth") or {}
    return {
        "company_number": r.get("company_number", ""),
        "psc_type": ptype,
        "is_beneficial_owner": "beneficial-owner" in kind,
        "name_raw": raw,
        "name_norm": norm,
        "natures_of_control": ";".join(noc),
        "ownership_band": ownership_band(noc),
        "postcode_norm": normalize_postcode(addr.get("postal_code", "")) or "",
        "reg_number": ident.get("registration_number", "") or "",
        "reg_country": ident.get("country_registered", "") or "",
        "nationality": d.get("nationality", "") or "",
        "country_of_residence": d.get("country_of_residence", "") or "",
        "dob_year": dob.get("year"),
        "notified_on": d.get("notified_on", "") or "",
        "ceased_on": d.get("ceased_on", "") or "",
    }


def to_table(rows):
    df = pd.DataFrame(rows, columns=COLS)
    # Nullable Int64 -> int64 on disk, which is the right type for a year and what any
    # non-pandas reader (arrow, the Neo4j loader) will see. pandas still returns float64
    # from a default read_parquet; read with dtype_backend="numpy_nullable" to get Int64 back.
    df["dob_year"] = pd.to_numeric(df["dob_year"], errors="coerce").astype("Int64")
    df["is_beneficial_owner"] = df["is_beneficial_owner"].astype(bool)
    for c in COLS:
        if c not in ("dob_year", "is_beneficial_owner"):
            df[c] = df[c].fillna("").astype(str)
    return pa.Table.from_pandas(df, schema=SCHEMA, preserve_index=False)


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    assert_not_shared(OUT)
    stats, types, bands, stmts = Counter(), Counter(), Counter(), Counter()
    writer, batch = None, []
    swriter, sbatch = None, []

    def flush():
        nonlocal writer, batch
        if batch:
            if writer is None:
                writer = pq.ParquetWriter(OUT, SCHEMA)
            writer.write_table(to_table(batch))
            batch = []

    def flush_stmt():
        nonlocal swriter, sbatch
        if sbatch:
            table = pa.Table.from_pandas(
                pd.DataFrame(sbatch, columns=["company_number", "statement"]).astype(str),
                schema=STMT_SCHEMA, preserve_index=False)
            if swriter is None:
                swriter = pq.ParquetWriter(OUT_STMT, STMT_SCHEMA)
            swriter.write_table(table)
            sbatch = []

    with open(SRC, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                stats["parse_fail"] += 1
                continue
            d = r.get("data", {})
            kind = d.get("kind", "")

            if "statement" in kind:                              # PSC statement, not an edge
                stmt = d.get("statement", "")
                stmts[stmt] += 1
                stats["statements"] += 1
                sbatch.append({"company_number": r.get("company_number", ""),
                               "statement": stmt})
                if len(sbatch) >= BATCH:
                    flush_stmt()
                continue
            if "exemption" in kind or kind.startswith("totals"):  # not ownership data
                stats["skipped"] += 1
                continue

            row = build_row(r)                                    # real PSC = ownership edge
            stats["rows"] += 1
            types[row["psc_type"]] += 1
            bands[row["ownership_band"] or "(none)"] += 1
            if row["reg_number"]:
                stats["has_reg_number"] += 1
                stats["reg_number_" + row["psc_type"]] += 1
            if row["postcode_norm"]:
                stats["has_postcode"] += 1
            if not row["name_norm"]:
                stats["blank_name"] += 1
                stats["blank_name_" + row["psc_type"]] += 1
            batch.append(row)
            if len(batch) >= BATCH:
                flush()
                if stats["rows"] % 1_000_000 == 0:
                    print(f"  ...{stats['rows']:,} PSC edges")
    flush()
    flush_stmt()
    if writer:
        writer.close()
    if swriter:
        swriter.close()

    n = stats["rows"]
    print("\n=== PSC data-quality report ===")
    print(f"Real PSC edges          : {n:,}")
    print(f"PSC statements (separate): {stats['statements']:,}")
    print(f"Exemptions/totals skipped: {stats['skipped']:,}")
    print(f"Parse failures          : {stats['parse_fail']:,}")
    # Not "super-secure only": measured 2 Sep 2026 as 534 super-secure (suppressed by design),
    # 27 individual and 11 corporate. Report the split rather than assert it.
    blank_by_type = ", ".join(f"{stats[k]:,} {k[len('blank_name_'):]}"
                              for k in sorted(stats) if k.startswith("blank_name_"))
    print(f"Blank normalised names  : {stats['blank_name']:,}"
          + (f" ({blank_by_type})" if blank_by_type else ""))
    # The label used to say "corporate" while the counter counted every type. Measured 7 Sep
    # 2026 they are the same set -- all 991,748 rows carrying a registration number are corporate
    # -- but the split is printed rather than assumed, so a future snapshot in which an individual
    # carries one is visible instead of being folded silently into a corporate figure.
    by_type = ", ".join(f"{stats[k]:,} {k[len('reg_number_'):]}"
                        for k in sorted(stats) if k.startswith("reg_number_"))
    print(f"PSCs carrying a registration number: {stats['has_reg_number']:,} "
          f"({by_type}) -> candidate company->company ownership edges")
    print(f"Has valid postcode      : {stats['has_postcode']:,} "
          f"({100*stats['has_postcode']/n:.1f}%)")
    print("\nBy PSC type (ownership edges):")
    for t, c in types.most_common():
        print(f"  {c:>9,}  {t}")
    print("\nOwnership bands:")
    for b, c in bands.most_common():
        print(f"  {c:>9,}  {b}")
    print("\nTop PSC statements (-> concealment signal):")
    for s, c in stmts.most_common(5):
        print(f"  {c:>9,}  {s}")
    print(f"\nWritten: {OUT}")
    print(f"Written: {OUT_STMT}")


if __name__ == "__main__":
    main()
