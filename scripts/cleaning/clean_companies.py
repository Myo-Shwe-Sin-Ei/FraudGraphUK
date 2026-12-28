# Carried over from the first build (its scripts/cleaning/clean_companies.py, commit 0f667b3) with the changes
# listed in scripts/PROVENANCE.md. Reads and writes only through scripts/paths.py.
"""
Clean Companies House Basic Company Data into the Company node table.

Input : <RAW>/companies_house/BasicCompanyDataAsOneFile-2026-07-01.csv  (~5M rows)
Output: <PROC>/companies.parquet          (paths.py: this build's data/processed)

Reads in chunks (memory-safe), normalises names, extracts UK postcodes (vectorised) and
SIC codes, and streams to parquet. Accumulates a data-quality report (Methods §3.1).
"""
import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from normalize import normalize_company_name          # noqa: E402
from paths import RAW, PROC, assert_not_shared        # noqa: E402

CSV = RAW / "companies_house/BasicCompanyDataAsOneFile-2026-07-01.csv"
OUT = PROC / "companies.parquet"
CHUNK = 200_000

KEEP = {
    "CompanyName": "name_raw",
    "CompanyNumber": "company_number",
    "CompanyCategory": "category",
    "CompanyStatus": "status",
    "CountryOfOrigin": "country_of_origin",
    "IncorporationDate": "incorporation_date",
    "DissolutionDate": "dissolution_date",
    "RegAddress.PostTown": "post_town",
    "RegAddress.Country": "reg_country",
    "RegAddress.PostCode": "postcode_raw",
    "SICCode.SicText_1": "sic1", "SICCode.SicText_2": "sic2",
    "SICCode.SicText_3": "sic3", "SICCode.SicText_4": "sic4",
}
_PC = re.compile(r"([A-Z]{1,2}[0-9][A-Z0-9]?)\s*([0-9][A-Z]{2})")


def snake(col):
    """RegAddress.AddressLine1 -> reg_address_address_line1, for columns outside KEEP."""
    s = col.replace(".", "_")
    s = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", s)
    return re.sub(r"__+", "_", s).lower().strip("_")


def process_chunk(df):
    df.columns = [c.strip() for c in df.columns]           # header has stray spaces
    # KEEP ALL SOURCE COLUMNS. Cleaning normalises values and ADDS derived columns; it never
    # discards fields. Dropping RegAddress.AddressLine1, BusinessRegistrationNumber and
    # PreviousName_* previously cost an entity-resolution join key, address identity, and a
    # shell-company signal — each discovered only weeks later.
    df = df.rename(columns=KEEP)
    df = df.rename(columns={c: snake(c) for c in df.columns if c not in KEEP.values()})

    df["company_number"] = df["company_number"].astype(str).str.strip()
    df["name_raw"] = df["name_raw"].fillna("").str.strip()
    df["name_norm"] = df["name_raw"].map(normalize_company_name)

    # postcode: vectorised extract + canonical format
    pc = df["postcode_raw"].fillna("").str.upper().str.extract(_PC)
    df["postcode_norm"] = (pc[0] + " " + pc[1]).where(pc[0].notna())

    # incorporation year (dates are dd/mm/yyyy)
    df["incorporation_year"] = (
        df["incorporation_date"].fillna("").str.extract(r"(\d{4})$")[0]
    )

    # SIC codes: leading digits of each SicText_n, joined
    sic_cols = [c for c in ["sic1", "sic2", "sic3", "sic4"] if c in df.columns]
    codes = pd.DataFrame({c: df[c].fillna("").str.extract(r"^(\d+)")[0] for c in sic_cols})
    df["sic_codes"] = codes.apply(lambda r: ";".join([x for x in r if pd.notna(x)]), axis=1)

    # Normalised full address line, for address identity (a postcode is not an address:
    # 160 postcodes hold >1,000 companies each, and one holds 88,424).
    #
    # ⚠ BOTH LINES, and until 2 Sep 2026 only line 1 was used. `l2` was fetched and silently
    # discarded, despite the comment above saying "full". Line 2 is populated on 3,410,613 of
    # 5,734,779 companies (59.5%), and dropping it does not merely lose detail -- it removes the
    # BRIDGING TOKENS that let address_clusters() recognise one building recorded two ways.
    #
    # At CR0 2RF, "STONEMEAD HOUSE" (2,111 companies) and "95 LONDON ROAD" (444) are the same
    # premises, share NO tokens, and could never merge under subset matching. With line 2 both
    # become supersets of a common form and the building resolves to one node.
    #
    # Measured register-wide: line variants merged 279,131 -> 402,494; distinct address nodes
    # 2,390,612 -> 2,365,900 (-24,712); largest cluster 436 -> 466, so no runaway over-merging;
    # clustering cost 134s -> 140s. Address identity is load-bearing here -- the shared-address
    # typology, the ICIJ cross-layer keying and the Global Witness prevalence comparison all rest
    # on it -- so this is a correctness fix, not a refinement.
    #
    # The column keeps the name address_line1_norm: it is referenced by graph_rules.py and
    # by both graph builders, and renaming it would be a wide change for no gain.
    l1 = df.get("reg_address_address_line1", pd.Series("", index=df.index)).fillna("")
    l2 = df.get("reg_address_address_line2", pd.Series("", index=df.index)).fillna("")
    df["address_line1_norm"] = ((l1 + " " + l2).str.upper()
                                  .str.replace(r"[^A-Z0-9 ]", " ", regex=True)
                                  .str.split().str.join(" "))
    df["address_key"] = df["address_line1_norm"] + "|" + df["postcode_norm"].fillna("")

    # Former names, semicolon-separated: a renaming signal in its own right, and one of the
    # non-structural fields the injector samples from real neighbours.
    prev = [c for c in df.columns if c.startswith("previous_name") and c.endswith("company_name")]
    if prev:
        df["previous_names"] = (df[prev].fillna("")
                                .apply(lambda r: ";".join(x.strip() for x in r if x.strip()),
                                       axis=1))

    # Lead with the canonical columns so the file stays readable; keep everything else after.
    lead = ["company_number", "name_raw", "name_norm", "category", "status",
            "country_of_origin", "incorporation_date", "incorporation_year",
            "dissolution_date", "post_town", "reg_country", "postcode_raw",
            "postcode_norm", "sic_codes", "address_line1_norm", "address_key",
            "previous_names"]
    lead = [c for c in lead if c in df.columns]
    return df[lead + [c for c in df.columns if c not in lead]]


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    assert_not_shared(OUT)
    stats = Counter()
    status_counts, sic70100 = Counter(), 0
    writer, schema = None, None

    # on_bad_lines="error", NOT "skip". Verified 26 Aug: the 2026-07-01 snapshot parses
    # cleanly with 'error' and yields all 5,734,779 records, so 'skip' was dropping nothing —
    # but it would have dropped rows SILENTLY on a future snapshot, and a run that quietly
    # loses companies is worse than one that stops. (`wc -l` reports 5,734,781 data lines;
    # the difference is two records containing a newline inside a quoted field, which pandas
    # parses correctly and wc miscounts. It is not data loss.)
    reader = pd.read_csv(CSV, chunksize=CHUNK, dtype=str,
                         encoding="latin-1", on_bad_lines="error")
    for i, chunk in enumerate(reader):
        out = process_chunk(chunk)
        stats["rows"] += len(out)
        stats["blank_name"] += (out.name_raw == "").sum()
        stats["blank_norm"] += (out.name_norm == "").sum()
        stats["has_postcode"] += out.postcode_norm.notna().sum()
        stats["has_incorp_year"] += out.incorporation_year.notna().sum()
        status_counts.update(out.status.fillna("(none)"))
        sic70100 += out.sic_codes.str.contains(r"\b70100\b", na=False).sum()

        # Pin an explicit all-string schema from the first chunk. Everything is read with
        # dtype=str, but pyarrow infers per chunk, so a column that happens to be entirely
        # empty in one chunk (e.g. dissolution_date) is typed `null` there and `string`
        # elsewhere — which the writer rejects mid-run, after millions of rows.
        if schema is None:
            schema = pa.schema([(c, pa.string()) for c in out.columns])
            writer = pq.ParquetWriter(OUT, schema)
        out = out.reindex(columns=schema.names)      # lock column order too
        writer.write_table(pa.Table.from_pandas(out, schema=schema, preserve_index=False))
        if (i + 1) % 5 == 0:
            print(f"  ...{stats['rows']:,} rows")
    if writer:
        writer.close()

    # ---- data-quality report ----
    n = stats["rows"]
    print("\n=== companies data-quality report ===")
    print(f"Total companies        : {n:,}")
    print(f"Blank raw names        : {stats['blank_name']:,}")
    print(f"Blank normalised names : {stats['blank_norm']:,}")
    print(f"Valid UK postcode      : {stats['has_postcode']:,} "
          f"({100*stats['has_postcode']/n:.1f}%)")
    print(f"Has incorporation year : {stats['has_incorp_year']:,} "
          f"({100*stats['has_incorp_year']/n:.1f}%)")
    print(f"SIC 70100 (head offices, shell-relevant): {sic70100:,}")
    print("\nTop company statuses:")
    for s, c in status_counts.most_common(6):
        print(f"  {c:>9,}  {s}")
    print(f"\nWritten: {OUT}")


if __name__ == "__main__":
    main()
