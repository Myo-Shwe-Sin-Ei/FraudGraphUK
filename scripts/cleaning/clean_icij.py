# Carried over from the first build (its scripts/cleaning/clean_icij.py, commit ed5ae93) with the changes
# listed in scripts/PROVENANCE.md. Reads and writes only through scripts/paths.py.
"""
Clean the ICIJ Offshore Leaks data, filtered to the UK-linked subgraph.

Input : <RAW>/icij/full-oldb*/  (resolved by glob -- see _find_icij_dir)
Output: <PROC>/icij_entities.parquet          (paths.py: this build's data/processed)
        <PROC>/icij_officers.parquet
        <PROC>/icij_addresses.parquet
        <PROC>/icij_intermediaries.parquet
        <PROC>/icij_relationships.parquet

Approach (ICIJ-level seed-and-expand, Methods §3.1/§3.2):
- UK-linked nodes = country_codes contains GBR (or countries contains 'United Kingdom').
- Keep structural relationships (officer_of / registered_address / intermediary_of /
  underlying / connected_to) that touch >=1 UK node; drop ICIJ's fuzzy resolution links
  (same_name_as / similar / same_as) — they are matching hints, not real edges.
- Keep UK nodes + their 1-hop neighbours so no edge dangles. `is_uk` flags seeds vs neighbours.
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from normalize import normalize_company_name, normalize_person_name, normalize_postcode, looks_corporate  # noqa: E402
from paths import RAW, PROC, assert_not_shared                                                            # noqa: E402

# Resolve the dump directory rather than hardcoding it. It was written as
# "full-oldb.LATEST (1)" -- the browser's duplicate-download suffix -- and the machine B
# migration of 1 Sep 2026 renamed it to "full-oldb.LATEST", which silently broke this script:
# the path simply did not exist and the first read would have failed. Glob for whichever
# form is on disk, and fail loudly with what was searched if neither is.
def _find_icij_dir() -> Path:
    base = RAW / "icij"
    for cand in sorted(base.glob("full-oldb*")):
        if cand.is_dir() and (cand / "nodes-entities.csv").exists():
            return cand
    raise SystemExit(
        "No ICIJ dump found. Looked for a directory matching 'full-oldb*' containing\n"
        f"nodes-entities.csv under {base}\n"
        "Extract the ICIJ zip there, or correct the path.")


ICIJ = _find_icij_dir()
OUT = PROC

KEEP_REL = {"officer_of", "registered_address", "intermediary_of", "underlying", "connected_to"}


def uk_mask(df):
    cc = df["country_codes"] if "country_codes" in df else pd.Series("", index=df.index)
    ct = df["countries"] if "countries" in df else pd.Series("", index=df.index)
    return (cc.fillna("").str.contains("GBR", case=False, na=False) |
            ct.fillna("").str.contains("United Kingdom", case=False, na=False))


def load(name):
    return pd.read_csv(ICIJ / f"{name}.csv", dtype=str).fillna("")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    assert_not_shared(OUT)
    ent = load("nodes-entities")
    off = load("nodes-officers")
    adr = load("nodes-addresses")
    inm = load("nodes-intermediaries")
    rels = load("relationships")

    # 1. UK-linked node ids (seeds)
    uk_ids = set()
    for df in (ent, off, adr, inm):
        uk_ids |= set(df.loc[uk_mask(df), "node_id"])

    # 2. structural relationships touching a UK node
    rels = rels[rels["rel_type"].isin(KEEP_REL)]
    uk_rels = rels[rels["node_id_start"].isin(uk_ids) | rels["node_id_end"].isin(uk_ids)].copy()

    # 3. keep set = UK nodes + 1-hop neighbours
    keep_ids = uk_ids | set(uk_rels["node_id_start"]) | set(uk_rels["node_id_end"])

    def finalize(df, cols):
        df = df[df["node_id"].isin(keep_ids)].copy()
        df["is_uk"] = df["node_id"].isin(uk_ids)
        return df[cols + ["is_uk"]]

    # --- entities ---
    ent["name_raw"] = ent["name"].str.strip()
    ent["name_norm"] = ent["name_raw"].map(normalize_company_name)
    ent["postcode_norm"] = ent["address"].map(lambda s: normalize_postcode(s) or "")
    # CLEANING MUST NOT DROP COLUMNS -- the rule every cleaner follows, and which this script
    # broke three times over. All three were found on 2 Sep 2026 (first build):
    #   ibcRUC                    the offshore registration number, populated on 562,466 of
    #                             814,344 entities. NOT an identity link: of 10,873 values that
    #                             exist in the register, 10,859 (99.87%) were chance collisions
    #                             (§12f). Kept because cleaning does not drop columns; the
    #                             layers meet by co-location only (graph_rules.icij_address_key).
    #   jurisdiction_description  the jurisdiction NAME. `jurisdiction` alone is a code (BVI,
    #                             KY, MLT) that joins to nothing; the description matches the
    #                             FSI secrecy-score table for 82.6% of entities.
    #   former_name               6,837 populated; former names are kept on the Companies
    #                             House side too.
    # service_provider and struck_off_date come too: the first clusters entities by formation
    # agent -- the ICIJ-side equivalent of the shared-address typology -- and the second is a
    # lifespan signal.
    ent_out = finalize(ent, ["node_id", "name_raw", "name_norm", "jurisdiction",
                             "jurisdiction_description", "ibcRUC", "former_name",
                             "service_provider", "company_type", "incorporation_date",
                             "struck_off_date", "status",
                             "country_codes", "countries", "address", "postcode_norm", "sourceID"])

    # --- officers (may be person or company) ---
    off["name_raw"] = off["name"].str.strip()
    off["is_corporate"] = off["name_raw"].map(looks_corporate)
    off["name_norm"] = off.apply(
        lambda r: normalize_company_name(r["name_raw"]) if r["is_corporate"]
        else normalize_person_name(r["name_raw"]), axis=1)
    off_out = finalize(off, ["node_id", "name_raw", "name_norm", "is_corporate",
                             "country_codes", "countries", "sourceID"])

    # --- addresses ---
    adr["postcode_norm"] = adr["address"].map(lambda s: normalize_postcode(s) or "")
    adr_out = finalize(adr, ["node_id", "address", "postcode_norm",
                             "country_codes", "countries", "sourceID"])

    # --- intermediaries ---
    inm["name_raw"] = inm["name"].str.strip()
    inm["name_norm"] = inm["name_raw"].map(normalize_company_name)
    inm_out = finalize(inm, ["node_id", "name_raw", "name_norm",
                             "country_codes", "countries", "sourceID"])

    # --- write ---
    ent_out.to_parquet(OUT / "icij_entities.parquet", index=False)
    off_out.to_parquet(OUT / "icij_officers.parquet", index=False)
    adr_out.to_parquet(OUT / "icij_addresses.parquet", index=False)
    inm_out.to_parquet(OUT / "icij_intermediaries.parquet", index=False)
    uk_rels[["node_id_start", "node_id_end", "rel_type", "link", "status",
             "start_date", "end_date"]].to_parquet(OUT / "icij_relationships.parquet", index=False)

    # ---- data-quality report ----
    print("=== ICIJ UK-linked subgraph report ===")
    print(f"UK-linked nodes (seeds)    : {len(uk_ids):,}")
    print("Total nodes kept (+neighbours):")
    print(f"  entities      : {len(ent_out):,}  (UK: {ent_out.is_uk.sum():,})")
    print(f"  officers      : {len(off_out):,}  (UK: {off_out.is_uk.sum():,})")
    print(f"  addresses     : {len(adr_out):,}  (UK: {adr_out.is_uk.sum():,})")
    print(f"  intermediaries: {len(inm_out):,}  (UK: {inm_out.is_uk.sum():,})")
    print(f"UK-linked relationships    : {len(uk_rels):,}")
    print("\nRelationship types kept:")
    print(uk_rels["rel_type"].value_counts().to_string())
    print(f"\nUK entities with a postcode : {(ent_out.is_uk & (ent_out.postcode_norm != '')).sum():,}")
    print(f"Corporate ICIJ officers     : {off_out.is_corporate.sum():,}")
    print("\nWritten 5 parquet files to data/processed/")


if __name__ == "__main__":
    main()
