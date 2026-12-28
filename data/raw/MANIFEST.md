# Data manifest — FraudGraphUK

> This build reads items 1, 2 and 4 only: the company file, the extracted PSC snapshot and the ICIJ CSVs, whose cleaned tables are `data/processed/`. It also uses two reference sources that are not raw data: the 2018 Financial Secrecy Index names (item 10) and Global Witness's 2018 figures (item 11). Items 5–9 are the sources the 4 Sep design dropped and nothing in this build reads them. Item 3 is the FIRST build's officers pull (50,350 companies) and is not used either: this build pulled its own officers for its 49,500 sample on 5–6 Sep 2026 (169,267 appointments over 48,845 companies, 655 with none on file), held as `data/scope/officers.parquet`. The raw files themselves are not in this folder. The hashes below remain the record of what was downloaded in July.


Snapshot identity of every raw dataset, for reproducibility (Methods §3.1).
Downloaded week of 13 July 2026. SHA-256 recorded for each file as held on disk.
Raw data itself is git-ignored; this manifest is the committed record of what was used.

**Every checksum below was re-verified on 30 August 2026** (16 of 17 present, 0 mismatches) and
the on-disk state re-checked on **3 September 2026**: **15 of the 17 recorded files are present
and hash exactly as recorded, 0 mismatches.** The two absent files are both archives whose
extracted contents are present and verified: the PSC `.zip` (item 2, deleted after extraction
on machine A) and the GLEIF `.zip` (item 7, deleted 2 September after the extracted XML was
hash-verified). Neither absence loses data. Re-run the check by hashing each file listed and
comparing. `data/raw` is ~24 GB on disk with the GLEIF XML extracted. (This paragraph records the
disk as checked on 3 September 2026; items 5, 6, 8 and 9 were removed afterwards, see below.)

**The links give today's file, not the one used.** Companies House replaces its bulk files every
month and the ICIJ link is a "LATEST" download, so following a link below will not return the
snapshot this project used. The snapshot dates and SHA-256 values are what identify the exact files.

---

## 1. Companies House — Basic Company Data
- **Purpose:** Company nodes (backbone of the graph)
- **Source:** http://download.companieshouse.gov.uk/en_output.html
- **Snapshot date:** 2026-07-01 (in filename)
- **Licence:** Open Government Licence v3.0
- **Files:**
  | File | Size | SHA-256 |
  |---|---|---|
  | `companies_house/BasicCompanyDataAsOneFile-2026-07-01.csv` | 2.6G | `c9099221850c1129aa49f0333763f6359e5c9c2efd5b57e98dc5074ccf06a6b6` |
  - *(original .zip extracted and removed)*

## 2. Companies House — PSC (People with Significant Control)
- **Purpose:** BeneficialOwner nodes + ownership edges
- **Source:** http://download.companieshouse.gov.uk/en_pscdata.html
- **Snapshot date:** 2026-07-13 (in filename)
- **Licence:** Open Government Licence v3.0
- **Format:** JSON Lines (one JSON object per line, `.txt`)
- **Files:**
  | File | Size | SHA-256 |
  |---|---|---|
  | `companies_house/persons-with-significant-control-snapshot-2026-07-13.zip` | 2.0G | `67db4f30f13be924703beaff7c35ba7ff033839fb9105d16cb03f06920cc9ef4` |
  | `companies_house/persons-with-significant-control-snapshot-2026-07-13.txt` | 12G | `34366dea3a93fab3d6794a3994fbe7f7c7bafc8714e65d98629ecce7e3fe8385` |
  - *(original .zip extracted and removed; its checksum is the download record and is no
    longer verifiable on disk. The extracted .txt is the file the pipeline reads, and its
    SHA-256 above was re-verified on 30 August 2026.)*

## 3. Companies House — Officers
> ↻ **FIRST BUILD's pull (50,350 companies, 25–26 Aug), not used by this build.** This build's own pull for its 49,500 sample is described in the status note at the top and in Appendix B.4 of the report.
- **Purpose:** Officer nodes + directorship edges (outlier-directorships query)
- **Source:** API only — GET /company/{number}/officers (https://developer.company-information.service.gov.uk/)
- **Status:** ✔ PULLED 2026-08-25/26. API-derived, so the **pull date is the snapshot date**
  (unlike the static files above, this is not a published snapshot).
- **Scope:** all 50,350 companies in `data/processed/scoped_company_numbers.txt`, requested in
  shuffled order (fixed seed 42) so that an incomplete pull would have been a random sample.
  **Coverage is complete: 50,350 / 50,350, every record `status: "ok"`.** No abandonment was
  needed, so there is no partial-coverage caveat for Methods §3.1.
- **Yield:** 169,194 officer appointments, mean 3.36 per company; 1,472 companies returned no
  officers (dissolved, or none on file).
- **Rate limit:** 600 requests / 5 min per key; throttled to ~1.67 req/s. ~9 h wall clock.
- **Licence:** Open Government Licence v3.0
- **Files:**
  | File | Size | SHA-256 |
  |---|---|---|
  | `data/processed/officers.jsonl` | 119M (124,618,408 bytes) | `ebb21f16f07f4b36104fd41159daa588b962a653f2d0c6f18f046d5bc84c5504` |
  - *(derived output, git-ignored under `data/processed/`; listed here as the provenance record)*
- **Note:** three companies initially returned connection-reset errors. Those records held no
  officer data but counted as done in the resume logic, so the file read as complete at
  50,350 lines while three were unretrieved. `already_done()` in `scripts/pull_officers.py`
  no longer treats an error record as done; the three were re-fetched successfully.

## 4. ICIJ Offshore Leaks
- **Purpose:** UK-linked offshore entities/officers/addresses + relationships (RQ2 enrichment)
- **Source:** https://offshoreleaks-data.icij.org/offshoreleaks/csv/full-oldb.LATEST.zip
- **Snapshot date:** data generated 2025-03-31 (per GENERATED_ON_20250331.txt)
- **Licence:** ODbL (database structure) + CC BY-SA (content). Attribution to ICIJ required.
- **Files:** (extracted to `icij/full-oldb.LATEST (1)/`)
  | File | Size | SHA-256 |
  |---|---|---|
  | `nodes-entities.csv` | 190M | `5946fa549c8304cef02c03c536ae07bb8c784ab44d97eaf27075bf3cfcda71fa` |
  | `nodes-officers.csv` | 87M | `ca63c1b23563012759402b79fa82e8ccd3cb8c61300193002b8f52c31fdf8e00` |
  | `nodes-addresses.csv` | 69M | `c24d66e198c87cbc09b8d56793c1c6bbbf070cdab04041608637c5e8ee1ccd04` |
  | `nodes-intermediaries.csv` | 3.8M | `2ec43bb73da0b8ca58c476ecfb36c16fc4a30014f829f8cfec69f39cb6b3c397` |
  | `nodes-others.csv` | 392K | `32f6532c8bb290233d67423de5d778cb5a55478e721d0a07e9c8a2991a1b82c0` |
  | `relationships.csv` | 247M | `1363226ca173e8f26f4741504dd677fe44e941233af854ff03b45c99cbba2bb2` |
  | `GENERATED_ON_20250331.txt` | 0B | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |

## 5. UK Sanctions List (FCDO) — GROUND TRUTH LABELS
> ⛔ **DROPPED by the 4 Sep design.** No ground truth is used; the folder is off disk. Kept as the download record of the first build.
- **Purpose:** Positive labels. Supersedes the OFSI Consolidated List (closed 28 Jan 2026).
- **Source:** https://www.gov.uk/government/publications/the-uk-sanctions-list
  - XML: https://sanctionslist.fcdo.gov.uk/docs/UK-Sanctions-List.xml
- **Download date:** 2026-07-13
- **Content:** 6,295 designations; fields incl. IndividualEntityShip, RegimeName, Names, Addresses, SanctionsImposed
- **Licence:** Crown Copyright, free use with attribution
- **Files:**
  | File | Size | SHA-256 |
  |---|---|---|
  | `sanctions/UK-Sanctions-List.xml` | 21M | `33827518cc8886d0a5022653dda7a40bc709d5eee75ac3243ce10b741cb37142` |
  | `sanctions/SanctionsListSchema-4.33.3.xsd` | 20K | `073d5db327d7a43c077b1a364118dacf8b7f45a6df91559a6001e34a83c8108a` |

## 6. OFSI Consolidated List — frozen snapshot (VALIDATION cross-check only)
> ⛔ **DROPPED by the 4 Sep design.** Off disk. Kept as the download record.
- **Purpose:** Cross-check that the asset-freeze filter on the UK Sanctions List reproduces the old OFSI positive set. Not the primary label source.
- **Source:** https://www.gov.uk/government/publications/financial-sanctions-consolidated-list-of-targets
- **Snapshot date:** frozen 2026-01-28 (list closed); downloaded 2026-07-13
- **Note:** styled HTML, not a parseable table
- **Files:**
  | File | Size | SHA-256 |
  |---|---|---|
  | `sanctions/CONSOLIDATED LIST OF FINANCIAL SANCTIONS TARGETS IN THE UK.html` | 6.1M | `4dcadd0deb87dd465b460970b2481e55bc42a6df86721faae2a1a7cbd9221dca` |

## 7. GLEIF LEI — Level 1 (LEI-CDF)
> ⛔ **DROPPED by the 4 Sep design.** Nothing in this build reads GLEIF; `clean_gleif.py` was not carried over. The extracted XML was still on disk (7.7 GB) when last checked and was not deleted, because it cannot be re-downloaded at this snapshot date.
- **Purpose:** Tier-2 entity resolution (LEI → registration number / legal name). Needed week 4.
- **Source:** https://www.gleif.org/en/lei-data/gleif-concatenated-file/download-the-concatenated-file
- **Snapshot date:** 2026-07-13 (in filename)
- **Licence:** GLEIF Public Domain (CC0)
- **Note:** Level 1 only. Level 2 (ownership relationships) deliberately NOT used — see scoping note.
- **Cleaner:** `scripts/cleaning/clean_gleif.py` → `data/processed/gleif_uk.parquet` (229,612 GB
  records of 3,370,929). Reads the extracted XML by preference and the zip as a fallback, so
  either file alone is a complete copy of the snapshot. Both hashes are recorded; verified
  2 Sep 2026.
- **Files:**
  | File | Size | SHA-256 |
  |---|---|---|
  | `gleif/20260713-gleif-concatenated-file-lei2.xml.6a54aeadbd702.zip` | 504M | `45863ae359431c62e78467674515bb6de725068ba81e263679c039c8e52af112` |
  | `gleif/20260713-gleif-concatenated-file-lei2.xml.6a54aeadbd702/20260713-gleif-concatenated-file-lei2.xml` | 7.7G (8,252,098,088 bytes) | `ff9de0e24409a27039de76eeccf04a501eaa11b9661228d288bba1122e0e5e85` |
  - *(The `.zip` is no longer on disk — deleted 2 September 2026 once the extracted XML was
    hash-verified; its checksum above is the download record. The XML re-hashed to
    `ff9de0e2…22e0e5e85` on 3 September. `clean_gleif.py` reads the XML by preference and the
    zip only as a fallback, so the XML alone is a complete copy of the snapshot. The stray
    `data/raw/gleif.zip` transfer wrapper noted here earlier has also been deleted.)*

## 8. OpenSanctions — enrichment indicator 1
> ⛔ **DROPPED by the 4 Sep design.** The enrichment axis is gone with the labels; off disk.
- **Purpose:** Independent suspicion indicator (enrichment ratios); fallback if positives < 300
- **Source:** https://data.opensanctions.org/datasets/latest/default/targets.simple.csv
- **Download date:** 2026-07-13 (updated daily)
- **Licence:** CC BY-NC 4.0 (non-commercial — fine for academic research)
- **Files:**
  | File | Size | SHA-256 |
  |---|---|---|
  | `enrichment/targets.simple.csv` | 465M | `9d872f91a09c0a9eebd0390bcf5b413b0b9c1cf25f787d6795ec9655aa107285` |

## 9. OFAC SDN — enrichment indicator 2
> ⛔ **DROPPED by the 4 Sep design.** Off disk.
- **Purpose:** Independent suspicion indicator (enrichment ratios)
- **Source:** https://www.treasury.gov/ofac/downloads/sdn.xml
- **Download date:** 2026-07-13 (updated daily)
- **Licence:** US Government public domain
- **Files:**
  | File | Size | SHA-256 |
  |---|---|---|
  | `enrichment/sdn.xml` | 27M | `8f0ef27af29ca41c471db4321a28fa523643e8ee7abe2df9a443d8a89ad660f7` |

## 10. Financial Secrecy Index 2018 — jurisdiction names
> ✔ **Used by this build**, as a list of names only (`scripts/jurisdiction_map.py`): it gives one name per jurisdiction for the `Jurisdiction` nodes. No secrecy score is stored in the graph or read by any rule.
- **Purpose:** One standard name for each of the 112 jurisdictions the index covers
- **Source:** Tax Justice Network, Financial Secrecy Index 2018, https://fsi.taxjustice.net (accessed 10 August 2026)
- **Licence:** see the Tax Justice Network's terms on the source site
- **Files:** (in this folder, carried over unchanged from the first build)
  | File | Size | SHA-256 |
  |---|---|---|
  | `scripts/fsi2018_secrecy_scores.json` | 2,142 bytes | `909ac9e906b8aca263fb6abeee53937c3aade404379b4956909ace88f918b9d3` |
  - *(SHA-256 computed on the submitted copy on 1 October 2026; its first 12 characters match the record in `scripts/PROVENANCE.md`.)*

## 11. Global Witness (2018), *The Companies We Keep* — 2018 comparison figures
> ✔ **Used by this build** for the 2018 column of `out/rules/prevalence_2018_vs_2026.md` (report Table 4.6). Nothing is downloaded or recomputed: the figures are quoted from the outputs saved in Global Witness's published notebook, and `scripts/measure_prevalence.py` names the cell each one comes from.
- **Purpose:** Red-flag prevalence on the register of 1 March 2018, for comparison with 2026
- **Source:** https://github.com/Global-Witness/the-companies-we-keep-public, notebook `companies_we_keep_analysis.ipynb` (https://github.com/Global-Witness/the-companies-we-keep-public/blob/master/companies_we_keep_analysis.ipynb). The repository was archived on 23 September 2021 and is read-only, so the notebook outputs cannot change.
- **Briefing:** https://www.globalwitness.org/en/campaigns/corruption-and-money-laundering/anonymous-company-owners/companies-we-keep/
- **Files:** none held; the figures are quoted in the script with their cell numbers.

---

