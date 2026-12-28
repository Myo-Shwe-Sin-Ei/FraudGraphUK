# Data-Quality Report — FraudGraphUK

> **Status for this folder (FraudGraph3, 23 Sep 2026).** §1 (normalisation), §2's live-only finding, §3 (PSC) and §5's ICIJ figures remain valid for this build and match the EDA. §2's sanctions-positive bullets, §4 (sanctions labels), §5's seed-set and RQ2 purpose, §6 (the 50,350-company officers pull) and §7's sanctions, split and gold-set notes describe the first build's withdrawn design: this build has no labels, folds or gold set, and pulled its own officers for its 49,500 sample on 5–6 Sep 2026 (169,267 appointments over 48,845 companies, 655 with none on file; report Appendix B.4). Appendix B of the draft cites only the surviving sections. Register-wide additions from the EDA: `CountryOfOrigin` is the company jurisdiction field (99.22% UK); `RegAddress.Country` is blank on 16.06% and spells the UK five ways; 31 PSC rows carry an impossible birth year (before 1900 or after 2026: 24 distinct values from 1 to 9998, among them 2086 and 1864), which are register errors; SIC 99999 and 74990 are statuses, not trades.


Deliverable for Methods §3.1. Covers the cleaning of the six source datasets, missing-data
coverage, normalisation methodology and accuracy, and validity notes. Produced by the week-2
cleaning pipeline (`scripts/cleaning/`); provenance (URLs, snapshot dates, SHA-256) in
`data/raw/MANIFEST.md`.

Snapshot dates: Companies House Basic **2026-07-01**, PSC **2026-07-13**, ICIJ generated
**2025-03-31**, UK Sanctions List downloaded **2026-07-13**, CH Officers pulled
**2026-08-25/26** for the first build and **2026-09-05/06** for this one (API-derived, so the pull date *is* the snapshot date).

> **Updated 26 August 2026.** Adds §6 (officers) and three findings that emerged during entity
> resolution and the graph build: the register file is live-only (§2), the sanctions labels
> now retain three fields needed for entity resolution (§4), and the PSC statement count was
> previously quoted as a total when it is a subset (§3).

> **Re-verified 2 September 2026.** Every figure below was recomputed from the parquet files
> and the raw downloads and checked against the publishers' specifications (Companies House
> free-data field list and PSC enumerations, the FCDO format guide, the ICIJ FAQ, the
> OpenSanctions CSV documentation, GLEIF LEI-CDF). Three corrections resulted: the blank-name
> breakdown in §3, the Register of Overseas Entities note in §3, and the name-type note in §4.

---

## 1. Normalisation methodology and accuracy

All cross-source matching keys are produced by shared, deterministic functions in
`scripts/cleaning/normalize.py`. Normalisation is applied for *matching only*; original values
are retained alongside the normalised keys.

- **Company names** — uppercase; `&`→`AND`; punctuation→space; strip leading and trailing legal forms
  (LIMITED, LTD, PLC, LLP, LLC, LP, CIC, CIO, INC, etc.). Ambiguous words (HOLDINGS, GROUP, CO,
  COMPANY) are deliberately retained as they are usually part of the name.
- **Person names** — uppercase; reorder `SURNAME, Forename`→`FORENAME SURNAME`; drop titles
  (MR/MRS/DR/SIR…) and punctuation.
- **UK postcodes** — regex extraction from free text; canonical `OUTWARD INWARD` format.
- **Entity-type heuristic** — corporate-token test, used only where no explicit type field exists.

---

## 2. Companies (`companies.parquet`)

Source: Companies House Basic Company Data (2.6 GB CSV, streamed in 200k-row chunks).

| Metric | Value |
|---|---|
| Total companies | **5,734,779** |
| Blank raw names | 0 |
| Blank normalised names | 27 (0.0005%) |
| Valid UK postcode | 5,633,520 (**98.2%**) |
| Incorporation year present | 5,734,779 (100%) |
| SIC 70100 "head offices" (shell-relevant) | 32,159 |

Top statuses: Active 5,213,454; Active – Proposal to Strike off 404,834; Liquidation 109,250;
In Administration 3,744; Receiver Manager 2,106; Voluntary Arrangement 568.

*Assessment:* excellent completeness; 98.2% postcode coverage strongly supports the
shared-registered-address query. The 27 blank normalised names are names composed entirely of
legal-form tokens/punctuation and are unmatchable (negligible).

**⚠ THIS FILE IS LIVE-COMPANIES-ONLY, and it is the single most consequential property of the
dataset.** The status breakdown above contains no `Dissolved` category at all: Companies House
Basic Company Data carries only companies currently on the register. The PSC snapshot does
retain dissolved companies, so they are visible there and nowhere else. Two consequences:

- **39% of the sanctions positives are invisible here.** 49 of the 129 matched positive
  companies exist only in PSC. Verified against the live API — they are genuine dissolved
  companies and the officers endpoint still serves them. They are carried into the graph from
  PSC data alone, with no address, SIC code or status.
- **The background sample inherits the same restriction.** Drawn from this file, it contains
  no dissolved companies at all, while 39% of positives are dissolved. That asymmetry must be
  controlled for in the evaluation: a detector could otherwise separate the classes on
  liveness alone. Carried into Methods §3.1 and §5.2.

**Parse integrity.** Re-verified 26 Aug by re-reading the full 2.6 GB with `on_bad_lines=
'error'`: all 5,734,779 records parse cleanly and **nothing was ever skipped**. `wc -l` reports
5,734,781 data lines; the difference is two records containing a newline inside a quoted field,
which pandas parses correctly and `wc` miscounts. The cleaner now uses `'error'` rather than
`'skip'` so that a future snapshot fails loudly instead of dropping rows silently.

**Company-number format.** Numbers are always 8 characters but use **ten distinct shapes**, not
the two commonly assumed. 5,147,775 are 8 digits and 581,092 are a 2-letter prefix + 6 digits.
The remaining **5,912** are non-standard: IP (5,001) and SP (571) industrial and provident
societies, RS (241) registered societies, R0 (93) pre-partition Northern Ireland companies and
SL (6) Scottish limited partnerships with a suffix letter — `IP23563R`, `SP1776RS`, `R0000419`.
5,809 of them carry the category "Registered Society". The prefixes match Companies House's
published list, which notes that IP, SP and RS bodies are registered elsewhere and only mirrored
on the register. Any code validating a company number by pattern alone will silently drop all
5,912; `graph_rules.ch_number()` recognises them by register membership instead.

**Raw file conformance.** The CSV header carries all 55 fields of the Companies House free data
product specification, in the specification's order; six header names carry a leading space
(` CompanyNumber`, ` RegAddress.AddressLine2`, four `PreviousName_n.CompanyName`) which the
cleaner strips. The product is documented as "basic company data of live companies on the
register", compiled to the previous month-end — which is the source of the live-only limitation
above.

---

## 3. PSC — beneficial ownership (`psc.parquet`, `psc_statements.parquet`)

Source: PSC snapshot (12 GB JSON Lines, streamed line-by-line). Records split into real PSCs
(ownership edges) and PSC *statements* (declarations, not edges).

| Metric | Value |
|---|---|
| Real PSC ownership edges | **14,810,515** |
| PSC statements (routed separately) | 913,070 |
| Exemptions / totals skipped | 109 |
| Parse failures | 0 |
| Blank normalised names | 572 — 534 super-secure (name suppressed by design), 27 individual, 11 corporate |
| Corporate PSCs with registration number | **991,748** |
| — of those, resolving to a real UK company (→ company→company edges) | **935,467** |
| — not identifying a UK company (→ Organisation nodes) | 56,281 |
| Valid postcode | 14,341,154 (**96.8%**) |

PSC types: individual 13,719,875; corporate 1,071,908; legal-person 18,198; super-secure 534.
Ownership bands: 75–100% 8,214,189; 25–50% 4,827,816; none 1,182,857; 50–75% 585,653.

**Record kinds, checked against the raw file.** The snapshot's own totals record reports
14,810,515 PSCs, 913,070 statements and 108 exemptions, and the file's 15,723,694 lines are
exactly those plus the totals line — so the cleaner's row counts are the publisher's. The PSC
rows come in eight `kind` values: four `*-person-with-significant-control` (13,685,426
individual; 1,056,293 corporate; 17,616 legal-person; 375 super-secure) and four
`*-beneficial-owner` (34,449; 15,615; 582; 159). **The 50,805 `*-beneficial-owner` rows are
Register of Overseas Entities records** — the beneficial owners of the 30,246 "Overseas Entity"
companies (OE-prefixed numbers), not PSCs of UK companies. They carry the same fields and are
kept, flagged by `is_beneficial_owner`, so they can be separated where the distinction matters.

**PSC statements (concealment signal, `psc_statements.parquet` — 913,070 rows in total; the
figure below is the largest subset, not the file size. Earlier drafts quoted 619,576 as the
row count):**
no-individual-or-entity-with-signficant-control **619,576**; all-beneficial-owners-identified
102,950; nobody-changed 76,605; steps-to-find-PSC-not-yet-completed 29,292;
details-not-confirmed 26,224; PSC-exists-but-not-identified 25,810; no-beneficial-owner 10,898.

⚠ "signficant" is Companies House's own spelling in the source enum and is preserved verbatim;
no value uses the correct spelling. A separate `-partnership` variant carries the same
declaration for 2,525 further companies, so the concealment signal totals 622,101 if both are
counted. The headline figure quoted throughout is the 619,576 non-partnership value.

*Assessment:* the ownership backbone is large and clean. Two findings of analytical value:
(i) 935,467 company→company ownership links (of 991,748 corporate filings carrying a registration number) make deep-chain and circular-ownership queries viable
at scale; (ii) 619,576 "no beneficial owner" declarations are a direct FATF
"no human beneficial owner" red flag, preserved as a candidate extra suspicion indicator.

---

## 4. Sanctions labels (`labels.parquet`) — first build only, withdrawn

Source: UK Sanctions List (FCDO) XML — supersedes the OFSI Consolidated List (closed 28 Jan 2026).
One row per name variant (primary + aliases) for entity resolution. Ships dropped.

| Metric | Value |
|---|---|
| Designations parsed | 6,295 |
| Ships dropped (not matchable) | 657 |
| Matchable designations | **5,638** (1,622 entities + 4,016 individuals) |
| Name variants (with aliases) | 14,733 |
| Asset-freeze designations | 5,629 (**99.8%**) |
| Empty normalised names | 0 |
| Designations with a business registration number | 566 |
| Designations with a DOB year | 3,330 |
| Designations with a nationality | 2,900 |
| Designations with a **UK postcode** | **31** (23 of 1,622 entities; individuals carry 8) |

**Three fields retained for entity resolution (added 25 Aug).** `business_reg_numbers`,
`dob_years` and `nationalities` were previously parsed past and discarded, and all three turned
out to be the only usable join or corroboration signal available — the proposal's specified
tier-1 key ("registration number and LEI") does not otherwise exist in this data, since the
list carries no LEI at all. They are now columns, and both ER scripts read them instead of
each re-parsing the raw XML. `business_reg_numbers` joins its elements on `|` because 13 of the
690 contain a semicolon (verified lossless: 690 written, 690 recovered).

**Name types are inconsistently spelled in the source.** The FCDO format guide defines three
`NameType` values — Primary Name, Primary Name Variation, Alias — but the XML carries six
spellings: "Primary Name" 3,319, "Primary name" 2,322, "Primary Name Variation" 2,936,
"Primary name variation" 2,502, "Alias" 3,653 and one "ALias". The value is stored verbatim; both
ER tiers lower-case and strip before testing, so every alias is held to the alias threshold. The
5,438 primary-name variations are treated as primary names (minimum length 10) rather than
aliases (minimum length 14); that is a stated design choice, not an oversight. The guide also
confirms DOB is published as `dd/mm/yyyy` with day and month suppressed to `dd/mm` where
unknown, which is why only the year is retained.

**The postcode row is why the proposal's tier-2 design had to change.** Only 31 designations of
5,638 carry a UK postcode. "Deterministic match on normalised name and postcode" leans on a
field that is essentially unpopulated, so postcode cannot serve as a blocking key. It is
retained as a *corroboration filter* on the former-name arm, where it works precisely.

Top regimes: **Russia 2,830 (50%)**; Syria 353; ISIL/Al-Qaeda 336; Iran (Nuclear) 303;
Iran 2023 266; DPRK 224; Global Human Rights 181; Belarus 167.

*Assessment:* two consequences. (i) The asset-freeze filter is near-identity (99.8%), so the
"financial subset" ≈ the full list. (ii) **Russia dominance (50%) is a construct-validity risk** —
post-2022 Russia sanctions are largely geopolitical, not shell-company laundering. Mitigation:
regime-stratified split + Russia-excluded robustness check.

---

## 5. ICIJ Offshore Leaks — UK-linked subgraph (`icij_*.parquet`)

Source: ICIJ CSV bundle. Filtered to UK-linked nodes (`country_codes` contains GBR) plus their
1-hop neighbours; fuzzy resolution links (same_name_as/similar/same_as) dropped.

| Node type | Kept (UK-linked + neighbours) | of which UK (seed) |
|---|---|---|
| Entities | 76,754 | 18,636 |
| Officers | 43,552 | 28,603 |
| Addresses | 26,764 | 12,101 |
| Intermediaries | 2,227 | 2,096 |
| **UK-linked seed nodes (total)** | | **61,436** |

Relationships kept (228,900): officer_of 141,934; registered_address 43,882;
intermediary_of 41,942; underlying 711; connected_to 431. UK entities with a postcode 14,694;
corporate ICIJ officers 7,073.

*Assessment:* UK-linked entity count (18,636 entities / 61,436 total nodes) is within the
expected 50–80k range and provides the S2 seed set for the integrated graph.

---

## 6. Companies House officers (`officers.jsonl`) — first build's pull; this build's is in the status note

Source: Companies House REST API, `GET /company/{number}/officers`. Not a published snapshot —
pulled 25–26 August 2026 for the 50,350 companies in the graph scope, in shuffled order (fixed
seed 42) so that an incomplete pull would have been a random sample rather than a seed-first
bias. Rate-limited to 600 requests / 5 min per key; throttled to ~1.67 req/s; ~9 h.

| Metric | Value |
|---|---|
| Companies requested | 50,350 |
| Records returned | **50,350 (100%)**, every one `status: "ok"` |
| Officer appointments | **169,194** |
| Mean appointments per company | 3.36 |
| Companies with no officers on file | 1,472 (2.9%) |
| Duplicate or malformed records | 0 |

*Assessment:* coverage is complete for the scoped graph, so no partial-coverage caveat is
needed in Methods. The mean of 3.36 is well above the 2.51 suggested by the 100-company pilot,
so the officer layer is denser than the plan assumed.

**A completeness caveat worth recording as a method note.** The pull first reported 50,350 of
50,350 while three companies had never actually been fetched: their records carried
`status: "error"` from connection resets, held no officer data, and the resume logic counted
them as retrieved. The file looked complete because the line count was right. `already_done()`
no longer treats an error record as done, and the three were re-fetched. A line count proves
the puller *visited* a company, not that it *got* anything.

---

## 7. Summary and cross-cutting notes

| Dataset | Cleaned output | Records | Postcode coverage |
|---|---|---|---|
| Companies | companies.parquet | 5,734,779 | 98.2% |
| PSC ownership | psc.parquet | 14,810,515 | 96.8% |
| PSC statements | psc_statements.parquet | 913,070 | — |
| Sanctions labels (first build only) | labels.parquet | 5,638 (14,733 variants) | n/a |
| ICIJ UK subgraph | icij_*.parquet (5 files) | 61,436 seeds / 228,900 edges | — |
| CH officers (first build) | officers.jsonl | 50,350 companies / 169,194 appointments | n/a |
| CH officers (this build) | data/scope/officers.parquet | 169,267 appointments over 48,845 companies (49,500 pulled; 655 with none on file) | n/a |

**Validity notes carried forward:**
- Russia-regime dominance (50%) → regime-stratified split + Russia-excluded robustness check.
- UK Sanctions List asset-freeze filter is near-identity (99.8%).
- Normalisation is conservative. (The first build's plan to measure residual entity-resolution error on a
  hand-labelled gold set was dropped with the labelled design.)
- Bonus signals surfaced: 619,576 "no-PSC" concealment declarations; 935,467 company→company
  ownership links.
