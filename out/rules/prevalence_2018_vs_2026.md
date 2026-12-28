# Global Witness (1 March 2018) beside this project (basic data 1 Jul 2026, PSC 13 Jul 2026)

Measured by scripts/measure_prevalence.py on 2026-09-18 00:57. The 2018 column is quoted from Global Witness's own notebook outputs (cell numbers in the script); the 2026 columns are measured here. Threshold-matched, not key-matched (D44); the officer row is omitted (D43); a shift is a baseline finding, not an evaluation of the 2023 Act (D45).

| row | Global Witness, 1 Mar 2018 (register) | this project, 2026, register-wide | this project, 2026, the 49,500 sample | note |
|---|---|---|---|---|
| Base: active companies | 4,154,291 | 5,734,779 live | 49,500 | their base is the active register; this project's live file carries no dissolved company |
| Base: companies in the PSC regime | 4,096,049 | 5,629,481 (D35) | 49,500 | both exclude the legal forms outside the regime; denominators below |
| 'No PSC' statement filed | 335,010 (8.18%) | 346,757 (6.16%) | 3,037 (6.14%) | like-for-like: the same statement string, CONTAINS (both variants), current filings; a reported row, not a flag (D39) |
| PSCs controlling > 100 companies, individuals | 31 | 132 | -- | threshold-matched, key-different (D44): theirs splits, this project's merges; direction known, ratio not exact |
|   corporate controllers > 100 companies | not counted (their key was individuals only) | 121 | -- | reported separately so the individual row stays like-for-like |
| Companies controlled by such a PSC (individuals) | 9,199 (0.22%) | 12,804 (0.23%) | 119 (0.24%) | current filings, > 100, individuals |
|   by any such controller, individual or corporate | -- | 29,148 (0.52%) | 264 (0.53%) | this project's rule 3 on current filings (its headline reading counts ceased filings too) |
| Companies in a circular control structure | 328 (0.01%) | 1,334 (0.02%) | 14 (0.03%) | like-for-like: cycles on current corporate PSC filings, measured directly |
| Largest company factory (companies at one address) | 32,889 (20-22 Wenlock Road, exact line + postcode) | 88,423 clustered; 75,507 exact line + postcode (71 75 SHELTON STREET COVENT GARDEN, WC2H 9JQ) | -- | the clustered figure is an upper bound on their unit; the exact-string figure is their unit |
| Companies at an address holding > 1,000 | 208,572 (5.02%) | 534,901 (9.33%) | 4,682 (9.46%) | their flag counts PSC records at an exact line + postcode; this project counts companies at a clustered premises -- same cut, different unit |
|   at an address holding > 100 (this project's rule 1) | -- | 1,730,553 (30.18%) | 15,156 (30.62%) | rule 1's cut; not one of their flags |
| Corporate owner in a secrecy jurisdiction / outside the UK | 11,559 (0.28%) | 28,053 (0.50%) | 277 (0.56%) | NOT like-for-like: their secrecy list vs. any owner the map resolves outside the UK (current filings); the rule itself was dropped (D42) |
| Three or more red flags | 2,682 (0.06%) | -- | 163 (0.33%) | NOT like-for-like: their band runs over EIGHT flags, this project's over four structural rules |

Sources of the 2018 literals:
- active_companies: 4,154,291 -- cell 15
- psc_regime_applies: 4,096,049 -- cell 18
- no_psc_statement_companies: 335,010 -- cell 66: statement CONTAINS 'no-individual-or-entity-with-signficant-control', active statements on active companies
- pscs_over_100: 31 -- cell 92: key forename + surname + birth month/year + postcode, current PSC records, > 100
- companies_under_pscs_over_100: 9,199 -- cell 95
- circular_control_companies: 328 -- cell 146: MATCH (c1)<-[:CONTROLS*1..]-(c1) on current corporate PSC records
- largest_factory: 32,889 -- cell 149: 20-22 WENLOCK ROAD, N1 7GU, exact first line + postcode, active companies
- mailbox_flag_companies: 208,572 -- cell 179: registered_at_mailbox -- an exact first line + postcode holding > 1,000 PSC records
- secrecy_corporate_psc_companies: 11,559 -- cell 109: at least one corporate PSC based in a secrecy jurisdiction, their list
- three_or_more_flags: 2,682 -- cell 181: 3 flags 2,660 + 4 flags 22, over EIGHT flags
