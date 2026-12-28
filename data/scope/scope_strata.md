# Scope strata

Drawn 2026-09-05 by scripts/build_scope.py: n = 49,500, seed = 42, stratified by status, from companies.parquet (5,734,779 rows, modified 2026-09-04), after removing the legal forms outside the PSC regime (D35), leaving 5,629,481 eligible companies.
No seeds, no expansion, no selection on signal (D30).

| category excluded (D35) | companies | share of file |
|---|---:|---:|
| Charitable Incorporated Organisation | 39,924 | 0.70% |
| Scottish Charitable Incorporated Organisation | 7,809 | 0.14% |
| Registered Society | 10,765 | 0.19% |
| Industrial and Provident Society | 159 | 0.00% |
| Royal Charter Company | 908 | 0.02% |
| Other company type | 15,487 | 0.27% |
| Overseas Entity | 30,246 | 0.53% |
| **all excluded** | **105,298** | **1.84%** |

| status | eligible register | share | sample | share |
|---|---:|---:|---:|---:|
| Active | 5,108,307 | 90.74% | 44,916 | 90.74% |
| Active - Proposal to Strike off | 404,834 | 7.19% | 3,560 | 7.19% |
| Liquidation | 109,119 | 1.94% | 959 | 1.94% |
| In Administration | 3,737 | 0.07% | 33 | 0.07% |
| Live but Receiver Manager on at least one charge | 2,106 | 0.04% | 19 | 0.04% |
| Voluntary Arrangement | 568 | 0.01% | 5 | 0.01% |
| In Administration/Administrative Receiver | 333 | 0.01% | 3 | 0.01% |
| RECEIVERSHIP | 182 | 0.00% | 2 | 0.00% |
| ADMINISTRATION ORDER | 120 | 0.00% | 1 | 0.00% |
| ADMINISTRATIVE RECEIVER | 104 | 0.00% | 1 | 0.00% |
| In Administration/Receiver Manager | 58 | 0.00% | 1 | 0.00% |
| RECEIVER MANAGER / ADMINISTRATIVE RECEIVER | 10 | 0.00% | 0 | 0.00% |
| VOLUNTARY ARRANGEMENT / RECEIVER MANAGER | 2 | 0.00% | 0 | 0.00% |
| VOLUNTARY ARRANGEMENT / ADMINISTRATIVE RECEIVER | 1 | 0.00% | 0 | 0.00% |
