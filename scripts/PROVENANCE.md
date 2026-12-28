# Provenance of every file in this folder

This file records where each file in the submitted `FraudGraph3` folder came from: what is new code,
what was carried over from the project's first build, what is upstream code with this project's
changes, what was made by hand, and which script wrote each data and result file. The PG Project
Guidance (Appendix C) asks for code to be identified as generated, reused, library or original; this is
that record. It lists only files that are in this folder. Files left out of the submission are listed at
the end with the reason.

## Authorship

- **Code written with generative AI.** The scripts, launchers, tests and the figures notebook were written
  with a generative AI assistant (Claude Code) under the author's direction, to requirements and design
  decisions the author set, and reviewed and tested by the author. This is declared in Chapter 5 of the
  report, and the prompts are given in Appendix F. Two test files also say so in their headers.
- **Upstream code.** The five files under `patches/OWL2Vec-Star/` are files of the OWL2Vec\* reference
  implementation (KRR-Oxford/OWL2Vec-Star, commit `e7cdc4d`) with this project's changes applied. Their
  original code is not this project's work; only the changes listed in section 4 are.
- **Made by hand.** The ontology TBox (built in Protégé), the judging verdicts and the raw-data manifest
  were made by the author by hand.
- **Third-party libraries** (pandas, scikit-learn, gensim, rdflib, owlready2, PyKEEN, the Neo4j driver and
  others) are installed from `environment.yml` and are not included here.

## How to read the code tables

- **New:** written for the final design of the project (from 4 September 2026).
- **Carried over, trimmed:** the logic comes from the project's first build, with code for that build's
  dropped design removed (sanctions labels, entity resolution, GLEIF, folds) and paths changed.
- **Carried over, unchanged:** the code is the same as in the first build.

Source commits are in the first build's repository. `sha` is the first 12 hex characters of the source
file's SHA-256 when it was copied.

## 1. Code: new in this build

| file | what it does |
|---|---|
| `scripts/paths.py` | The one place every data and output path is defined. Refuses to write under the shared raw-data folder |
| `scripts/env.py` | The one place credentials are read from `.env`: the Companies House API key and the Neo4j login and database. Never prints a value |
| `scripts/build_scope.py` | Draws the stratified random sample of 49,500 live companies by status (seed 42), after removing the seven legal forms outside the PSC regime, and writes the register-wide address table. Keeps one function, `stratified_sample()`, from the first build's `build_scope.py` (commit `0f667b3`, sha `a2f7389fc4fb`) |
| `scripts/jurisdiction_map.py` | Maps the register's free-text country names onto one name per jurisdiction, using the 112 names of the 2018 Financial Secrecy Index as the vocabulary |
| `scripts/rules.py` | The four rules in one place: each threshold and its source, the Cypher run on Neo4j, and a version computed from the parquet files that predicts what the Cypher returns. Writes nothing |
| `scripts/measure_chain_depth.py` | Measures ownership-chain depth and cycles across the whole register, and what the sample can see of them. Writes nothing |
| `scripts/select_hub_hosts.py` | Picks the real in-sample addresses that may host an address-hub plant: in the right occupancy band, at most 5,000 occupants, and no occupant already flagged by rules 2 to 4 |
| `scripts/transe_config.py` | The fixed TransE settings (PyKEEN 1.10.2, 100 dimensions, L1, 200 epochs, seed 42). Writes nothing |
| `scripts/real_pools.py` | Loads every real distribution the synthetic-company generator copies from: officer rosters, PSC rows, names at their real frequencies, statement kinds, control counts and co-occupancy. `--self-test` |
| `scripts/inject_plants.py` | Generates the synthetic set: 300 plants carrying the hub, chain and controller structures (60 carry two), two nominee officers laid over them, and 200 matched twins. Mints company numbers above the register's maximum, copies everything else from real companies, checks its invariants, and writes the answer key |
| `scripts/leak_check.py` | Tests whether a classifier can tell the synthetic companies from matched real ones on non-structural features alone, before the graph is built. Passes at AUC 0.60 or below. `--self-test` |
| `scripts/audit_synthetic.py` | Three checks before the graph is built: the values in every field, the shape of every date field, and that each typology still separates its own plants. `--self-test` |
| `scripts/structural_probe.py` | Tests whether a classifier can tell a twin from a real company it could have been, using only the shape of its neighbourhood in the graph, against a permutation null. `--self-test` |
| `scripts/build_graph.py` | Builds the one graph in memory that both representations are written from: the sample, the synthetic companies, one hop of corporate owners, the ICIJ layer, ceased filings as `had*` edges, the control counts, and 1,000 held-out edges removed before either writer runs |
| `scripts/build_abox.py` | Writes the populated ontology from the graph model after the hand-built TBox, and the TransE triples file. Rewritten, not copied, from the first build's builder |
| `scripts/load_neo4j.py` | Writes the same graph model to Neo4j and re-counts every label and relationship type. Rewritten, not copied, from the first build's loader |
| `scripts/build_master.py` | One row per in-scope company for inspection and checks: what it filed, its neighbourhood and its rule flags. Holds no synthetic marker and no person's name, and is never an input to any method |
| `scripts/run_rules.py` | Runs the four rules on Neo4j (ceased filings counted, and current filings only) for the 50,000 in-scope companies; writes the full ranking per rule, the red-flag count, the weak labels, the threshold sweeps and a check against the parquet prediction |
| `scripts/measure_prevalence.py` | Puts Global Witness's 2018 figures beside the same measures on the 2026 register |
| `scripts/train_transe.py` | Trains TransE with the fixed settings and writes the entity and relation vectors. Run in the separate `fgu2-transe` environment |
| `scripts/check_representation.py` | After the walk, tests whether the walk corpus or the trained vectors separate synthetic from real companies, and whether synthetic surnames cluster. `--self-test` |
| `scripts/diagnose_representation.py` | Investigates why the OWL2Vec\* vectors still separate the twins, changing one thing at a time (the comparison set, and OWL2Vec\* against TransE). Changes no reported figure. `--self-test` |
| `scripts/score.py` | The three evaluation layers: the embedding detectors, layer 3 (nearest-neighbour gate, link prediction, rule recovery, overlap), layer 2 (recovery of the plants), the layer-1 judging pool, and scoring of the verdicts. The only script that scores against the answer key. `--self-test` |
| `scripts/build_cards.py` | Builds the evidence cards for blind judging from the snapshot tables only, and the blank verdict sheets; never overwrites a sheet that holds verdicts. `--self-test` |
| `scripts/test_graph_rules.py` | Unit tests for `graph_rules.py` on a few invented rows |
| `transfer/run_pipeline.ps1` | Runs the build stages in order (leak check, graph, ontology, Neo4j, equivalence check, rules), logging each and stopping at the first failure |
| `transfer/transe_env.ps1` | Builds and checks the separate TransE environment (Python 3.8.20, torch 2.4.1, PyKEEN 1.10.2) |
| `transfer/ablation_lexical.cfg` | The OWL2Vec\* configuration with the label text switched off, used only for the diagnosis; no Chapter 4 figure comes from it |
| `notebooks/report_figures.ipynb` | Draws every report figure from the result files in this folder and checks the plotted numbers against the report |

## 2. Code: carried over from the first build, trimmed

| file | source (commit, sha) | what changed |
|---|---|---|
| `scripts/graph_rules.py` | `0f667b3`, `d2ae3615e574` | Entity-resolution code removed; `scoped_officers()` takes a file path. The identity rules (company numbers, address clustering, ICIJ address keys, occupancy) are unchanged; one comment reworded |
| `scripts/cleaning/clean_companies.py` | `0f667b3`, `714f50ea4c99` | Paths through `paths.py`; write guard; one comment reworded |
| `scripts/cleaning/clean_psc.py` | `0f667b3`, `cb7495ac7f99` | Paths through `paths.py`; write guard; the registration-number count is now split by owner type (report only) |
| `scripts/cleaning/clean_icij.py` | `ed5ae93`, `6a0b6baf642a` | Paths through `paths.py`; write guard; three comments reworded |
| `scripts/cleaning/normalize.py` | `d6296cf`, `521095110b96` | Comments reworded; no code change |
| `scripts/console_utf8.py` | `0f667b3`, `ded2d2a2ba94` | Two docstring sentences reworded; no code change |
| `scripts/pull_officers.py` | `b6e97b5`, `a481f6804aae` | Key read through `env.py`; writes to `data/scope/`; write guard. Rate limiting and resume logic unchanged |
| `scripts/ingest_officers.py` | `4d6847a`, `d66e745fc9bc` | Reads and writes `data/scope/`; `--src` and `--out` options; write guard. Two defects fixed on 7–8 Sep: the address key now uses premises and both address lines, and postcodes are normalised |
| `scripts/verify_equivalence.py` | `43a5d4a`, `48f49f825217` | Property map rewritten for this graph; credentials through `env.py`; new checks that every held-out edge is absent and every synthetic company present in both representations |
| `scripts/test_verify_equivalence.py` | `43a5d4a` | The first build's test against its own ontology figures removed; the rest updated to this build's property map |
| `scripts/test_owl2vec_streaming.py` | `4643040`, `f811f052b71e` | This build's paths; the uncapped equivalence case at walk depth 4; two cases added for `root_types`. Six cases |
| `transfer/full.cfg` | `236a94c`, `349fe8807106` | This build's paths; `root_types` added (no person is a walk root) |
| `transfer/launch_full.ps1` | `236a94c`, `5707d96349ae` | Finds this folder from its own location; `FG3_PYTHON` names another interpreter; refuses a config without `root_types` or with a path outside this folder |
| `transfer/run_phases.ps1` | `236a94c`, `f3a336aa3c57` | Finds this folder from its own location; `FG3_PYTHON` override |
| `transfer/status_full.ps1` | `236a94c`, `6a7ee584e10f` | Finds this folder from its own location; shows the last training epoch beside the walk checkpoint |
| `transfer/prepare_machine.ps1` | `236a94c`, `ab4a69228016` | Usage comment only |

## 3. Code: carried over from the first build, unchanged

| file | source (commit, sha) |
|---|---|
| `patches/apply_owl2vec_patches.py` | `236a94c`, `893b8e74a77d` (two docstring lines reworded, code identical) |

## 4. Upstream OWL2Vec\* files with this project's changes

Each file below is a file of the reference implementation (KRR-Oxford/OWL2Vec-Star, commit `e7cdc4d`),
stored in the same layout as upstream. `patches/apply_owl2vec_patches.py` copies them into a clone of
the upstream repository, and `--check` reports any file that differs. Only the changes listed are this
project's work.

**Licence.** OWL2Vec-Star is distributed under the Apache License 2.0 (Copyright 2021, University of
Oxford and City, University of London). Its full text is the `LICENSE` file of the upstream repository at
commit `e7cdc4d` (https://github.com/KRR-Oxford/OWL2Vec-Star/blob/e7cdc4d/LICENSE) and at
https://www.apache.org/licenses/LICENSE-2.0. The four files below other than `Streaming.py` are modified
copies of upstream files: this project changed them, and the changes are the ones listed in the table.
`Streaming.py` is not an upstream file. The upstream files carry no copyright header of their own, and
the upstream repository has no NOTICE file.

| file | this project's changes |
|---|---|
| `OWL2Vec_Standalone.py` (sha `3d6bf02db868` when copied from the first build; `5ef26513cb82` as submitted, after this build's changes) | Two-phase run (`--projection_only`, `--from_cache`); streamed corpus; per-root walk cap; numpy and Python seeded, and a capped run refused without `PYTHONHASHSEED`; UTF-8 file handling; nltk `punkt_tab`; `root_types` applied to the walk roots (7 Sep); a marker line in `annotations_pre.txt`; one log line per training epoch (8 Sep). The upstream in-memory path is kept for the tests |
| `owl2vec_star/lib/Streaming.py` (sha `9deec713568f` as submitted; `0cc75edde398` before one comment was reworded on 1 Oct 2026) | **New file, written for this project** and placed in the upstream tree (2 Sep): writes walks to disk with resumable checkpoints and builds a uniformly shuffled corpus on disk |
| `owl2vec_star/lib/RDF2Vec_Embed.py` (sha `f1c0f668307b`) | A `walks_per_graph` parameter (the walk cap); the default keeps upstream behaviour |
| `owl2vec_star/rdf2vec/graph.py` (sha `8f9760e5d1e2`) | Memory-leak fix in `get_neighbors` and `get_inv_neighbors` (31 Aug): `.get(vertex, set())` instead of creating an entry on every lookup |
| `owl2vec_star/rdf2vec/walkers/random.py` (sha `9aacd63ad131`) | `extract_root()`: the walks of one root, de-duplicated and sorted, for the streaming walker |

## 5. Ontology, documents and environment

| file | provenance |
|---|---|
| `ontology/fraudgraphuk.owl` | Built by hand by the author in Protégé on 6 Sep 2026 from an empty ontology, and extended by hand on 7 Sep with the two control-count properties: 211 triples, six classes, twelve object and fourteen data properties, eight proof-of-concept individuals. HermiT and Pellet report it consistent |
| `docs/injector_rules.md` | Specification of `inject_plants.py` and `leak_check.py` (rules R1 to R37), 5 Sep 2026, drafted with the assistant from the author's design decisions |
| `docs/judging_protocol.md` | The layer-1 blind-judging protocol, 7 Sep 2026, written before any ranked list existed; the author set the judging criteria and the assistant drafted the protocol from them |
| `docs/data_quality_report.md` | Carried over from the first build (`0f667b3`, `216e62c70d13`); describes the cleaned register-wide tables. Since added: a status note for this build and this build's officers pull |
| `scripts/fsi2018_secrecy_scores.json` | Third-party data: the 112 jurisdiction scores of the Tax Justice Network's Financial Secrecy Index 2018, carried over unchanged (`fd43168`, `909ac9e906b8`). Used only as a list of jurisdiction names |
| `data/raw/MANIFEST.md` | Kept by hand: the size and SHA-256 of each raw download. The raw files are not included |
| `environment.yml`, `requirements.txt` | The `fraudgraph` environment: `environment.yml` gives the set-up steps and the non-Python requirements and installs the environment; `requirements.txt` records every installed package at its version, and `environment.yml` holds the install to it |
| `requirements-transe.txt` | The installed versions of the separate `fgu2-transe` environment TransE was trained in, recorded on 1 Oct 2026 |
| `README.md` | The project overview: what the pipeline does, its architecture and stages, the frozen configuration, the main results, the checks, the set-up and run order, and what is not included. 1 Oct 2026, drafted with the assistant (Claude Code) from the files in this folder |
| `scripts/PROVENANCE.md` | This file |

## 6. Data and result files, and the script that wrote each

| file | written by |
|---|---|
| `data/scope/scope_strata.md` | `build_scope.py` |
| `data/scope/answer_key.parquet` | `inject_plants.py` |
| `data/scope/leak_check.json` | `leak_check.py` |
| `data/scope/graph_model.json`, `data/scope/heldout_edges.parquet` | `build_graph.py` |
| `data/scope/structural_probe.json` | `structural_probe.py` |
| `data/scope/master.parquet`, `data/scope/master.json` | `build_master.py` |
| `data/scope/representation_check.json` | `check_representation.py` |
| `data/scope/diagnose_representation.json`, `diagnose_representation_ablation.json` | `diagnose_representation.py` (the second from the label-free model) |
| `out/rules/rule_*_all.parquet`, `red_flag_count.parquet`, `weak_label_table.parquet`, `rules_run.json` | `run_rules.py` |
| `out/rules/prevalence_2018_vs_2026.md` | `measure_prevalence.py` (the 2018 column is quoted from Global Witness's published notebook) |
| `out/transe/transe_run.json` | `train_transe.py` |
| `out/full/run_20260912_050750.log` | The patched `OWL2Vec_Standalone.py`, launched by `transfer/launch_full.ps1` and `run_phases.ps1` |
| `out/scores/rank_*.parquet`, `scores.json`, `judging_pool.parquet`, `judging_arm_map.parquet` | `score.py` |
| `out/scores/layer1.json` | `score.py --layer1-score`, from the verdict sheets |
| `out/judging/verdicts.csv`, `repeat_verdicts.csv` | Written blank by `build_cards.py`; every verdict and reason was entered by the author by hand |

## 7. Not in this folder

| left out | why |
|---|---|
| Raw snapshots (23 GB) and the cleaned register tables in `data/processed/` (1.5 GB) | Size, and the cleaned tables hold real people's details. The raw files are identified in `data/raw/MANIFEST.md` |
| `data/scope/officers.parquet`, the other person-level scope files, and `out/judging/cards.md` | They show real people's names, birth years and nationalities, which the project processes but never publishes |
| `ontology/fraudgraphuk_populated.owl`, the OWL2Vec\* model and walk cache (`out/full/`), the label-free model (`out/ablation/`), the TransE vectors and triples (`out/transe/`) | Size (about 3 GB together). Every ranked list built from them is in `out/scores/` |
| `rule_*_current.parquet` | Not needed: their counts are in `rules_run.json` |
| The first build's code | Kept in the first build's repository; the commits and hashes above identify every file taken from it |
