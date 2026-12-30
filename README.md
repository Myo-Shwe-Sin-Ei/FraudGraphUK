# FraudGraphUK - Rules vs Ontology Embeddings vs Knowledge-Graph Embeddings for the MSc Data Science Individual Project

FraudGraphUK is one knowledge graph of UK corporate structures. It combines Companies House company, ownership (PSC) and officer data with the UK-related part of the ICIJ Offshore Leaks database. The project compares three ways of finding suspicious ownership structures on that graph, called **arms**:

1. **Rules:** four hand-written red-flag rules, built on FATF indicators, run as Cypher queries over a Neo4j property graph.
2. **OWL2Vec\*:** ontology embeddings of the same data, written as a lightweight OWL ontology.
3. **TransE:** knowledge-graph embeddings trained on the same triples, used as the structural baseline.

No labelled ground truth exists, so the arms are compared on three label-free layers:

- **Layer 1:** blind judging of each arm's top companies.
- **Layer 2:** recovery of 300 planted synthetic companies.
- **Layer 3:** checks that the embeddings learned the graph.

Built by Myo Shwe Sin Ei as the MSc Data Science individual project at City St George's, University of London, supervised by Ernesto Jiménez-Ruiz (submitted 1 October 2026). No transaction data is used, and the study makes no finding that any entity in it engaged in illegal activity.

---

## 1. Quick reference

**Research question.** On a knowledge graph of UK corporate structures, do learned representations (OWL2Vec\* and TransE) detect suspicious structures better than hand-written rules over the same graph, or find ones the rules miss? And does encoding the graph as an ontology add value beyond its structure alone?

| Objective | Result |
|---|---|
| O1 build the graph twice, verified equal | Met. Neo4j and the populated ontology agree on all 14 node and edge classes and on property coverage: 467,270 nodes, 601,963 edges |
| O2 plant synthetic structures that pass a leak check | Met. AUC 0.506 / 0.470 on the 200 twins and 0.530 / 0.470 on the 339 companies without a nominee (pass at ≤ 0.60) |
| O3 four Cypher rules, thresholds fixed in advance | Met. No rule flagged a company its independent prediction did not; the 250, 125 and 19 predicted but not flagged are all explained by held-out edges |
| O4 train both embedding arms with fixed hyperparameters | Met. Link-prediction MRR 0.114 (OWL2Vec\*) and 0.260 (TransE) against chance 0.0515, i.e. 2.2× and 5.0× chance |
| O5 score every arm on three label-free layers | Met. Layers 3, 2 and 1 each reported with intervals and against random selection |

### Headline results

| Arm (judged list) | Layer 1: precision at 100 [Wilson 95%] | Layer 2: best AUC for the 300 plants |
|---|---|---|
| Rules (red-flag count) | **0.20** [0.13, 0.29] | **0.784** (controller rule) |
| OWL2Vec\* (isolation forest) | 0.01 [0.00, 0.05] | 0.617 (logistic regression) |
| TransE (isolation forest) | 0.01 [0.00, 0.05] | 0.696 (cosine) |
| Random selection | 0.02 [0.00, 0.11] (1 of 49) | 0.472 |

The rules' top 100 was the only list judged suspicious above the base rate (Fisher's exact test, p = 0.002), and it differed from each embedding arm at p < 0.001. Both embedding arms learned the graph (layer 3) but didn't turn that into better rankings. The lightweight ontology added nothing measurable over TransE.

### Contributions

1. A registry knowledge graph written as a Neo4j graph and as an OWL ontology over a hand-built TBox, verified equivalent.
2. A seeded injector of planted synthetic companies carrying known typologies, with matched benign twins as controls and an answer key kept outside the graph.
3. A three-layer, label-free evaluation with the full set of blind judgements and results withheld due to concerning real companies.

### Project information

| | |
|---|---|
| Tools | Python (pandas, scikit-learn), Neo4j with Cypher, Protégé with HermiT and Pellet, gensim through a patched OWL2Vec\*, PyKEEN |
| Main environment | Python 3.8.20 (OWL2Vec\* needs 3.7 or 3.8), numpy 1.24.4, pandas 2.0.3, scikit-learn 1.3.2, gensim 4.3.3, rdflib 7.1.1, owlready2 0.46 |
| TransE environment | Python 3.8.20, torch 2.4.1 (CUDA 12.1), PyKEEN 1.10.2 |
| Graph database | Neo4j Enterprise 2026.07.1 |
| Data | Companies House basic company data and PSC snapshots (July 2026), officers from the Companies House API, ICIJ Offshore Leaks (March 2025), 2018 Financial Secrecy Index (jurisdiction names) |
| Register cleaned | 5,734,779 live companies, 14,810,515 PSC filings (935,467 company-to-company), 913,070 PSC statements |
| Scope | 49,500 live companies (stratified random sample by status, seed 42) + 500 synthetic = 50,000 |
| Graph | 134,340 companies (50,000 in scope, 7,586 from ownership expansion, 76,754 ICIJ entities); 467,270 nodes, 601,963 edges; 3,503,903 ABox triples |
| Ontology | 6 classes, 12 object properties, 14 data properties, 211 triples |
| Ranked lists compared | 14: four rules, the red-flag count, four detectors per embedding arm, and a random ordering |
| Blind judging | 344 companies (294 from the three judged lists + 50 random); 23 judged A; 68 judged twice, kappa 1.00 |
| Hardware | Windows 11 laptop, 16 GB RAM, NVIDIA RTX 4060 Laptop GPU (8 GB) |
| Sample size | 0.86% of the live register |

---

## 2. System architecture

One graph model is built in memory and written twice, so all three arms read exactly the same data.

```
   ┌───────────────────────────────────────────────────────────────────────┐
   │ Public data: Companies House company and PSC snapshots (July 2026),   │
   │ officers from the Companies House API, ICIJ Offshore Leaks (2025)     │
   └───────────────────────────────────┬───────────────────────────────────┘
                                       │
                      ┌────────────────▼────────────────┐
                      │ Register-wide cleaning          │
                      │ 5.7M companies, 14.8M filings   │
                      │ premises clustered by spelling  │
                      └────────────────┬────────────────┘
                                       │
                      ┌────────────────▼────────────────┐
                      │ Scope                           │
                      │ 49,500 live companies, seed 42  │
                      │ + officers, one hop of owners   │
                      └────────────────┬────────────────┘
                                       │
                      ┌────────────────▼────────────────┐
                      │ Synthetic set                   │
                      │ 300 plants + 200 benign twins   │
                      │ leak check AUC ≤ 0.60 first     │
                      └────────────────┬────────────────┘
                                       │
                      ┌────────────────▼────────────────┐
                      │ One in-memory graph model       │
                      │ 1,000 held-out edges removed    │
                      └───────┬─────────────────┬───────┘
                              │                 │
                ┌─────────────┘                 └───────┐
                │                                       │
     ┌──────────▼──────────┐             ┌──────────────▼──────────────┐
     │ Neo4j               │             │ Populated OWL ontology      │
     │ property graph      │             │ + object-property triples   │
     └──────────┬──────────┘             └──────┬───────────────┬──────┘
                │  both counted, equal (O1)     │               │
     ┌──────────▼──────────┐             ┌──────▼──────┐ ┌──────▼──────┐
     │ Rules arm           │             │ OWL2Vec*    │ │ TransE      │
     │ 4 Cypher rules      │             │ walks +     │ │ PyKEEN on   │
     │ + red-flag count    │             │ word2vec    │ │ the triples │
     └──────────┬──────────┘             └──────┬──────┘ └──────┬──────┘
                └──────────────────────┬────────┴───────────────┘
                      ┌────────────────▼────────────────┐
                      │ 14 ranked lists of 50,000       │
                      │ layer 3 · layer 2 · layer 1     │
                      └─────────────────────────────────┘
```

The contrast under test is **hand-written rules against representation learning**, not Neo4j against OWL2Vec\*. Rules are precise, interpretable and follow paths of any length, but they only find what has been written down. Ontology embeddings are approximate, limited by walk depth (six here) and shaped by the class hierarchy and labels. TransE is approximate and reads only triples. This leads to three commitments:

1. The evaluation is label-free, and each layer states what it can claim.
2. Both learned arms use the same input graph.
3. Rule thresholds come from the literature or were fixed before the plants existed, with no tuning.

If the embeddings surface the same companies as the rules, the rules are enough. If they surface different companies that are judged suspicious blind, they have found structure the rules miss. If OWL2Vec\* and TransE perform alike, the ontology adds nothing.

---

## 3. Stage-by-stage walkthrough

### Data and scope

**What it does.** Cleans the full register and draws the sample:
- Normalises name and postcode strings across the whole register (5,734,779 live companies, 14,810,515 PSC filings, 913,070 statements).
- Draws a stratified random sample of 49,500 live companies by status (seed 42), after excluding legal forms outside the PSC regime (1.84%).
- Adds every owner, officer, address and jurisdiction linked to a sampled company.
- When a sampled company has a corporate owner, reads that owner's own filing one hop further.

**Design decisions fixed from an exploratory register profile** (person fields masked):
- 73.1% of companies were incorporated since 2015, so synthetic companies take their dates from nearby real companies.
- About 15.1% of ownership records are ceased, so history is stored as separate edges.
- A long tail of owners controls hundreds or thousands of companies, so the controller rule counts across the whole register.
- About 22.5% of companies sit at an exact address string holding over 100 companies (30.2% after clustering spelling variants), so the hub rule ranks rather than flags.

**Design rationale.**
- *Register-wide cleaning, sample-wide graph.* Pulling officers for and walking all 5.7 million companies was beyond the budget. Control counts and address occupancy are still measured on the whole register.
- *Never sampled on rule signals.* The sample isn't selected on anything the rules read, so no arm is favoured.
- *One-hop owner expansion.* Without it, the layering rule would fire on 20 sampled companies instead of 1,918 (before held-out edges are removed).
- *Officers keyed by Companies House `person_number`.* Merging officers on name and birth year would create 3,602 duplicate keys (2.37%) that are really different people. PSCs have no ID number, so they're keyed on name and birth year.
- *Postcodes are not addresses.* 159 postcodes hold more than 1,000 companies and one holds 88,424. Addresses are keyed on premises and clustered by spelling within a postcode, using token-subset matching under union-find; 48 spellings of one virtual office resolved to one location. The 29 postcodes too dense to cluster use exact keys.

### Ontology

**What it does.** Defines a lightweight, factual TBox built by hand in Protégé with the NeOn methodology, and checked consistent with HermiT and Pellet.

| Class | Superclass | Note |
|---|---|---|
| Agent | - | anything that can own or serve a company |
| Person | Agent | a natural person; disjoint with Organisation |
| Organisation | Agent | a legal person that isn't a natural person |
| Company | Organisation | a company on the UK register or an ICIJ entity |
| Address | - | a premises |
| Jurisdiction | - | one per resolved jurisdiction name |

Object properties include `hasOfficer` / `hadOfficer`, `hasBeneficialOwner` / `hadBeneficialOwner`, `registeredAt`, `locatedAt`, `incorporatedIn`, `intermediaryFor` and the symmetric `linkedTo`. Data properties include `controlCount` and `controlCountCurrent`.

**Design rationale.**
- *No "suspicious" or threshold axioms.* The data model doesn't encode the claim under test.
- *Ceased filings become `had*` edges,* not linked to their current counterparts, so a dismantled chain is never read as current.
- *Ownership is neither transitive nor asymmetric.* Transitivity would erase chain depth; asymmetry would make circular ownership inconsistent.
- *Register-wide control counts as data properties.* In a 0.86% sample, the busiest real owner controls 24 companies, against 2,220 register-wide on current filings (5,802 including ceased ones).
- *Built, not reused.* euBusinessGraph, the Beneficial Ownership Data Standard (a JSON schema, not OWL) and FIBO were considered. FIBO is a large family of ontologies built for financial contracts, far beyond the lightweight register model needed here.

### Knowledge base construction

**What it does.** Writes the one in-memory graph model to a Neo4j property graph and to a populated OWL ontology (from which TransE's object-property triples are taken), through a common identity module. Then counts both independently and compares every node and edge class and property.

**Design rationale.**
- *Why a knowledge graph.* Each typology is a relationship between entities, not a property of one company. A flat table stores only counts chosen in advance and loses the chain itself. A relational database needs a self-join per hop, while a graph query follows the chain directly.
- *Joining four sources.* The sources use different identifiers (company numbers, officer IDs, PSC names with birth years, ICIJ nodes). A graph joins them at shared entities without one schema for all.
- *ICIJ joins by address only.* Of 10,873 ICIJ registration numbers recorded in the register, 99.87% failed name verification, so ICIJ nodes join register companies only through a shared address or location.
- *Why a walk-based ontology embedding.* The register records facts, not definitions, so there are no restriction axioms. Embeddings that model axioms geometrically would have very little to encode. Graph neural networks would need labelled nodes.

### Synthetic typologies and benign twins (O2)

**What it does.** Adds 500 synthetic companies: 300 plants and 200 benign twins. Each typology is sized above and below its rule's threshold, so every rule has a real miss rate.

| Typology | Companies | Structures and sizes | Where the cut is |
|---|---:|---|---|
| address hub | 80 | one plant per real in-sample host; 20 hosts in each band of 40–60, 150–300, 300–700 and 1,400–5,000 occupants | rule cuts above 100; the lowest band is below it |
| ownership layering | 90 | 21 chains of depth 2, 3, 4 and 5 | rule cuts at depth two, counted upward |
| outlier controller | 190 | five invented owners of 101, 40, 19, 15 and 15 companies | one structure above the cut, four below |
| outlier officer (overlay) | 161 | two invented nominees on 101 and 60 companies | one above the cut, one below |
| benign twins | 200 | one each for 200 plants, matched on industry, status, age and filing completeness | ordinary structure; no rule fires |

Sixty plants carry two typologies. The answer key stays outside the graph, and no rule or embedding reads it.

**Algorithm.** Each synthetic company copies one real company's record whole, and takes its officer roster and ownership rows from a second real company of the same industry, status and age. Only identities are minted: company numbers, company names and people's names, built from the register's own name tokens at their real frequencies. No real person is linked to a synthetic company and no real company is changed. Every size is re-measured with the rules' own counting functions before the answer key is written.

**The leak check.** Before either representation is built, gradient-boosted and logistic classifiers (5-fold CV) try to tell each synthetic company from five matched real companies, using 29 non-structural variables. The pass line is AUC ≤ 0.60, fixed before generation. That's about four standard errors above chance for 200 twins, and inside the 0.5–0.7 range usually read as poor discrimination. Structural variables and the company number are excluded. A structural probe of neighbourhood shape and a representation check of the trained vectors cover what a tabular check can't see.

**Design rationale.**
- *Twins as controls.* A detector that ranks twins highly is detecting "synthetic", not a structure.
- *Regenerated from scratch.* An earlier set passed the leak check at 0.53, but its trained vectors separated the twins at 0.82 and the structural counts at 0.927. All synthetic officers were British, each twin had one owner of one company, and names came from only 22 surnames. The generator was revised, and the set, graph and embeddings were rebuilt. Reaching the final pass took eight failed attempts, each exposing a real defect through permutation importance.

### Rule-based detection (O3)

**What it does.** Four Cypher queries each give a full ranking of all 50,000 companies. A fifth list, the **red-flag count**, counts how many of the four fire for each company (Global Witness's design). All four rules use FATF indicators (FATF and Egmont Group, 2018, Annex E).

| Rule | Flags / ranks a company when | Threshold source |
|---|---|---|
| 1 address hub | its address holds more than 100 companies register-wide; ordered by occupancy | Global Witness (2018) filtering |
| 2 ownership layering | it sits two or more company-to-company hops down a chain, cycles included; ordered by depth | this project |
| 3 outlier controller | an owner controls more than 100 companies register-wide | Global Witness (2018) |
| 4 outlier officer | an officer holds more than 100 appointments (FATF's mass nominee director) | Global Witness (2018) |

**Design rationale.**
- *No tuning.* Thresholds were taken from the literature or fixed before the plants existed.
- *The hub rule ranks rather than flags,* because about 30% of companies qualify.
- *Layering cuts at two hops* because the one-hop owner expansion is complete at that depth.
- *Ceased filings count,* as evidence of dismantled structures. On current filings alone the officer rule would flag no companies.
- *Known over-flagging.* The name-and-birth-year key over-merges people by about 2.4%, so the controller rule over-flags by at least that much.
- *A fifth rule was dropped.* A corporate owner in a high-secrecy jurisdiction was removed because 79 of 112 jurisdictions cleared its threshold.
- *The "no PSC" statement is read by the judge, not flagged,* because it's a declaration, not a structure.
- *Independent prediction.* Each rule has a separate prediction of what the Cypher will return, and the live result must match it (O3).

### Embedding-based detection (O4)

**What it does.** OWL2Vec\* walks the populated ontology and trains word2vec on the walks and labels. TransE is trained by PyKEEN on the graph's 601,963 object-property triples. Each set of vectors feeds four detectors:

| Detector | Trained on | Role |
|---|---|---|
| Isolation forest | nothing (unsupervised) | owes nothing to the rules; the judged list for each arm |
| Random forest | "at least one rule fired" (weak label), scored out of fold | rule-guided |
| Logistic regression | same weak label, scored out of fold | rule-guided |
| Cosine to the centroid of rule-flagged companies | rule flags | used only if the nearest-neighbour gate passes |

**Design rationale.**
- *Walk settings.* Depth 6 (three company-to-company steps), at most 100 walks per root. Person entities aren't used as roots because they cost about three times as much per root, and their edges are still walked from the company side.
- *Raw random walks, not Weisfeiler-Lehman,* because that variant obscures the co-occurrence of companies sharing an address.
- *A streaming walker.* The reference walker held every walk in memory, which didn't fit the laptop. It was modified to stream walks to disk, and tested to produce an identical multiset of sentences.
- *No tuning.* Hyperparameters are the reference defaults; only walk depth, walk cap and epochs (5 instead of 10) differ. Tuning could only have been judged against the plants.
- *IRI vectors only.* The question is structural, so detectors read only the vector learned for each entity's identifier. A company's word vector is just the mean of its name tokens, and TransE has no lexical vector. This is the weakest OWL2Vec\* setting in Chen et al. (2021), so the arm is deliberately weakened but fair.
- *Length-normalised before the isolation forest,* because a vector's length reflects how often its token was trained.
- *TransE as the baseline.* It learns only from triples, so it shows what the class hierarchy and labels add. It's known to struggle where many entities share one resource, such as one address with many companies, so a poor TransE result is evidence about translational embeddings of this graph, not about knowledge-graph embeddings in general.

---

## 4. Frozen configuration

All values were fixed before the graph existed. Each arm was trained once.

| Setting | Value |
|---|---|
| OWL2Vec\* walker | raw random walks, depth 6, at most 100 walks per root |
| OWL2Vec\* walk roots | every entity type except persons |
| OWL2Vec\* training | reference defaults, 5 epochs; detectors read the IRI vector only |
| TransE | PyKEEN 1.10.2; 601,963 triples with inverses; 100 dimensions; L1 score; margin-ranking loss; 25 negatives per positive; 200 epochs |
| Rule thresholds | hub > 100 (register-wide), layering ≥ 2 hops, controller > 100 (register-wide), officer > 100 appointments |
| Leak-check criterion | AUC ≤ 0.60 on the readings with no typology |
| Held-out edges (layer 3) | 1,000: 500 registered addresses (half at occupancy ≤ 100, half higher) and 500 current ownership links |
| Seed | 42 for every random step |

---

## 5. Evaluation design (O5)

The original criterion, recall against sanctioned companies, failed for three reasons:
- Designations are often political.
- Of the 127 companies the designations resolved to, three of the four typologies showed no separation or the wrong sign, and none of 22 other label sources was usable.
- Such labels break the random-selection assumption of positive-unlabelled evaluation.

Three label-free layers replace it. They're named in order of evidential importance and reported in reverse, because each depends on the one before.

| Layer | What it reads | What it can claim |
|---|---|---|
| 3 instrument checks | the embedding vectors | the embeddings learned the graph |
| 2 recovery of planted structures | each full ranking against the answer key | recall for the planted structures only |
| 1 blind precision | each arm's top 100 real companies, judged blind | whether surfaced companies look like concealment |

**Layer 3.** 1,000 edges of ordinary real companies are removed before training, and each is kept reconstructable by leaving both endpoints another edge. Each true endpoint is ranked against 100 random candidates of its type. MRR is compared with its chance value of 0.0515, and vectors that fail this aren't interpreted. A **nearest-neighbour gate** asks, for 50 probe companies, whether a company at the same address is among the 10 nearest neighbours, compared with chance. **Rule recovery** tests whether each detector ranks each rule's flagged companies highly. **Rank-biased overlap** measures how far the arms' top companies overlap.

**Layer 2.** Every list is scored over its entire ranking: AUC with a DeLong interval, average precision, median rank, recall at 100, 300 and 500, and chance-adjusted precision, all against a seeded random ordering. Twins in each top k give the false-positive rate.

**Layer 1.** Each judged list contributes its first 100 real companies: the red-flag count for the rules, and the isolation forest for each embedding arm, as the only embedding detector that owes nothing to the rules. These are pooled with 50 random companies, shuffled and stripped of the arm that ranked them. From an evidence card, each company is given a verdict:
- **A:** a structure consistent with concealment.
- **B:** ordinary.
- **C:** cannot tell.

Precision at 25, 50 and 100 is reported with Wilson intervals against the random base rate. One-fifth of the pool is judged twice for Cohen's kappa. Arms are compared with an exact McNemar-type test on the A verdicts only one arm surfaced, and with Fisher's exact test.

**Honest caveat.** The judging protocol and the three judged lists were fixed before any ranking existed, but the choice of statistical tests was made after all verdicts were given.

---

## 6. Results

### 6.1 The graph (O1)

| | Neo4j | Populated OWL |
|---|---|---|
| Company / Person / Organisation | 134,340 / 255,789 / 13,112 | equal |
| Address / Jurisdiction | 63,970 / 59 | equal |
| hasOfficer / hadOfficer | 188,555 / 78,594 | equal |
| hasBeneficialOwner / hadBeneficialOwner | 65,976 / 16,738 | equal |
| registeredAt / incorporatedIn / other | 59,516 / 115,878 / 76,706 | equal |
| nodes / edges | 467,270 / 601,963 | equal |

OWL2Vec\* ran for 52 h 13 min over 211,491 roots and 21,149,100 random walks, with 1,929,378 unique training tokens. TransE trained in 125.3 min, with loss falling from 0.635 to 0.0089.

### 6.2 The planted set and its checks (O2)

AUC separating synthetic from matched real companies (gradient boosting / logistic regression); pass at ≤ 0.60.

| Check | Reading | Result |
|---|---|---|
| leak check, non-structural variables | 200 twins vs matched real | 0.506 / 0.470, pass |
| | 339 companies without a nominee | 0.530 / 0.470, pass |
| | all 500, typology included | 0.659 / 0.636, reported, not a criterion |
| structural probe | twins vs companies a twin could have been | 0.546, inside the permutation null (max 0.561) |
| representation, OWL2Vec\* | twins, normalised vectors | 0.610 / 0.744, fail |
| | surname tokens, mean pairwise cosine | 0.383 against 0.332 matched real, fail |
| representation, TransE | twins, normalised vectors | 0.567 / 0.567, pass |

The full 500-company reading isn't a criterion, because the officer overlay gives the companies under its name a single nationality and birth year, which is the typology itself.

Some residual separation remains in the OWL2Vec\* vectors only. It isn't caused by the address policy (0.744 → 0.709 with occupancy matched) or the lexical document (0.754 without it), and TransE doesn't share it. So the OWL2Vec\* layer-2 figures are an upper bound, but a tight one: the twin false-positive rate is at most 0.005 at 300 and 0.010 at 500, against a plant base rate of 0.006.

### 6.3 Layer 3 - did the embeddings learn the graph?

| Arm | Nearest-neighbour hit rate (chance about 0.0006) | Link-prediction MRR (chance 0.0515) | Hits@10 |
|---|---:|---:|---:|
| OWL2Vec\* | 0.32 (about 490× chance) | 0.114 | 0.199 |
| TransE | 0.12 (about 200× chance) | **0.260** | **0.389** |

Both arms pass the gates. On the 1,000 held-out edges, TransE ranked the true endpoint first 18.6% of the time and OWL2Vec\* 6.0%. By relation:

| Relation | TransE MRR | OWL2Vec\* MRR |
|---|---:|---:|
| ownership | 0.352 | 0.106 |
| location | 0.167 | 0.121 |

**Rule recovery** (AUC of each detector against each rule's flagged set; rule-trained detectors scored out of fold):

| Detector | Hub | Layering | Controller | Officer | Red-flag count |
|---|---:|---:|---:|---:|---:|
| random | 0.500 | 0.496 | 0.520 | 0.507 | 0.499 |
| OWL2Vec\* isolation forest | 0.435 | 0.707 | 0.521 | 0.666 | 0.469 |
| OWL2Vec\* random forest | 0.812 | 0.642 | 0.709 | 0.705 | 0.809 |
| OWL2Vec\* logistic regression | **0.846** | 0.661 | 0.733 | 0.694 | **0.841** |
| OWL2Vec\* cosine | 0.663 | 0.225 | 0.480 | 0.310 | 0.610 |
| TransE isolation forest | 0.483 | 0.624 | 0.466 | 0.538 | 0.498 |
| TransE random forest | 0.650 | 0.658 | 0.662 | **0.868** | 0.676 |
| TransE logistic regression | 0.611 | 0.574 | 0.603 | 0.785 | 0.625 |
| TransE cosine | 0.580 | 0.529 | 0.615 | 0.653 | 0.586 |

Once trained on the companies a rule flags, the vectors show they contain the typologies. The unsupervised isolation forests recover little beyond chance, except the layering typology on both arms and the officer typology on OWL2Vec\*. The OWL2Vec\* cosine detector is inverted for layering and officer because 89% of the flagged centroid is hub-flagged.

**Overlap.** Complementarity between arms is limited:
- No pair of lists from two different arms has a rank-biased overlap above 0.068 (the hub rule against TransE's random forest, with eleven companies in common).
- The rules' judged list shares no company with either embedding arm's top 100.
- The hub rule and the red-flag count share no top-100 companies yet have a full-ranking Spearman correlation of 0.94. That's why the top-weighted measure is the one read.

### 6.4 Layer 2 - recovery of the 300 plants among 50,000 companies

| List | AUC [95%] | Recall at 100 / 300 / 500 | Chains (21) at 300 | Controllers (5) at 300 |
|---|---|---|---:|---:|
| random | 0.472 [0.440, 0.504] | 0.003 / 0.007 / 0.010 | 0.000 | 0.2 |
| rules: address hub | 0.550 [0.530, 0.570] | 0.000 / 0.000 / 0.000 | 0.000 | 0.0 |
| rules: layering | 0.574 [0.549, 0.599] | **0.050 / 0.090 / 0.100** | **0.667** | **0.8** |
| rules: controller | **0.784** [0.749, 0.819] | 0.000 / 0.000 / 0.010 | 0.000 | 0.0 |
| rules: officer | 0.764 [0.735, 0.793] | 0.000 / 0.000 / 0.000 | 0.000 | 0.0 |
| rules: red-flag count | 0.719 [0.695, 0.742] | 0.010 / 0.050 / 0.053 | 0.238 | 0.2 |
| OWL2Vec\* isolation forest | 0.464 [0.431, 0.497] | 0.003 / 0.003 / 0.007 | 0.000 | 0.0 |
| OWL2Vec\* random forest | 0.594 [0.566, 0.623] | 0.000 / 0.000 / 0.000 | 0.000 | 0.0 |
| OWL2Vec\* logistic regression | 0.617 [0.591, 0.643] | 0.000 / 0.003 / 0.007 | 0.000 | 0.0 |
| OWL2Vec\* cosine | 0.516 [0.481, 0.551] | 0.007 / 0.010 / 0.013 | 0.000 | 0.2 |
| TransE isolation forest | 0.397 [0.364, 0.429] | 0.000 / 0.000 / 0.000 | 0.000 | 0.0 |
| TransE random forest | 0.612 [0.586, 0.638] | 0.000 / 0.000 / 0.000 | 0.000 | 0.0 |
| TransE logistic regression | 0.474 [0.444, 0.504] | 0.000 / 0.000 / 0.000 | 0.000 | 0.0 |
| TransE cosine | 0.696 [0.667, 0.724] | 0.007 / 0.017 / 0.033 | 0.000 | 0.4 |

**Reading the table.**
- *The rule lists behaved as designed,* with a step at each rule's threshold.
- *The hub rule reached only 0.550,* because its plants sat at hosts of 40 to 5,000 occupants while 2,688 real companies sat at busier addresses.
- *The controller and officer rules separated the plants* (0.784, 0.764), but recall at each cut was essentially zero. Plants sized just above the thresholds ranked below real companies with larger counts. The controller rule only reached recall 0.34 just past k = 500, inside a tied block at a depth no investigator was assumed to read.
- *The layering rule is the exception:* about 9% of plants and 14 of 21 chains at 300.
- *TransE cosine reached 0.696;* no OWL2Vec\* detector exceeded it, and both isolation forests fell below 0.5. To an anomaly detector, the plants look less unusual than the register's largest company groups.
- *No embedding list placed more than 1.7% of the plants in its top 300.* TransE cosine found two of five controller structures against random's one. But one of them was the 101-company structure, which a random ordering would include in its top 300 with a probability of about 0.45.

**Recall at 300 per typology** (typologies overlap, so a company can count twice; lists with zero everywhere omitted):

| List | Hub (80) | Chain (90) | Controller (190) | Officer overlay (161) |
|---|---:|---:|---:|---:|
| random | 0.000 | 0.000 | 0.011 | 0.012 |
| rules: layering | 0.025 | **0.300** | 0.037 | **0.124** |
| rules: red-flag count | **0.163** | 0.078 | **0.047** | 0.081 |
| OWL2Vec\* isolation forest | 0.013 | 0.000 | 0.000 | 0.006 |
| OWL2Vec\* logistic regression | 0.013 | 0.000 | 0.000 | 0.000 |
| OWL2Vec\* cosine | 0.037 | 0.000 | 0.005 | 0.012 |
| TransE cosine | 0.013 | 0.000 | 0.026 | 0.012 |

No embedding list exceeds 4% for any typology.

### 6.5 Layer 1 - blind precision

The pool held 344 companies: 294 from the three judged lists and 50 random. Each was judged to one standard before the arm map was opened. A mailbox address alone, a "no PSC" statement explained by its legal form, or a chain ending in a named group all count as ordinary.

| Judged list | @25 | @50 | @100 |
|---|---|---|---|
| rules: red-flag count | **0.36** [0.20, 0.55] | **0.18** [0.10, 0.31] | **0.20** [0.13, 0.29] |
| OWL2Vec\* isolation forest | 0.00 [0.00, 0.13] | 0.00 [0.00, 0.07] | 0.01 [0.00, 0.05] |
| TransE isolation forest | 0.04 [0.01, 0.20] | 0.02 [0.00, 0.10] | 0.01 [0.00, 0.05] |
| base rate, 50 random companies | - | - | 0.02 [0.00, 0.11] |

| Arms | Shared A | b | c | p (exact binomial) | p (Fisher) |
|---|---:|---:|---:|---|---|
| rules vs OWL2Vec\* | 0 | 20 | 1 | < 0.001 | < 0.001 |
| rules vs TransE | 0 | 20 | 1 | < 0.001 | < 0.001 |
| OWL2Vec\* vs TransE | 6 | 1 | 1 | 1.000, underpowered | 1.000 |

**Key findings.**
- *Only the rules arm beat the base rate:* 20 of 100, interval 0.13–0.29, against 1 of 49 at random (the fiftieth random company was judged C). Fisher's exact test gives p = 0.002. Both embedding arms sat at the base rate.
- *Why precision dips and recovers* (0.36 at 25, 0.18 at 50, 0.20 at 100): companies with three or four flags are presented first.
- *Agreement is perfect but uninformative.* All 68 repeat judgements matched (kappa = 1.00). With 66 B against 2 A, though, one changed verdict would have put kappa between 0.66 and 0.79, so no claim about reliability is made.
- *Plants removed first.* Synthetic companies were stripped from each list before judging, and no judged list lost more than 3. Before stripping, the raw top 100s held 15 plants for the layering rule, 3 for the red-flag count, 2 for each cosine detector and 1 each for the OWL2Vec\* isolation forest and the random ordering.

**What the judge found.** Of the 23 companies judged A, 19 fall into five shape types, and none of them is a count:
- 5 controlled by one nominee company that controls over a thousand
- 4 non-trading vehicle companies whose corporate trustee ceased on a single day and was replaced by a "no registrable person" statement
- 5 professionally administered vehicle companies held for an unnamed party
- 2 with an owner filed without a country or registration number
- 3 private trust vehicles held by two separate trustee companies

Within the rules' 100, six of the eleven companies with a "no PSC" statement were judged A (0.55, interval 0.28–0.79), against 14 of the 89 without one (0.16). Outside that list, none of the 87 companies with the statement was judged A. Alongside a structure, the statement contradicts the filings. The numbers are small enough to indicate a direction only.

### 6.6 Threshold sensitivity and prevalence

| Rule | Flags, ceased filings counted (headline) | Flags, current filings only |
|---|---:|---:|
| address hub | 14,966 | 14,966 |
| ownership layering | 1,841 | 1,455 |
| outlier controller | 600 | 249 |
| outlier officer | 1,148 | 0 |

Held-out edges removed 250, 125 and 19 companies from the first three sets, so the figures are conservative. The flagged sets change smoothly as thresholds move; for example, the controller rule flags 1,583 companies at 25 and 227 at 500. 163 real companies fire three or more of the four rules.

**Compared with Global Witness (2018):**

| Red flag | Global Witness, March 2018 | Register, July 2026 | Sample |
|---|---:|---:|---:|
| "no PSC" statement filed | 8.18% | 6.16% | 6.14% |
| individuals controlling more than 100 companies | 31 | 132 | - |
| companies controlled by such an individual | 0.22% | 0.23% | 0.24% |
| companies in a circular control structure | 0.01% | 0.02% | 0.03% |
| companies at an address holding more than 1,000 | 5.02% | 9.33% | 9.46% |

Every structural rate is at least as high in 2026. The "no PSC" rate is lower. Global Witness's person key splits one individual into several, while this project's key merges them. Public data also can't separate growth, the register's age and identity verification. So the 2026 figures are a reference point for evaluating the Economic Crime and Corporate Transparency Act 2023, not an assessment of it.

---

## 7. Discussion

**The rules won.** In layer 1, twenty of the rules arm's top 100 were judged consistent with concealment against a base rate of 0.02; each embedding arm found one. In layer 2 the best rule rankings reached AUC 0.784 and 0.764 against 0.696. At a depth a person can read, the layering rule recovered 9% of the plants and two-thirds of the chains, while no embedding list recovered more than 1.7% of the plants or a single chain.

**The embeddings learned the graph; the decision step failed.** Both spaces captured co-location and reconstructed held-out edges above chance, and rule-trained detectors recovered the hub typology at 0.846. But an isolation forest ranks the statistically unusual, and on this register the unusual are large, transparent groups rather than concealment.

**The ontology added nothing measurable.** The two embedding arms differ, often by more than the DeLong interval, but in no consistent direction, and they're indistinguishable on the judged lists. OWL2Vec\* was worse at link prediction but placed co-located companies together more often. With a shallow TBox and company names as labels, the hierarchy and labels add very little the triples don't already hold. This is consistent with OWL2Vec\*'s gains coming mainly from its lexical channel (Chen et al., 2021).

**Complementary in coverage, not in yield.** The arms' top 100s barely overlap, but the companies only the embeddings surfaced were judged at the base rate. The plants weren't easier to find than the register's own companies, as the design had assumed: sized at or below the rules' cuts and with nothing else distinctive, they ranked below the register's largest groups.

**The signal is in history and statements.** A verdict rests on things like a nominee that withdrew or trustees that all ceased on one day, and no rule reads these. One of the two most common shapes the judge found, a nominee controlling over a thousand companies, matches a risk named in the UK's 2025 National Risk Assessment (para. 5.235).

### What this means in practice

- **Use a red-flag count as a cheap first triage.** Four fixed thresholds give a top 25 in which about one-third is worth examining, about 18× the base rate. Read its output as shapes to examine, not as offenders.
- **Registry analysis should use filing history and statements,** for example checks qualified by a "no PSC" statement.
- **Test synthetic sets early, on a small graph, in the representation they'll be scored in.** A tabular leak check alone isn't enough.

---

## 8. Run times

Measured on a laptop with 16 GB RAM and an 8 GB GPU. Every long run was rehearsed first on a 300-company graph.

| Run | Duration |
|---|---|
| Officers pull from the Companies House API, 49,500 companies | about 0.66 s per company |
| Equivalence check, property graph vs populated ontology | 4.5 min |
| Four Cypher rules on the live database, with the prediction check | 4.7 min |
| TransE, 200 epochs on the laptop GPU | 125.3 min |
| OWL2Vec\* walk and word2vec training, 211,491 roots | 52 h 13 min |
| Scoring all fourteen ranked lists on layers 2 and 3 | about an hour |

---

## 9. Limitations and threats to validity

- **No external ground truth.** The layers support narrower claims. A plant is a shape, not money laundering. With only one structure above each of the controller and officer cuts, per-structure recovery for those rules is a found-or-not reading.
- **Residual OWL2Vec\* separation.** Its vectors still separate twins from matched real companies above the criterion, probably because the twins' officers and owners exist only in synthetic walks. TransE doesn't show it.
- **One sample, one run per arm.** The graph covers 0.86% of the register, which truncates chains and controller networks (the largest controller degree in the graph is 24, against 2,220 in the register). Each arm was trained once, untuned, and OWL2Vec\* has no published evaluation at this scale.
- **The officer rule covers the sample only,** because officers were pulled only for sampled companies. The controller rule reads a register-wide control count the embeddings can't read, built on identity keys that over-merge people.
- **Methods not evaluated:** the Weisfeiler-Lehman walker, person roots, rotational and bilinear models, supervised detectors and graph neural networks.
- **One judge.** The ranking of the arms is consistent, but no claim is made about absolute precision or reliability.
- **Layer 1 is asymmetric.** The rules are judged on their designed list; each embedding arm on its isolation forest, which was its weakest layer-2 detector (AUC 0.464 for OWL2Vec\*, 0.397 for TransE). Layer 1 shows what the representations surface without guidance from the rules, not the best any embedding detector could do.
- **Link prediction uses 100 sampled candidates,** so it isn't comparable with published full-ranking results.
- **Prevalence comparisons are suggestive,** because the two studies used different identity keys.
- **No multiplicity adjustment** across the fourteen lists and three tests.
- **Generalisability.** The findings apply to these methods on this kind of data (one register, one sample, one run per arm). Many open registers share the UK's features, but few are as open, and running the full register could change the balance.

---

## 10. Reflections and future work

### Changes from the original plan

1. The sanctions-list evaluation was replaced by the three label-free layers, after it was measured to mark a political attribute rather than a structural one.
2. A second research question about the ICIJ layer was dropped, because the ICIJ layer had too little presence among the sampled companies.
3. node2vec was replaced by TransE, at the supervisor's suggestion, because TransE trains on triples directly.
4. A synthetic ground truth was introduced, on condition that it was leak-tested, and was regenerated in full once its fingerprints were found.

The project was also re-planned with gates and a cut list after an interruption of about two and a half weeks. The first full embedding run was killed at 27 hours by a memory leak, and the second was stopped at 23% when the design changed.

### Lessons learned

- **Postcodes are not addresses.** Treating them as addresses distorts both the address typology and the walks.
- **Silence is not success.** Several guards appeared to run but didn't, so each later guard was first made to fail on a planted defect.
- **A safeguard only sees its own channel.** The leak check passed at 0.53 while the trained vectors separated the same companies at 0.82.
- **A closed vocabulary is a fingerprint,** even when each word is plausible: twenty-two real surnames clustered in the trained model.

With hindsight, it would have been better to:
- design the evaluation before the data;
- keep the plants independent of the rules, since typologies built to the rules' quantities gave the rules home ground in layer 2;
- test the synthetic set in its representation early, with a walk over a few thousand companies;
- recruit a second judge.

### Future work

- Give the representations a goal other than anomaly detection: retrieval seeded from the 23 companies judged A, or a classifier trained on the judged set.
- Read the register's history and statements, with statement-qualified rules and sequence features (for example, a nominee period ending with a change of owner on the same day).
- Strengthen the evaluation with a second judge and a larger random sample, test the cause of the OWL2Vec\* residual, and evaluate a rotational embedding model.

---

## 11. GenAI usage

The use of generative AI is declared in Chapter 5 of the report:

- **Programming.** Claude Code developed the initial Python scripts: cleaning, sampling, graph construction, the four rules, TransE training, evaluation and validation tests. The author set the research question, the design, the rule thresholds and the functional requirements for each script.
- **Synthetic data and leak checks.** Claude Code wrote the injector and the leak check, and helped troubleshoot failed iterations. The author defined the four typologies, the number and size of the plants and the 0.60 threshold before anything was run.
- **Literature, citations and READMEs.** Claude Code helped brainstorm, find and summarise papers, double-check citations against their sources, and draft the README files.
- **Debugging.** Claude Code wrote the streaming walker that stores OWL2Vec\* walks on disk.
- **Evidence cards.** Claude Code wrote the scripts that generate the shuffled evidence cards and drafted the judging protocol from the author's criteria. During judging it explained company types and judged one example card. The author made every final verdict.
- **Presentation.** Claude Code drafted the presentation slides, the video script, the glossary and the figures notebook. The author reviewed and revised them.

Outputs were analysed and validated rather than accepted as given: errors were found by testing and by examining the result files. Eight analysis scripts carry self-tests, mostly by creating the defect each script is meant to detect. The research question, objectives, design choices, ontology, evaluation criteria, verdicts and the report's central argument are the author's. A large share of the scripts was written by the AI assistant under the author's direction and review.
