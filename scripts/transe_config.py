"""
The TransE arm's frozen configuration. One place, so the report quotes what the run used.

Written 7 September 2026 at plan step 4. The model was chosen on 5 September; what was left was the
environment and the hyperparameters, and this file is the second half. **Nothing here is tuned.**
Every value is fixed in advance and declared, for the same reason the rule thresholds are taken
from the literature rather than fitted: the arm exists to separate "learned representation" from
"ontology-aware representation", and an arm that has been searched over while the other has not
would confound method with tuning effort.

WHY TransE AND NOT RotatE (in one line each): the arm's job is to be a baseline rather than a
winner, so it should be the plainest member of its family; it is the supervisor's own example from
the 4 September meeting; Chen et al. (2025) put TransE under geometric modelling and OWL2Vec* under
sequence modelling, which is the contrast Chapter 2 draws; and its known weakness with one-to-many
relations is itself reportable, since one-to-many is exactly the hub and controller structure two of
the four typologies use.

DIMENSIONALITY IS MATCHED TO THE WALK ARM ON PURPOSE. `transfer/full.cfg` sets OWL2Vec*'s
`embed_size = 100`, so TransE gets 100 too. If the arms differed in capacity, a gap between them
could be read as "the smaller model lost" rather than "the sequence model and the geometric model
see different things", and the research question is about the second.

WHAT IS DELIBERATELY OFF. PyKEEN's link-prediction evaluation ranks every entity for every test
triple; on a graph of this size that is hours per epoch of evaluation and it measures something the
project does not ask. Training runs for a FIXED number of epochs with no early stopping and no
validation ranking. Layer 3's held-out link-prediction check is a separate, deliberate measurement
on ~1,000 edges hidden before the build (step 7), applied identically to both embedding arms.
"""

# ---------------------------------------------------------------- environment
# A SEPARATE conda environment, never `fraudgraph`. PyKEEN 1.10.2 declares
# python_requires >= 3.8 (read from its setup.cfg at tag v1.10.2) and torch >= 2.0, and torch 2.4.1
# is the last release with Python 3.8 wheels. Installing it into `fraudgraph` would put a torch
# stack beside gensim, rdflib and the walker patches for no reason and risk the arm that matters
# more.
ENV_NAME = "fgu2-transe"
PYTHON = "3.8"
PYKEEN = "1.10.2"
TORCH = "2.4.1"
DEVICE = "cuda"          # RTX 4060 Laptop, 8 GB. Falls back to CPU only with the reason logged.

# ---------------------------------------------------------------- model
MODEL = "TransE"
EMBEDDING_DIM = 100      # matches OWL2Vec*'s embed_size in transfer/full.cfg
SCORING_FCT_NORM = 1     # L1, the norm of Bordes et al. (2013)

# ---------------------------------------------------------------- training
EPOCHS = 200             # fixed; no early stopping, no validation ranking
BATCH_SIZE = 1024
LEARNING_RATE = 0.001
OPTIMIZER = "Adam"
LOSS = "MarginRankingLoss"
MARGIN = 1.0
NEGATIVES_PER_POSITIVE = 25   # mirrors word2vec's `negative = 25` in full.cfg, so the two arms
                              # differ in model family rather than in how hard negatives are drawn
RANDOM_SEED = 42              # the project's seed everywhere: the draw, the injector, the walk

# ---------------------------------------------------------------- triples
# The SAME triples the walk arm reads, so the comparison is on one graph. Object properties only:
# TransE scores head + relation ~= tail over typed edges, and a data property is a literal, not an
# entity. That exclusion is not a limitation of this configuration but a property of the model
# family, and it is why the register-wide controller stamp of rule 3 is invisible to this arm
# (draft §3.5, §6.2.2) -- stated there rather than discovered in the results.
CREATE_INVERSE_TRIPLES = True   # inverses materialised as in the projection
EVALUATION = None               # off; see the docstring

# ---------------------------------------------------------------- what the report quotes
# The CONFIGURATION only. The device the run actually used is a fact about the run, not about the
# configuration, and train_transe.py records it, measured, in out/transe/transe_run.json; Methods
# takes it from there. Until 9 Sep this sentence ended "trained on one RTX 4060", a claim written
# before any run existed.
SUMMARY = (
    f"TransE (Bordes et al., 2013) via PyKEEN {PYKEEN}, {EMBEDDING_DIM}-dimensional to match the "
    f"walk arm, L{SCORING_FCT_NORM} scoring, margin-ranking loss at margin {MARGIN}, "
    f"{NEGATIVES_PER_POSITIVE} negatives per positive, Adam at {LEARNING_RATE}, batch {BATCH_SIZE}, "
    f"{EPOCHS} fixed epochs with no early stopping and link-prediction evaluation disabled, "
    f"inverse triples materialised, seed {RANDOM_SEED}."
)

if __name__ == "__main__":
    print(SUMMARY)
