#!/usr/bin/env python3
# New in this build (9 Sep 2026, plan step 9). Reads and writes only through scripts/paths.py.
"""
Train the TransE arm on the graph's object-property triples, at the frozen configuration of
scripts/transe_config.py, and write the entity vectors with their IRIs.

RUN IN THE `fgu2-transe` ENVIRONMENT, never in `fraudgraph`:
    <conda>\\envs\\fgu2-transe\\python.exe scripts\\train_transe.py   (the env transfer/transe_env.ps1 builds)

INPUT   out/transe/triples.tsv -- head, relation, tail as IRIs, one line per object-property triple,
        written by scripts/build_abox.py in the same pass as the populated ontology, so the arm trains
        on exactly the triples the walk arm reads (601,944 on 8 Sep; 601,963 in the final graph, 1,203,926 with inverses).
OUTPUT  under out/transe/ (gitignored):
        embedding.npy         float32 [entities x 100], row i is entity i
        entities.txt          the IRI of row i, one per line, in the same order
        relations.txt         the label of row i of relations.npy: real relation j at row 2j, its
                              inverse at 2j + 1 (PyKEEN's order; see relation_labels)
        relations.npy         float32 [relations x 100], inverses included
        checkpoint.pt         PyKEEN's own checkpoint, written every --checkpoint-every epochs and
                              RESUMED from on relaunch (the walk beside this run takes a day and a
                              half; a reboot must not cost the whole training)
        transe_run.json       what ran: the configuration, device, losses per epoch, time

WHAT IS FIXED AND WHY (transe_config.py carries the reasons): 100 dimensions to match the walk
arm; L1 scoring, margin-ranking loss at margin 1, 25 negatives per positive, Adam at 0.001, batch
1024, 200 epochs, seed 42; inverse triples materialised as the walker's projection materialises
them; NO link-prediction evaluation during training, because PyKEEN's ranks every entity for every
held-out triple and on 467,261 entities that is hours per epoch measuring something the project
does not ask. Layer 3's held-out check is a separate measurement on data/scope/heldout_edges.parquet
applied identically to both embedding arms.

MEMORY. The GPU holds the model (467,261 x 100 floats, 187 MB) and a batch; the host holds the
triples factory (~1.2 M triples). It runs beside the walk only if status_full.ps1 shows 3 GB free
after the walk's first hour and the rate holds; otherwise after it.

Usage:
    python scripts/train_transe.py                                  # the real run, defaults above
    python scripts/train_transe.py --triples <tsv> --out <dir> --epochs 3   # a rehearsal
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import console_utf8                                                     # noqa: E402
console_utf8.enable()
from paths import OUT, assert_not_shared                                # noqa: E402
import transe_config as C                                               # noqa: E402

TRIPLES = OUT / "transe" / "triples.tsv"
OUT_DIR = OUT / "transe"


def relation_labels(real):
    """The label of each row of the relation matrix, given the real relations in id order.

    ⚠ CORRECTED 23 Sep 2026. PyKEEN 1.10's DefaultRelationInverter (pykeen/inverse.py) stores
    real relation i at row 2i and its inverse at row 2i + 1. Until this date the export labelled
    rows 0..R-1 as the real relations and R..2R-1 as their inverses, so every relation but the
    first was read with another row's vector, and the 18 Sep link-prediction gate scored
    hasBeneficialOwner with row 2 (hadOfficer's) instead of row 4 and registeredAt with row 8
    instead of row 16. Measured on the trained model before the fix: for each relation, the row
    that best fits h + r = t over its own training triples is 2i, and 2i + 1 for t + r = h
    (incorporatedIn, whose 59 tails are nearly one point, is the one flat exception).
    """
    return [lab for r in real for lab in (r, r + "^-1")]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--triples", default=str(TRIPLES))
    ap.add_argument("--out", default=str(OUT_DIR))
    ap.add_argument("--epochs", type=int, default=C.EPOCHS, help="override ONLY for a rehearsal")
    ap.add_argument("--checkpoint-every", type=int, default=10, help="epochs between checkpoints")
    ap.add_argument("--cpu", action="store_true", help="force CPU (a rehearsal on a busy GPU)")
    ap.add_argument("--recover-relations", action="store_true",
                    help="write relations.npy and relations.txt from an existing checkpoint.pt; "
                         "trains nothing and overwrites nothing else")
    args = ap.parse_args()
    t0 = time.perf_counter()

    import numpy as np
    import torch
    import pykeen
    from pykeen.triples import TriplesFactory
    from pykeen.models import TransE
    from pykeen.losses import MarginRankingLoss
    from pykeen.training import SLCWATrainingLoop
    from pykeen.sampling import BasicNegativeSampler
    from pykeen.utils import set_random_seed

    if pykeen.get_version() != C.PYKEEN:
        sys.exit(f"pykeen {pykeen.get_version()} is not the frozen {C.PYKEEN}; run in the {C.ENV_NAME} environment")
    if args.epochs != C.EPOCHS:
        print(f"⚠ {args.epochs} epochs, not the frozen {C.EPOCHS}: a REHEARSAL, not the run the report quotes")
    device = "cpu" if args.cpu or not torch.cuda.is_available() else C.DEVICE
    if device == "cpu" and not args.cpu:
        print("⚠ CUDA not available: training on CPU. The device is recorded in transe_run.json; "
              "Methods must quote what it says, and the walk beside this run will slow.")
    gpu = torch.cuda.get_device_name(0) if device == "cuda" else "cpu"

    out = assert_not_shared(Path(args.out))
    out.mkdir(parents=True, exist_ok=True)

    # ---- recover relations.npy (and its labels) from a finished run's checkpoint, nothing else
    # The 12 Sep run trained for 200 epochs and exported everything except the relation vectors,
    # so the held-out link-prediction gate of draft 3.7.4 could not be scored. Retraining to
    # recover them would cost two hours and produce a DIFFERENT model (the run of record is the
    # one the report quotes), so they are read out of the checkpoint instead. The state dict is
    # read directly rather than loaded into a model: it needs no triples factory, no GPU and no
    # seed, and it cannot touch anything else on disk.
    if args.recover_relations:
        ck_path = out / "checkpoint.pt"
        if not ck_path.exists():
            sys.exit(f"{ck_path} not found: there is no finished run to recover from")
        sd = torch.load(str(ck_path), map_location="cpu")["model_state_dict"]
        rel = sd["relation_representations.0._embeddings.weight"].cpu().numpy().astype(np.float32)
        ent = sd["entity_representations.0._embeddings.weight"].cpu().numpy().astype(np.float32)
        # The labels are REBUILT, not read from relations.txt, which the pre-23 Sep export wrote
        # in the wrong order: PyKEEN numbers the real relations in sorted label order
        # (create_relation_mapping), and relation_labels interleaves their inverses.
        real = sorted({ln.split("\t")[1] for ln in Path(args.triples).read_text(encoding="utf-8").splitlines()
                       if ln.strip()})
        labels = relation_labels(real)
        if len(labels) != rel.shape[0]:
            sys.exit(f"{len(labels)} relation labels from {args.triples}, the checkpoint {rel.shape[0]} vectors")
        # PROVE it is the same run before writing: the checkpoint's entity matrix must equal the
        # embedding.npy the report's figures were computed from. Without this the gate could be
        # scored on relation vectors from one model and entity vectors from another.
        emb_path = out / "embedding.npy"
        if emb_path.exists():
            existing = np.load(emb_path)
            if existing.shape != ent.shape or not np.allclose(existing, ent, atol=1e-6):
                sys.exit("the checkpoint's entity vectors differ from embedding.npy: it is a "
                         "DIFFERENT run, and mixing the two would score the gate on two models")
            print(f"checkpoint matches embedding.npy exactly ({ent.shape[0]:,} x {ent.shape[1]})")
        np.save(out / "relations.npy", rel)
        (out / "relations.txt").write_text("\n".join(labels) + "\n", encoding="utf-8")
        print(f"wrote {out / 'relations.npy'}  {rel.shape}  and relations.txt "
              f"({len(labels)} relations, inverses interleaved)")
        return

    set_random_seed(C.RANDOM_SEED)

    triples = Path(args.triples)
    if not triples.exists():
        sys.exit(f"{triples} not found: scripts/build_abox.py writes it beside the populated ontology")
    tf = TriplesFactory.from_path(str(triples), create_inverse_triples=C.CREATE_INVERSE_TRIPLES)
    print(f"triples: {tf.num_triples:,} (inverses materialised: {C.CREATE_INVERSE_TRIPLES}); "
          f"entities {tf.num_entities:,}; relations {tf.num_relations:,}; device {gpu}")

    model = TransE(triples_factory=tf, embedding_dim=C.EMBEDDING_DIM, scoring_fct_norm=C.SCORING_FCT_NORM,
                   loss=MarginRankingLoss(margin=C.MARGIN), random_seed=C.RANDOM_SEED).to(device)
    optimizer = torch.optim.Adam(model.get_grad_params(), lr=C.LEARNING_RATE)
    loop = SLCWATrainingLoop(model=model, triples_factory=tf, optimizer=optimizer,
                             negative_sampler=BasicNegativeSampler,
                             negative_sampler_kwargs={"num_negs_per_pos": C.NEGATIVES_PER_POSITIVE})
    print(f"training {C.MODEL} for {args.epochs} epochs, batch {C.BATCH_SIZE}, "
          f"{C.NEGATIVES_PER_POSITIVE} negatives per positive, checkpoint every {args.checkpoint_every} epochs")
    losses = loop.train(triples_factory=tf, num_epochs=args.epochs, batch_size=C.BATCH_SIZE,
                        use_tqdm=False, use_tqdm_batch=False,
                        checkpoint_name="checkpoint.pt", checkpoint_directory=str(out),
                        checkpoint_frequency=args.checkpoint_every, checkpoint_on_failure=True)

    # ---- export: row i of embedding.npy is entity i of the factory, whose IRI is line i of entities.txt
    emb = model.entity_representations[0](indices=None).detach().cpu().numpy().astype(np.float32)
    np.save(out / "embedding.npy", emb)
    labels = [tf.entity_id_to_label[i] for i in range(tf.num_entities)]
    (out / "entities.txt").write_text("\n".join(labels) + "\n", encoding="utf-8")
    # PyKEEN labels only the real relations; the rows interleave each with its inverse
    rel_labels = relation_labels([tf.relation_id_to_label[i] for i in range(tf.real_num_relations)])
    if len(rel_labels) != tf.num_relations:
        sys.exit(f"{len(rel_labels)} relation labels for {tf.num_relations} relation rows")
    (out / "relations.txt").write_text("\n".join(rel_labels) + "\n", encoding="utf-8")
    # ⚠ THE RELATION VECTORS, added 18 Sep 2026. Until then this exported the entity vectors and
    # the relation LABELS and not the relation VECTORS, so `h + r ~= t` could not be scored from
    # the exported files at all and draft 3.7.4's held-out link-prediction GATE -- which gates the
    # interpretation of every detector over these vectors -- had to be reported as pending. The
    # vectors were in checkpoint.pt the whole time. Row i is relation i of the factory, whose
    # label is line i of relations.txt, inverses included.
    rel = model.relation_representations[0](indices=None).detach().cpu().numpy().astype(np.float32)
    np.save(out / "relations.npy", rel)
    if rel.shape != (tf.num_relations, C.EMBEDDING_DIM):
        sys.exit(f"relation shape {rel.shape} is not ({tf.num_relations}, {C.EMBEDDING_DIM})")
    if emb.shape != (tf.num_entities, C.EMBEDDING_DIM):
        sys.exit(f"embedding shape {emb.shape} is not ({tf.num_entities}, {C.EMBEDDING_DIM})")
    n_company = sum(1 for l in labels if "/id/company_" in l)
    report = {"summary": C.SUMMARY, "triples": str(triples), "num_triples": int(tf.num_triples),
              "num_entities": int(tf.num_entities), "num_relations": int(tf.num_relations),
              "epochs": args.epochs, "rehearsal": args.epochs != C.EPOCHS, "device": gpu,
              "pykeen": pykeen.get_version(), "torch": torch.__version__,
              "losses": [float(x) for x in losses], "minutes": round((time.perf_counter() - t0) / 60, 1),
              "finished": time.strftime("%Y-%m-%d %H:%M"), "company_entities": n_company}
    (out / "transe_run.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"embedding {emb.shape} written to {out}; {n_company:,} company entities; "
          f"loss {losses[0]:.4f} -> {losses[-1]:.4f} over {len(losses)} epochs; {report['minutes']} min")


if __name__ == "__main__":
    main()
