"""
Where things are. THE ONLY place in FraudGraph3 that defines a path to data, ontology or output.

FraudGraph3 is the THIRD build of FraudGraphUK and the live one; the first two are frozen
beside it. It reads the RAW snapshots from <DATA_ROOT>/raw, by default the data/raw folder beside this one (in the author's layout, the first build's), which is 23 GB (measured 7 Sep 2026) and cannot be re-downloaded (Companies House replaces
each monthly file). Nothing else is shared with the first build: not its processed tables, not
its scope, not its ontology files, not its embedding output, not its code.

    ROOT       this folder                      C:\\...\\FraudGraphUK\\FraudGraph3
    RAW        <DATA_ROOT>/raw                  READ-ONLY. Default DATA_ROOT is ../data
    PROC       ROOT/data/processed              register-wide cleaned tables (scripts/cleaning/)
    SCOPE      ROOT/data/scope                  the 49,500 sample, the officers pull, every table
                                                derived from the sample (addresses, plants, key)
    ONTOLOGY   ROOT/ontology                    the TBox and the populated ABox of THIS build
    OUT        ROOT/out                         embedding runs of THIS build

Override the raw location with the FG3_DATA_ROOT environment variable (FGU2_DATA_ROOT is still read). Nothing in this
project may WRITE under DATA_ROOT; `assert_not_shared()` is the guard a writer calls first.

Every other script imports from here:

    sys.path.insert(0, str(Path(__file__).resolve().parent))          # scripts/
    from paths import RAW, PROC, SCOPE

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))      # scripts/cleaning/
    from paths import RAW, PROC
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
assert ROOT.name == "FraudGraph3", f"paths.py has moved: {ROOT}"

# The superseded second build sits beside this folder and still holds the pre-fix synthetic
# set, the old graph and a 17 GB walk. Nothing here may resolve into it (12 Sep 2026).
SUPERSEDED = ROOT.parent / "FraudGraph" "UK2"

DATA_ROOT = Path(os.environ.get("FG3_DATA_ROOT") or os.environ.get("FGU2_DATA_ROOT")
                 or ROOT.parent / "data").resolve()
RAW = DATA_ROOT / "raw"

PROC = ROOT / "data" / "processed"
SCOPE = ROOT / "data" / "scope"
ONTOLOGY = ROOT / "ontology"
OUT = ROOT / "out"


def assert_raw():
    """Fail loudly if the raw snapshots are not where DATA_ROOT says."""
    probe = RAW / "companies_house"
    if not probe.is_dir():
        raise SystemExit(
            f"raw data not found at {RAW}\n"
            "Set FG3_DATA_ROOT to the folder that contains raw/.")
    return RAW


def assert_not_shared(path):
    """Refuse to write under DATA_ROOT: the first build's data is read-only from here."""
    p = Path(path).resolve()
    try:
        p.relative_to(DATA_ROOT)
    except ValueError:
        return p
    raise SystemExit(f"refusing to write under the shared data root: {p}\n"
                     f"FraudGraph3 writes only under {ROOT / 'data'}")


def assert_not_superseded(path):
    """Refuse any path resolving into the superseded second build."""
    q = Path(path).resolve()
    try:
        q.relative_to(SUPERSEDED.resolve())
    except ValueError:
        return q
    raise SystemExit(f"refusing to touch the superseded build: {q}")


def ensure_dirs():
    for d in (PROC, SCOPE, ONTOLOGY, OUT):
        d.mkdir(parents=True, exist_ok=True)


if __name__ == "__main__":
    for name in ("ROOT", "DATA_ROOT", "RAW", "PROC", "SCOPE", "ONTOLOGY", "OUT"):
        p = globals()[name]
        print(f"{name:<10} {p}   {'exists' if p.exists() else 'MISSING'}")
