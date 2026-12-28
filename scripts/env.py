"""
Read FraudGraph3/.env. The only place credentials are parsed; nothing here prints a value.

    CH_API_KEY       Companies House API key            (pull_officers.py)
    NEO4J_URI        e.g. neo4j://127.0.0.1:7687        (the loader and verify_equivalence.py)
    NEO4J_USER
    NEO4J_PASSWORD
    NEO4J_DATABASE   optional; default fraudgraph3          (this build's OWN database inside the DBMS.
                     The DBMS's default `neo4j` held the first build's pilot graph when step 7 ran
                     and was emptied by the student later that evening; it stays empty and unused)

Environment variables of the same name win over the file, so a shell can override one value
without editing it. The file is gitignored and must never be committed or shown on screen.
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import ROOT  # noqa: E402

ENV_FILE = ROOT / ".env"


def load_env() -> dict:
    values = {}
    if ENV_FILE.exists():
        for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, _, v = line.partition("=")
            values[k.strip()] = v.strip().strip('"').strip("'")
    for k in ("CH_API_KEY", "NEO4J_URI", "NEO4J_USER", "NEO4J_PASSWORD", "NEO4J_DATABASE"):
        if os.environ.get(k):
            values[k] = os.environ[k]
    return values


def _require(values, key):
    if not values.get(key):
        raise SystemExit(f"{key} not set: add it to {ENV_FILE} or the environment")
    return values[key]


def ch_api_key() -> str:
    return _require(load_env(), "CH_API_KEY")


def neo4j_credentials():
    v = load_env()
    return (v.get("NEO4J_URI") or "neo4j://127.0.0.1:7687",
            v.get("NEO4J_USER") or "neo4j",
            _require(v, "NEO4J_PASSWORD"))


NEO4J_DATABASE_DEFAULT = "fraudgraph3"


def neo4j_database() -> str:
    """The database this build reads and writes. Every session must pass it: the DBMS's default
    database `neo4j` is not this build's (it held the first build's pilot graph until 8 Sep; empty since)."""
    return load_env().get("NEO4J_DATABASE") or NEO4J_DATABASE_DEFAULT


if __name__ == "__main__":
    v = load_env()
    for k in ("CH_API_KEY", "NEO4J_URI", "NEO4J_USER", "NEO4J_PASSWORD"):
        print(f"{k:<16} {'set' if v.get(k) else 'MISSING'}")
    print(f"{'NEO4J_DATABASE':<16} {neo4j_database()}  ({'set' if v.get('NEO4J_DATABASE') else 'default'})")
