#!/usr/bin/env python3
# Carried over from the first build (its scripts/pull_officers.py, commit b6e97b5) with the changes
# listed in scripts/PROVENANCE.md. Reads and writes only through scripts/paths.py.
"""
Pull Companies House officers for a scoped set of companies.

API is rate-limited to 600 requests / 5 min, so this throttles to ~1.7 req/s and is
RESUMABLE: it appends one JSON line per company to the output file and skips company
numbers already present, so you can Ctrl-C and restart without losing progress or
re-spending your rate budget.

Usage:
    # 1. put your key in FraudGraph3/.env  ->  CH_API_KEY=xxxx
    # 2. draw the scope (scripts/build_scope.py), then feed it the SHUFFLED list
    python scripts/pull_officers.py \
        --companies data/scope/scoped_shuffled.txt \
        --out       data/scope/officers.jsonl

    # pilot first (prove the mechanics on 100 companies):
    head -100 data/scope/scoped_shuffled.txt > pilot.txt
    python scripts/pull_officers.py --companies pilot.txt --out data/scope/pilot_officers.jsonl

FraudGraph3: a fresh pull for a fresh scope. Do NOT point --out at the first build's
officers.jsonl -- a random 49,500 of ~5.7M overlaps it by about 1%, so resuming against it
saves nothing and mixes two pull dates in one file. Budget the full ~8 h.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from env import ch_api_key                    # noqa: E402  -- the one .env reader
from paths import assert_not_shared           # noqa: E402

API_BASE = "https://api.company-information.service.gov.uk"
MIN_INTERVAL = 0.60          # seconds between requests -> ~1.66/s, under the 600/300s limit
ITEMS_PER_PAGE = 100         # max page size to minimise request count
TIMEOUT = 30


def load_api_key() -> str:
    return ch_api_key()


def already_done(out_path: Path) -> set:
    """
    Company numbers already RETRIEVED, so we can resume.

    Records with status "error" do NOT count as done. They are written so the run keeps its
    place, but they hold no officer data — a transient connection reset would otherwise become
    permanent silent data loss, because the resume logic would skip the company for ever and
    the file would still look complete at 49,500 of 49,500 lines. Re-running now retries them.
    """
    done = set()
    if out_path.exists():
        with out_path.open() as f:
            for line in f:
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if "company_number" in rec and rec.get("status") != "error":
                    done.add(rec["company_number"])
    return done


def fetch_officers(session: requests.Session, company_number: str) -> dict:
    """Fetch all officer pages for one company. Returns a record dict."""
    officers, start_index, total = [], 0, None
    while True:
        url = f"{API_BASE}/company/{company_number}/officers"
        params = {"items_per_page": ITEMS_PER_PAGE, "start_index": start_index}
        r = session.get(url, params=params, timeout=TIMEOUT)

        if r.status_code == 429:                      # rate limited -> back off and retry
            wait = int(r.headers.get("Retry-After", 30))
            time.sleep(wait + 1)
            continue
        if r.status_code == 404:                      # no officers / company not found
            return {"company_number": company_number, "status": "not_found", "officers": []}
        if r.status_code >= 500:                       # transient server error -> retry once
            time.sleep(5)
            r = session.get(url, params=params, timeout=TIMEOUT)
        r.raise_for_status()

        data = r.json()
        officers.extend(data.get("items", []))
        total = data.get("total_results", len(officers))
        start_index += ITEMS_PER_PAGE
        if start_index >= total or not data.get("items"):
            break
        time.sleep(MIN_INTERVAL)                        # throttle between pages too

    return {"company_number": company_number, "status": "ok",
            "total_results": total, "officers": officers}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--companies", required=True, help="text file, one company number per line")
    ap.add_argument("--out", required=True, help="output JSONL (appended, resumable)")
    args = ap.parse_args()

    key = load_api_key()
    numbers = [ln.strip() for ln in Path(args.companies).read_text().splitlines() if ln.strip()]
    out_path = Path(args.out)
    assert_not_shared(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    done = already_done(out_path)
    todo = [n for n in numbers if n not in done]
    print(f"{len(numbers)} companies, {len(done)} already done, {len(todo)} to fetch")
    est_hours = len(todo) * MIN_INTERVAL / 3600
    print(f"Estimated time (1 request/company): ~{est_hours:.1f} h")

    session = requests.Session()
    session.auth = (key, "")
    session.headers.update({"User-Agent": "FraudGraphUK-MSc-research"})

    with out_path.open("a") as f:
        for i, num in enumerate(todo, 1):
            try:
                rec = fetch_officers(session, num)
            except requests.RequestException as e:
                rec = {"company_number": num, "status": "error", "error": str(e), "officers": []}
            f.write(json.dumps(rec) + "\n")
            f.flush()
            if i % 200 == 0:
                print(f"  {i}/{len(todo)}  (last: {num}, {rec['status']})")
            time.sleep(MIN_INTERVAL)

    print("Done.")


if __name__ == "__main__":
    main()
