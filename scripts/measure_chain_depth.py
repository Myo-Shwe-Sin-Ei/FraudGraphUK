#!/usr/bin/env python3
"""
Measure ownership-chain depth REGISTER-WIDE, which injector rule R20 requires before the chain
plants' intensities can be fixed. Plan step 4.

WHY THIS HAS TO BE MEASURED AND NOT ASSUMED. Rule 2 flags a company at the foot of a chain of two
or more company-to-company beneficial-ownership hops (draft 3.5). The only depth figures the
project holds are the first build's, and they were taken on its 50,350-company SCOPE, not on the
register: 4,852 company-to-company edges, of which 4,819 were depth one, 31 depth two and 2 depth
three, and the only cycles were three companies filed as their own owner. A scope of 50,000
companies drawn at random from 5.7 million holds almost none of any real chain -- the chain's
other links are simply not in the sample -- so those numbers say what a sample looks like, not
what the register does. The chain plants are sized against the register (R19: intensities are
sampled from real tails, never set to a constant), so the register is what has to be counted.

WHAT IT COUNTS. A company-to-company edge exists where a corporate PSC's registration number
resolves to a real Companies House company through `graph_rules.ch_number()` -- the same function
both builders use, so this measures the graph that will be built rather than a different reading
of the same file. 991,748 corporate rows carry a registration number and 935,467 of them resolve;
the 56,281 that do not become Organisation nodes and are not chain links. That 935,467 is asserted
below as a calibration: if this script does not reproduce it, something upstream has changed.

DEPTH. For a company C, depth(C) is the longest run of company-to-company hops that can be
followed upward from C through current (or, in the second reading, current-or-ceased) ownership
filings. A company owned only by individuals has depth 0. Rule 2 fires at depth >= 2.

CYCLES ARE REPORTED SEPARATELY, NOT GIVEN A DEPTH. Circular ownership has no longest path, and
the project deliberately refuses to make it a contradiction: draft 3.2.4 records that asserting
`hasBeneficialOwner` asymmetric would have made circular ownership a logical inconsistency, and
circular ownership is one of the structures under detection. So every company inside a strongly
connected component of more than one node, and every company filed as its own owner, is counted
and listed rather than folded into the depth distribution. Rule 2 flags them on the same footing
as a depth-2 chain, which is what "cycles included" in draft 3.5 means.

TWO READINGS, because rule 2 reads both. Current filings only, and current plus ceased -- the
ceased ones being the `hadBeneficialOwner` edges, 2,237,046 records register-wide, 15.1%.
A chain dismantled before the snapshot is still a chain that existed, and the had* edges are in
the graph precisely so it stays visible.

Writes nothing. Run it, read it, and record the figures in injector rule
R20 with this command beside them, per the standing rule that a figure is quoted from the file or
the command that produced it and never from recall.

Usage:
    python scripts/measure_chain_depth.py
    python scripts/measure_chain_depth.py --examples 20    # longest chains, printed as numbers only
"""
import argparse
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import console_utf8                                   # noqa: E402
console_utf8.enable()
import graph_rules                                    # noqa: E402
from paths import PROC                                # noqa: E402

RESOLVED_EDGE_ROWS_EXPECTED = 935_467      # register-wide, measured 30 Aug 2026; see ch_number()
CEASED_ROWS_EXPECTED = 2_237_046           # register-wide


def load_edges():
    """Company -> owning company, as filed. Returns (edges_all, edges_current) as row lists."""
    companies = pd.read_parquet(PROC / "companies.parquet", columns=["company_number"])
    n = graph_rules.load_register(companies["company_number"])
    print(f"register loaded: {n:,} company numbers")
    del companies

    psc = pd.read_parquet(PROC / "psc.parquet",
                          columns=["company_number", "psc_type", "reg_number", "ceased_on"])
    corporate = psc[psc["psc_type"] == "corporate"]
    print(f"corporate PSC rows: {len(corporate):,}")

    owner = corporate["reg_number"].map(graph_rules.ch_number)
    resolved = corporate.assign(owner=owner).dropna(subset=["owner"])
    print(f"rows resolving to a real company: {len(resolved):,}"
          f"  (expected {RESOLVED_EDGE_ROWS_EXPECTED:,})")
    if len(resolved) != RESOLVED_EDGE_ROWS_EXPECTED:
        print("  !! this differs from the documented register-wide figure -- do not quote either "
              "until the difference is explained")

    ceased = resolved["ceased_on"].astype(str) != ""
    print(f"of those, ceased: {ceased.sum():,}  current: {(~ceased).sum():,}")

    child = resolved["company_number"].astype(str).tolist()
    parent = resolved["owner"].astype(str).tolist()
    is_ceased = ceased.tolist()
    all_edges = list(zip(child, parent))
    current_edges = [e for e, c in zip(all_edges, is_ceased) if not c]
    return all_edges, current_edges


def build(edges):
    """Distinct child -> {parents}. A pair filed twice is one edge."""
    up = defaultdict(set)
    for child, parent in edges:
        up[child].add(parent)
    return up


def find_cycles(up):
    """
    Tarjan's algorithm, iterative. Returns (node -> component id, components of size > 1,
    self-loops). Recursion is not an option: a pathological chain could be thousands deep and
    Python's default limit is 1,000.
    """
    index = {}
    low = {}
    on_stack = set()
    stack = []
    comp_of = {}
    comps = []
    counter = 0

    nodes = set(up) | {p for ps in up.values() for p in ps}
    for root in nodes:
        if root in index:
            continue
        work = [(root, iter(sorted(up.get(root, ()))))]
        index[root] = low[root] = counter
        counter += 1
        stack.append(root)
        on_stack.add(root)
        while work:
            node, it = work[-1]
            advanced = False
            for nxt in it:
                if nxt not in index:
                    index[nxt] = low[nxt] = counter
                    counter += 1
                    stack.append(nxt)
                    on_stack.add(nxt)
                    work.append((nxt, iter(sorted(up.get(nxt, ())))))
                    advanced = True
                    break
                if nxt in on_stack:
                    low[node] = min(low[node], index[nxt])
            if advanced:
                continue
            work.pop()
            if work:
                low[work[-1][0]] = min(low[work[-1][0]], low[node])
            if low[node] == index[node]:
                comp = []
                while True:
                    w = stack.pop()
                    on_stack.discard(w)
                    comp.append(w)
                    if w == node:
                        break
                cid = len(comps)
                comps.append(comp)
                for w in comp:
                    comp_of[w] = cid

    multi = [c for c in comps if len(c) > 1]
    self_loops = sorted(n for n in up if n in up[n])
    return comp_of, multi, self_loops


def depths(up, cyclic):
    """
    depth(node) = longest run of company-to-company hops upward. Iterative memoised DFS over the
    acyclic part; a node that is cyclic, or that can reach a cyclic node, gets no depth and is
    counted separately -- a longest path through a cycle is not defined.
    """
    memo = {}
    reaches_cycle = set()
    for start in list(up):
        if start in memo or start in reaches_cycle:
            continue
        stack = [(start, False)]
        while stack:
            node, expanded = stack.pop()
            if node in memo or node in reaches_cycle:
                continue
            if node in cyclic:
                reaches_cycle.add(node)
                continue
            parents = up.get(node, ())
            if not parents:
                memo[node] = 0
                continue
            if not expanded:
                pending = [p for p in parents
                           if p not in memo and p not in reaches_cycle and p not in cyclic]
                if pending:
                    stack.append((node, True))
                    stack.extend((p, False) for p in pending)
                    continue
                expanded = True
            if any(p in cyclic or p in reaches_cycle for p in parents):
                reaches_cycle.add(node)
                continue
            memo[node] = 1 + max(memo[p] for p in parents)
    return memo, reaches_cycle


def report(label, edges, examples):
    print("\n" + "=" * 78)
    print(f"{label}")
    print("=" * 78)
    up = build(edges)
    pairs = sum(len(v) for v in up.values())
    print(f"filed rows                     {len(edges):,}")
    print(f"distinct company->company pairs{pairs:>12,}")
    print(f"companies with a company owner {len(up):>12,}")

    comp_of, multi, self_loops = find_cycles(up)
    cyclic = {n for c in multi for n in c} | set(self_loops)
    print(f"companies filed as their own owner (self-loop)  {len(self_loops):,}")
    print(f"cycles of two or more companies                 {len(multi):,}"
          f"  covering {sum(len(c) for c in multi):,} companies")
    if multi:
        sizes = pd.Series([len(c) for c in multi]).value_counts().sort_index()
        print("  cycle sizes: " + ", ".join(f"{k} companies x{v}" for k, v in sizes.items()))

    memo, reaches = depths(up, cyclic)
    dist = pd.Series([d for d in memo.values() if d > 0]).value_counts().sort_index()
    print("\ndepth distribution over companies that have a company owner")
    print("  (depth = longest run of company-to-company hops upward)")
    total = 0
    for d, k in dist.items():
        total += k
        print(f"    depth {d:<3} {k:>10,}")
    print(f"    cyclic or leading into a cycle {len(cyclic | reaches):>10,}")

    flagged = int(dist[dist.index >= 2].sum()) + len(cyclic | reaches)
    print(f"\nRULE 2 AT DEPTH >= 2, cycles included: {flagged:,} companies register-wide"
          f"  ({flagged / 5_734_779:.4%} of the live register)")
    print(f"  of which by depth alone {int(dist[dist.index >= 2].sum()):,},"
          f" by cycle {len(cyclic | reaches):,}")

    if examples and len(memo):
        deepest = sorted(((d, c) for c, d in memo.items() if d >= 2), reverse=True)[:examples]
        if deepest:
            print("\ndeepest chains (company numbers only, never names -- draft 3.8):")
            for d, c in deepest:
                print(f"    depth {d:<3} {c}")
    return dist, len(cyclic | reaches)


def scope_reading(edges, scope_path):
    """
    What rule 2 can see on the DRAWN SAMPLE, under the two expansion policies open at step 7.

    The register's chains are long (see above) and the sample holds 49,500 of 5,734,779 companies,
    so a chain's other links are almost never sampled. Which of them enter the graph anyway is a
    builder decision that is NOT yet taken, and it decides whether rule 2 fires on a single real
    company. Both policies are measured here so the decision is made on numbers:

      P1  a sampled company's corporate owner enters as a node, and its OWN filings are not read.
          In-graph edges are those whose child is sampled. A chain of depth 2 then needs the owner
          to be sampled too, which is a 49,500-in-5.7-million coincidence.
      P2  the owner enters and its own ownership filing is read as well, one hop further out.
          Chains of depth 2 become visible wherever the register has one.

    Neither is anchor expansion in the sense of draft 3.1.4 -- no company enters because of what it
    is connected to; both attach a sampled company's own context, and P2 attaches one more link of
    it. The full-register figure is printed beside them as the ceiling.
    """
    scope = {ln.strip() for ln in Path(scope_path).read_text().splitlines() if ln.strip()}
    print("\n" + "=" * 78)
    print(f"ON THE DRAWN SAMPLE  ({len(scope):,} companies, {scope_path})")
    print("=" * 78)

    up_all = build(edges)
    owners_of_scope = {p for c in scope for p in up_all.get(c, ())}
    print(f"sampled companies with a corporate owner that resolves: "
          f"{sum(1 for c in scope if c in up_all):,}")
    print(f"their owning companies (would enter the graph): {len(owners_of_scope):,}"
          f"  of which sampled themselves: {len(owners_of_scope & scope):,}")

    for label, keep in (("P1  owner is a node, its filings not read", scope),
                        ("P2  owner's own filing read too, one hop further", scope | owners_of_scope)):
        up = {c: ps for c, ps in up_all.items() if c in keep}
        _, multi, self_loops = find_cycles(up)
        cyclic = {n for c in multi for n in c} | set(self_loops)
        memo, reaches = depths(up, cyclic)
        dist = pd.Series([d for d in memo.values() if d > 0]).value_counts().sort_index()
        deep = {c for c, d in memo.items() if d >= 2} | cyclic | reaches
        hits = len(deep & scope)
        print(f"\n  {label}")
        print("    depth distribution: "
              + ", ".join(f"depth {d}: {k:,}" for d, k in dist.items() if d <= 6)
              + (f", deeper: {int(dist[dist.index > 6].sum()):,}" if (dist.index > 6).any() else ""))
        print(f"    RULE 2 fires on {hits:,} of the {len(scope):,} sampled companies "
              f"({hits / len(scope):.3%})")

    full_up = up_all
    _, multi, self_loops = find_cycles(full_up)
    cyclic = {n for c in multi for n in c} | set(self_loops)
    memo, reaches = depths(full_up, cyclic)
    ceiling = {c for c, d in memo.items() if d >= 2} | cyclic | reaches
    n = len(ceiling & scope)
    print("\n  CEILING  every link of every chain present (not a policy on offer)")
    print(f"    RULE 2 would fire on {n:,} of the {len(scope):,} sampled companies "
          f"({n / len(scope):.3%})")
    print("\n  The gap between P1, P2 and the ceiling is what the sample truncates, and it is the")
    print("  reason the chain plants (R22, synthetic companies end to end) dominate rule 2.")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--examples", type=int, default=10,
                    help="how many of the deepest chains to print (numbers only)")
    ap.add_argument("--scope", default="data/scope/scoped_company_numbers.txt",
                    help="the drawn sample, for the in-graph reading; '' to skip")
    args = ap.parse_args()

    all_edges, current_edges = load_edges()
    report("CURRENT FILINGS ONLY  (hasBeneficialOwner)", current_edges, args.examples)
    report("CURRENT AND CEASED  (hasBeneficialOwner + hadBeneficialOwner)",
           all_edges, args.examples)
    if args.scope:
        scope_reading(all_edges, args.scope)
    print("\nRecord these in injector rule R20 with the command beside them.")


if __name__ == "__main__":
    main()
