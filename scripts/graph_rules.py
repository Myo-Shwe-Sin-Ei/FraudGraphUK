# Carried over from the first build (its scripts/graph_rules.py, commit 0f667b3) with the changes
# listed in scripts/PROVENANCE.md. Touches no data path of its own; callers pass paths from scripts/paths.py.
"""
Node-identity rules shared by BOTH graph representations.

WHY THIS MODULE EXISTS. The research question compares rules and trained embeddings
*on the same graph*. The two arms consume different representations of that graph — the Cypher
arm reads a Neo4j property graph, the embedding arm reads a populated OWL file — and if the two
are built by separate code, they drift. Address identity is the obvious way it would happen: if
Neo4j keyed Address nodes on postcode while the ABox keyed them on premises, then WC2H 9JQ
would be one 88,424-company hub on one side and thousands of buildings on the other. The
comparison would stop being between methods and become one between two different graphs, and the result would be
uninterpretable rather than merely wrong.

FraudGraph3: unchanged identity rules. The scope is now a stratified sample (build_scope.py),
the synthetic companies are keyed exactly like real ones, and the entity-resolution
helper the first build kept here (the scope annotator) is gone with the labels.

So every decision about WHAT IS A NODE and WHEN ARE TWO THINGS THE SAME NODE lives here, and
both builders import it. Nothing in this module knows about rdflib or Neo4j.

  ch_number()        is this PSC registration number a real Companies House company?
  address_clusters() which (address line, postcode) pairs denote the same premises?
  h()                deterministic key for a non-numeric identity (person, org, address)

Loading order matters: call load_register() before anything else, because ch_number() needs
the register to recognise society numbers.
"""
import hashlib
import re
from pathlib import Path

import pandas as pd

# The register's only real invariant is that a company number is EIGHT CHARACTERS; it uses ten
# distinct shapes. This pattern covers the common ones (8 digits; SC/NI/OC/SO/FC/OE/SL + 6
# digits) but NOT the 5,912 non-standard numbers — IP/SP industrial and provident societies,
# RS registered societies, R0 pre-partition Northern Ireland companies and SL partnerships
# with a suffix letter: IP23563R, SP1776RS, R0000419. Those are recognised by register
# membership instead.
CH_STRICT = re.compile(r"^(?:[A-Z]{2}\d{6}|\d{8})$")

# Every company number in companies.parquet. Populated by load_register(); while empty,
# ch_number() falls back to the pattern alone.
KNOWN_NUMBERS = set()


def load_register(company_numbers) -> int:
    """Populate KNOWN_NUMBERS so ch_number() can recognise society formats."""
    KNOWN_NUMBERS.update(str(n) for n in company_numbers)
    return len(KNOWN_NUMBERS)


def h(s: str) -> str:
    """Deterministic 16-hex-char key. Same input -> same node in both representations."""
    return hashlib.md5(s.encode("utf-8")).hexdigest()[:16]


def normalise_number(value) -> str:
    """CH numbers are fixed-width strings; a lost leading zero is a lookup that fails."""
    s = str(value or "").strip().upper()
    if s.isdigit() and len(s) < 8:
        s = s.zfill(8)
    return s


def ch_number(value):
    """
    Normalise to a Companies House number, or None if the value is not one.

    PSC `registration_number` is free text ("B 190276", "Isin: Ch0016440353", "422 483 214").
    Treating those as company numbers minted malformed identifiers and asserted that foreign
    entities were UK-registered companies. They become Organisation nodes instead — which is
    what they are.

    THE FIGURES, and note which side of normalisation each one describes — they were conflated
    once and the difference is a factor of three (all re-measured 30 Aug 2026):
        1,071,908  corporate PSC rows
          991,748  of them carry a registration number at all
          185,163  are not CH-format AS WRITTEN, before normalise_number() zero-pads
           56,612  are still not CH-format AFTER that padding
           11,883  contain a space or quote character (any of [\s'"])
          935,467  RESOLVE HERE — i.e. actually become company->company edges
    So "has a registration number" (991,748) is NOT "is a company in the graph" (935,467).
    The 56,281 difference becomes Organisation nodes. Quoting the first as an edge count
    overstates the graph by 6%.

    Accepted if it is IN THE REGISTER (whatever its shape — this is what recognises the
    society formats) or else matches the strict pattern (which keeps dissolved UK companies
    linkable, since the register file is live-only).

    Accepting any 8-character alphanumeric instead was measured and rejected: it admits 1,777
    values of which only 331 are real, the rest foreign numbers and outright junk —
    "LPO21541", "17S07546", and a literal "SCOTLAND".
    """
    s = normalise_number(value)
    if not s:
        return None
    if s in KNOWN_NUMBERS:
        return s
    return s if CH_STRICT.match(s) else None


# ---------------------------------------------------------------- ICIJ identity
#
# ICIJ nodes are keyed on their own `node_id`, namespaced with an "icij_" prefix so they can
# never collide with a Companies House number. They are NOT merged with Companies House nodes
# here: linking an ICIJ entity to the UK company it corresponds to is an entity-resolution
# task with its own precision/recall, and doing it implicitly inside a graph builder would
# manufacture identity claims that nothing has verified. Both builders therefore create a
# parallel ICIJ layer; the two layers meet only by CO-LOCATION at a shared premises
# (icij_address_key), which claims that two parties share a building and nothing more.
#
# SCOPE, and it was measured rather than assumed. The cleaners already restricted the ICIJ
# dump to relationships with at least one UK endpoint, so what is on disk is the UK-touching
# subgraph: 149,297 nodes and 228,900 edges, of which 61,436 nodes are themselves UK-linked.
# Keeping only edges with BOTH ends UK-linked would retain 45,945 edges (20%) — but just
# 4,790 of the 141,934 officer_of edges, 3%. That would destroy the ICIJ officer layer, which
# is 62% of the ICIJ edge set and the reason the first build reinstated the officers pull.
# So UK-linked nodes are SEEDS and their one-hop neighbours come with them. (The Companies
# House side is SAMPLED, not expanded -- build_scope.py; an ICIJ node enters the graph when
# its address resolves onto the premises of a sampled company.)

ICIJ_PREFIX = "icij_"


def icij_key(node_id) -> str:
    """Namespaced key for an ICIJ node. Never collides with a CH company number."""
    return f"{ICIJ_PREFIX}{str(node_id).strip()}"


# ICIJ relationship type -> (ontology property, reversed?)
#
# `officer_of` runs officer -> entity, but the ontology models officership as
# hasOfficer: Company -> Agent, so that edge is REVERSED on load. Everything else keeps its
# direction. registered_address is split by the type of its subject, because the TBox
# distinguishes registeredAt (Company -> Address) from locatedAt (Agent -> Address) — see
# icij_address_property().
ICIJ_REL = {
    "officer_of":         ("hasOfficer",      True),
    "intermediary_of":    ("intermediaryFor", False),
    "underlying":         ("linkedTo",        False),
    "connected_to":       ("linkedTo",        False),
    "registered_address": (None,              False),   # resolved per-subject
}


def icij_address_property(subject_is_entity: bool) -> str:
    """registeredAt for an ICIJ entity (a Company), locatedAt for an officer (an Agent)."""
    return "registeredAt" if subject_is_entity else "locatedAt"


def address_clusters(df, max_lines=500):
    """
    Map (address_line1_norm, postcode) -> (canonical key, display text).

    A POSTCODE IS NOT AN ADDRESS. Keying on postcode alone made WC2H 9JQ a single node shared
    by 88,424 companies, which floods the shared-address pattern and puts every company at that
    postcode two hops from every other, destroying the local neighbourhood structure the random
    walks exist to learn.

    But exact (line + postcode) equality over-fragments in the other direction: the same
    building is recorded as "THE MANOR" on one company and "THE MANOR BODDINGTON LANE" on
    another. Token-subset matching — the same_building() rule of the first build's proof-of-concept
    finder — accepts that pair while still separating "UNIT 4" from "UNIT 9". Measured on the
    first build's 50,350-company scope: exact keying would wrongly split 1,899 line-pairs across
    943 postcodes.

    Applied WITHIN a postcode only, and only where a postcode holds more than one distinct
    line, so the pairwise cost stays trivial.

    ⚠ Union-find makes the relation TRANSITIVE, which the pairwise predicate is not: if
    "THE MANOR" is a subset of both "THE MANOR COTTAGE" and "THE MANOR BARN", all three merge.
    Inside one postcode that is the intended trade-off — the alternative splits genuinely
    shared addresses — and the occupancy count, not address granularity, is the primary
    defence against hub addresses.

    It also EXPOSES virtual-office hubs rather than hiding them: 48 variants reading
    "OFFICE 13412 182 184 HIGH STREET NORTH" are one building, and exact keying would have
    presented that mail-drop as 48 distinct small addresses.

    `max_lines` bounds the cost. Clustering is pairwise within a postcode, so a postcode with
    n distinct lines costs n(n-1)/2. Register-wide that totals 482,822,783 comparisons — hours
    in Python — and 89% of it comes from a single postcode holding 29,274 distinct lines. At
    max_lines=500 only 25 postcodes are skipped and the cost falls to ~9.1M, about 50x less.

    Skipped postcodes fall back to exact keying, which is the right behaviour rather than a
    concession: token-subset merging becomes MORE likely to join unrelated premises as the
    number of lines grows, because union-find is transitive. And these are precisely the
    postcodes where occupancy, not granularity, is the defence. The count of skipped postcodes
    is returned so it can be reported rather than passing silently.
    """
    canon, merged, biggest, skipped = {}, 0, 0, []
    for pc, grp in df.groupby("postcode_norm"):
        if not pc:
            continue
        lines = sorted({l for l in grp.address_line1_norm.dropna().unique() if l})
        if not lines:
            continue
        if len(lines) > max_lines:
            # Too dense to cluster affordably: key each line exactly.
            skipped.append((pc, len(lines)))
            for m in lines:
                canon[(m, pc)] = (f"{m}|{pc}", m)
            continue
        toks = {l: set(l.split()) for l in lines}
        parent = {l: l for l in lines}

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for i, a in enumerate(lines):
            for b in lines[i + 1:]:
                if toks[a] <= toks[b] or toks[b] <= toks[a]:
                    ra, rb = find(a), find(b)
                    if ra != rb:
                        parent[max(ra, rb)] = min(ra, rb)   # lexicographic min wins: stable

        groups = {}
        for l in lines:
            groups.setdefault(find(l), []).append(l)
        for members in groups.values():
            if len(members) > 1:
                merged += len(members) - 1
                biggest = max(biggest, len(members))
            # Key AND label on the common core — the fewest-token variant, which is the
            # building rather than one tenant's suite. Labelling a shared premises with the
            # longest member would name one occupant.
            core = min(members, key=lambda m: (len(toks[m]), m))
            for m in members:
                canon[(m, pc)] = (f"{core}|{pc}", core)
    return canon, merged, biggest, skipped


def icij_address_line(address, postcode) -> str:
    """
    Normalise an ICIJ free-text address into the same shape as CH `address_line1_norm`.

    THIS IS THE CROSS-LAYER FIX (first build). Until 2 Sep 2026 ICIJ addresses were keyed
    `icij_<node_id>` while Companies House addresses were keyed (premises, postcode), so the
    same building became two unconnected nodes purely because of which file it arrived in.
    The two layers therefore shared a database and had **zero edges between them**, so the
    ICIJ layer could reach a Companies House vector only through second-order training
    effects.

    The shapes differ and that is the whole difficulty. CH gives line 1 only, already
    uppercased with non-alphanumerics collapsed ("71 75 SHELTON STREET"). ICIJ gives the whole
    address as free text with inconsistent separators, including the postcode and often the
    country ("#401; 302 REGENT STREET; LONDON W1B 3HH; UK").

    So ICIJ is normalised the same way and left LONGER. That is deliberate: address_clusters()
    merges on a symmetric token-subset test, so a CH line that is a subset of the ICIJ token set
    merges with it. Stripping ICIJ down to a guessed "line 1" would be a second, different
    identity rule — exactly what this module exists to prevent.

    Only the postcode and trailing country words are removed: the postcode because it is the
    grouping key and appears in no CH line, and the country because it is never discriminating.
    Nothing else is dropped, because every token removed is a chance to merge two premises that
    are not the same building.
    """
    s = str(address or "").upper()
    pc = str(postcode or "").upper()
    if pc.strip():
        # The postcode may appear spaced ("W1B 3HH") or unspaced ("W1B3HH"); remove both forms
        # before tokenising. (Until 2 Sep this swapped spaces for NUL bytes around the first
        # substitution — a no-op, since the unspaced pattern contains no space to protect.
        # Simplified and proved identical on all 103,518 ICIJ addresses and entity addresses.)
        s = re.sub(re.escape(pc.replace(" ", "")), " ", s)
        s = re.sub(re.escape(pc), " ", s)
    s = re.sub(r"[^A-Z0-9 ]", " ", s)
    toks = [t for t in s.split() if t not in _ADDR_COUNTRY_NOISE]
    return " ".join(toks)


# Removed from ICIJ address lines only. Deliberately short: every token removed is a chance to
# merge two premises that are not the same building. Localities (LONDON, MANCHESTER) are NOT
# here — they can be part of a building name, and extra tokens are harmless under subset
# matching anyway.
_ADDR_COUNTRY_NOISE = {"UK", "U K", "GB", "GREAT", "BRITAIN", "UNITED", "KINGDOM", "ENGLAND"}


def icij_address_key(clusters, ch_occupancy, node_id, address, postcode, hub_cap=200):
    """
    Key for an ICIJ address: the shared CH premises if there is one, else its own ICIJ node.

    Returns (key, display, merged) where `merged` is True only when the address resolved onto a
    Companies House premises — the count of those is the cross-layer link yield and should be
    reported, not assumed.

    ⚠ HUBS ARE EXCLUDED BY OCCUPANCY, not by address granularity. Merging at 71-75 Shelton
    Street (~88,000 companies) or Kemp House would not create a link, it would create a single
    node joining thousands of unrelated companies to the offshore layer and destroy the local
    neighbourhood structure the walks exist to learn. Four hub premises accounted for 1,957 of
    the raw 2,620 candidate pairs; excluding them kept 178 genuine premises linking 663
    in-scope companies (first build, measured 1 Sep on its scope). `hub_cap` is the same occupancy
    threshold the shared-address Cypher pattern already needs.

    This claims CO-LOCATION, which is observable, not identity, which would need its own
    precision and recall. An ICIJ entity and a UK company at one address are two parties in one
    building, and that is all the edge asserts.
    """
    line = icij_address_line(address, postcode)
    pc = str(postcode or "")
    if line and pc:
        key, text = clusters.get((line, pc), (None, None))
        # ⚠ BOTH BOUNDS MATTER, and the lower one is not obvious. The cluster map is built over
        # CH *and* ICIJ lines together — that is what lets a CH line merge with a longer ICIJ
        # one — so every ICIJ address finds itself in it. Testing only `<= hub_cap` therefore
        # passes at occupancy 0, i.e. an ICIJ address merging with nothing but itself, and the
        # first run of this reported 8,890 of 9,024 ICIJ addresses (89%) as cross-layer links
        # when almost none were. `>= 1` requires a real Companies House company on the premises.
        if key and 1 <= ch_occupancy.get(key, 0) <= hub_cap:
            return key, text, True
    k = icij_key(node_id)
    return k, (str(address) or k), False


def address_key(clusters, line1, postcode):
    """The canonical (key, display) for one company's address, or (None, None) if it has none."""
    line1 = str(line1 or "")
    postcode = str(postcode or "")
    key, text = clusters.get((line1, postcode), (f"{line1}|{postcode}", line1))
    if not key or key.strip("|") == "":
        return None, None
    return key, text


def address_occupancy(df, clusters):
    """
    Companies per canonical address, over whatever frame is passed.

    THE PRIMARY DEFENCE AGAINST HUB ADDRESSES, and the intended threshold for the
    shared-address Cypher pattern. Address granularity alone cannot help at 71-75 Shelton
    Street, which is ~88,000 companies at one genuine address — the discriminating feature is
    not WHETHER an address is shared but HOW MANY companies sit at it. Two companies at an
    address occupied only by them is a structure; the same pair inside a 200-tenant block is
    not.
    """
    keys = [address_key(clusters, r.address_line1_norm, r.postcode_norm)[0]
            for r in df.itertuples(index=False)]
    return pd.Series([k for k in keys if k]).value_counts().to_dict()


# ------------------------------------------------------- shared loading steps, both builders
#
# The three functions below were each pasted into the first build's build_abox.py AND load_neo4j.py,
# until 2 Sep 2026. That is the one way the two representations could still have drifted: an
# edit to one copy and not the other would have keyed addresses differently on the two sides,
# and the comparison would have been of two graphs instead of two methods. They live here so that there
# is exactly one definition, next to the identity rules they apply. The refactor was verified
# by rebuilding a 300-company sample ABox and a dry-run Neo4j build before and after: identical.

def register_address_clusters(proc_dir):
    """
    The ONE cluster map both builders key addresses from, and the occupancy computed on it.
    Returns (clusters, occupancy, merged, biggest, skipped).

    BUILT OVER THE WHOLE REGISTER, not the scope, for two reasons (2 Sep 2026).

    CORRECTNESS. load_neo4j.py used to key addresses from a SCOPE-clustered map and look the key
    up in occupancy computed from a REGISTER-clustered one. Different key spaces, so the lookup
    missed and silently wrote occupancy 0 — measured in the first build at 13,126 of 49,725 scoped companies,
    26.4%. A company factory holding 1,780 companies was recorded as occupancy 0, and the
    shared-address rule keys off exactly that field. With one map the miss rate is 0.

    METHOD. Address identity is a property of the world, not of the sample: a building is one
    building whether or not this scope includes a tenant there. Register-wide is the unbiased
    choice, and it is what Global Witness measured, so the prevalence comparison is between
    like units. It is also what the synthetic-address policy needs: a synthetic company placed at a
    real out-of-sample address carries that address's real register-wide occupancy stamp. Cost: ~131 s over 5.7M rows,
    and 1.82% fewer address nodes over the first build's scope (38,363 -> 37,663) because more variants of a
    building are seen and merged. Report as a limitation.

    ICIJ ADDRESS LINES ARE CLUSTERED IN, and that is what makes the cross-layer link exist:
    measured 7 merges without them against 2,064 with, because otherwise an ICIJ address can
    only merge on an exact string match with a CH line.

    Identity is constant whatever scope is drawn; only which companies are present differs.

    ⚠ OCCUPANCY IS COMPUTED FROM COMPANIES ONLY, never from the combined frame. The
    shared-address threshold (>100, Global Witness 2018) is calibrated on companies, and
    counting offshore entities into it would silently move the rule.
    """
    proc_dir = Path(proc_dir)
    allco = pd.read_parquet(proc_dir / "companies.parquet",
                            columns=["address_line1_norm", "postcode_norm"]).fillna("")
    iadr = pd.read_parquet(proc_dir / "icij_addresses.parquet",
                           columns=["address", "postcode_norm"]).fillna("")
    iadr = iadr[iadr.postcode_norm.astype(str).str.strip() != ""]
    iadr["address_line1_norm"] = [icij_address_line(a, p)
                                  for a, p in zip(iadr.address, iadr.postcode_norm)]
    combined = pd.concat([allco[["address_line1_norm", "postcode_norm"]],
                          iadr[["address_line1_norm", "postcode_norm"]]], ignore_index=True)
    clusters, merged, biggest, skipped = address_clusters(combined)
    occupancy = address_occupancy(allco, clusters)
    return clusters, occupancy, merged, biggest, skipped


def psc_only_company_names(proc_dir, numbers):
    """
    {company_number: name} for scoped companies that have no row in companies.parquet.

    CH Basic Company Data is a LIVE-company file — it carries no dissolved status at all —
    while the PSC snapshot retains dissolved companies. The FraudGraph3 sample is drawn from
    the live register, so on the sample itself this returns {}. It is kept because anchor
    expansion can reach a dissolved corporate OWNER of a sampled company, which the builders
    mint as a Company from PSC data alone. Only the number and the name are recoverable: the
    name comes from the PSC filing in which the company appears as a corporate owner. There is
    no address, SIC or status for them.
    """
    psc = pd.read_parquet(Path(proc_dir) / "psc.parquet",
                          columns=["reg_number", "name_raw"]).fillna("")
    psc["ch"] = psc.reg_number.map(ch_number)
    return (psc[psc.ch.isin(numbers)].drop_duplicates("ch")
            .set_index("ch").name_raw.to_dict())


def scoped_officers(officers_path, scope):
    """
    The officers table restricted to the scope, or None if the file is absent.

    FraudGraph3: the table is scope-derived and lives in data/scope/ (ingest_officers.py writes
    SCOPE / "officers.parquet"), not beside the register-wide tables in data/processed/. The first
    build looked in its processed dir; a builder here doing the same would get None and build a
    graph with no officer edges, silently. So the caller passes the FILE path (found 5 Sep).

    Fills only the object columns: dob_year is a nullable Int64 and fillna("") on it would
    either coerce the whole column to object or raise on the masked array, depending on the
    pandas path. Both builders must apply exactly this guard, or one would carry birth years
    the other does not.
    """
    path = Path(officers_path)
    if not path.exists():
        return None
    off = pd.read_parquet(path)
    for c in off.columns:
        if off[c].dtype == object:
            off[c] = off[c].fillna("")
    off["company_number"] = off["company_number"].astype(str)
    return off[off.company_number.isin(scope)]

