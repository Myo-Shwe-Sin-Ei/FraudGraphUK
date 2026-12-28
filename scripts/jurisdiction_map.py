"""
Fold the register's free-text jurisdiction strings onto the Financial Secrecy Index's names.

WHY THIS EXISTS -- AND THE REASON CHANGED ON 6 SEPTEMBER, SO READ THIS BEFORE THE REST.
It was written for a secrecy-owner rule: flag a company whose corporate beneficial owner is
registered in a jurisdiction scoring 60 or more on the 2018 Financial Secrecy Index. **That rule
was dropped** (the register publishes no secrecy score, and no score is stored on any node),
and **"rule 4" now names something else entirely -- the outlier-officer rule**. Nothing
below should be read as describing a live rule; where the old text says "rule 4" it means the
dropped secrecy rule, and those passages are marked.

**What the module is for now, and why it survived the rule it was built for:** both builders need
ONE name per jurisdiction to mint `Jurisdiction` nodes and `incorporatedIn` edges. The index's 112
names are used as that vocabulary -- as a list of names, not of scores. The register names
jurisdictions however the filer typed them: measured 5 Sep 2026 over the 979,157 corporate and
legal-person ownership records that carry a country at all, only 57,065 (5.8%) are already an exact
index name, so without this map the graph would carry thousands of junk Jurisdiction nodes and the
same country under a dozen spellings.

`secrecy_score()` and `is_secrecy_jurisdiction()` below are kept rather than deleted, because
draft 3.7.4's threshold sweep and any reinstatement would want them. **Nothing calls them.**

THREE VOCABULARIES MAP ONTO ONE (draft 3.2.6):

    owner jurisdiction     psc.parquet `reg_country`         free text, 3,419 spellings
    company jurisdiction   companies.parquet `country_of_origin`   228 values, 99.22% United Kingdom
    offshore jurisdiction  icij_entities.parquet `jurisdiction_description`   47 values

NEVER `RegAddress.Country`. That is the address country, blank on 16.06% of companies and spelling
the UK five ways; it is where the post goes, not where the company is incorporated. The EDA fixed
this: `country_of_origin` is the company's jurisdiction field.

THREE CLASSES OUT, AND ONLY ONE OF THEM CAN BE FLAGGED:

    UK          a British spelling. Resolves to `United Kingdom`, which scores 42 and is therefore
                below every threshold the rules use. 888,901 owner records, 90.8% of those with a
                country.
    SCORED      an index jurisdiction, with its score.
    UNSCORED    a placeholder ('N/A', 'Not Specified/Other', 'None', 'Unknown', 'Companies House'),
                a real place the 2018 index does not score (Nigeria, Pakistan, Egypt, Qatar), an
                ambiguous string that names more than one scored jurisdiction ('Channel Islands' is
                Jersey 65 or Guernsey 72; 'Virgin Islands' is British 69 or US 73), a historic state
                (USSR, West Germany, Netherlands Antilles), or a spelling too rare to be worth an
                alias. **UNSCORED is never flagged.** Absence of a score is not evidence of secrecy,
                and treating it as such would flag every filer who typed something unusual.

THE INDEX NAMES SOME JURISDICTIONS BY THEIR OFFSHORE CENTRE, and those entries stand for the
country: `Malaysia (Labuan)`, `Portugal (Madeira)`, `United Arab Emirates (Dubai)`. Plain
'Malaysia', 'Portugal' and 'United Arab Emirates' therefore resolve to them. That is a judgement,
it is recorded here so it can be
challenged.

⚠ THE USA SCORES 60, WHICH WAS EXACTLY THE DROPPED RULE'S THRESHOLD. Read from the score file,
not from memory: the 2018 secrecy score for the USA is 60 and the 84 is the United Arab Emirates
(Dubai). The USA is the largest single non-UK owner vocabulary in the register once its spellings
and its states are folded together, so whether the dropped rule cut at `>= 60` or `> 60` decided
whether thousands of ordinary American-owned companies were flagged. Recorded because it is the
sharpest illustration of why a third-party score was a poor thing to hang a rule on, and because
`is_secrecy_jurisdiction()` still defaults to that threshold if anyone reinstates it.

HOW IT RESOLVES, in order, and every stage is visible to the verifier:

    1. canonical form: uppercase, '&' to ' AND ', punctuation to space, whitespace collapsed
    2. an exact entry in ALIASES (which includes every index name in canonical form)
    3. a token rule for the two vocabularies that generate endless permutations, British and
       American, guarded by AMBIGUOUS so that 'New South Wales' is not read as Wales
    4. otherwise UNSCORED

Usage:
    from jurisdiction_map import resolve, secrecy_score
    resolve("Delaware, Usa")   -> Resolved(name='USA', kind='SCORED', score=60, via='token:US')
    resolve("England & Wales") -> Resolved(name='United Kingdom', kind='UK', score=42, via='alias')
    resolve("Not Specified/Other") -> Resolved(name=None, kind='UNSCORED', score=None, via='placeholder')

WHERE THIS IS APPLIED, and it is not the cleaners. This module sits in `scripts/` beside
`graph_rules.py` because it answers the same kind of question: when are two written strings the same
node. The cleaners normalise values for matching and never interpret them; deciding that 'Delaware'
and 'Gb-Eng' denote a jurisdiction with a secrecy score is a modelling step, and it belongs where
the graph is built. **Both builders import this one module at step 7**, exactly as they import
`graph_rules.py`, so the two representations cannot disagree: `resolve()` is a pure function of one
JSON file, so the ABox and the property graph receive identical answers by construction. Three
consequences follow, and they are the whole of the decision:

  * the processed tables keep the register's own strings, so they stay unchanged and nothing is
    re-cleaned (a re-clean costs about two hours and a 12 GB stream)
  * a resolved jurisdiction becomes ONE `Jurisdiction` node named by its index name and carrying
    `jurisdictionName` only; `incorporatedIn` runs from a Company (via `country_of_origin`) and from
    an Organisation owner (via `reg_country`; the property's domain was widened to allow it). **The score is NOT stored on
    the node**: it is a dated third-party assessment rather than a registry fact, TransE never
    reads data properties anyway (draft 3.6.2), and address occupancy already set the precedent.
    the dropped secrecy rule would have taken the scored set from `secrecy_score()` /
    `is_secrecy_jurisdiction()` below as a query parameter rather than from a stamped property;
    no live rule does
  * an UNSCORED string gets **no Jurisdiction node and no edge**, because the filing does not say
    which jurisdiction it is. That is 0.71% of owner records and 0.03% of companies, and it is a
    stated limitation rather than a silent one. It also keeps roughly two thousand junk nodes
    ('Companies House', 'Essex', typos) out of the graph

Changing a threshold therefore never means re-cleaning; it means re-running the rule.
"""
import json
import re
import sys
from collections import namedtuple
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))       # scripts/, for paths.py
from paths import ROOT                                          # noqa: E402  -- the one root

Resolved = namedtuple("Resolved", "name kind score via")

_SCORES_FILE = ROOT / "scripts" / "fsi2018_secrecy_scores.json"
SCORES = json.loads(_SCORES_FILE.read_text(encoding="utf-8"))

UK_NAME = "United Kingdom"
US_NAME = "USA"


def canon(value) -> str:
    """Uppercase, '&' to AND, punctuation to space, whitespace collapsed."""
    s = str(value or "").upper().replace("&", " AND ")
    s = re.sub(r"[^A-Z0-9 ]", " ", s)
    return " ".join(s.split())


# ------------------------------------------------------------------ placeholders
# Filed instead of a jurisdiction. 'Companies House' and 'Registered In England And Wales' are the
# register's own words appearing in a country field; 'Overseas' and 'Other' name no jurisdiction.
PLACEHOLDERS = {canon(x) for x in (
    "N/A", "NA", "None", "Not Specified/Other", "Not Applicable", "Unknown", "Other", "Overseas",
    "Not Specified", "Not Known", "Nil", "-", "Companies House", "Not Disclosed", "Undetermined",
    "Not Stated", "Unspecified", "Not Provided",
)}

# ------------------------------------------------------------------ ambiguous by construction
# Each names more than one scored jurisdiction, or a jurisdiction that no longer exists. Resolving
# them would invent a fact the filing does not carry, so they are UNSCORED and never flagged.
AMBIGUOUS = {canon(x): why for x, why in (
    ("Channel Islands", "Jersey 65 or Guernsey 72"),
    ("Virgin Islands", "British 69 or US 73"),
    ("Netherlands Antilles", "dissolved 2010; Curacao 75 is one successor of several"),
    ("USSR", "historic state"),
    ("West Germany", "historic state"),
    ("Yugoslavia", "historic state"),
    ("Great Britain And Northern Ireland", "reads as the UK but is filed for both UK and Irish entities"),
    ("Georgia", "the country (unscored) or the US state"),
    ("Britain", "resolved as UK by token rule, kept here only for the record"),
)}
AMBIGUOUS.pop(canon("Britain"), None)   # 'Britain' is unambiguous in this register; see UK_TOKENS

# ------------------------------------------------------------------ British spellings
# The register spells one legal jurisdiction many ways. All resolve to United Kingdom (42).
UK_TOKENS = {canon(x) for x in (
    "ENGLAND", "WALES", "SCOTLAND", "BRITAIN", "GB", "GBR", "UK", "KINGDOM", "LONDON", "CARDIFF",
    "EDINBURGH", "BELFAST", "ENGALND", "ENGAND", "SCOTALND", "KINDOM", "KINGDON", "ENGLANG",
    "GBENG", "GBSCT", "GBWLS", "GBNIR", "EW",
)}
# Strings that contain a British token but are not British.
NOT_UK_PHRASES = {canon(x) for x in (
    "New South Wales", "New England", "Wales Australia", "New South Wales Australia",
)}

# ------------------------------------------------------------------ American spellings
# Every state that appears in the register's country field, plus the ways the USA itself is written.
# GEORGIA is deliberately absent: it is also a country, and the country is not scored by the 2018
# index, so the string is ambiguous and goes to UNSCORED.
US_STATES = {canon(x) for x in (
    "Alabama", "Alaska", "Arizona", "Arkansas", "California", "Colorado", "Connecticut", "Delaware",
    "Florida", "Hawaii", "Idaho", "Illinois", "Indiana", "Iowa", "Kansas", "Kentucky", "Louisiana",
    "Maine", "Maryland", "Massachusetts", "Michigan", "Minnesota", "Mississippi", "Missouri",
    "Montana", "Nebraska", "Nevada", "New Hampshire", "New Jersey", "New Mexico", "New York",
    "North Carolina", "North Dakota", "Ohio", "Oklahoma", "Oregon", "Pennsylvania", "Rhode Island",
    "South Carolina", "South Dakota", "Tennessee", "Texas", "Utah", "Vermont", "Virginia",
    "Washington", "West Virginia", "Wisconsin", "Wyoming", "District Of Columbia",
)}
US_TOKENS = {canon(x) for x in ("USA", "US", "U S", "AMERICA", "AMERICAN", "UNITED STATES")}
# Regions that contain AMERICA and are not the USA; checked before the US token rule.
NOT_US_REGIONS = tuple(canon(x) for x in ("CENTRAL AMERICA", "SOUTH AMERICA", "LATIN AMERICA",
                                          "NORTH AMERICA"))

# ------------------------------------------------------------------ Canadian provinces
CA_PROVINCES = {canon(x) for x in (
    "Ontario", "Quebec", "British Columbia", "Alberta", "Manitoba", "Saskatchewan", "Nova Scotia",
    "New Brunswick", "Newfoundland", "Prince Edward Island",
)}

# ------------------------------------------------------------------ Australian states
# Tested BEFORE the British rule, because 'New South Wales' and 'Victoria' would otherwise be read
# as Wales and as a British place name.
AU_STATES = {canon(x) for x in (
    "New South Wales", "Victoria", "Queensland", "Western Australia", "South Australia",
    "Tasmania", "Australian Capital Territory", "Northern Territory",
)}

# Prefixes a filer adds to a jurisdiction's own name. Stripped, then the lookup is retried, which
# is what turns 'Republic Of Mauritius' into Mauritius (72) without an entry per country.
_PREFIXES = ("REPUBLIC OF THE ", "REPUBLIC OF ", "THE REPUBLIC OF ", "STATE OF ", "KINGDOM OF ",
             "COMMONWEALTH OF ", "PRINCIPALITY OF ", "THE ", "ISLAND OF ", "ISLANDS OF ")

# ------------------------------------------------------------------ explicit aliases
# Written spelling -> index name. Everything with 30 or more owner records is covered here; the
# long tail is left to the token rules and then to UNSCORED. Grouped by target so the intent of
# each group can be read at a glance, and printed back grouped by target by the verifier.
_ALIAS_GROUPS = {
    UK_NAME: [
        "England", "Wales", "Scotland", "Northern Ireland", "United Kingdom", "England And Wales",
        "England & Wales", "Uk", "U.K.", "U.K", "Gb", "Gbr", "Great Britain", "Britain",
        "Gb-Eng", "Gb-Sct", "Gb-Wls", "Gb-Nir", "Gbr-Eng", "England/Wales", "England Wales",
        "England &Wales", "England / Wales", "England And Wales,", "E&W", "Engalnd",
        "Engalnd And Wales", "Engalnd & Wales", "Engand", "Scotalnd", "United Kingdon",
        "United Kindom", "United Kingdom (England And Wales)", "United Kingdom (England)",
        "United Kingdom (England & Wales)", "United Kingdom (Scotland)", "United Kingdom (Wales)",
        "Uk (England And Wales)", "Uk (Scotland)", "Uk/England", "Uk/Scotland",
        "Uk/England And Wales", "England, United Kingdom", "England, Uk", "Scotland, United Kingdom",
        "Scotland United Kingdom", "Scotland, Uk", "England And Wales, England", "London",
        "Cardiff", "Cardiff, Wales", "Registered In England And Wales", "Wales, United Kingdom",
        "Northern Ireland, United Kingdom", "England, Wales",
        # Misspellings observed in the register with 20 or more records each. Added from the
        # verifier's residue list, never guessed.
        "United Kindgom", "Englad", "Scotand",
    ],
    US_NAME: [
        "United States", "United States Of America", "Usa", "U.S.A.", "U.S.", "America",
        "Delaware", "Delaware, Usa", "Delaware, United States", "Delaware Usa",
        "Delaware, United States Of America", "State Of Delaware", "State Of Delaware, Usa",
        "Usa (Delaware)", "United States, Delaware", "Florida, United States", "Wyoming, Usa",
        "California, Usa", "New York, Usa", "Nevada, Usa", "United States Minor Outlying Islands",
    ],
    "United Arab Emirates (Dubai)": ["United Arab Emirates", "Uae", "Dubai", "U.A.E.", "Abu Dhabi"],
    "British Virgin Islands": [
        "Virgin Islands, British", "Bvi", "B.V.I.", "British Virgin Island",
        "British Virgin Isles", "The British Virgin Islands", "Tortola",
    ],
    "Ireland": ["Republic Of Ireland", "Ireland (Republic Of)", "Eire", "Southern Ireland"],
    "Netherlands": ["The Netherlands", "Holland", "Nederland"],
    "Cayman Islands": ["Cayman", "Grand Cayman", "The Cayman Islands"],
    "Jersey": ["Jersey, Channel Islands", "Jersey Channel Islands"],
    # Alderney and Sark are within the Bailiwick of Guernsey, which is what the index scores.
    "Guernsey": ["Guernsey, Channel Islands", "Bailiwick Of Guernsey", "Alderney", "Sark"],
    "Isle of Man": ["Isle Of Man", "Iom"],
    "Gibraltar": ["Gibraltor", "Gibralter"],
    "Seychelles": ["Republic Of Seychelles", "The Seychelles"],
    "Cyprus": ["Republic Of Cyprus"],
    "Panama": ["Republic Of Panama"],
    "St. Kitts and Nevis": [
        "Saint Kitts And Nevis", "St Kitts And Nevis", "St Kitts-Nevis", "Nevis",
        "St. Kitts & Nevis", "Saint Christopher And Nevis",
    ],
    "St. Vincent and the Grenadines": ["Saint Vincent And The Grenadines", "St Vincent And The Grenadines", "St Vincent"],
    "St. Lucia": ["Saint Lucia", "St Lucia"],
    "Anguilla": ["British Anguilla"],
    "Turks and Caicos Islands": ["Turks & Caicos Islands", "Turks And Caicos"],
    "US Virgin Islands": ["Virgin Islands, U.S.", "United States Virgin Islands"],
    # The index names these three by their offshore centre; the entry stands for the country.
    "Malaysia (Labuan)": ["Malaysia", "Labuan"],
    "Portugal (Madeira)": ["Portugal", "Madeira"],
    "Hong Kong": ["Hong Kong Sar", "Hongkong"],
    "South Korea": ["Korea", "Republic Of Korea"],
    "Taiwan": ["Republic Of China (Taiwan)"],
    "Russia": ["Russian Federation"],
    "Canada": ["Ontario, Canada", "British Columbia, Canada"],
    "Australia": ["Victoria, Australia", "New South Wales, Australia", "Commonwealth Of Australia"],
    "Switzerland": ["Swiss Confederation"],
    "Curacao": ["Curaçao"],
    "Macao": ["Macau"],
    "Czech Republic": ["Czechia"],
    "Macedonia": ["North Macedonia"],
}

ALIASES = {}
for _target, _forms in _ALIAS_GROUPS.items():
    if _target not in SCORES:
        raise SystemExit(f"jurisdiction_map: alias target {_target!r} is not an index name")
    for _f in _forms:
        ALIASES[canon(_f)] = _target
# Every index name resolves to itself.
for _k in SCORES:
    ALIASES.setdefault(canon(_k), _k)


def _token_rule(c: str):
    """The vocabularies that generate endless permutations. Returns (name, via) or None."""
    toks = set(c.split())
    # Australia first: 'New South Wales' and 'Victoria' contain British place names.
    if c in AU_STATES or (toks & {canon("AUSTRALIA")}):
        return "Australia", "token:AU"
    if c in NOT_UK_PHRASES:
        return None
    if toks & UK_TOKENS:
        return UK_NAME, "token:UK"
    # 'Central America' is a region, not the USA, and 'Belize, Central America' is Belize. Strip
    # the region and retry the aliases only; a bare region has no index name and stays UNSCORED.
    for region in NOT_US_REGIONS:
        if region in c:
            rest = " ".join(c.replace(region, " ").split())
            return (ALIASES[rest], "region-stripped") if rest in ALIASES else None
    if (toks & US_TOKENS) or (toks & US_STATES) or c in US_STATES:
        return US_NAME, "token:US"
    if (toks & CA_PROVINCES) or c in CA_PROVINCES:
        return "Canada", "token:CA"
    return None


def _strip_prefix(c: str):
    """'REPUBLIC OF MAURITIUS' -> 'MAURITIUS'. Returns the shortened form, or None."""
    for p in _PREFIXES:
        if c.startswith(p) and len(c) > len(p):
            return c[len(p):]
    return None


def _resolved(name: str, via: str) -> Resolved:
    return Resolved(name, "UK" if name == UK_NAME else "SCORED", SCORES[name], via)


def resolve(raw) -> Resolved:
    """Fold one written jurisdiction onto an index name, or declare it UNSCORED."""
    c = canon(raw)
    if not c:
        return Resolved(None, "UNSCORED", None, "blank")
    if c in PLACEHOLDERS:
        return Resolved(None, "UNSCORED", None, "placeholder")
    if c in AMBIGUOUS:
        return Resolved(None, "UNSCORED", None, f"ambiguous ({AMBIGUOUS[c]})")
    name = ALIASES.get(c)
    via = "alias"
    if name is None:
        # 'Republic Of Mauritius' -> 'Mauritius'. Retried once, aliases only: a token rule on a
        # stripped string would let 'The States' reach the USA. This runs BEFORE the token rule
        # since 8 Sep: KINGDOM is a British token, so 'Kingdom Of Bahrain', 'Kingdom Of Saudi
        # Arabia' and 'Kingdom Of Spain' (nine owner records) folded to the United Kingdom.
        short = _strip_prefix(c)
        if short is not None and short in ALIASES:
            return _resolved(ALIASES[short], "prefix-stripped")
        hit = _token_rule(c)
        if hit is None:
            return Resolved(None, "UNSCORED", None, "no alias")
        name, via = hit
    kind = "UK" if name == UK_NAME else "SCORED"
    return Resolved(name, kind, SCORES[name], via)


def secrecy_score(raw):
    """The score, or None when the string is UNSCORED. None is never flagged."""
    return resolve(raw).score


def is_secrecy_jurisdiction(raw, threshold: int = 60) -> bool:
    """The dropped secrecy rule's test (NOT the current rule 4, which is the outlier
    officer). Called by nothing. UNSCORED is False by construction: no score, no flag."""
    s = resolve(raw).score
    return s is not None and s >= threshold


if __name__ == "__main__":
    for probe in ("England & Wales", "Delaware, Usa", "United States", "Uae", "Channel Islands",
                  "Not Specified/Other", "New South Wales", "Bvi", "Malaysia", "Nigeria", ""):
        r = resolve(probe)
        print(f"  {probe!r:<26} -> {r.name!r:<28} {r.kind:<9} {str(r.score):<5} via {r.via}")
