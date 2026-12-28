# Carried over from the first build (its scripts/cleaning/normalize.py, commit d6296cf) with the changes
# listed in scripts/PROVENANCE.md. Touches no data path of its own; callers pass paths from scripts/paths.py.
"""
Shared normalisation utilities for FraudGraphUK cleaning pipeline.

These functions produce the *keys* on which nodes are identified across sources
(draft §3.1.3, §3.3). They are deliberately conservative and deterministic. Original values are always
kept alongside these normalised keys in the processed data — normalisation is for
matching, not for display.
"""
import re

# --- company names ---------------------------------------------------------

# Legal-form suffixes stripped from the END of a company name for matching.
# Multi-word forms must be listed; the code tries longest-first.
# NOTE: deliberately excludes ambiguous words like HOLDINGS, GROUP, CO, COMPANY —
# they are often meaningful parts of a name, not legal forms.
_LEGAL_SUFFIXES = [
    "PUBLIC LIMITED COMPANY",
    "LIMITED LIABILITY PARTNERSHIP",
    "LIMITED LIABILITY COMPANY",   # without this, LIMITED strips first and
                                   # "LIMITED LIABILITY COMPANY BELINVEST" is
                                   # mangled to "LIABILITY COMPANY BELINVEST"
    "LIMITED PARTNERSHIP",
    "COMMUNITY INTEREST COMPANY",
    "LIMITED", "LTD", "PLC", "LLP", "LLC", "LP",
    "CIC", "CIO", "INCORPORATED", "INC", "CORPORATION", "CORP",
]
_LEGAL_SUFFIXES = sorted(_LEGAL_SUFFIXES, key=len, reverse=True)


def normalize_company_name(name: str) -> str:
    """Uppercase, expand &->AND, strip punctuation and trailing legal forms."""
    if not name:
        return ""
    s = name.upper().strip()
    s = s.replace("&", " AND ")
    s = re.sub(r"[^A-Z0-9 ]", " ", s)          # punctuation -> space
    s = re.sub(r"\s+", " ", s).strip()
    changed = True
    while changed:                              # strip stacked forms e.g. "... UK LTD"
        changed = False
        # Companies House writes "(THE)" AFTER the legal form — '"BACHELORS" LIMITED(THE)' —
        # and punctuation stripping turns that into a trailing " THE", which displaces the
        # legal form out of final position and defeats a suffix-only rule.
        if s.endswith(" THE"):
            s = s[:-4].strip()
            changed = True
        # _LEGAL_SUFFIXES is sorted longest-first above, which matters: a short form must not
        # win over a longer one containing it, or 'LIMITED' strips before 'PUBLIC LIMITED
        # COMPANY' and leaves 'PUBLIC ... COMPANY' stranded mid-name.
        for suf in _LEGAL_SUFFIXES:
            if s == suf:
                return ""
            # LEADING forms matter for foreign-registered owners and ICIJ entities, where
            # continental and post-Soviet naming puts them first: "LLC Synesis", "LIMITED LIABILITY COMPANY BELINVEST".
            # A suffix-only rule leaves those unnormalised and they can never match a UK
            # company written the other way round.
            if s.startswith(suf + " "):
                s = s[len(suf) + 1:].strip()
                changed = True
                break
            if s.endswith(" " + suf):
                s = s[: -(len(suf) + 1)].strip()
                changed = True
                break
    # ONLY leading and trailing are stripped. A form in the MIDDLE is part of the name:
    # "10A CORPORATION STREET LTD" keeps CORPORATION, because that is a street.
    return re.sub(r"\s+", " ", s).strip()


# --- person names ----------------------------------------------------------

_TITLES = {"MR", "MRS", "MS", "MISS", "DR", "SIR", "DAME", "LORD", "LADY",
           "PROF", "PROFESSOR", "REV", "HON", "MX", "MADAM"}


def normalize_person_name(name: str) -> str:
    """Uppercase, reorder 'SURNAME, Forename' -> 'FORENAME SURNAME', drop titles/punctuation."""
    if not name:
        return ""
    s = name.upper().strip()
    if "," in s:                                # "SMITH, JOHN" -> "JOHN SMITH"
        surname, _, rest = s.partition(",")
        s = f"{rest.strip()} {surname.strip()}"
    s = re.sub(r"[^A-Z0-9 ]", " ", s)
    tokens = [t for t in s.split() if t not in _TITLES]
    return " ".join(tokens)


# --- UK postcodes ----------------------------------------------------------

# Outward (e.g. GL51, SW1A, EC1A) + inward (e.g. 0TJ). Tolerates missing/any spacing.
_UK_POSTCODE = re.compile(r"([A-Z]{1,2}[0-9][A-Z0-9]?)\s*([0-9][A-Z]{2})")


def normalize_postcode(text: str):
    """Extract a UK postcode from free text; return canonical 'OUTWARD INWARD' or None."""
    if not text:
        return None
    m = _UK_POSTCODE.search(text.upper())
    if not m:
        return None
    return f"{m.group(1)} {m.group(2)}"


# --- entity type heuristic -------------------------------------------------

# Used only where an explicit type field is absent (e.g. ICIJ officers). For PSC/CH,
# prefer the explicit `kind`/officer-type field.
_CORP_TOKENS = {
    "LIMITED", "LTD", "PLC", "LLP", "LLC", "LP", "INC", "INCORPORATED",
    "CORP", "CORPORATION", "COMPANY", "CO", "HOLDINGS", "GROUP", "TRUST",
    "FOUNDATION", "SA", "NV", "BV", "GMBH", "AG", "SARL", "SL", "OY", "AB",
    "PARTNERS", "ASSOCIATES", "SERVICES", "CAPITAL", "INVESTMENTS", "ENTERPRISES",
}


def looks_corporate(name: str) -> bool:
    """Heuristic: does this name contain a corporate token? (fallback classifier)."""
    if not name:
        return False
    tokens = set(re.sub(r"[^A-Z ]", " ", name.upper()).split())
    return bool(tokens & _CORP_TOKENS)
