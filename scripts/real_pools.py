#!/usr/bin/env python3
"""
New in the third build (12 Sep 2026). Every real distribution the injector draws from, in one
place, loaded once from the register and the sample.

WHY THIS EXISTS. The second build's synthetic set carried two measured artefacts and both had one
cause: fields invented from a constant or a small closed set. Its officers were all British, all
dated, all directors, all individuals; its people came from a hand-written list of 22 surnames, so
each surname carried 75 synthetic people where the register carries 3.6, and in the trained model
those 22 tokens sat at mean pairwise cosine 0.613 against 0.304 for frequency-matched real
surnames. The company row escaped all of this only because four leak-check iterations had already
forced it to COPY a real neighbour rather than sample field by field.

So the rule for the third build is the same move applied one level deeper, and this module is what
makes it possible: a plant's people and ownership rows are copied from a real donor, and only the
identity is minted.

WHAT IS NOT HERE, deliberately. No synthetic row is built in this module and no RNG state is
owned by it: every draw takes the injector's `random.Random` so that the whole set stays
reproducible from SEED alone. The module only answers "what does the register actually look like".

Usage:
    from real_pools import RealPools
    pools = RealPools().load()
    roster = pools.officer_roster(donor_number)        # the donor's real appointments
    name   = pools.mint_officer_name(rng, "Polish", taken)   # 'KOWALSKI, Marek'

    python scripts/real_pools.py --self-test    # 12 checks, no files written
"""
import argparse
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
import pyarrow.dataset as pds

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import PROC, SCOPE                      # noqa: E402

# Rule cuts, repeated from inject_plants so a draw can be truncated below them. Both are STRICTLY
# greater than (R37), so a value equal to the cut does not fire.
CONTROL_CUT = 100          # rule 3
OCCUPANCY_CEILING = 60     # a non-hub synthetic company at an OUT-of-sample address
HUB_CUT = 100              # rule 1. A minority of non-hub companies go in-sample, below this
INSAMPLE_CEILING = 95      # with margin, so a synthetic occupant cannot push a real address
                           # over rule 1's cut and change a real company's flags

# Real officer labels are upper case 6.6% of the time overall, but a corporate officer carries
# a COMPANY name, which is upper case and has no comma. Counting those into the individual
# rate made the synthetic set 11.3% upper case against the real 6.6%. Individuals only.
OFFICER_ALLCAPS_RATE = 0.045
# A nationality needs at least this many distinct surnames before it gets its own pool; below it
# the global pool is used, because a handful of surnames is exactly the closed vocabulary this
# module exists to avoid.
MIN_SURNAMES_PER_NATIONALITY = 40
# An officer serving at least this many companies counts as a mass nominee for the nominee draw.
MASS_OFFICER_MIN = 10


def _split_officer_name(raw):
    """'TREDGET, Emily Rachel' -> ('TREDGET', 'Emily Rachel'). 93.5% of real labels carry a comma."""
    raw = str(raw or "").strip()
    if "," in raw:
        s, f = raw.split(",", 1)
        return s.strip(), f.strip()
    parts = raw.split()
    if not parts:
        return "", ""
    return parts[-1], " ".join(parts[:-1])


class RealPools:
    """The register's own distributions. Load once; every method is a pure draw against `rng`."""

    def __init__(self):
        self.rosters = {}            # company_number -> [officer row dicts]
        self.psc_rows = {}           # company_number -> [psc row dicts]
        self.surnames_by_nat = {}    # nationality -> ([surname], [weight])
        self.surnames_global = ([], [])
        self.forenames_by_surname = {}   # surname -> ([forename], [weight])
        self.forenames_global = ([], [])
        self.statements = ([], [])   # ([kind], [weight])
        self.owner_counts = []       # companies ONE owner controls, register-wide
        self.control_count_max = []  # largest such stamp among a COMPANY's owners
        self.cooccupancy = []        # n_in_sample at addresses below OCCUPANCY_CEILING
        self.real_identities = set()  # (surname_upper, forename_upper, dob_year)
        self.psc_corporates = []     # real CORPORATE filings. The PSC file and the company
                                     # file spell a registered country differently ('England'
                                     # against 'ENGLAND'), so a corporate owner's country has
                                     # to come from a real FILING, not from its own company row.
        self.psc_individuals = []    # real individual filings, for a synthetic owner's
                                     # nationality, residence and birth year
        self.dates = {}              # field -> real values, so no date is ever synthesised
        self.rosters_nonempty = []   # company numbers that actually have officers
        self.mass_officers = []      # real officers who serve many companies, for the
                                     # two nominees: a synthetic mass nominee should look
                                     # like a real one, not like an arbitrary individual
        # ONE set for the whole run. Officers, owners and nominees are minted in three
        # different places and a name must not repeat across them.
        self.minted = set()
        self.officer_share_rate = 0.0   # share of officer KEYS serving more than one company
        self.officer_share_appointments = 0.0   # share of APPOINTMENTS made by such an
                                     # officer. This is the one a per-company feature sees,
                                     # and using the key rate instead left the twins at 0.045
                                     # shared officers against a real 0.351.
        # Companies with an owner that have an ORGANISATION owner: a corporate filing whose
        # registration number does NOT resolve to a UK company. 1.55% on the sample. The
        # wider corporate rate is 11.23%, but the other 10.08% are owners that resolve to a
        # real company, and a synthetic company cannot have one of those without either
        # pointing at a real company or becoming a chain.
        self.organisation_owner_rate = 0.0
        self.owner_share_per_company = 0.0
        # R26, added 12 Sep 2026. The share of ownership APPOINTMENTS made by an owner who owns
        # more than one company, over the companies a twin could have been. Counted as distinct
        # companies per owner, which is what the graph shows; a share of KEYS was the wrong
        # statistic, exactly as it had been for officers.
        self.owner_share_appointments = 0.0
        self._loaded = False

    # ------------------------------------------------------------------ load
    def load(self, verbose=True):
        scope = {ln.strip() for ln in
                 (SCOPE / "scoped_company_numbers.txt").read_text().splitlines() if ln.strip()}
        if verbose:
            print("RealPools: loading the register's distributions (~1 min)...", flush=True)

        self._load_officers(scope, verbose)
        self._load_psc(scope, verbose)
        self._load_statements(scope, verbose)
        self._load_addresses(scope, verbose)
        # Last: it needs the per-company stamp from _load_psc AND the register occupancy from
        # _load_addresses, because it conditions on both.
        self._build_control_pool(verbose)
        self._build_owner_sharing(verbose)
        self._loaded = True
        return self

    def _load_officers(self, scope, verbose):
        off = pd.read_parquet(SCOPE / "officers.parquet")
        off["company_number"] = off.company_number.astype(str)

        for row in off.to_dict("records"):
            self.rosters.setdefault(row["company_number"], []).append(row)

        self.rosters_nonempty = [c for c, r in self.rosters.items() if r]
        # Real date VALUES, per field. Every synthetic date is drawn from these rather than
        # composed from parts. The second build composed them with a day between 1 and 28, so not
        # one of its four date fields ever landed after the 28th, against 7% to 18% of real ones.
        for f in ("appointed_on", "resigned_on"):
            self.dates[f] = [v for v in off[f].astype(str) if v and v.strip() and v != "nan"]

        # sharing rate, on DISTINCT people rather than appointments
        per_key = off.groupby("officer_key").company_number.nunique()
        self.officer_share_rate = float((per_key > 1).mean())
        shared_keys = set(per_key[per_key > 1].index)
        self.officer_share_appointments = float(off.officer_key.isin(shared_keys).mean())
        # The officer typology is one person on many companies, so the nominee's attributes
        # propagate to every company that person serves. Drawn from an ordinary officer they
        # are an arbitrary draw stamped on 101 companies at once, and the leak check read the
        # British share on the overlay plants at AUC 0.367 for exactly that reason. Drawn
        # from the real officers who ALREADY serve many companies, they are typical of the
        # population the typology imitates.
        busy = per_key[per_key >= MASS_OFFICER_MIN].index
        self.mass_officers = off[off.officer_key.isin(busy)].to_dict('records')

        # name pools, from distinct people so a busy director does not dominate the vocabulary
        people = off.drop_duplicates("officer_key")
        nat_sur = defaultdict(Counter)
        sur_fore = defaultdict(Counter)
        sur_all = Counter()
        fore_all = Counter()
        for raw, nat, dob in zip(people.name_raw, people.nationality, people.dob_year):
            sur, fore = _split_officer_name(raw)
            if not sur:
                continue
            # "SMITH, John, Jr" splits to a forename token of "John," -- the comma has to
            # go, or a minted PSC label carries one and PSC labels never do.
            toks = [t.strip(" ,.;:") for t in fore.split()]
            toks = [t for t in toks if t]
            first = toks[0] if toks else ""
            sur_all[sur] += 1
            if first:
                sur_fore[sur][first] += 1
                fore_all[first] += 1
                nat_sur[str(nat or "").strip()][sur] += 1
            if first and not pd.isna(dob) and dob:
                self.real_identities.add((sur.upper(), first.upper(), int(dob)))

        self.surnames_global = self._as_weighted(sur_all)
        self.forenames_global = self._as_weighted(fore_all)
        self.forenames_by_surname = {s: self._as_weighted(c) for s, c in sur_fore.items()}
        self.surnames_by_nat = {n: self._as_weighted(c) for n, c in nat_sur.items()
                                if n and len(c) >= MIN_SURNAMES_PER_NATIONALITY}
        if verbose:
            print("  officers %s rows over %s companies; %s distinct people, %s surnames, "
                  "%s forenames; %s nationalities get their own pool; %.2f%% of keys shared"
                  % (f"{len(off):,}", f"{len(self.rosters):,}", f"{len(people):,}",
                     f"{len(sur_all):,}", f"{len(fore_all):,}", f"{len(self.surnames_by_nat):,}",
                     100 * self.officer_share_rate))

    def _load_psc(self, scope, verbose):
        cols = ["company_number", "psc_type", "name_raw", "name_norm", "natures_of_control", "ownership_band",
                "postcode_norm", "reg_number", "reg_country", "nationality",
                "country_of_residence", "dob_year", "notified_on", "ceased_on"]
        n_rows = 0
        owner_keys = Counter()
        for batch in pds.dataset(str(PROC / "psc.parquet")).to_batches(columns=cols,
                                                                      batch_size=500_000):
            d = batch.to_pandas()
            d["company_number"] = d.company_number.astype(str)
            d = d[d.company_number.isin(scope)]
            if not len(d):
                continue
            n_rows += len(d)
            for row in d.to_dict("records"):
                self.psc_rows.setdefault(row["company_number"], []).append(row)
                if row.get("psc_type") == "individual":
                    self.psc_individuals.append(row)
                elif row.get("psc_type") == "corporate":
                    self.psc_corporates.append(row)
                for f in ("notified_on", "ceased_on"):
                    v = str(row.get(f) or "").strip()
                    if v:
                        self.dates.setdefault(f, []).append(v)
                key = (str(row["name_raw"] or "").strip().upper(), row["dob_year"])
                if key[0]:
                    owner_keys[key] += 1
        shared = sum(1 for k, v in owner_keys.items() if v > 1)
        self.owner_share_per_company = shared / max(len(scope), 1)
        # Companies with at least one ORGANISATION owner, which is the only corporate owner a
        # synthetic company can hold. Resolution is decided exactly as build_graph decides it.
        from graph_rules import ch_number
        has_any, has_org = set(), set()
        for c, rows in self.psc_rows.items():
            has_any.add(c)
            for r in rows:
                if r.get("psc_type") != "corporate":
                    continue
                num = str(r.get("reg_number") or "").strip()
                if not (num and ch_number(num)):
                    has_org.add(c)
                    break
        self.organisation_owner_rate = len(has_org) / max(len(has_any), 1)
        if verbose:
            print("  organisation-owner rate %.2f%% of companies with an owner; officer "
                  "appointments by a shared officer %.2f%%"
                  % (100 * self.organisation_owner_rate, 100 * self.officer_share_appointments))
            print("  psc %s rows over %s sampled companies; %.3f shared owners per company"
                  % (f"{n_rows:,}", f"{len(self.psc_rows):,}", self.owner_share_per_company))

        # Two distributions, and the difference between them is the whole point of the
        # decision. `owner_counts` is how many companies ONE owner controls register-wide, which
        # is what build_graph stamps on an agent. `control_count_max` is the largest such stamp
        # among a COMPANY's owners, which is the feature the structural probe reads.
        #
        # CORRECTED 12 Sep 2026, twice over, after the twins read 5.28 against a real 3.38.
        # (1) THE COUNT IS OF COMPANIES, NOT OF FILING ROWS. build_graph._control_counts
        #     de-duplicates (owner, company) before counting, so an owner who filed twice for one
        #     company -- a ceased filing and a current one -- counts ONCE there. Counting rows
        #     here made the pool heavier than the stamp the graph actually carries. The stamp
        #     must be the graph's quantity, so it is counted the graph's way.
        # (2) The pool is CONDITIONED on the companies a twin could have been; see
        #     _build_control_pool, which applies that and holds the reasoning.
        #
        # Only owners OF SAMPLED COMPANIES are counted, which keeps the pass small. The COUNT for
        # each of them is still register-wide -- every company that owner controls, in the sample
        # or outside it -- which is the whole point of the stamp.
        wanted = set()
        for rows in self.psc_rows.values():
            for r in rows:
                nm = str(r.get("name_norm") or "").strip()
                if nm and nm != "nan":
                    wanted.add((nm, r.get("dob_year")))
        pairs_all, pairs_cur = set(), set()
        for batch in pds.dataset(str(PROC / "psc.parquet")).to_batches(
                columns=["company_number", "name_norm", "dob_year", "ceased_on"],
                batch_size=1_000_000):
            d = batch.to_pandas()
            for cn, nm, dob, ce in zip(d.company_number.astype(str), d.name_norm.astype(str),
                                       d.dob_year, d.ceased_on.fillna("").astype(str)):
                if not nm or nm == "nan":
                    continue
                k = (nm, dob)
                if k not in wanted:
                    continue
                pairs_all.add((k, cn))
                if not ce.strip():
                    pairs_cur.add((k, cn))
        counts, current = Counter(), Counter()
        for k, _ in pairs_all:
            counts[k] += 1
        for k, _ in pairs_cur:
            current[k] += 1
        self.owner_counts = [c for c in counts.values() if c <= CONTROL_CUT]

        # The PAIR, not the total alone. The graph carries controlCount AND controlCountCurrent,
        # and raising one without the other would put a synthetic owner at a ratio of current to
        # ceased that the register does not produce.
        self._stamp_max = {}
        for c, rows in self.psc_rows.items():
            best, best_cur = 0, 0
            for r in rows:
                nm = str(r.get("name_norm") or "").strip()
                if nm and nm != "nan":
                    k = (nm, r.get("dob_year"))
                    if counts.get(k, 0) > best:
                        best, best_cur = counts[k], current.get(k, 0)
            self._stamp_max[c] = (best, best_cur)

        # Which sampled companies hold a COMPANY owner, resolved exactly as build_graph resolves
        # it. A twin cannot hold one without becoming a chain, so these are not companies a twin
        # could have been, and _build_control_pool drops them.
        self._has_company_owner = set()
        for c, rows in self.psc_rows.items():
            for r in rows:
                if r.get("psc_type") != "corporate":
                    continue
                num = str(r.get("reg_number") or "").strip()
                if num and ch_number(num):
                    self._has_company_owner.add(c)
                    break
        if verbose:
            print("  control counts: %s owners of sampled companies, counted as DISTINCT "
                  "companies controlled (mean per owner %.2f)"
                  % (f"{len(counts):,}",
                     sum(self.owner_counts) / max(len(self.owner_counts), 1)))

    def _load_statements(self, scope, verbose):
        kinds = Counter()
        for batch in pds.dataset(str(PROC / "psc_statements.parquet")).to_batches(
                columns=["company_number", "statement"], batch_size=500_000):
            d = batch.to_pandas()
            d = d[d.company_number.astype(str).isin(scope)]
            kinds.update(d.statement.astype(str))
        self.statements = self._as_weighted(kinds)
        if verbose:
            print("  statements: %d kinds on the sample, commonest %.1f%%"
                  % (len(kinds), 100 * max(kinds.values()) / max(sum(kinds.values()), 1)))

    def _load_addresses(self, scope, verbose):
        # What a real SAMPLED company below rule 1's cut actually experiences, weighted by
        # companies and not by addresses: mean 1.08, with a second sampled occupant 6.6% of the
        # time. Measured at the cut rather than at the out-of-sample ceiling of 60, because the cut is what a
        # synthetic company must stay below and the two give materially different answers.
        ac = pd.read_parquet(SCOPE / "address_candidates.parquet",
                             columns=["occupancy", "n_in_sample"])
        held = ac[ac.n_in_sample > 0]
        per_company = held.loc[held.index.repeat(held.n_in_sample)]
        self.cooccupancy = per_company[per_company.occupancy < HUB_CUT].n_in_sample.astype(int).tolist()
        if verbose:
            s = pd.Series(self.cooccupancy)
            print("  co-occupancy as a sampled company below rule 1's cut sees it: n=%s, "
                  "mean %.2f, two or more %.1f%%"
                  % (f"{len(s):,}", s.mean(), 100 * (s >= 2).mean()))

        # The REGISTER-WIDE occupancy of each sampled company's own address, which is the
        # quantity RULE 1 flags on. It is NOT the number of sampled companies at that address,
        # and confusing the two is what sent the address retarget in the wrong direction on
        # 12 Sep. The cluster map is the one build_graph uses, so the two agree by construction.
        from graph_rules import address_key, register_address_clusters
        if verbose:
            print("  clustering addresses for the per-company register occupancy (~2.5 min)...",
                  flush=True)
        clusters, occupancy, *_ = register_address_clusters(PROC)
        self.reg_occupancy_by_company = {}
        for batch in pds.dataset(str(PROC / "companies.parquet")).to_batches(
                columns=["company_number", "address_line1_norm", "postcode_norm"],
                batch_size=500_000):
            d = batch.to_pandas()
            d["company_number"] = d.company_number.astype(str)
            d = d[d.company_number.isin(scope)]
            for c, line1, pc in zip(d.company_number, d.address_line1_norm, d.postcode_norm):
                k, _ = address_key(clusters, line1, pc)
                self.reg_occupancy_by_company[c] = int(occupancy.get(k, 0)) if k else 0
        if verbose:
            quiet = sum(1 for v in self.reg_occupancy_by_company.values() if v <= HUB_CUT)
            print("  register occupancy per sampled company: %s of %s at or below rule 1's cut"
                  % (f"{quiet:,}", f"{len(self.reg_occupancy_by_company):,}"))

    def _build_control_pool(self, verbose):
        """The pool of the stamp a twin's principal owner carries.

        Drawn from the real companies a twin COULD HAVE BEEN, because a twin is built so it
        cannot trip a rule and must be compared against companies that also do not. Each
        condition is expressed in the quantity ITS OWN rule reads:

            rule 1   a quiet address  -> the REGISTER-WIDE occupancy, never an in-graph count
            rule 3   the stamp itself -> at or below the cut, so a draw cannot trip the rule
            design   no Company owner -> a twin holding one would become a chain

        Measured on the graph, the conditioning matters: all sampled companies give a mean of
        4.13, a quiet registered address 3.89, and no Company owner as well 3.38.
        """
        pool = []
        self._twin_eligible = set()
        for c, (best, best_cur) in self._stamp_max.items():
            if self.reg_occupancy_by_company.get(c, 0) > HUB_CUT:
                continue
            if c in self._has_company_owner:
                continue
            self._twin_eligible.add(c)
            if 0 < best <= CONTROL_CUT:
                pool.append((best, best_cur))
        self.control_count_max = pool
        if verbose:
            mean = sum(m[0] for m in pool) / max(len(pool), 1)
            print("  per-company MAXIMUM stamp, the quantity the probe reads, over the %s "
                  "companies a twin could have been: mean %.2f"
                  % (f"{len(pool):,}", mean))

    def _build_owner_sharing(self, verbose):
        """R26. How often a real company shares a beneficial owner with another company.

        DISTINCT COMPANIES per owner, never edges. A company filing both a current and a ceased
        interest in one person produces two ownership edges to ONE company, and counting those
        as sharing trebles the figure: 0.051 shared owners per company against the 0.013 the
        feature is actually named for.

        Measured over the companies a twin could have been, for the same reason the stamp pool is:
        a twin is compared against those companies and no others.
        """
        def owner_key(row):
            if row.get("psc_type") != "individual":
                return None
            nm = str(row.get("name_norm") or "").strip()
            return (nm, row.get("dob_year")) if nm and nm != "nan" else None

        owns = defaultdict(set)
        for c, rows in self.psc_rows.items():
            for r in rows:
                k = owner_key(r)
                if k:
                    owns[k].add(c)
        shared = {k for k, cs in owns.items() if len(cs) > 1}

        appointments = n_shared = 0
        for c in self._twin_eligible:
            for k in {owner_key(r) for r in self.psc_rows.get(c, [])} - {None}:
                appointments += 1
                if k in shared:
                    n_shared += 1
        self.owner_share_appointments = n_shared / max(appointments, 1)
        if verbose:
            print("  owner sharing over the companies a twin could have been: %.2f%% of "
                  "appointments, by %s owners holding more than one company"
                  % (100 * self.owner_share_appointments, f"{len(shared):,}"))

    @staticmethod
    def _as_weighted(counter):
        if not counter:
            return ([], [])
        items = counter.most_common()
        return ([k for k, _ in items], [v for _, v in items])

    # ------------------------------------------------------------------ draws
    def officer_roster(self, company_number):
        """The donor's real appointments, as filed. Copied as a UNIT: the within-company
        current-or-resigned correlation is the point, and drawing each row independently is the
        defect the second generator iteration had."""
        return self.rosters.get(str(company_number), [])

    def psc_roster(self, company_number):
        return self.psc_rows.get(str(company_number), [])

    def draw_psc_individual(self, rng):
        """A real individual ownership filing, for the attributes a synthetic owner carries:
        nationality, country of residence and birth year, in their real joint distribution. The
        second build drew nationality from five values and the birth year from five decades."""
        return rng.choice(self.psc_individuals)

    def draw_psc_corporate(self, rng):
        """A real corporate ownership filing, for the attributes a corporate owner carries."""
        return rng.choice(self.psc_corporates) if self.psc_corporates else             rng.choice(self.psc_individuals)

    def draw_date(self, rng, field):
        """A real value of that date field, copied whole. Never composed from parts."""
        return rng.choice(self.dates[field])

    def draw_mass_officer(self, rng):
        """A real officer who already serves many companies, for the two nominees."""
        return rng.choice(self.mass_officers) if self.mass_officers else             rng.choice(self.officer_roster(self.donor_with_roster(rng)))

    def donor_with_roster(self, rng):
        """A company number that has officers, for the 1.3% of sampled companies that have none."""
        return rng.choice(self.rosters_nonempty)

    def _draw_surname(self, rng, nationality):
        pool = self.surnames_by_nat.get(str(nationality or "").strip()) or self.surnames_global
        return rng.choices(pool[0], weights=pool[1], k=1)[0]

    def _draw_forename(self, rng, surname):
        """Conditioned on the surname, from the forenames actually observed with it. Drawing the
        two independently would manufacture a name-to-nationality correlation the register does
        not have, which is the same mistake in a new place."""
        pool = self.forenames_by_surname.get(surname) or self.forenames_global
        return rng.choices(pool[0], weights=pool[1], k=1)[0]

    def mint_person(self, rng, nationality, dob_year, taken=None, tries=200):
        """One invented identity. Returns (surname, forename).

        Rejected if the (surname, forename, birth year) already belongs to a real person in the
        graph or to a synthetic one already minted. That is R17's company-name collision check
        applied to persons, on the identity key this project uses for owners (§3.1.3)."""
        taken = self.minted if taken is None else taken
        for _ in range(tries):
            sur = self._draw_surname(rng, nationality)
            fore = self._draw_forename(rng, sur)
            key = (sur.upper(), fore.upper(), int(dob_year) if dob_year else None)
            if key in self.real_identities or key in taken:
                continue
            taken.add(key)
            return sur, fore
        raise SystemExit("mint_person: %d draws all collided -- the pool is too small" % tries)

    def mint_officer_name(self, rng, nationality, dob_year, taken=None):
        """The Companies House officer form: 'SURNAME, Forename', upper case 6.6% of the time."""
        sur, fore = self.mint_person(rng, nationality, dob_year, taken)
        if rng.random() < OFFICER_ALLCAPS_RATE:
            return ("%s %s" % (sur, fore)).upper()
        return "%s, %s" % (sur.upper(), fore.title())

    def mint_psc_name(self, rng, nationality, dob_year, taken=None):
        """The PSC form, which is a DIFFERENT form: 'Forename Surname' in title case, no comma.
        Measured on this build's data: officer labels carry a comma 93.5% of the time and PSC
        labels 0.0%, and 0.0% of PSC labels are upper case."""
        sur, fore = self.mint_person(rng, nationality, dob_year, taken)
        return "%s %s" % (fore.title(), sur.title())

    def draw_control_count_max(self, rng):
        """The stamp for a synthetic company's PRINCIPAL owner, drawn from the distribution
        of the largest stamp a real sampled company's owners carry, as an (all, current) PAIR.
        Always at or below rule 3's cut, so a twin cannot trip the rule by chance."""
        a, c = rng.choice(self.control_count_max)
        return int(a), int(c)

    def draw_control_count(self, rng, cap=None):
        """The stamp for any other owner: the per-owner distribution, never above `cap`,
        so the company's maximum stays the one drawn by draw_control_count_max."""
        v = int(rng.choice(self.owner_counts))
        return min(v, int(cap)) if cap else v

    def draw_cooccupancy(self, rng):
        """How many SAMPLED companies share the address, at a quiet address."""
        return int(rng.choice(self.cooccupancy))

    def draw_statement(self, rng):
        return rng.choices(self.statements[0], weights=self.statements[1], k=1)[0]


# --------------------------------------------------------------------------- self-test
def self_test():
    ok, fail = [], []

    def check(name, cond, detail=""):
        (ok if cond else fail).append(name)
        print("  %s  %s%s" % ("ok  " if cond else "FAIL", name,
                              "" if cond or not detail else "\n        " + detail))

    print("real_pools self-test\n")
    p = RealPools().load(verbose=True)
    print()
    rng = random.Random(42)

    check("officer rosters cover the sample", len(p.rosters) > 40_000, f"{len(p.rosters)}")
    check("psc rows cover most of the sample", len(p.psc_rows) > 40_000, f"{len(p.psc_rows)}")
    check("surname pool is the register's, not a list",
          len(p.surnames_global[0]) > 30_000, f"{len(p.surnames_global[0])} surnames")
    check("forename pool is the register's",
          len(p.forenames_global[0]) > 15_000, f"{len(p.forenames_global[0])} forenames")
    check("no drawn control count can trip rule 3",
          p.control_count_max and max(m[0] for m in p.control_count_max) <= CONTROL_CUT
          and max(p.owner_counts) <= CONTROL_CUT,
          f"max {max(m[0] for m in p.control_count_max) if p.control_count_max else 'n/a'}")
    check("the stamp is an (all, current) pair and current never exceeds all",
          all(c <= a for a, c in p.control_count_max))
    mean_max = sum(m[0] for m in p.control_count_max) / max(len(p.control_count_max), 1)
    # TWO-SIDED, and both sides are a defect this file has actually had.
    # Too LOW would mean the per-owner distribution had been used, whose mean is about 1.5; the stamp
    # exists precisely because that distribution is the wrong one.
    # Too HIGH would mean the conditioning had been dropped. Measured on the graph, the mean over
    # all sampled companies is 4.13 and over the companies a twin could have been it is 3.38.
    # Drawing from the first put the twins at 5.28 and made them separable on this feature alone.
    check("the per-company maximum is used, not the per-owner distribution",
          mean_max > 2.5, f"mean {mean_max:.2f}")
    check("the pool is conditioned on companies a twin could have been, not on all of them",
          2.8 < mean_max < 4.0, f"mean {mean_max:.2f}, want about 3.4 (unconditioned is 4.1)")
    check("conditioning actually removes companies",
          len(p.control_count_max) < 0.9 * len(p._stamp_max),
          f"{len(p.control_count_max):,} of {len(p._stamp_max):,} kept")
    # Recomputed from the stated definition, so the pool cannot quietly stop matching it.
    eligible = [c for c, (b, _) in p._stamp_max.items()
                if 0 < b <= CONTROL_CUT
                and p.reg_occupancy_by_company.get(c, 0) <= HUB_CUT
                and c not in p._has_company_owner]
    check("the pool holds exactly the companies a twin could have been",
          len(eligible) == len(p.control_count_max),
          f"{len(eligible):,} eligible, {len(p.control_count_max):,} pooled")
    check("owner sharing is held as a share of APPOINTMENTS, not of keys",
          0.002 < p.owner_share_appointments < 0.04,
          f"{100 * p.owner_share_appointments:.2f}% of appointments")
    share2 = sum(1 for v in p.cooccupancy if v >= 2) / max(len(p.cooccupancy), 1)
    check("co-occupancy matches a real company below the cut (about 6.6% see two or more)",
          0.04 < share2 < 0.10, f"{100 * share2:.1f}% see two or more")
    check("more than one statement kind", len(p.statements[0]) >= 5,
          f"{len(p.statements[0])} kinds")
    check("real mass officers are held for the nominee draw",
          len(p.mass_officers) > 200, f"{len(p.mass_officers):,} appointments")
    check("the APPOINTMENT share is held, not just the key share",
          0.04 < p.officer_share_appointments < 0.15,
          "%.2f%% of appointments vs %.2f%% of keys"
          % (100 * p.officer_share_appointments, 100 * p.officer_share_rate))
    check("the organisation-owner rate is held, not the wider corporate one",
          0.005 < p.organisation_owner_rate < 0.05,
          "%.2f%% (the corporate rate of 11.23%% would be 7x too many)"
          % (100 * p.organisation_owner_rate))
    check("real corporate ownership filings are held",
          len(p.psc_corporates) > 3000, f"{len(p.psc_corporates):,}")
    check("real individual ownership filings are held",
          len(p.psc_individuals) > 40_000, f"{len(p.psc_individuals):,}")
    check("real values held for all four date fields",
          all(len(p.dates.get(f, [])) > 1000
              for f in ("appointed_on", "resigned_on", "notified_on", "ceased_on")),
          {k: len(v) for k, v in p.dates.items()})
    # the defect this replaces: the second build never wrote a day after the 28th
    import datetime as _dt
    def _day(v):
        for fmt in ("%Y-%m-%d", "%d/%m/%Y"):
            try:
                return _dt.datetime.strptime(v[:10], fmt).day
            except ValueError:
                pass
        return 0
    days = [_day(p.draw_date(rng, "appointed_on")) for _ in range(3000)]
    late = sum(1 for d in days if d > 28) / max(sum(1 for d in days if d), 1)
    check("drawn dates reach the 29th to 31st like real ones", 0.03 < late < 0.15,
          f"{100*late:.1f}% after the 28th")

    # forms
    taken = set()
    offs = [p.mint_officer_name(rng, "British", 1974, taken) for _ in range(2000)]
    pscs = [p.mint_psc_name(rng, "British", 1974, taken) for _ in range(2000)]
    comma = sum(1 for n in offs if "," in n) / len(offs)
    caps = sum(1 for n in offs if n == n.upper()) / len(offs)
    check("officer form carries a comma about 93.5%% of the time", 0.90 < comma < 0.97,
          f"{100*comma:.1f}%")
    check("officer form is upper case about 6.6%% of the time", 0.03 < caps < 0.11,
          f"{100*caps:.1f}%")
    check("psc form carries no comma and is not upper case",
          not any("," in n for n in pscs) and not any(n == n.upper() for n in pscs))

    # the pool is open, not closed: 4,000 draws should be nearly all distinct surnames
    sur = {n.split(",")[0] if "," in n else n.split()[-1] for n in offs}
    check("the minted surname pool is open (>=800 distinct in 2,000 officer draws)",
          len(sur) >= 800, f"{len(sur)} distinct")
    check("no minted identity collides with a real one",
          not any((s.upper(), f.upper(), 1974) in p.real_identities
                  for s, f in [(n.split(", ")[0], n.split(", ")[1]) for n in offs if ", " in n]))

    print("\n%d/%d passed" % (len(ok), len(ok) + len(fail)))
    return 1 if fail else 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        sys.exit(self_test())
    RealPools().load()
