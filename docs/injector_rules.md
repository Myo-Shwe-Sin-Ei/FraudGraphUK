# Rules for producing the synthetic companies

Specification for `scripts/inject_plants.py` and `scripts/leak_check.py` (plan step 5), written 5 Sep
2026 from the verified EDA of the register and the design decisions taken by then.
Every rule names the figure that motivates it and the check that proves it held. The draft's
Appendix D is built from this file.

The design in one line: **500 synthetic companies enter a 49,500-company stratified sample of the live
register: about 300 shell plants carrying three structural FATF typologies (address hub, layering chain,
outlier controller) plus an officer overlay, and about 200 benign twins. The only thing that
is regular across a family is the structure under test. Everything else is drawn from the register's
own distributions, missingness included, and a classifier must fail to tell plants and twins from
real companies on non-structural fields before anything is built.**

---

## A. What the register looks like, so a plant does not look otherwise

The EDA fixed the distributions below on all 5,734,779 live companies. A synthetic company that sits
outside them is a fingerprint, and a fingerprint is what the leak check exists to catch.

| field | register-wide distribution (source) | rule |
|---|---|---|
| incorporation year | 73.1% since 2015; 2025 cohort 782,275; 1,183,470 in the youngest band | **R1** sample the year from the real neighbours' distribution within the SIC family × status band; never a fixed "recent" year, never uniform over decades |
| accounts category | micro entity 32.4%, no accounts filed 25.7%, total exemption full 23.4%, dormant 11.4%, unaudited abridged 2.9%, full 1.5% | **R2** sample it; a plant with full accounts is rarer than a plant with none. Dormant and no-accounts must appear among plants AND twins in register proportion |
| status | Active 90.91%, proposal to strike off 7.06%, liquidation 1.91%; the other eleven 0.13% | **R3** sample status from the three strata that carry 99.9%; the eleven rare statuses are never synthesised |
| company category | private limited 92.5%, guarantee/no share capital 2.1%, LP 1.1%, LLP 0.9% | **R4** sample; ownership structure must be legal for the category (an LLP has members, a guarantee company has no shares, so no share-based nature of control) |
| primary SIC | wholesale/retail, professional, real estate, construction lead; 99999 dormant 109,996; 74990 non-trading 41,406; none 231,429 | **R5** sample the SIC code (not the section) from the neighbourhood; 99999 and 74990 are statuses and must co-occur with dormant/no-accounts, as they do in the register; 4.0% carry no SIC |
| previous names | 90.7% none | **R6** at most one in ten synthetic companies carries a previous name |
| address form | line 2 populated 59.5%; `RegAddress.Country` blank 16.06%, five UK spellings; London areas 20.2% | **R7** the address is a REAL register address string, so its form is real by construction; do not normalise it |
| mortgages, partnership counts | 99.97% zero on part-satisfied charges; general partners zero for 99.0% | **R8** zero unless the sampled category implies otherwise |
| register errors | 31 PSC rows carry an impossible birth year register-wide, 24 distinct values from 1 to 9998 (2086 and 1864 are the two in the first million lines); SIC text typos; `Engalnd` | **R9** never inject errors on purpose; realism is the register's distribution of missingness, not its typos |

**Owner and officer fields** (R10, R11, R14, R15 from the full `psc.parquet`; R12, R13 from the first
million lines of the raw PSC snapshot, the notebook's part 2.2 sample; **R16 from THIS build's
49,500-company officers pull, corrected 7 Sep**):

| field | distribution | rule |
|---|---|---|
| owner type | individual 92.64%, corporate 7.24%, legal person 0.12% | **R10** a plant's owners are individuals unless the family needs a corporate owner — the chain family, and any combined plant built on a foreign corporate owner. *(This once read "chain, secrecy"; that family was dropped on 7 Sep.)* |
| natures of control | 75–100% band 55.5% of records, 25–50% 32.6%, 50–75% 4.0%, no band 8.0% | **R11** sample the band and the nature strings verbatim from the register's vocabulary; one owner per ordinary company in the 75–100% band is the modal case |
| nationality / residence | first-million sample: British 74.7%, birth decades 1970s 24.4%, 1980s 24.2%, 1960s 21.3%. ⚠ **Register-wide (all 13,719,875 individual owners, measured 5 Sep late): British 71.8%, English 2.9%, Romanian 1.8%; residence England 52.7%, United Kingdom 31.9%; 1980s 26.2%, 1970s 23.3%, 1960s 18.2%, 1990s 17.0%, 1950s 8.3%; a birth year is missing on 0.003%** | **R12** sample nationality, residence and birth year jointly from real individual owners' distribution, **from the full `psc.parquet`, never from the first-million-line sample**: those first records are the April 2016 filing cohort and skew about three points older (1960s 21.3% against 18.2% register-wide) and three points more British. Keep the register's own missing-year rate |
| PSC address country | blank 13.6% **in the first-million-line raw sample only** — the cleaned `psc.parquet` carries no address-country column, and its nearest field, `country_of_residence`, is blank on **0.25%** of individual owners (measured 7 Sep) | **R13** keep a blank rate, but take it from the field the builders actually read, not from the raw sample. State which |
| ceased control | 15.1% of ownership records ceased | **R14** ordinary synthetic companies may carry a ceased owner at the register rate; a chain plant may include ONE ceased link so that the `had*` edges are not a real-only feature |
| statements | 619,576 filings, by 613,057 distinct companies, declare no controlling person (measured 6 Sep, re-verified 7 Sep against the exact value `no-individual-or-entity-with-signficant-control`, which carries the register's own typo; the two counts differ because a company can re-file). ⚠ **A second variant exists and had not been recorded: `…-signficant-control-partnership`, 2,525 rows** | **R15** twins and non-ownership plants may carry a PSC statement instead of a named owner at the register rate; a plant whose family IS an ownership structure may not (the structure must be filed) |
| officers | **THIS BUILD's pull, measured 7 Sep** (the figure here was the first build's until then): 169,267 appointments over 48,845 of the 49,500 sampled companies, **3.42 per sampled company** or **3.47 per company that has any officer** — quote the base with the mean — and **49.2% of officer rows resigned** (83,256 of 169,267) | **R16** every synthetic company gets 1–4 generated officers with the register's resigned share, so `hadOfficer` is not a real-only feature; officer names are invented and never reused from the register; keys are hashed |

**Names.** **R17** company names are generated from the token distribution of the SIC family (length in
tokens, legal-form suffix share, share of names containing a place or a surname-like token) and
checked against the whole register for collision; no template, no counter, no shared stem across
plants. Person names are invented from separate forename/surname pools and never match a real PSC.

**Identifiers.** **R18 — amended 8 Sep: eight digits drawn at random from a high band
ABOVE the register's maximum, not a contiguous range, and the band is a correctness rule rather
than a convenience.** Measured 8 Sep over both tables: 9,777,087 eight-digit numbers are known to
this project across a span of 17,334,447, so 56.4% of the span is occupied and **7,557,360 numbers
inside the range are absent from both files**. Those are not free numbers — the Basic Company Data
file is live-only and the PSC file covers only companies that filed, so a number missing from both
is most likely a real DISSOLVED company. Minting there would assert a synthetic name, address,
owner and officers under a real company's identifier. Scattered rather than contiguous because a
block is visible to anyone who sorts the file, and the collision assertion costs the same either
way. Confirm every minted number is absent from `companies.parquet` AND `psc.parquet` before use;
5,912 non-standard shapes exist, so do not mint letter prefixes. Person keys are salted
hashes; the salt and the mapping sit beside the answer key, outside the graph directory.

---

## B. Structure: what is planted, at what intensity

**R19 Intensities are sampled from real tails, never set to a constant.** The rules' thresholds are
fixed at step 4 before any plant exists, and plants are then placed around them:

⚠ **THE TABLE BELOW IS NOT A PARTITION (8 Sep).** Typologies are laid OVER the pool of 300
and may overlap: 240 companies carry exactly one and 60 carry exactly two, so the per-typology
totals are **hub 80, chain 90, controller 190 — 360 assignments over 300 companies**. The rows below
give the SINGLE-typology allocation fixed on 8 Sep; the extra 60 are twenty of each pairing.
`combined` is no longer a row here because it is no longer a family: it is derived from
`n_typologies >= 2`. Built as a family it was hollow — its owners held one company each and its
addresses sat below rule 1's cut, so those sixty plants carried no typology at all.

| family (single-typology allocation) | allocation (8 Sep) | intensity source | EDA figure |
|---|---|---|---|
| address hub | **40** | host occupancy bands 40–60, 150–300, 300–700, 1,400–5,000; 20 each (the plan's ~10 each predates the 80 hub plants of the overlapping design); the eligible hosts are in `data/scope/hub_hosts.parquet` (R24) | ⚠ **corrected 7 Sep to the CLUSTERED key, which is what the rule reads**: **30.2% of the register and 30.62% of the sample** sit above occupancy 100, not the 22.5% previously quoted here, which counted variants of one building as separate addresses. On the clustered key the 20 busiest addresses hold 324,545 companies (the 301,028 once quoted here was the exact-key figure); the busiest single clustered premises holds 88,423 |
| layering chain | **50** | depth 2, 3, 5; ending in a person or a cycle | **measure register-wide first (R20)** |
| outlier controller | **150** | counts drawn from the real tail, plus below-threshold values 15 and 40 | ⚠ **re-measured 7 Sep: 263 owners at ≥100 current companies — 138 individual and 125 corporate**, not the 115 corporate previously quoted; the difference is the corporate-owner key (§5a decision 5), not the register. Maxima 2,220 individual and 2,133 corporate on current control. ⚠ **`scripts/rules.py` cuts at STRICTLY greater than 100**, which is what Global Witness's own code does, so the rule's own count is 462 controllers over all filings (both counts exclude the keyless rows that shared a phantom key until 8 Sep) |
| ~~secrecy owner~~ **DROPPED 6 Sep** — the ~30 plants went to `combined` | ~~~30~~ | ~~jurisdictions sampled from the 57,065 FSI-matched corporate-owner records after the alias map; above AND below score 60~~ | 79 of 112 jurisdictions score ≥60, so "below" means e.g. Ireland (51), Germany (59), France (52), and "on" means China, Iceland, Japan or **the USA**, all at exactly 60. ⚠ Corrected 5 Sep (late), re-read from `scripts/fsi2018_secrecy_scores.json`: the USA scores **60**, not 84 — 84 is the United Arab Emirates (Dubai). The 5 Sep audit "corrected" 60 to 84 and was itself wrong; the USA is the largest single unmatched owner country (6,452 records before aliasing), so which side of the threshold it falls on decides whether thousands of real owners are flagged, and the alias map must map it to the key `USA` |
| **outlier officer** — NEW (7 Sep); **an OVERLAY (8 Sep)**, so it consumes no plant budget | **0 companies** | appointments per officer drawn from the real tail; the in-sample tail is 8 officers above 100, busiest 461 rows over 439 companies | Global Witness 2018 counted **802 directors on more than 100 companies** register-wide |
| ~~combined~~ — **DERIVED, NOT ALLOCATED**: 60 companies carry two typologies, twenty of each pairing, laid over the pool | ~~**60**~~ | two of the above on one company | the shape real cases take. ⚠ The alternative allocation once floated here, 40/40/125/30/60, assumed five families including secrecy and is void: that family was dropped and an officer typology was added, which R36 makes an OVERLAY rather than a family. The counts are a step-5 decision |

⚠ **AS BUILT (8 Sep, recorded after the pre-step-7 audit), where the code departs from the rows
above and the departure is deliberate.** Controller sizes are the constants **101, 40, 15, 15 and
the remainder 19** (R37's flagship just above the cut, the rest below it), not values sampled from
the real tail: the family's purpose is one structure the rule must find and several it must not,
and a sampled size could land on the cut by chance. Chains end in a synthetic person only; **no
cycle is planted** (the rule's cycle half is exercised by the 3,795 real companies in cycles of two
or more companies, current and ceased filings). The 90
chain companies cycle through depths 2, 3 and 5 and the tail is truncated, so **one chain is depth
4** (21 chains: seven of depth 2, seven of 3, one of 4, six of 5). Rule 2 counts hops upward from
each company, so in a chain of depth D only the bottom D-1 companies are at depth >= 2: **48 of the
90 chain companies fire**; `above_threshold` in the answer key is true for any rule, so the 48 are
identified as `chain_depth - chain_position >= 2` (every chain company was marked above threshold
until 8 Sep). Officer counts copy the real neighbour's, not "1-4" (R16): three synthetic companies
(one plant, two twins) have none, as 1.3% of real sampled companies have none.

✔ **SETTLED 8 Sep. The allocation above is current and sums to exactly 300.**
40 + 50 + 150 + 60 = 300 shell plants, plus 200 twins, for the 500 synthetic companies the design fixes.
The officer typology consumes none of it, because R36 is answered as an overlay. The freed ~30
secrecy plants went to `combined`, which rises from ~20 to 60: it was the one family below the
30-per-family floor R19 has worried about since it was written, and a combined plant is the shape
the case material actually describes (§G). `combined` continues to mean **deliberately built with
two or more STRUCTURAL typologies** — it is not the same thing as carrying the officer overlay, and
the answer key records the two separately (R34).
⚠ **The counts were set so the injector could be written, and were kept after review.** Nothing downstream is hard-wired to them: they are constants at the top of
`inject_plants.py` and changing one is a re-run under the same seed, not a redesign.

**R20 ✔ DONE 6 Sep — chain depth measured register-wide, and it overturned the assumption behind
this rule.** `scripts/measure_chain_depth.py`. Of 935,467 resolving company-to-company ownership
edges, **254,202 companies (4.43%) sit at depth two or more on current filings alone**, 313,233 with
ceased filings; the deepest chain runs 22 hops on current filings and 28 with ceased; 3,795 companies
lie in a directed cycle of two or more companies (current and ceased filings; 1,291 on current alone),
and 4,195 counting the 402 companies filed as their own owner. **Layering is NOT rare in the register.** What is rare is layering visible in
a 0.86% sample: under the one-hop owner expansion the rule fires on 1,918 of the 49,500, and on 20 without
it. So chain plants at depth 2 and 3 sit inside a real distribution rather than above an empty one,
and depth 5 remains sparse in-sample (8 companies) and should be planted knowing that. The pilot's 31
depth-2 and 2 depth-3 chains were an artefact of reading a 50,350-company sample. *(New requirement introduced by this spec, 5 Sep.)* Run the count on `psc.parquet`
first; if depth ≥3 is as rare register-wide as it was on the scope, say so in Methods §3.5 and let the
plants dominate their rule by construction.

**R36 ✔ ANSWERED 8 Sep: the officer typology is an OVERLAY, option (a), with TWO
nominees — one above the rule's cut and one below it.** Rule 4 fires when an officer holds **more
than 100 appointments**, and the design forbids hanging a synthetic person on a real company. A
nominee officer plant therefore needs more than a hundred SYNTHETIC companies to be appointed to — a
third of the whole plant budget — which no reallocation of the ~30 secrecy plants could pay for.
⚠ **The unit is DISTINCT COMPANIES, not appointment rows.** `scripts/rules.py` counts
`groupby("officer_key").company_number.nunique()`, so a company on which the nominee holds both a
current and a resigned appointment counts ONCE. The note at the foot of this rule about reaching the
threshold on a mix of current and resigned appointments is true and must not be read as counting a
company twice.
**What was fixed.** Nominee **A** is appointed across **101 or more** plants and trips rule 4
— rule 4 cuts strictly above 100 for the same reason R37 now spells out, so 100 exactly would not
fire, and the unit is DISTINCT COMPANIES as stated above;
nominee **B** across about **60** and does not. That is deliberately the same above-and-below design
the hub bands already use (the 40–60 band exists to ask whether an arm can find a hub the rule
cannot), and draft §3.4.1 already promised the officer sizes "20–60 (below threshold), above 100",
so this makes the specification match what the report says. Neither nominee is ever appointed to a
twin: twins carry the generator's fingerprint and none of its signal (R26).
⚠ **The risk, and how it is contained.** Nominee A touches roughly a third of the plant set, and a
high-degree officer node joining 100+ synthetic companies could become the DOMINANT signal in layer
2, so plants would be recovered for the overlay rather than for their own family and per-family
attribution would be contaminated. Three mitigations, all cheap: keep A **just above** the cut rather
than comfortably above it; spread both nominees **proportionally across hub, chain and controller**
rather than concentrating them in one family; and record the overlay in the answer key as a separate
flag (R34) so every layer-2 per-family metric can be reported **with and without** overlay carriers.
If the two readings diverge materially, that divergence is itself a Chapter 4 result about what the
methods are actually keying on.
  *(The three options as they stood while the question was open. (a) was recommended and is now
  chosen.)*

  **(a) Overlay, recommended.** One or two invented nominee officers are appointed ACROSS the plants
  of the other families — hub, chain and controller — exactly as a real TCSP nominee is. This is what
  the case material actually describes (§G4) and it costs no extra companies. Its price is that every
  company carrying the nominee becomes a combined plant by definition, so the answer key must record
  the officer typology as an overlay flag rather than as a family, and the layer-2 per-family metrics
  must be read accordingly.

  **(b) A real officer family**, which means raising the plant count above 300 or taking ~110
  companies from the controller family. The design fixes the synthetic total at 500 and the graph at 50,000,
  so this trades against the controller family, not against the real sample.

  **(c) Below-threshold officer plants only**, i.e. plant nominees at 20-60 appointments and report
  that rule 4 is exercised by real companies alone. Cheapest and weakest: layer 2 then says nothing
  about whether any method recovers a planted nominee.

Whichever is chosen, **resigned appointments count towards the total** (the rule requires this: on current
appointments alone the busiest officer in the sample holds 75 and rule 4 flags zero), so a nominee
may reach the threshold on a mix of current and resigned appointments at the register's own resigned
share, which R16 already applies.

**R37 The controller family has the same arithmetic and it already survives it.**
⚠ **Corrected 8 Sep, and it was an off-by-one that would have cost the whole family its point.**
This rule said rule 3 fires at `>=100` and asked for a flagship controller owning "100 or more".
`scripts/rules.py` cuts **STRICTLY above 100** (`counts > CONTROL_COMPANIES`), because Global
Witness's own code filters with `groups[groups > 100]` and this project is committed to their
thresholds — so a synthetic controller owning exactly 100 companies would NOT have been flagged, and
the one plant the family exists to demonstrate would have been invisible to the rule it was built
for. R21 stamps the synthetic owner with the count of synthetic companies it owns, so at least one
controller plant must own **101 or more** of them. With **150** controller plants (this rule
said ~155, which predates that decision) that is affordable exactly once and leaves 49; the
remaining plants take the below-threshold values (15, 40) R19 already lists. Say so in Methods rather than implying the family holds several
above-threshold controllers.

**R21 A controller plant never touches a real company.** The synthetic person owns only synthetic
companies. The count stamped on that person is the number of synthetic companies they own,
computed by the same register-wide stamping step as real owners, so the rule reads real and
synthetic owners identically.

**R22 A chain plant is a chain of synthetic companies** ending in a synthetic person or in a cycle;
no real company is a link. Depth is counted in company-to-company hops exactly as the layering rule
counts it.

**R23 ⛔ DROPPED 6 Sep, with the secrecy family it served.** It read: a secrecy plant's
owner is a synthetic foreign organisation with a `country_registered` string drawn verbatim from the
register's spellings for that jurisdiction. Kept struck through rather than deleted because its one
good idea outlives it — **a plant should exercise the jurisdiction map exactly as a real owner does**
— and that still applies to any chain or controller plant whose owner is foreign. The map itself is
unchanged; only the rule that read a secrecy score is gone.

**R24 Hub plants take real IN-SAMPLE addresses that pass the hub-host pre-check** (occupancy inside the
plant's band and outside 700–1,400 — ≥150 for the three flagged bands, 40–60 for the below-threshold
band, where no real occupant is flagged by rule 1 at all; no real occupant flagged by any rule other
than rule 1; **occupancy at or below 5,000**); one plant per host.
✔ **The third condition was a rank and is now a ceiling (5 Sep).** It read "not among the 100
largest addresses", which contradicted the top band: the 100th largest address holds 1,272
companies, so the rule excluded the whole 1,400–5,000 band — 68 addresses, all in-sample, all inside
the top 100, zero hosts. The ceiling of 5,000 is already implied by that band's upper bound, so the
two cannot contradict again; it excludes exactly the 19 addresses above 5,000 that the rule exists
to keep out; and it does not move with the snapshot, as a rank does. **The full pre-check was then
run early** against rules 2–4 at their fixed thresholds. ⚠ **Those first counts were taken against the OLD rule set, with secrecy as rule 4; re-run on
7 Sep with the rules as fixed the eligible hosts are 40–60 **876**, 150–300 **1,509**,
300–700 **690**, 1,400–5,000 **36**, and the list is on disk as `data/scope/hub_hosts.parquet`
(3,111 rows) rather than in a probe's output.** The earlier figures were 892 / 1,569 / 734 / 39. Condition
(b) is the binding one at the top: 42.6% of hosts in that band have a flagged real occupant, against
11.5% at 150–300, because the median host there carries 18 sampled occupants rather than 2.

**R24a Every other synthetic company — every twin and every chain, controller and ownership-only
combined plant, 420 in all (220 plants without the hub typology and 200 twins; this read 460 before
typologies were allowed to overlap) — takes a real OUT-OF-SAMPLE address whose register-wide occupancy is
BELOW 60 (7 Sep).** [superseded in the 12 Sep regeneration: 397 of the 420 take such an address,
and 23 sit at in-sample addresses of fewer than 95 occupants, adding one occupant each; R25 and report §3.4.] Plants and twins never share an address; at most two synthetic companies per
address, one if it has fewer than five real occupants. The pool is
`data/scope/address_candidates.parquet`: 2,328,542 out-of-sample addresses, of which **2,325,892 sit
below 60**, so the constraint binds on nothing. The clustered occupancy stamp is what the rules read.
⚠ **This replaces "occupancy-matched to ordinary sampled companies, avoiding the bands 60–140 and
700–1,400", which was measured before the injector was written and withdrawn on two grounds.**
**It cannot be satisfied.** Occupancy as a sampled company experiences it runs p50 4, p75 170, p90
868, p95 6,673 (reproduced exactly from §10b), so a faithful match sends **52 of the 460** (the
count from before typologies could overlap, since superseded by 420) above
occupancy 700 — and the register holds **2** out-of-sample addresses above 700 and **none** above
1,400. That is structural, not a shortage: at occupancy 700 the chance a 0.86% sample drew none of
the occupants is about 1 in 500, so a busy address is almost always in the sample already.
**And where it could be satisfied it should not be.** An out-of-sample address has NO in-graph
occupant, so a plant at one of the 474 addresses in 140–700 trips rule 1 on the register-wide stamp
while the embeddings see a sole occupant — the exact rule-versus-embedding disagreement the hub-host design gives as
its reason for placing hub plants INSIDE the sample, reappearing in the families that are not being
tested on addresses at all. Below rule 1's cut no such disagreement can arise, and keeping the
threshold at 60 rather than 100 preserves the existing 60–140 gap, so a plant still cannot tip a
real company across the cut. **The cost, stated in draft §6.2.1: no non-hub plant or twin ever
carries a rule-1 flag.** It is not a give-away — 32% of real sampled companies are the sole occupant
of their address and 52.6% sit at an address of five or fewer, so the plants sit in the modal region of
the real distribution rather than at its edge — and it is arguably right anyway: a chain or
controller plant exists to test its own typology, not to trip the address rule by accident.

**R24b A Companies House DEFAULT ADDRESS is never in the R24a pool (9 Sep).** When a registered
office is struck, the registrar assigns the company a default address whose text carries that
company's own number — `05915703 COMPANIES HOUSE DEFAULT ADDRESS, CF14 8LH` — and by construction it
holds exactly that company. The candidate table holds **30,732** of them, every one at occupancy 1
(29,118 beginning with an 8-digit number, 1,450 with an SC or NI prefix, 154 with another prefix --
OC 141, LP 6, SO 5, FC 1, GE 1 -- and 10 with no leading number, PO Box forms such as "BOX 4385
COMPANY NUMBER 16146844 COMPANIES HOUSE DEFAULT"). Because R24a's draw is weighted by occupancy they are rarely chosen, but
the 8 Sep set had **8 of the 420** non-hub synthetic companies at one (4 plants, 4 twins), each
carrying a real company's number in its address line: a state the register cannot be in. No arm can
read it — the rules do not read address text, TransE sees no literal, and the walk sees a once-seen
number token whether the occupant is real or synthetic — so this is realism, not a leak; it was found
by reading the rehearsal walk corpus, not by the leak check. `inject_plants.is_default_address()`
filters the pool on the phrase and an invariant beside R30–R32 refuses a set that lands on one. The
regeneration under seed 42 changed the address of 405 non-hub companies and nothing else (hub hosts
are drawn before the pool and were identical); the leak check re-passed at 0.557 / 0.561 for all 500
and 0.527 / 0.509 for the twins. [superseded: those are the 9 Sep set's readings. The final set of
12 Sep (`data/scope/leak_check.json`) reads 0.506 / 0.470 for the twins and 0.530 / 0.470 for the 339
companies carrying no officer nominee, both passing, and 0.659 / 0.636 for all 500, which is reported
without applying the criterion; see R29.] The same text is the one route by which a company number reaches
the literal document as a bare token.

---

## C. Twins

**R25 ✔ SETTLED 8 Sep: ONE TWIN PER PLANT.** 200 of the 300 plants are drawn without
replacement and given one twin each, matched to the same SIC-section and status-band cohort. The
wording that stood here — "one twin per shell plant, or per structure in the chain and controller
families, about 200 in all" — offered two readings that do not agree: counted per structure it gives
about 117, and the design fixes the count at 200. The difference falls entirely on chain and controller,
since a hub or combined plant is already one company. Per plant is chosen because the detectors rank
COMPANIES, so the control must be matched at the level being scored; because per structure would
leave the 150-plant controller family with about three twins; because R29's second reading tests the
generator and needs the twins to span the plants' own cohort mix; and because a structure-keyed
`twin-of` would make two of four families report over structures while the arms rank companies. A
per-structure recall figure remains computable from the answer key afterwards, so nothing is lost.
About 200 twins A twin matches its plant on SIC family, status, age band, category, name style, region and
per-field completeness, and has ordinary structure. Its officer roster and ownership rows are copied
from a real company matched on officer count, with only the people's identities minted, so it has
whatever that donor had: 0 to 50 officers (median 2), and one owner (133 twins), two to five (53)
or, instead of an owner, a PSC statement (14). Owners are individuals except for 4 corporate rows,
and each owner's register-wide control count is drawn below rule 3's cut (at most 67). A twin sits
at a real address of fewer than 95 occupants (192 out of the sample, at most 54; 8 in it), and no
twin trips any rule. [This read "one individual owner with one company, one to four generated
officers exactly as R16" until the 12 Sep regeneration, which copies real donors.]

**R26 Twins are generated by the same code path as plants with the structure switched off**, under
the same seed, so any generator fingerprint is shared. That is the point of them: they carry the
fingerprint and none of the signal.

---

## D. The leak check, before anything is built

**R27 Run `scripts/leak_check.py` on the processed tables immediately after injection and before either
representation is built.** A failure here costs a regeneration; after the build it costs the build;
after the walk it costs the walk (planned at 32 hours; the run of record took 52 h 13 min).

**R28 Features are non-structural only**, and the list must include the two most skewed register
fields the EDA found: **incorporation year (with weekday) and accounts category**. Full list: name
form (token count, length, suffix, digit share), **NO company-number feature at all in any
encoding (8 Sep, corrected the same day)** — testing the form rather than the value was tried
and measured worse, since 27.2% of real sampled companies carry a leading zero and 8.7% a letter
prefix where the plants carry neither, and a leading zero means a value inside the range R18
forbids — because R18 mints above the register's maximum so a
value feature separates the sets by construction, measures a channel no arm can read (the rules
threshold on occupancy, depth, `controlCount` and officer degree; TransE excludes data properties;
OWL2Vec\* sees an opaque IRI token and the company's name) and pins the metric at 1.000 where it can
no longer report a real leak — incorporation year and
weekday, category, status, accounts category, SIC code and section, previous-name presence, address
form (line-2 present, country spelling, postcode area), attached persons' nationality, residence,
birth decade and missing-year flag, officer count and resigned share, a missingness flag per field.
**Excluded because they are the structure under test**: occupancy, owner and officer degree, chain
membership, owner jurisdiction, and the controller stamp `controlCount` / `controlCountCurrent`. "Jurisdiction score" is deliberately not in this list: no score is stored anywhere.

**R29 Two readings, both must pass**: all 500 synthetic versus a 5:1 matched real sample (same SIC
family and status band), and the 200 twins alone versus theirs. Gradient-boosted trees and logistic
regression, five-fold stratified CV, AUC with a 95% interval. **Pass: both AUCs ≤ 0.60**, fixed before
the run. On failure, permutation importance names the field, the generator is corrected, the set is
regenerated under the SAME seed, the check reruns, and every iteration is logged for Reflections.
[superseded 12 Sep: THREE readings are reported, and the 0.60 criterion applies to the two
that carry no typology, the 200 twins and the 339 companies carrying no officer nominee. The all-500
reading is reported but is not a pass criterion, because the officer overlay gives 161 plants one
nominee's nationality and birth year, which is the typology itself.]

---

## E. Invariants asserted after injection, reported in §4.2

- **R30** Every rule recomputed on the real companies alone gives a flag set identical to the one
  before injection: number of real companies whose status changed = 0.
- **R31** No synthetic person or organisation is attached to any real company; no real person is
  attached to any synthetic company.
- **R32** Real companies sharing an address with a synthetic one = the occupants of the hub hosts,
  and nothing else.
- **R33** Every plant and every twin is present in BOTH representations, and the ~1,000 held-out
  edges are absent from both; held-out edges are sampled from real, ordinary companies, never from
  plants. ✔ **Asserted at step 7 (8 Sep) by `verify_equivalence.step7_checks()` and HOLDS: 500 of 500
  present on both sides, 0 of 1,000 held-out edges present on either.**
  ⚠ **And `build_abox.py` must never leave an individual unlabelled (corrected 8 Sep) — its
  `label_of()` falls back to `build_graph.fallback_label()`, and the census reads 0 unlabelled.** `verify_equivalence.py` already asserts a per-class `rdfs:label` invariant and exits 1
  on a breach, so no new check is needed — but ICIJ entities are typed `Company` and node 55042667
  has no name, so without a fallback the invariant fails for a benign reason at step 7, and a check
  that fails benignly is one somebody loosens. Fall back to a deterministic non-numeric label from
  the source id. It matters because an unlabelled entity falls through to `URI_parse`, which splits
  the IRI and puts the company NUMBER into the walk corpus.
- **R34 — amended 8 Sep.** The answer key (`data/scope/answer_key.parquet`, outside the graph
  directory) records per synthetic company: the **set** of typologies it carries (`typologies`,
  `n_typologies`, `combined` derived from the count), the **structure id** for each
  (`hub_id`, `chain_id`, `controller_id`), the hub band, chain depth and **chain position** (0 is
  the bottom company; a company's own upward depth, which rule 2 reads, is `chain_depth -
  chain_position`), controller size, the address assignment, the officer overlay flag, twin-of,
  `above_threshold` (measured against the rows by the rules' own functions before the key is
  written, 8 Sep), and the seed. A set and structure ids rather than
  one family, because typologies overlap and because layer 2 reports **per company** (the unit all
  three arms rank) with a **per-structure** reading beside it, and both must come from one file. No
  rule or embedding reads it; it is scored against only at scoring (§3.7.3), and the checks read it
  only to tell synthetic companies from real ones.
- **R35** Plant share of each raw top-100 is reported before plants are stripped for blind judging
  (§3.7.2); twins are scored on false-positive rate at every k (§3.7.3).

---

## F. Open items folded in from the EDA (each becomes a line in the file named)

| item | goes to | what to do |
|---|---|---|
| Company jurisdiction comes from `CountryOfOrigin` (99.22% UK, clean overseas tail), never from `RegAddress.Country` (16% blank, five UK spellings) | builders, step 7; jurisdiction map, step 1 | read `country_of_origin` for `incorporatedIn`; a blank address country is unknown, not UK |
| ✔ Jurisdiction alias map — DONE 5 Sep (`scripts/jurisdiction_map.py`, unresolved owner countries 3.4% → 0.71%) | step 1 | the 30 most frequent unmatched spellings hold 60.6% of the 33,191 unmatched owner records, most of them aliasable; 'N/A', 'None', 'Not Specified/Other', countries the 2018 index does not score, and the rare residue are UNSCORED and never flagged |
| Leak-check features | step 5 (R28) | incorporation year and accounts category are mandatory |
| ✔ Three effective status strata — written into the draft | Methods §3.1.4 | one sentence: Active, proposal to strike off and liquidation carry 99.9%; the eleven others round to a handful or none |
| ✔ Clustered occupancy figure — DONE; R19 above was the last place still quoting the exact-key 22.5% and was corrected 7 Sep | Results §4.6 | quote the clustered register-wide share at >100 from `address_candidates.parquet`, not the exact-key 22.5% |
| ✔ Controller stamp — NAMED AND PAIRED 7 Sep | step 7 | `controlCount` (all filings) and `controlCountCurrent`, on Agent in the TBox, `control_count` / `control_count_current` in Neo4j, both paired in `verify_equivalence.py`'s PROP_MAP. Still holds: never quote 5,802 (ceased included) beside 2,220 (current) without saying the bases differ |
| ✔ Chain depth register-wide — DONE 6 Sep (R20 above) | step 4 | measured on `psc.parquet`; layering is common register-wide and rare in a sample, which is the opposite of what the pilot suggested |
| Walk cost with `had*` edges | step 9 | 2,237,046 ceased records add about 18% to the 12.57 M current ownership edges; re-measure per-root cost before trusting 32 h; cap 75 is the lever [superseded: the run used cap 100 and took 52 h 13 min] |
| Register errors | data-quality report | ⚠ **corrected 7 Sep: 31 impossible birth years over 24 distinct values, from 1 to 9998** — "two" was the count inside the first million raw lines (2086 and 1864), not register-wide. A further 15,111 rows give a birth year of 2010 or later, implausible rather than impossible, and are not currently reported anywhere. SIC 99999 (109,996 companies) and 74990 (41,406) are statuses, not trades, counted on the PRIMARY code |
| ICIJ layer is historical | Results §4.1, §6.2.2 | report the shared-premises count. ⚠ **corrected 7 Sep: the figures once given here — peaks 2000/2007, 42.2% struck off — are for the WHOLE ICIJ dump. This build carries only the UK-touching subgraph** (76,754 entities), where the peaks are 3,219 in 2000 and 4,829 in 2007, 40 of 74,946 dated entities are 2018 or later, and 35.8% are struck off. Quote the subgraph for anything describing the graph and the dump only for the source |

---

## G. Case provenance: what each family is modelled on (added 7 Sep 2026 — plan step 3)

**Why this section exists.** Plan step 3 asked for "the plant recipes per family with a citation
each". The recipes were written on 5 September from the register's own distributions (§A, §B), which
is what makes a plant *look* ordinary — but nothing in this file said where the *structures* come
from, while draft §3.4 already claims the plants are "built from the FATF descriptions and the
Global Witness (2018) and Transparency International UK (2017) case material". This section supplies
the evidence for that claim, family by family. Every figure was read from the local copy named.

**The typology list itself is FATF's.** *Concealment of Beneficial Ownership* (FATF and Egmont
Group, 2018, p. 26) states that beneficial ownership is commonly obscured through shell companies,
"especially in cases where foreign ownership is spread across jurisdictions"; complex ownership and
control structures; bearer shares; "unrestricted use of legal persons as directors"; and formal
nominee shareholders and directors. Four of those five are structural and are the four families
below; bearer shares leave no trace in the register and are out of scope. `fatf2018concealment`

### G1. Address hub — modelled on the UK "company factory"

| evidence | figure | what it fixes in the recipe |
|---|---|---|
| TI UK (2017), *Hiding in Plain Sight*, p. 26 (local copy `Hiding in Plain Sight_0.pdf`) | **374 of the 760 companies — about half (the report's summary, p. 4, gives 766 companies, the figure the report quotes) — identified in 52 corruption and money-laundering cases were registered at just eight addresses**, one of them 43 Bedford Street, whose manager told Reuters "we don't know who is behind the companies" | that a hub host is a REAL, heavily occupied address rather than an invented one — the whole point of the hub-host design — and that one plant per host is realistic, since a factory's occupants are overwhelmingly ordinary |
| Global Witness (2018), read from their code | company factories at 1 March 2018: **20-22 Wenlock Road 32,889 companies, 71-75 Shelton Street 19,466, Kemp House 14,745, Brunel House 11,335, 27 Old Gloucester Street 8,091** | the occupancy bands of R24. This register's busiest clustered address now holds **88,423**, so the 2018 factories have grown by roughly 2.7x and the >5,000 ceiling excludes the same kind of address it excluded then |
| FATF (2018) Annex E §11, §12 | "address of mass registration (usually the address of a TCSP…)"; "only a post-box address" | that the typology is mass registration, not merely a shared address |
| Bowers et al. (2020) | the Danske Estonia shell-company "factories" | motivation only; no figure is taken from it |

### G2. Layering chain — modelled on offshore-owned UK partnerships

| evidence | figure | what it fixes in the recipe |
|---|---|---|
| TI UK (2017), pp. 4, 10 | "offshore anonymous companies have been used regularly to obscure the real owners of UK limited partnerships (LPs) and limited liability partnerships (LLPs)"; SLP incorporations rose sharply after the Companies Act 2006 required a natural-person director, and SLPs entered the PSC regime only in June 2017 | that a chain plant ends offshore or in a person, and that the chain's LEGAL FORMS matter: R4 must allow LP and LLP links, not only private limited companies |
| FATF (2018) Annex E §8 | complex corporate structures "that do not appear to legitimately require that level of complexity" | that depth is the signal, not the presence of a corporate owner |
| Global Witness (2018), read from their code | **328 companies were part of circular control structures** at 1 March 2018 | the cycle intensity. Register-wide now: **4,195 companies in a directed cycle** on current and ceased filings, counting the 402 filed as their own owner (3,795 in cycles of two or more companies). Like for like, on current filings and Global Witness's own definition, the register holds 1,334 against their 328, about four times as many (about three times as a share of the register; `out/rules/prevalence_2018_vs_2026.md`), which is a §3.7.4 finding in its own right |
| Abbott Pugh and Irish (2024), Open Ownership | the only published depth threshold found: five or more **observable** layers | why R20's depths (2, 3, 5) are right for the plants and why the rule cannot use a five-layer cut on a 0.86% sample |

### G3. Outlier controller — modelled on the mass nominee shareholder

| evidence | figure | what it fixes in the recipe |
|---|---|---|
| Global Witness (2018), read from their code | **31 PSCs controlled more than 100 companies, between them controlling 9,199 companies** at 1 March 2018 | the intensity distribution of R19, and the calibration for R37: one above-threshold controller is what the real tail looks like at plant scale. Register-wide in 2026 this project measures **138 individual and 125 corporate controllers at >=100 current companies**, and 132 individuals at Global Witness's own cut of more than 100 — a four-fold rise on that threshold, and the single most quotable line for §3.7.4 |
| FATF (2018) Annex E §10 | formal nominees, "who may be 'mass' nominees who are nominated agents for a large number of shell companies" | that the controller is one identity across many companies, which is exactly what R21 stamps |
| Jofre and Knobel (2025), Open Ownership / TJN | individuals linked to 1,296 and 1,064 entities in this register | an independent confirmation that the tail R19 samples from is real and not an artefact of this project's controller key |

### G4. Outlier officer — modelled on the "farm of directors" (NEW)

| evidence | figure | what it fixes in the recipe |
|---|---|---|
| TI UK (2017), footnote 20 | two directors "testified to selling their names to a TCSP resulting in their extensive use as 'nominee directors' for thousands of shell companies" | the family exists at all, and that the nominee is a real person lending a name across unrelated companies — which is why R36(a) appoints ONE invented officer across many plants rather than inventing one officer per plant |
| Global Witness (2018), read from their code | **802 directors held more than 100 directorships** at 1 March 2018, against 31 PSCs above the same cut | that the officer tail is roughly 25x fatter than the controller tail, so a plant at 100-150 appointments sits inside the real distribution rather than at its edge |
| TI UK (2017), pp. 23-24 | the TCSP business model: @UKPLC formed "over 300,000 companies in twelve years" at £16.99 a formation, and a TCSP is defined in law as anyone who arranges for another person to act as director or nominee shareholder | that nominee officership and mass registration co-occur in the same business, so an officer plant sitting at a hub address is realistic, not a contrivance — relevant to how R36(a)'s overlay is placed |
| FATF (2018) Annex E §10, §7 | mass nominees; and, separately, "the resignation and replacement of directors or key shareholders shortly after incorporation" | that resigned appointments belong in the count rather than being noise |

### G5. Combined — modelled on the cases as wholes

TI UK's 52 cases are not single typologies: the same companies appear at a factory address, under an
offshore chain, with nominee directors. That is the justification for the combined family and for
R36(a)'s overlay. No separate figure is taken; the citation is `tiuk2017hiding` at the case level.

### G6. The synthetic-precedent half of step 3, and the gap claim

Already discharged and recorded elsewhere; noted here so step 3 can be closed in one place. The
precedents are `altman2023realistic` (AMLworld), `weber2018scalable` (AMLSim), `vandenbeukel2026tide`,
`campo2023engine`, `ding2019deep` (DOMINANT, the injection protocol), `liu2022bond` (the caveat that
detectors good at injected outliers can be useless on organic ones) and `ma2021comprehensive` (the
caveat that injecting into a REAL graph muddies precision, because the graph may already hold the
same anomaly). **The gap claim** — that no published generator plants ownership typologies
in a corporate registry graph, the nearest being transaction simulators — is written into draft §3.4
and is the novelty line for this injector.
