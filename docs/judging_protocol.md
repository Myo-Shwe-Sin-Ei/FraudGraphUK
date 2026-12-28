# Blind-judging protocol (evaluation layer 1), and twin reporting

Written 7 September 2026, at plan step 4, **before any ranked list exists**. That order is the
point of the document: §3.7.2 of the draft promises that the protocol is fixed before judging
begins, and a protocol written after seeing the lists is a protocol fitted to them.

Decisions taken here on 7 September: one ranked list per arm at k = 100; the judge sees the
snapshot and nothing else; a fifth of the pool is re-judged for self-consistency.

---

## 1. Why this exists at all

The project has no external label set (§3.7.1). Under the standard assumption for
positive-unlabelled data, **recall is estimable and precision is not**:
with no confirmed negatives, nothing in the data says whether a company at rank 7 is a false
positive. Layer 2's plants supply recall against a known answer. Precision has to be manufactured,
and the only instrument available is a person reading the filings.

So layer 1 asks one question of each arm: **of the companies this method ranks highest, what share
would a reader judge to show a concealment structure?** It is a measurement of the arms' output,
not of the register.

---

## 2. What is judged

### 2.1 The pool

**One ranked list per arm, top 100 each.**

| arm | the list |
|---|---|
| rules | companies ordered by red-flag count (0–4), ties broken by address occupancy descending |
| OWL2Vec\* | the isolation-forest ranking on the IRI vectors |
| TransE | the isolation-forest ranking on the entity embeddings |

Three lists, 300 rows, fewer after overlap. Judging one list per arm rather than one per detector
keeps the three-way comparison clean and keeps the work inside a day; the other detectors
(random forest on rule-hit weak labels, gated cosine) are compared to these in layer 3 rather than
judged separately.

**k = 100 is fixed in advance** and is not chosen after the fact. Precision is reported at 25, 50 and
100 from the same judged set, so the three cut points cost no extra judging.

⚠ **The 100 are the top 100 REAL companies, counted after the plants are removed.** Each arm's
export therefore runs deeper than 100 — take rank 1 downwards, discard synthetic companies as they
appear, and stop at the hundredth real one. Defining it the other way, top 100 then strip, would
give the three arms different denominators for the same k, and the arm that ranked the most plants
highest — which is the arm doing best on layer 2 — would be judged on the fewest companies.

### 2.2 Plants are stripped, after being counted

Synthetic companies are removed from every list **before** judging, so that layer 1 measures each
arm on real companies only. The plant share of each **raw** top-100 is recorded first and reported
in §4.5, because "how much of this arm's top 100 was synthetic" is itself a result and it must not
be silently deleted.

The answer key is not opened for any other purpose until judging is complete.

### 2.3 The base-rate sample

**Fifty companies drawn at random from the 49,500 real companies that appear in no arm's top 100**,
judged under the same protocol and mixed into the same sheet. Without it a precision of, say, 18%
is uninterpretable: the base rate is what says whether that is a signal or the background.

Fifty gives a wide interval on the background rate, and that is accepted deliberately — the
comparison the report needs is between arms, which share the same background.

### 2.4 The repeat set

**A random 20% of the pool, re-judged after the first pass**, with the earlier
verdicts hidden. Reported as Cohen's kappa. One adjudicator is a stated limitation (§6.2); a
self-consistency figure is the least that limitation can be given.

---

## 3. What the judge may see

**The snapshot, and nothing else.** The evidence is the graph and the processed tables as of the
Companies House file of 1 July 2026 and the PSC file of 13 July 2026, and the officer appointments as
returned by the Companies House API on 5–6 September 2026, the one part of the evidence that is not a
bulk file and therefore carries appointments and resignations dated up to that pull *(clause added 16
Sep, §9)*.

This is a deliberate restriction and it costs something. The judge cannot open a filed document,
read an annual return, or see what has happened since. What it buys is worth more: **the judgement
is reproducible** — anyone with the repository can re-run it — and **the judge sees what the
detectors saw**, so a company is never marked suspicious on evidence no method could have used.
Judging on the live register would let a company struck off in August 2026 be scored on facts that
did not exist when the graph was built.

### 3.1 The evidence card

Each company is presented as one card with these fields and no others. The fields are fixed here so
that every company is judged on the same evidence.

| field | source |
|---|---|
| company name, number, status, category | `companies.parquet` |
| incorporation date, accounts category, SIC codes *(with the text the register files beside each code, since 16 Sep, §9)* | `companies.parquet` |
| registered address, and how many companies share it register-wide | `address_candidates.parquet` |
| all beneficial owners: type, name, nature of control, notified and ceased dates | `psc.parquet` |
| for each beneficial owner: how many companies it controls register-wide, on all filings and on current filings *(added by the amendment of 16 Sep, §9)* | `psc.parquet`, register-wide, by `rules.control_counts` |
| for each corporate owner: registered country, and its own owners if the graph holds them | `psc.parquet` |
| any PSC statement filed *(with its notified and ceased dates, since 16 Sep, §9)* | `psc_statements.parquet`; dates from the raw PSC snapshot of 13 Jul 2026 |
| all officers: role, appointed and resigned dates, nationality, country of residence, occupation | `officers.parquet` |
| previous names, if any | `companies.parquet` |
| whether any ICIJ Offshore Leaks party shares the premises | `icij_*.parquet` |

**Person names are shown to the judge and never leave the judging sheet.** They are processed, not
displayed, and no name appears in the report or in a figure.

### 3.2 What the card does not show

- which arm ranked the company, or its rank
- the red-flag count, or which rules fired
- whether the company is a plant or a twin
- the address occupancy expressed as a flag rather than a number

The occupancy count is shown because it is a fact about the address. The rule's verdict on it is
not. The same holds for an owner's register-wide control count since §9: the number is shown, the
rule's cut is not, and the judge does not apply one.

---

## 4. The verdicts

Three, and exactly one per company.

**A — Structure consistent with concealment.** The filings show at least one of: a controller or
officer whose spread across companies is implausible for a genuine role; an ownership chain whose
length or circularity has no visible commercial purpose; a company whose registered presence is a
mailbox shared at a scale inconsistent with the business it claims; or an ownership structure that
terminates without reaching a natural person.

**B — Ordinary.** Nothing in the filings suggests concealment. Includes companies that are merely
small, dormant, newly incorporated, or sharing an address with a modest number of others.

**C — Cannot tell.** The filings are too sparse to support either verdict — typically a company
incorporated close to the snapshot with no accounts, no PSC filing and one officer.

**Every verdict carries a one-line reason**, written before moving on. The reasons are what
makes a challenged judgement auditable, and they are published with the verdicts.

C is reported separately and is **not** counted as a false positive. Precision is
`A / (A + B)` with C excluded, and the C rate is reported per arm, because a method that surfaces
uninterpretable companies is telling you something about itself.

---

## 5. Procedure

1. Export each arm's full ranking. Record the plant share of its raw top 100 — this is the §4.5
   figure and it is taken before anything is removed.
2. Walk each ranking from rank 1, discarding synthetic companies as they appear, and keep the first
   **100 real** companies (§2.1). Union the three lists, keep one row per distinct company, and
   record which arms ranked it and at what rank — **in a separate file the judge does not open**.
3. Draw the 50 base-rate companies and add them to the pool.
4. Shuffle the pool under a fixed seed. Number the rows. No arm labels, no ranks.
5. Judge every row: verdict plus one line of reason. Do not look up a company on the live register.
   Do not compute a rule. Do not open the answer key or the arm map.
6. Re-judge a random 20% with the first-pass verdicts hidden.
7. Only then join the verdicts to the arm map and score.

---

## 6. Scoring

- **Precision at 25, 50 and 100 per arm**, with **Wilson intervals**, C excluded from the
  denominator.
- **The base rate**, same measure on the 50 random companies, reported beside them as the
  comparison every precision figure is read against.
- **McNemar's test between each pair of arms**, on the companies both ranked, using the
  discordant pairs. Three pairwise tests, and the multiplicity is stated rather than corrected
  away. **Report the discordant-pair count beside every p-value**: with one list per arm and
  little overlap the counts may be small, and a null result then means low power rather than
  agreement between the arms. If a pair's discordant count is below about ten, say so and draw
  no conclusion from the test.
  ⚠ **Amended 18 September 2026, after judging, and the amendment is recorded rather than
  absorbed.** "The companies both ranked" was written on 7 September before any list existed and
  turned out to be inapplicable at the overlap the lists actually have: the rules list shares NO
  company with either embedding list and the two embedding lists share six, so the set both arms
  ranked is empty or near-empty and carries no information. `score.py` takes the discordant cells
  over the companies **exactly one** of the pair ranked — b is the A verdicts only the first arm
  surfaced, c the A verdicts only the second did — which is what "discordant pairs" can mean at
  this overlap. The shared count is printed beside every test so a reader can see which case
  applies. No verdict, list or pool changed; this fixes the description, not the measurement,
  and draft §3.7.2 and Table 4.8 now say the same thing.
- **Cohen's kappa** on the repeat set.
- **The C rate per arm.**
- **Plant share of each raw top-100**, from step 1, before stripping.

---

## 7. Twin reporting (layer 2)

Twins are not judged. They are scored automatically and reported with the plants, because their
whole purpose is to be a control the ranking either respects or does not.

**What a twin is.** One benign twin per shell plant, for 200 of the 300 plants drawn without
replacement (R25 as settled on 8 Sep; the per-structure alternative was rejected), 200 in all. A twin matches its plant on SIC family, status, age band,
category, name style, region and per-field completeness, and has ordinary structure: its officers
and owners are copied from a real company (0 to 50 officers, median 2; one to five owners, or a PSC
statement instead), each owner's register-wide control count sits below rule 3's cut, its address
is a real one of fewer than 95 occupants, and no twin trips any rule (injector R25). It is
generated by the same code path as its plant with the structure switched off, under the same seed
(R26), so it carries any generator fingerprint the plant carries and none of the signal.

**What is reported, per arm:**

| measure | definition |
|---|---|
| twin false-positive rate at k | twins in the top k, over 200, at k = 100, 300, 500 |
| twin rank distribution | median and interquartile range of twin ranks, against the plants' |
| twin-versus-plant separation | the gap between the two medians; this is the structural signal isolated from syntheticness |
| twin rate against the real base rate | twins in the top k over 200, against real companies in the top k over 49,500 |

**How to read it.** A twin sitting at the base rate is the result the design wants: the arm is
finding structure, not syntheticness. **Twins ranking with the plants is a leak**, and it means the
generator left a fingerprint the leak check of §3.4.3 did not catch — in which case the layer-2
numbers are reported as invalid rather than adjusted, and the reason is named.

The leak check runs before the build and is the primary defence; twin FPR is the check on the
check, measured on the finished rankings where a fingerprint would actually do its damage.

---

## 8. What layer 1 does not establish

It measures the share of each arm's top 100 that a reader judges to show a concealment structure,
under this protocol, on this evidence, by one judge with a stated self-consistency. It is not a
recall figure, it is not an estimate of how many shell companies the register holds, and a verdict
of A is not an allegation about any company: it is a statement that the filings have a shape,
which is the same disclaimer Global Witness and Transparency International UK attach to their own
published flags.

---

## 9. Amendment, 16 September 2026 — the control count is added to the card

**Taken before any company was judged** (`out/judging/verdicts.csv` held 0 of 344 verdicts; the
arm map and the answer key had not been opened), so the pool, the lists, the shuffle and the
repeat set are unchanged and no verdict was formed on the old card. The later same-day changes
recorded below came after judging had begun, with rows 1–13 on the sheet by the last of them.
The officers-pull clause changed this protocol's wording and no card. The held-out occupancy
changed six cards (rows 25, 47, 105, 137, 265 and 305), none of them among the first thirteen.
The statement dates changed six of the first thirteen (rows 3, 4, 5, 9, 12 and 13); 12 and 13
were re-read on the dated cards and carry the verdict given there, and for the other four the
record does not show whether the verdict was entered before or after the dates were added.

**The inconsistency.** The first shape of verdict A (§4) is "a controller or officer whose spread
across companies is implausible for a genuine role". The card of §3.1 lists the owners of ONE
company and, until this amendment, said nothing about how many other companies each of them
controls. On the officer side the shape is visible anyway, because the officer typology is a
company hosting many appointments and the card counts every appointment. On the controller side it
was not visible at all: the graph is a 0.86% sample, so even the register's busiest controller,
2,220 companies on current filings, would appear on a card as one owner of one company. The judge
was being asked to see a shape the card could not show.

**The change.** Each beneficial-owner line now ends with the number of companies that owner
controls register-wide, on all filings and on current filings, computed by `rules.control_counts`
on the key rule 3 counts on (individuals by normalised name and birth year, corporates by resolved
company number, else name and registered country). It is the number the graph builders stamp on
the owner node as `controlCount` and `controlCountCurrent`, so the judge sees what the graph holds.
It is shown as a number, never as a flag, exactly as occupancy is (§3.2), and the judge does not
apply the rule's cut to it. An owner with no key material (the register's nameless
"super-secure" filings) shows no count rather than a count of zero.

**What it does not change.** The pool of §2, the three verdicts of §4, the procedure of §5 and the
scoring of §6 are as written on 7 September. The judge still does not see which arm ranked the
company, its rank, the red-flag count, which rules fired, or whether it is a plant. The cards were
rebuilt from the same `judging_pool.parquet` and the two verdict sheets are unchanged from the
15 September build.

**Same day, later: the SIC text.** The card printed each SIC code as a bare number ("49410"),
although the basic-data file carries the description beside every code ("49410 - Freight
transport by road") and the processed table keeps it. The card now prints the description. No new
evidence is added: it is the same field from the same snapshot, made readable, so that the judge
can tell what the company claims to do without a code list.

**Same day, later still: the statement dates.** The card printed each PSC statement without its
notified and ceased dates, so a "no individual or entity with significant control" statement could
not be placed against the owner rows beside it: on a card with a current owner it read as if the
two held at once. The processed statements table keeps text only and is hash-guarded, so the dates
are read for the pooled companies from the raw PSC snapshot the table was cleaned from, the same
13 July 2026 file, and cross-checked against the table statement by statement. Same snapshot, no
new evidence: the dates were in the filing all along.

**Same day: the officers pull date.** §3 named the company file (1 July) and the PSC file
(13 July) and said nothing about the officers, which come from the API pull of 5–6 September
2026 and so carry appointments dated up to then; a card with a director appointed on 1 September
2026 made the omission visible. §3 now says so. The evidence is unchanged; its description was
incomplete.

**Same day, last: occupancy on the held-out cards.** The card took the address count from the
master table, which takes it from the rules run on the graph. The 500 companies whose
`registeredAt` edge is held out of the graph for the link-prediction gate (draft §3.7.4) have no
address edge there, so they read 0, and six pooled cards printed "0 companies" at a real office
whose register-wide counts are 14 to 92. The card now fills those from the register-wide address
clustering itself, the same map the graph's Address nodes were keyed from, so the count is the
one the hub rule would have read had the edge not been hidden. None of the six crosses the rule's
cut. A company with no address on file, one in the pool, whose register entry reads "NOT
AVAILABLE", now says so instead of printing 0. The address text was on those cards already; the
count adds nothing the judge could not see.

**And a rule for the builder, from the same rebuild.** The card builder used to rewrite both verdict
sheets blank on every run. That rebuild reached the write with 13 verdicts on the sheet and was
stopped only because the sheet was open in another program. The builder now writes a sheet only if
it is absent or still blank; a sheet holding verdicts is checked against the pool's rows and left
alone. The cards may be rebuilt at any time; the sheets are the judge's and are never regenerated.
