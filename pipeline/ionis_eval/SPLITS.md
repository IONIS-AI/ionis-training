# Splits and the sealed set: design, revision 6

How the evaluation harness defines every split of V28's evaluation, and how the sealed final check set is
guarded. It implements the training workflow §11.2, §11.3 and §11.5 (ionis-devel
planning/IONIS-TRAINING-WORKFLOW.md), the plan's M0, and the E2 contract's upstream exclusion. Where this and
those differ, they govern; above them all, the training protocol does
(ionis-devel planning/IONIS-TRAINING-PROTOCOL.md, whose section 11 lists where it changes this page). Status: **accepted, revision 9 (2026-12-28).** Revision 6 was accepted, then its co-location groups failed at real
scale (§1, measured); revisions 7–10 replaced them with callsign identities joined at identical locators of fixed sites, after every
critical finding; revisions 1–5 were rejected by review; the changes answer them point by point (end of file).

## The principle

**Every held-out set is also separated in time from what is fitted**: the sealed set by the cutoff, the
DXpedition folds by their activity-interval purge, and the path and station folds by time blocks. Then no
transmission, and no ionospheric moment, is on both sides, so nothing a held-out row did can decide which
training rows exist or what they say. This replaces revision 2's rule of removing a held-out transmission's
companions, which let a held-out decode decide training membership and, with 10 % of stations sealed, would
have removed almost every transmission (a transmission heard by ~50 receivers avoids all sealed ones with
probability ~0.9⁵⁰ ≈ 0.5 %).

**The harness does not label rows of a finished extract.** A held-out decode can create, change or remove a
training trial (it is the evidence a missed trial needs, it sets transmitter attributes, it feeds receiver
health and crowding). So the harness produces **exclusion specifications**, and E2 applies each one to the raw
evidence and every derived input **before** trials form (E2 contract, "Splits are built in, upstream"). One
specification per materialisation: the sealed set, and each development fold.

An exclusion specification is a frozen, checksummed file:

| Part | Content |
|---|---|
| `stations` | station groups held out, in either role |
| `paths` | unordered path blocks held out |
| `time` | the time window kept for fitting (and the buffer) |
| `purge` | DXpedition purge zones: (interval ± days) **or** (location + km) |
| `time_blocks` | the held-out time blocks and their buffers (development folds) |
| `meta` | seed, code commit, inputs' checksums, creation time |

## 1. Identity

An **internal identity and location map** (never published), from the registry and the build: per station, its
site keys, base callsign, and every reported 6-character locator with its dates. Codes are labels only (E2
contract). **The split-assignment map is frozen once, at M0, before any set is drawn**, from station metadata
that no outcome decides: registry sites and devices (one callsign at one square, never joined: site RULE-2,
device RULE-1), base-callsign parsing, and the registry's reported 6-character locators. Because the registry's
evidence includes held-out reports, **every group is checked for invariance**: rebuilt without each
materialisation's held-out rows, any group or assignment that changes is quarantined from the
strict score.
**After the freeze, assignments never change:** a newly seen station is grouped by the same rules; no frozen
assignment ever changes (bridges and moves: below). Every **learned** station statistic stays fold-local (§5).

**Station groups** (measured on registry v1's 3,785,225 sites, 2026-12-28; `grouping.build_groups`): a group is a
**callsign identity** (the base call with the parts that cannot be told from it), joined with every other identity
that reports an **identical 6-character locator at a fixed site**: one antenna, such as a WebSDR used by many
listeners under their own callsigns (one locator carries 90 receiving callsigns). A *fixed* site belongs to an
identity seen at no more than 3 squares, so a balloon or mobile passing a station never links it.

Why this rule, measured: distance links percolated (one group of 786,685 sites, driven by balloon callsigns at
thousands of squares, then by 15 km chaining); a 15 km buffer around held-out stations instead removed 70 % of the
remaining precise receivers (42 % even at 5 km), because receivers cluster in cities and at shared hubs; and
identical-locator links among fixed sites give a largest group of 44,590 sites and drop nobody: a hub is held out or
trained on whole. Nearby but different antennas are not one station; their shared ionosphere is the path blocks'
concern (§3), not the station split's.

**The strict new-station score** is on rows whose **both** ends are held out and precisely located (the same rule
for VOACAP's raw-dB comparison). It claims **unseen callsign identities and the antennas they share by locator.**
The same antenna reported at a different subsquare, or by a station that gives only its square, cannot be detected:
that is a stated limit. A held-out station known only by its square is still held out of training in every role,
and its rows are scored in a separate, labelled population. Mobile and portable calls and the largest groups are
listed for audit. Groups use only data up to the training cutoff.

**Bridges and moves after the freeze:** a new identity tie (VP2V/K1A) that would join two frozen groups with
different assignments quarantines both groups' endpoints from the strict score; a station that moves, or a newly
seen one, that starts reporting the locator of another group whose rows were already fitted or used in
selection quarantines its strict endpoints, since removing them from then on cannot undo the exposure. **The reverse move too:** each development
materialisation checks its own fitting **and selection** rows' locators (split-local evidence, the development
hold-out included) against the sealed groups' locators; a development station that starts reporting a sealed
group's locator has those rows excluded upstream, and if selection has already used them, the affected sealed
endpoints are quarantined from the strict score. No frozen
assignment ever changes.

**Feasibility, measured before freezing** (pre-cutoff evidence only): the fitting rows each fold and the sealed
exclusion retain after the groups, DC4/DC5 and the invariance checks, and the strict both-ends yield of
the sealed set. Shortfalls go to KI7MT as an M0 amendment, never a silent change. Sensitivity in development (§11.5): groups with the
fixed limit at 2 and 5 squares.

**De-duplication** happens in E2 before trial construction (E2 contract). E2 guarantees the segment and mode
fields it is keyed on; RBN and contest joins, and how an ambiguous match is resolved, are defined before those
sources are enabled. The canonical physical-report key:
(station codes, 2-minute cycle, band, segment, mode), with WsprDaemon preferred over WSPRnet for the same
report, and RBN/contest overlap matched on (skimmer or logger, DX call, minute, band). Separate receivers of
one transmission stay separate rows. E2 asserts that no physical report survives twice, in two tiers, or on both
sides of a fit boundary.

**Transmission identity:** one canonical key across feeds, tiers, decoded and missed trials: (the **physical
transmitter**, its registry site, cycle, band, segment, mode). Two transmitters in one co-location group are
still two transmitters; the group is used only to assign splits. E2 carries segment and mode on every row
(silver holds both); a row without them is excluded and counted, never guessed.

## 2. Time

| Role | Window |
|---|---|
| training | to 2025-11-15 23:59:59 |
| buffer | 2025-11-16 to 2025-11-29 (unused) |
| development | 2025-11-30 to 2026-05-31 |
| sealed | from 2026-06-01 |

Sensitivity runs in development only: the buffer at 7 and 21 days, a trimmed development end (2026-05-24) to show
a storm across the May/June boundary does not drive selection, and a 27-day-recurrence check.

## 3. The sealed set (frozen at M0, before E2)

Drawn once, seeded, **without looking at any outcome after the cutoff**:
- **sealed stations:** 10 % of station groups;
- **sealed paths:** 10 % of unordered path blocks (a block is the unordered pair of 2×2-field blocks of its two
  ends; A→B and B→A together).

**Coverage check before freezing:** using pre-cutoff counts only, measure (a) the training rows the two
exclusions remove, and the expected sealed-period yield of (b) Tier A trials on sealed paths and (c) Tier A trials
with **both** ends in sealed stations (~1 % of pairs at 10 %). M0 fixes both shares at 10 %; if (b) or (c) is
short of `[minimum n, from the bootstrap's needed precision]`, that is reported as a limit of the claim, or M0 is
amended by KI7MT before freezing. The harness never changes the shares itself.

New groups first seen after the freeze are assigned by the same seeded hash, so the rule is fixed in advance.

The sealed exclusion removes, from every training and development materialisation, across all history: any row
with either end in a sealed group and any row on a sealed path (from the evidence and candidate pairs, upstream).
Time already separates training (to 2025-11-15) from sealed scoring (from 2026-06-01), so no transmission spans
the two and no companion rule is needed. It is lifted only for the final retrain, after the sealed scoring.

## 4. Development folds (selection only)

Each is its own exclusion specification, materialised by E2 upstream, with its deletion test.

**Path and station folds pair the spatial hold-out with time blocks:** the training period's Tier A history is cut
into 10 contiguous blocks; fold k holds out blocks k and k+5, with 14-day buffers removed from fitting. A fold
scores **only** its held-out units inside its held-out blocks, and fits on everything outside its blocks and
buffers except its held-out units. Results are labelled **joint spatio-temporal diagnostics**. Only about 20 % of
path rows and 4 % of station pairs get a held-out score across the five folds, so **fit and score coverage are
checked before selection uses them**; where a history is too short (an M3 subset of a month), selection uses the
development hold-out instead, and the folds wait for the full history.

- **Path folds:** the non-sealed path blocks in 5 seeded folds.
- **Station folds,** mirroring the sealed test: the non-sealed groups in 5 folds; a held-out group leaves fitting
  in either role. Scored: rows with both ends held out (the cold-start score) and, reported separately, rows with
  one end held out; the two populations never mix.
- **DXpedition folds, run after M4** (KI7MT, 2026-12-28: they need DXpedition rows in training, and M4 decides
  RBN's role; M3 selects on the development hold-out). No generic time blocks: the activity-interval purge
  separates them in time, and blocks would leave an expedition scored nowhere. DXpeditions (2009 to the cutoff) first joined by union-find whenever two are within
  1,500 km, so near neighbours can never fall in different folds; the components packed into 5 groups by size,
  seeded. A held-out DXpedition's rows are removed, and every training row is purged that is **either** within
  ±7 days of its activity interval **or** has an endpoint or hop control point within 1,500 km of **any endpoint or
  hop control point of the held-out DXpedition's candidate paths**, across sources and bands. The candidate
  paths are fixed **independently of outcomes**: from the catalogue location to every receiver in an
  independent roster, the receivers that reported a decode of a station that is **not any held-out DXpedition** of
  the fold (or a noise row) during the interval. A skimmer whose only reports were held-out DXpeditions is not in
  it, so no held-out success can widen any purge. **Only roster paths are scored**; the reports of skimmers outside
  the roster are left out of scoring and counted.
  The deletion test rebuilds the **specification itself** with the held-out rows removed and requires it unchanged. **Feasibility check before
  use:** per DXpedition, a nonempty scored set and actual training membership in all four other folds after every
  exclusion. A failure is not just reported: M0's rotation needs KI7MT's amendment before it is claimed. Buffer sensitivity: 5 and 10 days, 1,000 and 2,000 km. The DXpedition training source (WSPR where a
  DXpedition ran it; RBN if M4 admits it) is stated with every rotation result. Control points come from the same deterministic geometry functions E2 uses,
  computed before splitting. Each fold reports what training coverage the purge left; if a fold leaves too little
  to train on, that is reported, not hidden.
- **Inner split** (early stopping, hyperparameters): a **temporal** block of the fold's fitting period with
  14-day buffers, so it shares no transmission or moment with the inner training rows; it is materialised by
  E2 upstream like any fold, with its deletion test, and **all** preprocessing is refitted inside the inner
  training partition.
- Residual dependence across adjacent path blocks and neighbouring stations is a stated limit; the blocks are
  sized to the ionosphere's correlation length (§11.2), not beyond it.

These folds choose between designs; their figures are diagnostics, never skill.

## 5. Learned inside the fold

Every statistic estimated from data (normalisation, DC4/DC5 qualification, per-receiver thresholds and noise
floors, idle drops, power-history and directivity flags, outlier removal, calibration, the crowding distribution,
climatology and its sparse fallbacks) is fitted on the materialisation's training rows and applied to its held-out
rows. **The deletion test** (E2 contract): rebuild with the held-out rows removed from the raw inputs; the
training trials (ids, tiers, labels, features, weights) and every fitted statistic must be identical.

**Cold start** for held-out stations: station effects from a stated default, never from their own rows;
crowding from the pooled training distribution by band and hour, each use counted (known receivers use their own
training-period distribution, §11.4). **Qualification of a scored trial needs independent evidence:** of
listening (DC4: the receiver's health and clock checks never count the target decode itself) and of transmission
(DC5: an **independently validated groundwave witness**, per plan DC5/M2; scheduled beacons stay deferred until
their silent cycles can be enumerated). Cold transmitters are qualified the same way, independently. **A scored trial's eligibility and transmitter
attributes never consult the target's own report:** they come from other receivers' decodes on the whole key with
the target left out (wspr.opportunity, ionis-core#130), so a decode and a miss resolve the same; a conflict among
the others makes the trial **unknown**, recorded with its effect on coverage, never a non-decode. A default can
stand in for a station effect, never for evidence that equipment worked. The counts qualification removes, by reason, are reported after unsealing.
(DC4/DC5 detail: plan M2.)

**Solar and geomagnetic inputs** (the hindcast): the same frozen final-values snapshot for every
materialisation, identical versions, cadence and gaps; imputation and scaling fitted on training rows only.
Solar-wind density coverage ending 2026-06-29 is reported.

## 6. The sealed guard

- **Physical separation:** the sealed extract, the sealed specification, every per-row sealed assignment, the
  sealed exclusion ids and reconciliation counts, and E2's manifests counted over unrestricted silver live in
  protected build records that the development account cannot read. Development code receives only the sealed
  specification's **checksum**, never its contents or any sealed-derived count. **Development runs read only
  their materialisations**, never silver, raw evidence or caches, which hold post-cutoff data; building
  materialisations is E2's job, in the build account.
- **No held-out data published before M5:** signatures v2's held-out split (plan M4b) is published only after the
  sealed scoring.
- **Prior exposure audit:** before M5, every earlier contact with sealed-period data is listed in the look log
  (archive-wide M2 checks, past named-case analyses, the D15 production checks that read 2026 counts). A logged
  exposure that shaped the design **invalidates** the affected untouched claim; logging does not undo it.
- **Preregistration, in two steps:** the primary metrics are committed **before M3** (§11.8). The complete
  scoring record (the skill criteria, the frozen candidate checkpoint hashes, the baselines, the scoring configuration,
  and the specification and extract checksums) is frozen and committed **after the candidate is trained and
  before the single sealed opening**; its hash goes in the run index.
- **One atomic scoring:** a single operation at M5 scores every preregistered comparison. The look-log entry is
  written and synced **before** the first sealed row is read. A second opening is refused; a failed run that
  read any sealed row counts as the look. M3 and every routine run can never open it.
- **The run index** on `/mnt/ionis-models` lists every run, abandoned ones included.
- Checksums detect change, not reading: the guard's job is to make reading require the one logged operation.

## 7. Records

Each materialisation's specification, its deletion-test result, per-fold coverage and the rows lost to purges and
buffers go in its run folder, with the reconciliation kept **separately** for fitted, scored and excluded ids
(candidates removed upstream included): every id once, counts by role and fold. The plan's V22 restrictions
(exposure audit, 2026-02-22 on, training-only calibration), the workflow's baseline rules (§11.7–11.8) and the
pre-retrain reporting distinction (§11.5) apply unchanged.

**Sealed score populations:** every sealed row is scored once, in the sealed-period population; its tags (on a
sealed path; both ends in sealed stations; one end) define reported subsets, which never double-count into the
headline. VK9XY and CQ WW CW 2026 overlap in time; their shared
evidence is de-duplicated before either is scored. Effective sample sizes use weather episodes and crossed station and path dependence (§11.8).

## Answers to the revision-1 review

| Finding | Where answered |
|---|---|
| C1 upstream dependence | the principle; §4–5; E2 contract |
| C2 shared transmissions | the principle: time blocking in every split (revision 3), not companion removal |
| C3 DXpedition buffers | §4: OR rule, union-find neighbours, control points before splitting, coverage reported |
| C4 sealed guard looks | §6: preregistration, one atomic scoring, log before read, refusal of a second opening |
| C5 alternate exposure | §6: physical separation, checksum only to development, prior-exposure audit, run index |
| H1 qualification | §5 cold start and independent evidence; plan M2 |
| H2 identity | §1 frozen map, cross-source groups, unresolved co-locations out of the strict claim |
| H3 de-duplication | §1, in E2 before trials, canonical keys, assertions |
| H4 boundaries | §2 sensitivity runs; §4 DXpedition union-find |
| H5 station folds, inner refits | §4 |
| H6 unseen-region claim | resolved: a diagnostic (KI7MT, 2026-12-28) |
| M1 solar | §5 |
| M2 reservations | §3 frozen without outcomes, coverage check first, new groups by hash; §7 |

## Answers to the revision-2 review

| Finding | Where answered |
|---|---|
| Critical: companion exclusion lets the held-out outcome decide training membership | the principle: time blocking replaces companion removal; §3 sealed is time-separated |
| High: retention vs 10 % reservations | §3: coverage measured on pre-cutoff data; shares fixed at M0's 10 %; shortfall reported or M0 amended by KI7MT |
| High: five-fold feasibility | §4 DXpedition feasibility check per expedition |
| High: preregistration order | §6 two steps: metrics before M3, full scoring record after training, before opening |
| C1 inner splits | §4 inner split temporal, materialised upstream with its deletion test |
| C3 control points | §4 distance to the held-out DXpedition's paths' endpoints and control points |
| C5 alternate routes | §6 development reads only materialisations; no held-out publication before M5; shaped-design exposure invalidates |
| H1 | §5 target decode never in its own DC4 checks; DC5 needs evidence, not a default |
| H2 | §1 co-location at any dates, device links, same rules before hashing new groups |
| H3 | §1 E2 field guarantees; RBN/contest joins defined before enabling |
| H4 | §4 DXpedition buffer sensitivities; adjacent-block dependence stated |
| H5 | §4 one-end and both-end populations kept apart; §5 crowding for known receivers |
| H6 | §7 VK9XY/CQ WW de-duplication; §4 the DXpedition source stated per checkpoint |
| M2 | §7 fit, score and excluded ids reconciled separately; V22 and baseline rules unchanged |

## Answers to the revision-3 review

| Finding | Where answered |
|---|---|
| Critical: time blocks break the DXpedition rotation | §4: DXpedition folds use only their activity-interval and spatial purges; feasibility checked |
| Critical: the specification can encode held-out outcomes | §1 identity map per materialisation from fitting rows; §4 candidate paths from active receivers, not successful ones |
| High: blocked folds can leave too little | §4 coverage checked before selection; the development hold-out for short histories; joint diagnostics |
| High: a co-location group is not a transmitter | §1 physical transmitter in the key; groups only assign splits |
| C5 | §6 protected build records hold sealed ids, counts and unrestricted manifests |
| H1 | §5 DC5 by independently validated groundwave witness; cold transmitters likewise |
| H3 | §1 segment and mode on every row, or excluded and counted |
| H4 | §4 DXpedition sensitivity no longer masked by a generic buffer |
| H5 | §7 sealed rows scored once, subsets by tag |
| H6 | §4 the DXpedition training source stated before the rotation is claimed |

## Answers to the revision-4 review

| Finding | Where answered |
|---|---|
| Critical: outcome-dependent purge roster | §4 independent roster (decodes of other stations or noise); the deletion test rebuilds the specification |
| Critical: circular identity map | §1 one split-assignment map frozen at M0 from outcome-free metadata; learned statistics fold-local; §7 quarantine |
| High: a scored success can disqualify itself | §5 eligibility and attributes from others only (opportunity, target left out); conflicts unknown |
| Five-fold feasibility | §4 nonempty score and four training memberships per expedition, else KI7MT amends M0 |
| H6 | §4 rotation after M4 (KI7MT, 2026-12-28) |
| C5 / M4b, H3 | the plan's M4b timing and the E2 contract's segment, mode and ambiguity lines: ionis-devel PR with this design |

## Answers to the revision-5 review

| Finding | Where answered |
|---|---|
| Overlapping held-out expeditions in the roster | §4 the roster excludes every held-out DXpedition of the fold |
| Locators supplied by held-out reports | §1 co-location links checked for invariance per materialisation; changes quarantined |
| Whole-key disagreement can null a decode | E2 contract: agreement among other receivers only, target left out, for both outcomes |
| Expedition-only skimmers unprotected | §4 only roster paths scored; the rest counted |
| Post-freeze bridges | §1 assignments never change; bridges quarantined |

## Review record

Binding review by the top Codex Astra tier at maximum effort, read-only, six rounds: REJECT ×5, then ACCEPT WITH
FIXES (one high: an existing station moving onto another's antenna after the freeze), fixed in §1.

## Revisions 7–10: measured at scale

Revision 6's union-find groups (same base call, same 6-character locator, 15 km) were accepted on paper and failed
on registry v1: one group of 786,685 sites, and 94.7 % of sites quarantined (most sites report only a square, and
almost every square has another station). A 15 km buffer then removed 70 % of the remaining precise
receivers. §1 now joins callsign identities at identical 6-character locators of fixed sites (largest group 44,590,
nobody dropped); 99.2 % of the Tier A receivers have a 6-character locator.

**Note:** the at-scale measurements above were read from registry v1, which spans all years. That is station
metadata used to choose a code rule; the model has not been trained or tuned on any of it, so the sealed set is
unaffected (KI7MT, 2026-12-28). The feasibility figures are re-measured on pre-cutoff evidence before freezing.

**Governing documents amended with this revision:** workflow §11.2 (co-located stations share a fold: identities joined at identical locators), plan M0 and the E2 contract: ionis-devel
PR.
