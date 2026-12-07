# Composition rules: review (7 Dec 2026)

The rules in `composition_rules.md` were added one problem at a time. This review asks, with what we now know, which
are superseded, which duplicate each other, and which could be rewritten as one simpler rule. Numbers are from the
March 2020 frames week (1-8 Mar) recomposed with merge 250 m / 48 h and the 6 h seed window unless stated.

## Summary

| # | Finding | Proposal | Needs |
|---|---|---|---|
| 1 | Three (four with the experiment) seed checks answer one question: is a trajectory already here now? | One occupancy rule: "where trajectories are, or will be" (lookahead), replacing the same-image check, the 6 h window and `seed_pending_hours` | Build + March week test |
| 2 | Merging exists to clean up duplicates that seeding created; with better seeding it has almost nothing left to do (merges 61,835 -> 6,074 with 6 h; 82 with the 96 h pending rule) | Drop merging once rule 1 is in, if residual merges stay near zero | Same test, merge on/off |
| 3 | 14 % of observations continue from a position that is not the trajectory's latest, so composition builds trees that the publisher then prunes to one chain | Decide in composition: continue only from the latest position, or keep trees on purpose and document them as such | Test latest-only: coverage, lifetime |
| 4 | Speed QC never fires: matching already rejects matches above 43.2 km/day, so 0 extensions exceed either speed limit; only the local-neighbour review flags anything (0.03 %) | Drop the two speed rules; keep one neighbour-consistency flag, which is the measure that separated poor links in the seeding tests | Small code change |
| 5 | Frames create work at three levels: the same-pass endpoint exception, same-pass pair exclusion, and the release twin cut (< 10 min, > 1 km) | Adopt stitched passes at the next rematch; all three then go | Rematch (already planned) |
| 6 | Land and open water are applied four times with two concentration products (OSI SAF tile gate at matching; ASI at planning, endpoints and seeds) | One surface mask (ASI + land raster) used everywhere, at the next rematch | Rematch |
| 7 | Four ways to fill a field where the plain node rule fails (node fallback, rigid-triangle gap fill, point-local gap fill, shear point estimate), two of them the same point-local estimator | One estimator: point-local where it is consistent, else node interpolation | Buoy validation; larger job, later |
| 8 | Exclusion radius 3 km on a 4 km grid lets the mesh densify to ~3 km where trajectories drift off their nodes | Revisit after rule 1, from the spacing distribution | Parameter sweep |

## 1. One occupancy rule for seeding

Today a node is not seeded if, within 3 km, there is (a) a trajectory observed on this image, or (b) the last position of
a trajectory seen on an earlier image less than 6 h ago. The experiment `seed_pending_hours` added (c) trajectories
whose image still has pairs to later images, moved with a velocity. All three are approximations of one thing: where
the ice we already track is at this image's time.

Composition has better information than any of them. When an image is finished, every pair leaving it is sampled at
all its trajectory positions (the futures in `pending`). So at seeding time we know, for each trajectory not on this
image, whether some pair already sampled carries it to a later image, and where. Its position now is the
interpolation in time between its last position and that endpoint. That gives one rule:

> Do not seed within the exclusion radius of any trajectory at its position now: observed on this image, or
> interpolated between its last position and a later position that a sampled pair supports.

What it replaces and why it should be better:

- (a) is the special case where the trajectory is on this image.
- (b) blocks on trajectories that will never be continued (24 h windows cost coverage for that reason) and uses
  unmoved positions; with lookahead the 6 h window may not be needed at all. Keep it only if the test shows
  trajectories that are seen recently, not continued, and still worth blocking.
- (c) guessed velocities; half of the trajectories it needed (seeds not yet continued) have no velocity of their
  own. The `seed_pending_hours` code can be deleted.
- It addresses 77 % of the close pairs left with the 6 h window (re-seeds on the same node, 15 %; seeds next to a
  stale position that had drifted in, 62 %) and leaves convergence after seeding (23 %) alone.

Caveat: the final choice at the target can still differ (another pair wins, the target validity mask, a merge), but
any supported sample means the ice is tracked.

## 2. Merging becomes a safety net, then unnecessary

The merge rule's own comment says why it exists: "Duplicates arise when a lost trajectory's reseeded replacement and
the old trajectory, continued later, both persist." The young / never-co-imaged conditions were added so that it would
not end converging trajectories (signal). That is seeding repair with careful exceptions. Fixing seeding removed 90 %
of merges with the 6 h window and 99.9 % with the pending rule. After rule 1, run the March week with merging off: if
close pairs and buoy errors do not change, drop the rule and its two settings, and the merges table.

## 3. Trees versus chains

Choosing "the best incoming pair, most recent source first" lets a trajectory continue from an older position when
the newest one has no supporting pair. 620,424 of 4,352,806 observations (14 %) in the 6 h run do so. This is why the
published tree format needs `source_point_index`, why users need the `latest` chain rule, and part of why the v0 chain
file had to be cut into `_1` pieces. Only 4.5 % of these follow an observation less than 10 min before, so they are
mostly not frame seams: they are trajectories seen on two overlapping scenes (e.g. S1A and S1B ~50 min apart) whose
newest scene has no pair onward.

Options:

- Latest only: a trajectory continues only from its latest position; if that fails it has a gap and can be continued
  from that position later. Composition then writes chains, the publisher needs no chain rule, and users get one
  path per trajectory. Risk: fewer continuations, shorter trajectories.
- Keep trees, but say so plainly in the product and in the rules: they record that the ice was measured along two
  routes. The publisher already supports this.

Test: recompose the March week latest-only and compare coverage, lifetime, buoy errors and the share of trajectories
that end early.

## 4. QC that does something

Done on `seed-live-check` (7 Dec): one physical speed bound, the matcher's maximum speed (43.2 km/day), rejects; the
60 km/day second limit and the "above the configured speed: review" level are gone. The bound stays as a guard for
interpolated and fallback displacements. Still to do: replace the local review (z > 8 and > 10 km residual, which
almost never fires) with a calibrated flag on `local_residual_m`.

### Original finding

The matcher discards matches faster than `maximum_speed_m_per_day` (43.2 km/day), so composed links cannot exceed it
by more than interpolation noise: in the March week no extension exceeded either 43.2 or 60 km/day, so both speed
rules are inert. The local-neighbour review flagged 1,430 of 4.35 M links. Meanwhile the deviation of a link from the
median of its neighbours on the same pair (the `local_residual_m` column already computed) was the measure that told
poor links apart in the seeding tests (median 27 m for all pack links, 82-122 m for the dropped ones). Proposal: one
QC flag on that residual with a validated threshold, and drop the speed rules (or keep 60 km/day only as an assert).

## 5. Stitched passes (at the next rematch)

Stitched passes (trial 6 Dec) remove frame seams, the same-pass endpoint exception and the release twin cut, and make
`exclude_same_acquisition_pass` automatic. Adopt them at the next rematch and remove that code after testing.

## 6. Land and open water: one validity rule, upstream filters only to save work

Where the masks act today:

| Where | What | Product | Purpose |
|---|---|---|---|
| Matching: tile pixels | inland pixels (>= 1 km) cannot anchor matches | land raster | match quality (not a validity rule) |
| Matching: tile gate | skip open-water tiles | OSI SAF (10 km) | GPU time |
| Planning: cells | drop land and open-water cells before choosing pairs | land raster + ASI | fewer pairs |
| Composition: endpoints | an endpoint on land or open water (target time) is not observed | land raster + ASI | validity |
| Composition: seeds | no seed on land or open water (seed image time) | land raster + ASI | validity |

The two composition uses are already one rule ("a position must be on ice at its own time", the same gate for
seeds and endpoints). Planning and the tile gate are not rules about the product but ways to skip work that the
composition rule would discard anyway. They are only correct if they never drop what composition would keep. The
tile gate breaks that: it uses a different, coarser product (OSI SAF), so near the ice edge it can skip tiles whose
positions ASI would accept, and the opposite. Proposal, without building a combined raster: keep one gate object
(land raster + ASI), evaluated once per image and day and cached, used for validity in composition; at the next rematch
let the tile gate ask the same gate (conservatively, e.g. any ice in the tile) instead of OSI SAF. The tile-pixel land
mask stays, since it is about matching quality.

## 7. Field fallbacks (later)

The plain node rule fails at some nodes; four mechanisms then step in: the refield node fallback (24 nearest, 10
agreeing within 500 m), rigid-triangle gap fill, point-local gap fill, and the shear point estimate. The last two use
the same point-local estimator, once where there is no triangle and once where the triangle's nodes disagree. A single
point estimator ("use the point's own matches when they agree, else interpolate the nodes") could replace three of
them. Each was validated at buoys separately, so this needs its own buoy comparison; it is the largest change and the
least urgent.

## 8. Radius versus grid

The 4 km grid and the 3 km radius together allow a new seed 3 km from a trajectory that drifted 1 km off its node.
With rule 1 most such cases come from real drift, not stale positions. Look at the spacing distribution after rule 1
before changing it; a radius closer to the grid spacing (3.5-4 km) would give a more regular mesh at a small
coverage cost at the ice edge.

## Test results (7 Dec 2026, March 2020 week, same pair products)

Code on `seed-live-check` (32f7de0): `seed_lookahead`, `continue_from_latest_only` (both off by default), one QC
speed bound; `seed_pending_hours` removed. Runs `mar2020-1w-frames-r-*` on Olivia (checkout chain-601b1cb).

| | 6 h window (current) | lookahead | lookahead + 6 h | lookahead, no merge | latest-only + 6 h | lookahead + latest-only, no merge |
|---|---|---|---|---|---|---|
| trajectories | 684,312 | 654,360 | 653,029 | 654,350 | 735,145 | 673,683 |
| positions | 5,037,118 | 4,930,476 | 4,924,520 | 4,933,461 | 4,600,295 | 4,381,642 |
| merges | 6,074 | 506 | 202 | off | 12,179 | off |
| positions with another < 1 km / < 2 km | 1.28 / 3.28 % | 0.29 / 1.03 % | 0.21 / 0.90 % | 0.40 / 1.15 % | 3.00 / 6.42 % | 0.18 / 0.79 % |
| nearest > 6 km | 0.043 % | 0.052 % | 0.050 % | 0.052 % | 0.078 % | 0.104 % |
| lifetime mean / median (d) | 4.51 / 5.97 | 4.62 / 6.00 | 4.62 / 6.00 | 4.62 / 6.00 | 4.21 / 5.01 | 4.42 / 5.01 |
| coverage all / pack / MIZ / coastal | .651/.677/.224/.590 | .650/.676/.223/.589 | .650/.676/.223/.588 | .650/.676/.223/.589 | .650/.676/.222/.589 | .648/.674/.221/.586 |
| avoidable losses /100 track-days | 1.34 | 1.15 | 1.13 | 1.13 | 2.31 | 1.93 |
| buoy link error median / p90 (m); coastal p90 | 36 / 138; 107 | 36 / 138; 107 | 36 / 138; 107 | 36 / 138; 107 | 35 / 132; 53 | 36 / 130; 53 |

Findings:

- **Lookahead works and supersedes the 6 h window and merging.** Close pairs < 1 km fall from 1.28 % to 0.29-0.40 %,
  the re-seeds and stale-position seeds almost disappear (pairs < 2.5 km: 45,427 -> 19,393, the rest mostly convergence
  after seeding), lifetimes are slightly longer, buoy errors unchanged. Adding the 6 h window changes little (0.21 %),
  and turning merging off changes little (0.40 %, 506 merges were left), so both can go.
- **Cost of lookahead:** coverage -0.001 (pack, MIZ, coastal). Positions without any lookahead-run position within
  4.5 km and 3 h: 0.19 % pack, 0.36 % coastal, 0.46 % MIZ. These are mostly intermediate observations of ice that is
  tracked again later (the blocking trajectory is interpolated, not observed, on that image). Their links deviate a
  little more from neighbours than average (median 46-50 m vs 26-33 m; > 500 m 8 % vs 3-5 %).
- **Latest-only in its simple form costs length:** median lifetime 6.0 -> 5.0 days, avoidable losses x1.7, coverage
  -0.003. By the agreed criterion it is not acceptable as is. But it improves buoy errors (p90 138 -> 130-132 m,
  coastal p90 107 -> 53 m), so the branches carry error.

Why branches happen (6 h run, 620,424 observations continued from a non-latest position):

| Case | Share | Typical timing | Link quality (12-30 h links: median / p90 / > 500 m from neighbours) |
|---|---|---|---|
| A: normal, from the latest position | - | - | 33 m / 215 m / 4.2 % |
| B: latest image has no planned pairs | 12 % | latest 0.8 h before the target, source ~24 h | 36 / 247 / 4.8 % |
| C: no pair from the latest image to this target | 77 % | latest 0.8 h before the target, source ~24 h | 34 / 250 / 4.8 % |
| D: pair from the latest image planned but it did not carry the trajectory | 11 % | latest ~10 h before the target | 73 / 795 / 11.6 % |

B and C (89 %) are one visit seen twice: the ice is imaged on two scenes ~50 min apart (no pair is planned under 1 h),
both reached from the same earlier scene. Their links are as good as normal ones; the branch is only bookkeeping.
D is a real fallback: the newest scene's pair could not carry the trajectory and an older one did; those links are
2-3x more often inconsistent with their neighbours. Proposal to test next: (1) treat two observations < 1 h apart
reached from the same source as one visit and keep only the later in the chain (removes B and C without losing
length); (2) forbid D (continue only from the latest position when the latest image had a pair to the target).

## Decisions and the sub-daily sightings (7 Dec 2026, later)

Adopted (commit 93131c6): predicted occupancy is fixed seeding behaviour; merging and the 6 h window are removed with
their settings and the merges table; one QC speed bound. Recomposing the March week with this code reproduced the
"lookahead, no merge" run exactly (identical points table). Latest-only continuation stays an experimental setting.

The sightings predicted occupancy gives up (positions of a blocked seed on images where the ice is tracked but the
tracking trajectory has no position):

- Their links are statistically worse than others, but by tens of metres: deviation from the neighbouring links of
  the same pair, pack median 46 vs 26 m (rank test p = 1e-10, 95 % interval of the difference 14-27 m), coastal 50
  vs 33 m (p = 0.002, 5-31 m); > 500 m 8 % vs 3-5 %. MIZ has 3 such links, too few to test.
- Why the tracking trajectory has no position on that image B (34,383 blocked seeds, blocker found for 91 %; A is the
  trajectory's previous image, ~24 h before B in the median):
  - 68 %: a primary pair A -> B was planned but did not carry the trajectory (no field support at its position or
    an invalid endpoint);
  - 32 %: A -> B is not a candidate at all (no time or pass exclusion applies: these are ~18-54 h apart, so the
    overlap thresholds, 5 % and 1,024 km2, or no shared ice cells exclude them);
  - 0.5 %: a candidate the next-observation selection did not keep.
  The planner's next-observation rule is therefore not the cause. Routes to put these sightings on the tracking
  trajectory: for the 68 %, find why A -> B fails there (field gaps at that position, endpoint validity), or place
  the trajectory on B from the pair B -> C, which is planned in 72 % of cases (solve x_B + d_BC(x_B) = x_C with the
  sampled endpoint x_C); for the 32 %, lower the overlap thresholds, which adds pairs to match.

## Suggested order

1. Done: lookahead tested; adopt it and drop the 6 h window and merging (findings 1-2).
2. Done: latest-only tested (too costly as is); next the visit rule and forbidding fallback continuations (3).
3. QC simplification (4): small, can go with 1.
4. At the next rematch: stitched passes and one surface mask (5-6).
5. Later: field estimator (7) and radius (8).
