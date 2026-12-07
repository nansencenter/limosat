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

The matcher discards matches faster than `maximum_speed_m_per_day` (43.2 km/day), so composed links cannot exceed it
by more than interpolation noise: in the March week no extension exceeded either 43.2 or 60 km/day, so both speed
rules are inert. The local-neighbour review flagged 1,430 of 4.35 M links. Meanwhile the deviation of a link from the
median of its neighbours on the same pair (the `local_residual_m` column already computed) was the measure that told
poor links apart in the seeding tests (median 27 m for all pack links, 82-122 m for the dropped ones). Proposal: one
QC flag on that residual with a validated threshold, and drop the speed rules (or keep 60 km/day only as an assert).

## 5-6. Inputs that a rematch would simplify

Both need new pair products, so do them together at the next rematch rather than separately:

- Stitched passes (trial 6 Dec): removes frame seams, the same-pass endpoint exception and the release twin cut, and
  `exclude_same_acquisition_pass` becomes automatic.
- One surface mask: the OSI SAF tile gate (in the matching fingerprint) and the ASI point mask do the same job at
  different resolutions; use ASI (with the land raster) for tiles, planning cells, endpoints and seeds.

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

## Suggested order

1. Build rule 1 (lookahead) and test it on the March week, with merging on and off (findings 1-2).
2. Latest-only test (3).
3. QC simplification (4): small, can go with 1.
4. At the next rematch: stitched passes and one surface mask (5-6).
5. Later: field estimator (7) and radius (8).
