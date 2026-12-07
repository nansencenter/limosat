# Primary composition

`limosat compose CONFIG OUTPUT_DIRECTORY` reads the immutable pair products
of every primary pair in the plan and writes trajectory points and directly
measured trajectory extensions to Parquet. It changes neither the run database nor
the pair products, so composition can be repeated with other composition settings
without rematching.

The Parquet tables are the internal composition format: composition emits rows in time order, image by image, which an
append-only columnar table holds well. The public release regroups them by trajectory into NetCDF (`limosat.publish`,
`published_trajectories.md`). The points table is what the analyses read (it holds the created seeds as well as the observed
positions); the extensions table is what the publisher reads.

At each image (in UTC order) a trajectory continues from its most recent position
through the incoming primary pair field that supports it best: the most recent
source, then more agreeing matches, lower residual and support radius. New
trajectories are seeded at the field nodes of the image's outgoing primary pairs
(`add_as_coverage_enters`) unless a trajectory is within `new_point_exclusion_radius_m`
(production 3 km) of the node at the image time: observed on the image, or predicted there (predicted occupancy,
below). Gaps are not stored: a trajectory
has no row on an image that a pair from its last position reaches without
supporting it, and it may continue later through another pair.

The local field defaults are 4 km grid spacing and a 6.4 km maximum triangle
edge; pair planning remains on a fixed 4 km grid. Recomposition of an existing
archive must use that archive's frozen configuration, not current defaults.

Every pair of the deterministic primary plan must have a product; a shared pair
store may hold other runs' pairs as well, which are ignored. Every marker, NPZ
file, array-content checksum, field checksum, matching fingerprint, scene and SIC
checksum, and pair identity is verified. The producer implementation hashes are
retained as provenance but do not have to equal the downstream consumer code
hash, and products from several producer versions may be composed together when
they share one matching fingerprint. This allows composition and publication code
to evolve without invalidating completed GPU measurements.

The command writes these files atomically:

- `trajectory-points-v1.parquet`, with created and observed rows;
- `trajectory-extensions-qc-v1.parquet`, containing only directly measured
  source-to-target extensions;
- `composition-manifest-v1.json`, written last as the completion marker.

Before choosing an incoming pair, composition checks each inferred endpoint
against that target image's raster bounds and invalid-pixel band. An endpoint
outside the raster or on a pixel with mask value at least 2 cannot become an
observed point; another valid incoming pair may still continue the trajectory.
If none does, the trajectory has a gap there. An endpoint that is invalid on the
target frame but valid on another frame of the same acquisition pass (same
platform and absolute orbit, seconds apart) is accepted: in the March 2020
archive about a quarter of gate rejections were such frame-seam positions.

The optional `surface` section adds land and point open-water exclusion. With
`land_raster` (an EPSG:3413 inland-distance `.npz`, such as the 1 km
OpenStreetMap raster), pixels at least `land_minimum_inland_km` inland are
removed from both matching tiles, and such endpoints are invalid; the coastal
band stays matchable so drift is kept up to the coast. With `point_sic_root`
(daily AMSR2 ASI GeoTIFFs, nearest cell, optional coarser fallback), endpoints
and new seeds below `point_open_water_threshold_percent` on the image date are
rejected; a missing concentration never rejects. Seeds are filtered by both.
The tile-level OSI SAF open-water gate is unchanged. On a Fram Strait week
(1-7 March 2020) this removed all 1,264 land or open-water positions (0.3 %)
while ice cell-days fell by 0.04 %.

## Node fallback at composition (refield)

Pair products always keep their matches. At composition every pair's stored field is
re-estimated where the plain node rule (12 nearest within 6 km, 8 agreeing within 1 km)
failed: those nodes get the 24 nearest matches with 10 agreeing within 500 m
(`fallback_*`); folds are then rejected as at matching. Nodes the plain rule estimated
keep their stored values. The fallback settings act at composition only, so they are
not in the matching fingerprint and one pair store serves any fallback rule without
rematching. The choice and the evidence are in `docs/field_rule_decision.md`.

## Point samples: shear estimates and gap filling

Also composition-only and outside the matching fingerprint. A point is normally moved
by linear interpolation between three 4 km nodes, which blends the two sides of a lead
or shear line running between them. Where those nodes disagree by more than the point's
own point-local estimate (12 matches within 3 km, 8 agreeing within 500 m, `point_*`)
disagrees with its matches, that estimate is used instead. On the January-April 2020
stored pairs the p90 displacement error at MOSAiC and IABP buoys fell from 152 to 124 m.

A point with no usable triangle first gets its own point-local estimate, then a rigid
triangle of accepted nodes up to `rigid_bridge_edge_m` (12.8 km) apart whose
displacements differ by at most `rigid_bridge_spread_m` (300 m). On the January 2020
test week lost tracks fell 5.9 %; over MOSAiC January-April 2020 13 %; at MOSAiC buoys
the added samples had median errors of 56-61 m against 47-51 m for ordinary samples.

A missing-node fallback (interpolating from more distant nodes) was tried and removed:
at MOSAiC and Beaufort buoys its points were 2-3x less accurate than measured nodes.

## Predicted occupancy (seed exclusion)

A trajectory can be tracked without having a position on every image of its ice: it may wait on its latest image for a
pair to a later one. Seeding must not start a second trajectory on that ice. When an image is finished, composition
samples every pair leaving it at all its positions, so at any later image it already knows which trajectories a pair
will continue and where it puts them. A node is therefore not seeded if, within the exclusion radius, there is a
trajectory observed on the image, or a trajectory whose latest position is on an earlier image and which a pair already
sampled carries to a later image, at its position interpolated in time between the two. Trajectories that no pair
continues block nothing. This is fixed behaviour, not a setting.

It replaced two rules (December 2026), which configurations can no longer select:

- merging young duplicates (`merge_radius_m` 250 m, `merge_maximum_younger_age_hours` 48 h), which ended the younger of
  two trajectories closer than 250 m that had never shared an image. It repaired seeding duplicates after the fact;
  with predicted occupancy only 506 merges were left in the March 2020 test week (61,835 before), and turning it off
  changed nothing measurable. Convergence of established trajectories, which it was careful not to end, is kept.
- the 6 h seed window (`seed_live_window_hours`), which counted the unmoved last positions of trajectories seen up to
  6 h before. With predicted occupancy it changed close pairs from 0.29 % to 0.21 % of positions.

Test (1-8 March 2020, same pair products): positions with another trajectory closer than 1 km 1.28 % -> 0.40 %,
lifetimes slightly longer, buoy errors unchanged, coverage -0.001. Its cost: about 0.2-0.5 % of positions, mostly
sightings on images between two observations of ice that is tracked anyway. Details: `composition_review.md`.

## Duplicate seeding from scenes under 1 h apart (fixed December 2026)

Found 7 December 2026 in the January–April 2020 composition (`jan-apr2020-nextobs-merge48`, release
`limosat_eloftr_v0` and its chain-only copy). Not fixed yet.

**What happens.** A seed is skipped when an existing trajectory lies within `new_point_exclusion_radius_m`
(3 km), but the occupancy check (`_active_positions(positions[step])` in `trajectory.py`) only sees trajectories
already observed on the current image. Pairs shorter than 1 hour are never planned, so when two overlapping
scenes are about 50 minutes apart (typically Sentinel-1A and 1B passes), the trajectories seeded on the
first scene never reach the second. The second scene then seeds the same 4 km grid nodes again.

**How much.** 158,554 trajectories (3.2% of grid seeds) start at a node that was seeded less than 1 hour
earlier (median 49 minutes). They hold 3.06 million observations (2.5% of the chain-only file). They
concentrate where 1A and 1B swaths overlap: up to 20% of seeds in parts of the Nansen Basin, the Barents and
Kara seas and along swath-overlap stripes in the western Arctic, and near zero elsewhere.

**Effect.** The two trajectories are different but very close parcels, so they do not add independent
coverage: median separation about 1 km a day after seeding and 0.5 km after 30 days. 65% of pairs stay within
1 km and 93% are observed together on a later scene. Most stay further apart than the 250 m merge radius, so
merging does not remove them. They make the spacing uneven (tight pairs on a 4 km design) and mean that
neighbouring trajectories are not independent samples. In 91% of pairs the older trajectory lasts at least as
long as the younger one.

**Fix to test: check against every live trajectory.** Before seeding an image, also count the latest positions
of trajectories last seen on an earlier image within a short window. A dry run on the January–April v0 file
(first-order only, no cascade; `live_dryrun.py`, `live_followup.py`, `live_examples.py`) gives:

| Blocking trajectory last seen | Share of skipped seeds | Seen together later | Later < 1.5 km apart | Later > 3 km apart |
|---|---|---|---|---|
| < 1 h before | 40% | 93% | 49% | 8% |
| 1–6 h before | 5% | 95% | 35% | 17% |
| 6–24 h before | 34% | 47% | 16% | 69% |
| 24–48 h before | 21% | 42% | 16% | 74% |

Up to about 6 h the blocking position is still where the ice is: the skipped seed would have run within the 3 km
exclusion radius of a trajectory that continues (median 1.5–2 km apart), which is the redundancy the rule is meant
to prevent. Beyond 6 h the last position is stale (ice drifts several km a day) and about half of those
trajectories are never seen again, so skipping there would leave real gaps. Use a window of about 6 h without
advection; a longer window needs the last position advected with a drift estimate. With a 48 h window 28% of seeds
would be skipped (12 h: 13%); the 6 h window skips about 45% of those 48 h cases, roughly 12% of seeds, and all
the same-node duplicates above. Close spacing from convergence after seeding is real signal for deformation and is
not affected.

**Implemented and tested (7 Dec 2026): `trajectories.seed_live_window_hours`** (default None = off). The seed
exclusion also counts the latest positions of trajectories last seen on an earlier image at most that many hours
before (not advected). The March 2020 frames week (1–8 Mar, pair products of `mar2020-1w-frames`) was recomposed
with merge 250 m / 48 h and windows off, 1 h, 6 h and 24 h (Olivia runs `mar2020-1w-frames-m48[-live1|-live6|-live24]`,
code `add8912` on the stitched-pass branch; scorecard `seedlive-mar`):

| | control | 1 h | 6 h | 24 h |
|---|---|---|---|---|
| trajectories | 787,232 | 691,160 | 684,312 | 668,065 |
| positions | 5,431,969 | 5,079,756 | 5,037,118 | 4,981,388 |
| same-node seeds < 1 h apart | 83,745 (10.6%) | 0 | 0 | 0 |
| merges (250 m, young) | 61,835 | 8,520 | 6,074 | 2,378 |
| positions with another trajectory < 1 km | 9.6% | 2.2% | 1.3% | 0.7% |
| positions with nearest trajectory > 6 km | 0.037% | 0.043% | 0.043% | 0.050% |
| single-position trajectories | 8.8% | 2.2% | 1.9% | 1.2% |
| coverage, all ice / MIZ | 0.651 / 0.225 | 0.651 / 0.224 | 0.651 / 0.224 | 0.651 / 0.223 |
| buoy link error median / p90 (m) | 35 / 138 | 36 / 138 | 36 / 138 | 36 / 137 |

In the overlap areas (Nansen Basin, Fram Strait) the control has a doubled mesh with pairs ~1 km apart; with the
window it is a single 4 km mesh. Coverage and buoy errors are unchanged, so the dropped positions were redundant.
Most merges in the control were these duplicates. The stale-blocker cost predicted by the dry run barely shows
(skipped nodes are seeded on a later image), but it starts at 24 h (MIZ and coastal coverage, gaps > 6 km).
Recommendation: `seed_live_window_hours: 6` for the next reprocessing. Caveat: one winter week from a fresh start;
check a summer week and a longer period. Figures: `~/projects/eloftr-tree-guide/seed_live/`
(`seedlive_maps.png`, `seedlive_summary.png`, scripts and metrics).

For released files, dropping the shorter-lived trajectory of each same-node pair is the workaround (applied to
`limosat_eloftr_v0_chain`). Evidence and figures: `~/projects/eloftr-tree-guide/spacing/`.

## Initial QC policy

This branch does not import the ORB production QC protocol wholesale. Its first
ELoFTR-specific policy is intentionally small:

- reject extensions faster than the matcher's maximum speed (43.2 km/day in production), a physical bound;
  matching already discards faster matches, so it guards interpolated and fallback displacements (none in
  1-8 March 2020; a second 60 km/day limit and a review level were removed in December 2026);
- calculate leave-one-out diagnostics using only extensions from the exact same
  source/target image pair; and
- mark strong local anomalies for review without rejecting them.

The neighbour defaults are a 20 km search radius, 8 minimum and 24 maximum
neighbours. The ELoFTR fields are already built from locally consistent matches
on a 4 km grid, so trajectory neighbours are correlated evidence. Automatic
local rejection requires a separate validation experiment. Sparse locations
with fewer than eight neighbours receive no local decision and remain subject
only to the speed gate.

`trajectory-extensions-qc-v1.parquet` records accepted, review and rejected rows.
The `accepted` column excludes only speed failures. PySIDA and public
exporters can select `accepted`, while validation can examine the review rows.

## Decade composition (parked)

Open, not started: composing a decade as one trajectory set, year by year.

- **Identifiers are already global.** `stable_trajectory_id` hashes the seed image id and the millimetre-rounded seed position (no
  counters), so any run gives a trajectory the same id.
- **Composition has no carry-in.** `compose_batches` starts empty. A run begun on 1 January seeds every cell again with ids from that
  day's scenes, so every trajectory alive on 31 December would break at the year boundary, and overlapping windows would not
  reproduce the ids either. Publishing needs no carry-in: files hold the displacements that end in their window and carry in the
  source observations (see `published_trajectories.md`).
- **Route (a), one pass over the decade, split when publishing.** No new code. About 3 h per 4 months of sequential choice makes
  roughly 90 h, without restart, and `identities` and `observations` are never pruned (about 160 million trajectories;
  tens of GB is a guess, unmeasured). The Slurm walltime limit was not checked.
- **Route (b), checkpoint and resume at each year end (preferred).** Hand over the positions of the active trajectories on the
  images that pending pairs still reference, each trajectory's latest image and the samples of pairs crossing the year end
  (predicted occupancy). `identities` seems to guard only against duplicate seeds within one image (to be confirmed). Check: compose January to
  April in one go, and as January to February plus March to April from a checkpoint, and compare the extension tables byte for byte.
- Sentinel-1B ended in December 2021 (2022 to 2024 are Sentinel-1A only): expect well below the January to April density of about 35
  million observations a month, so roughly 5 to 20 GB per yearly file.
