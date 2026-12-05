# Field rule for the melt season: decision record

Decided 2 December 2026. Evidence from 1-14 August 2020 (peak melt, the worst season), with July and
March as controls. All numbers: avoidable losses per 100 track-days; buoy error is the median / p90
link error at buoys (m). Raw scorecards and scripts are in the paper repository
(`limosat-eloftr-paper`, `notes/reports/2026-12-02-melt-rule-decision.md`, `analysis/summer-errors/`).

## Question

In July-August the matcher finds about 8 times fewer matches per tile, almost every track end is a
node with too few agreeing matches, and buoy errors are about twice the winter ones. Can the node rule
or the matcher settings recover coverage without losing accuracy?

## Decision

**Adopt the gated fallback** as the production node rule, applied at composition (`refield` in `limosat/field.py`, see
`docs/composition.md`): nodes the plain rule cannot estimate take the 24 nearest matches with 10 agreeing
within 500 m. It needs no new matching and does not change the pair fingerprint.

Evidence (August 2020, production 17.5 losses, 90 / 500 m): gated 15.6 losses, 96 / 539 m, pack median
track 2.06 -> 2.26 d. In July and March it cut losses by 4-7 % at the same accuracy. The nodes it adds are
less accurate than the nodes the plain rule finds (median 217 m, 19 % over 500 m at buoys, against about
100 m and 15 % for shared steps) but there are few of them (31 steps in the August buoy sample).

## Cost of refield at composition

Measured on the August 2020 two-week window (5,382 primary pairs, 16 CPUs): composition took 5.5 min
without refield, 81 min with the first implementation (every node of every pair re-estimated, twice), and
24.5 min with the shortcut used now (only nodes the stored field lacks are re-estimated). The shortcut gives
identical output (5,228,328 trajectory points, all positions and states identical). The remaining overhead
is about 0.2 s of wall time per pair, so roughly +3 h for a four-month composition and +90 h for ten years
(linear extrapolation, not measured). The nodes are still estimated twice (once for the new-seed nodes,
once for sampling); sharing that, and skipping the plain first pass for nodes that failed it, are the
next savings if composition time matters at decade scale.

## What was tested and not adopted

| option | result in August | why not |
|---|---|---|
| looser fallback (24/8/750 m, 32/10/750 m) | losses 13.7-14.1, pack track 3.0 d, p90 539 -> 717-757 m | the steps it adds are poor: 63 steps at buoys, median 285 m, 44 % over 500 m |
| stricter fallback (16/8/500, 24/12/500) | losses 16.4, errors at production level | most of the gain lost, nothing gained |
| matcher threshold 20 (+ gated) | MIZ coverage 0.38 -> 0.54, losses 17.5 -> 24.1, pack track 1.2 d | coverage fragments: salt-and-pepper along the ice edge, interleaved with positions production has; MIZ p90 error 4.7-5.5 km |
| matcher threshold 22 / 23 (1-7 Aug) | MIZ coverage +9-11 points, losses +44-61 % | same trade, no accuracy gain |
| tile size 1024 px | no gain | |
| tile size 768 px | p90 error 724 -> 519 m, coverage -1 point, losses +0.9 | one week, about 100 buoy samples: not conclusive; repeat on July and March |
| tile contrast stretch, 40 m pixels | no gain (21-22 Nov 2026 tests) | the VAE input already carries the contrast |
| other field sampling, pair-interval cap, edge-backup speed per cell, score-weighted consensus | no gain | see the November results log |

## Why rule tuning cannot do much more

Spatial maps of the differences (10 km cells, 8 August) show every rule trading positions around the
edge of the ice and of the imaged area, not adding coverage inside it. The planner is not the cause:
relaxing its overlap limits (1,024 km^2 and 5 % to 100 km^2 and 1 %) and minimum cells per pair (25 to 5)
adds 1,312 pairs but only 0.4 % more cells; allowing 168 h pairs adds 2.1 % (long pairs, which fail
most). Imaging coverage (about 69 % of ice cells imaged on a given day in January-April) and matching at
the edge are the limits. More imaging (RCM) is the lever for coverage.

## Uncertainty model: direction, not yet a decision

Per-step uncertainty currently uses interval, support radius and residual. Findings on 12,368 summer
samples (stored pairs at buoy positions, whole buoys held out):

| model | Spearman with error | AUC for error > 500 m |
|---|---|---|
| interval, support radius, residual | 0.42 | 0.78 |
| + triangle spread | 0.51 | 0.83 |
| + wide-rule spread and agreeing fraction | 0.51 | 0.84 |

- The raw matcher score adds almost nothing. A match-count term was dropped: shear zones naturally have
  fewer agreeing matches, and the agreeing fraction was no better than the triangle spread once that was in.
- On the weak-match stores (threshold 20/22/23) the current model does not rank errors (Spearman 0.17, 0.00,
  0.08); the extended model does (0.55, 0.46, 0.51).
- In March no tested feature ranks errors (Spearman 0.14 even fitted within March): this is a summer and
  melt-season improvement.
- Principle: a term stays only if it makes a clear difference to predicting errors; otherwise the model
  cannot be explained. On the production pool the wide-rule terms add nothing once the triangle spread is
  in (Spearman 0.506 vs 0.510), so for the adopted rule the likely model is the current three terms plus
  the triangle spread. On the weak-match stores they do matter (AUC for errors over 500 m, triangle
  spread alone vs with the wide-rule terms: 0.80 vs 0.85 at threshold 20, 0.76 vs 0.82 at 22, 0.62 vs
  0.79 at 23), so they only earn a place if a permissive rule is adopted later. Not final: it needs
  checking on out-of-sample windows and in the product's own steps. No tier column is published;
  uncertainty is continuous.

## Revisit when

- the product has node-level features at composition (triangle spread per step) and the uncertainty
  model has been refitted on them;
- tile 768 has been repeated on July and March;
- the permissive-rule plus uncertainty-filter frontier has been repeated with the extended model: if a
  looser rule filtered by uncertainty beats the gated rule at equal coverage, the rule choice can be
  reopened.
