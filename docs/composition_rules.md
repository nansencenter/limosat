# Composition rules at a glance

Every rule that decides where trajectories start, continue and stop, in the order the code applies them.
Production values are those written by `scripts/prepare_chain_olivia.py`. Status: **prod** = in production runs,
**new** = fixed behaviour since 7 Dec 2026, **experimental** = setting under test, **removed** = no longer in the code.

```mermaid
flowchart TD
    subgraph BEFORE["Before composition: fixed with the pair products"]
        P1["Plan pairs on 4 km ice cells<br/>next observation of each cell, 1-96 h apart<br/>backup pair if next one > 30 h away or near the target edge"]
        P2["Match each pair, build its displacement field<br/>on a 4 km node grid (refield fallback, gap fill,<br/>shear point estimates)"]
        P1 --> P2
    end
    P2 --> LOOP

    LOOP(["Next image, in time order"]) --> C1

    subgraph CONT["1. Continue existing trajectories"]
        C1["For every trajectory: its latest position,<br/>sampled by each pair arriving at this image<br/>(sampled when the source image finished)"]
        C2{"Endpoint valid?<br/>on the scene (or another frame of the pass),<br/>not 1 km+ inland, ASI >= 15 %"}
        C3["Pick the best pair:<br/>most recent source, then most matches,<br/>lowest residual, smallest support radius<br/>(experimental: only from the latest position)"]
        C4["No supporting pair: no row on this image (gap).<br/>Can continue later from the same position<br/>while its image still has pairs to later images"]
        C1 --> C2
        C2 -- yes --> C3
        C2 -- "no, for every pair" --> C4
    end

    C3 --> S1

    subgraph SEED["3. Seed new trajectories"]
        S1["Candidates: field nodes of the pairs<br/>leaving this image (4 km grid)"]
        S2{"Node on land or open water?"}
        S3{"Within 3 km of a trajectory<br/>on this image?"}
        S5{"Predicted occupancy: within 3 km of a trajectory<br/>that a pair already sampled will continue,<br/>at its position interpolated to now?"}
        S6["New trajectory: id = seed image + node"]
        SX["No seed"]
        S1 --> S2
        S2 -- no --> S3
        S2 -- yes --> SX
        S3 -- no --> S5
        S3 -- yes --> SX
        S5 -- no --> S6
        S5 -- yes --> SX
    end

    S6 --> O1
    SX --> O1
    O1["4. Sample every pair leaving this image<br/>at all positions on it (used at its target)"] --> LOOP

    LOOP -. "after the last image" .-> Q1
    subgraph QC["5. Extension QC"]
        Q1["Reject links > 43.2 km/day (matcher speed)<br/>review strong local anomalies (same pair, 20 km)"]
    end
```

## The rules

| # | Rule | Setting | Value | Status |
|---|---|---|---|---|
| P1 | Pairs: next observation of each 4 km ice cell (at least 25 cells per pair) | `routing.next_observation_*` | 1-96 h apart, same pass excluded | prod |
| P1 | Backup pair when the next observation is far away or near the target's edge | `next_observation_backup_after_hours`, `_edge_drift_m_per_day` | 30 h, 10 km/day | prod |
| P2 | Field nodes and fallbacks (fixed, see `field_rule_decision.md`) | `field.*`, `refield` | 4 km grid, 6.4 km triangles | prod |
| 1 | Endpoint on a valid scene pixel (another frame of the same pass also counts) | - | - | prod |
| 1 | Endpoint not on land, not open water | `surface.land_minimum_inland_km`, `point_open_water_threshold_percent` | 1 km, ASI 15 % | prod |
| 1 | Best incoming pair: most recent source, then matches, residual, support radius, pair id | - | - | prod |
| 1 | No supporting pair: a gap, no row; the trajectory may continue later | - | - | prod |
| 3 | Seed at the field nodes of outgoing pairs | `add_as_coverage_enters` | on | prod |
| 3 | No seed on land or open water | `surface.*` | as above | prod |
| 3 | No seed within the radius of a trajectory on this image | `new_point_exclusion_radius_m` | 3 km | prod |
| 3 | ...or of a trajectory a sampled pair will continue, at its interpolated position (predicted occupancy) | - | - | **new** |
| 1 | Continue only from a trajectory's latest position (no branches) | `continue_from_latest_only` | off | **experimental** |
| 5 | Reject links above the matcher speed; review strong local anomalies | QC | 43.2 km/day | **new** (60 km/day limit removed) |
| - | Merge young duplicates (250 m, 48 h); 6 h seed window; velocity-advected pending seeds | - | - | **removed** (superseded by predicted occupancy) |
| - | Missing-node fallback | `field.missing_node_fallback` | off | off |

## Where close pairs came from (March 2020 week, 6 h window run, pairs < 2.5 km; 45,427 -> 19,393 with predicted occupancy)

| Kind | Share | What happens | Wanted? |
|---|---|---|---|
| Re-seed on an older trajectory not seen for > 6 h | 15 % | The older one waits about a day for a longer pair; the image in between seeds its node again (74 % the same node). Separation then stays constant. | No: predicted occupancy blocks it |
| Seeded > 3 km from a stale position | 62 % | The older one, last seen ~24 h before (often a seed not yet continued), has drifted ~2 km toward the next node, which looks free. The pair runs in parallel 1.5-2 km apart. | No: predicted occupancy blocks it |
| Seeded at the same time, converged later | 23 % | Start 4-12 km apart, often close in one step, then parallel. | Keep (deformation signal), but check those steps against neighbouring links |
| Same node, scenes < 1 h apart | 10.6 % of seeds | Overlapping scenes ~50 min apart both seeded the same nodes. | No: predicted occupancy blocks it |

## What the published file adds (release only)

The NetCDF publisher keeps one chain per trajectory (`latest` source rule), and the v0 chain file for users also cut
twin observations (< 10 min, > 1 km apart) and dropped the shorter-lived trajectory of each same-node duplicate pair.
These are release fixes, not composition rules; with predicted occupancy the duplicate fix is no longer needed, and the twin cut goes with stitched passes.
