# Composition rules at a glance

Every rule that decides where trajectories start, continue, stop or merge, in the order the code applies them.
Production values are those written by `scripts/prepare_chain_olivia.py`. Status: **prod** = in production runs,
**new** = default since 7 Dec 2026, **proposed** = not built yet, **off** = available but not used.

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
        C3["Pick the best pair:<br/>most recent source, then most matches,<br/>lowest residual, smallest support radius"]
        C4["No supporting pair: no row on this image (gap).<br/>Can continue later from the same position<br/>while its image still has pairs to later images"]
        C1 --> C2
        C2 -- yes --> C3
        C2 -- "no, for every pair" --> C4
    end

    C3 --> M1
    subgraph MERGE["2. Merge young duplicates"]
        M1{"Two positions on this image<br/>within 250 m?"}
        M2{"Younger one at most 48 h old and<br/>never on an image with the other?"}
        M3["End the one with the shorter history"]
        M1 -- yes --> M2
        M2 -- yes --> M3
    end
    M1 -- no --> S1
    M2 -- "no: keep both (convergence)" --> S1
    M3 --> S1

    subgraph SEED["3. Seed new trajectories"]
        S1["Candidates: field nodes of the pairs<br/>leaving this image (4 km grid)"]
        S2{"Node on land or open water?"}
        S3{"Within 3 km of a trajectory<br/>on this image?"}
        S4{"Within 3 km of a trajectory last seen<br/>on an earlier image < 6 h ago?"}
        S5{"PROPOSED: within 3 km of a trajectory<br/>that a pair already sampled will continue,<br/>at its position interpolated to now?"}
        S6["New trajectory: id = seed image + node"]
        SX["No seed"]
        S1 --> S2
        S2 -- no --> S3
        S2 -- yes --> SX
        S3 -- no --> S4
        S3 -- yes --> SX
        S4 -- no --> S5
        S4 -- yes --> SX
        S5 -- no --> S6
        S5 -- yes --> SX
    end

    S6 --> O1
    SX --> O1
    O1["4. Sample every pair leaving this image<br/>at all positions on it (used at its target)"] --> LOOP

    LOOP -. "after the last image" .-> Q1
    subgraph QC["5. Extension QC"]
        Q1["Reject links > 60 km/day<br/>review links > 43.2 km/day<br/>review strong local anomalies (same pair, 20 km)"]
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
| 2 | Merge positions closer than the radius: shorter history ends | `trajectories.merge_radius_m` | 250 m | prod |
| 2 | ...only if the ended one is young and never shared an image with the survivor | `merge_maximum_younger_age_hours` | 48 h | prod |
| 3 | Seed at the field nodes of outgoing pairs | `add_as_coverage_enters` | on | prod |
| 3 | No seed on land or open water | `surface.*` | as above | prod |
| 3 | No seed within the radius of a trajectory on this image | `new_point_exclusion_radius_m` | 3 km | prod |
| 3 | ...or of a trajectory last seen < window ago (last position, not moved) | `seed_live_window_hours` | 6 h | **new** |
| 3 | ...or of a trajectory a future pair will continue, at its interpolated position | (lookahead) | - | **proposed** |
| 3 | (experimental) ...or of a trajectory whose image still has pairs to later images, moved with its or its neighbours' velocity | `seed_pending_hours` | off | off (cost coverage at 48 h) |
| 5 | Reject links above 60 km/day; review above the matcher speed and strong local anomalies | QC | 60 / 43.2 km/day | prod |
| - | Missing-node fallback | `field.missing_node_fallback` | off | off |

## Where close pairs come from (March 2020 week, 6 h window, pairs < 2.5 km)

| Kind | Share | What happens | Wanted? |
|---|---|---|---|
| Re-seed on an older trajectory not seen for > 6 h | 15 % | The older one waits about a day for a longer pair; the image in between seeds its node again (74 % the same node). Separation then stays constant. | No: the proposed lookahead blocks it |
| Seeded > 3 km from a stale position | 62 % | The older one, last seen ~24 h before (often a seed not yet continued), has drifted ~2 km toward the next node, which looks free. The pair runs in parallel 1.5-2 km apart. | No: the proposed lookahead blocks it |
| Seeded at the same time, converged later | 23 % | Start 4-12 km apart, often close in one step, then parallel. | Keep (deformation signal), but check those steps against neighbouring links |
| Same node, scenes < 1 h apart (before the 6 h window) | 10.6 % of seeds | Overlapping scenes ~50 min apart both seeded the same nodes. | No: removed by the 6 h window |

## What the published file adds (release only)

The NetCDF publisher keeps one chain per trajectory (`latest` source rule), and the v0 chain file for users also cut
twin observations (< 10 min, > 1 km apart) and dropped the shorter-lived trajectory of each same-node duplicate pair.
These are release fixes, not composition rules; with the 6 h window the duplicate fix is no longer needed.
