# Primary composition

`limosat compose CONFIG OUTPUT_DIRECTORY` reads the immutable pair products of every primary pair in the plan and
writes trajectory points and directly measured trajectory extensions to Parquet. It changes neither the run database
nor the pair products, so composition can be repeated with other composition settings without rematching.
Recomposition of an existing archive must use that archive's frozen configuration and code.

The Parquet tables are the internal composition format: composition emits rows in time order, image by image. The
public release regroups them by trajectory into NetCDF (`limosat.publish`, [published trajectories](published_trajectories.md)).
The points table holds the created seeds and the observed positions; the extensions table is what the publisher reads.

## Workflow

```mermaid
flowchart TD
    subgraph BEFORE["Before composition: fixed with the pair products"]
        P1["Plan pairs on 4 km ice cells:<br/>next observation of each cell, 1-96 h apart,<br/>backup pair if it is > 30 h away or near the target edge"]
        P2["Match each pair and build its displacement field<br/>on a 4 km node grid"]
        P1 --> P2
    end
    P2 --> LOOP

    LOOP(["Next image, in time order"]) --> C1

    subgraph CONT["1. Continue existing trajectories"]
        C1["Each trajectory's latest position, sampled by<br/>the pairs from its image to this one<br/>(sampled when the source image finished)"]
        C2{"Endpoint valid?<br/>on the scene (or another frame of the pass),<br/>not inland, not open water"}
        C3["New observation: one path per trajectory.<br/>Same visit (< 1 h): replaces the latest one.<br/>Past a dead end: from an earlier one"]
        C4["No supporting pair: no row on this image (a gap).<br/>It can continue later from the same position"]
        C1 --> C2
        C2 -- yes --> C3
        C2 -- "no, for every pair" --> C4
    end

    C3 --> S1
    subgraph SEED["2. Seed new trajectories"]
        S1["Candidates: field nodes of the pairs<br/>leaving this image (4 km grid)"]
        S2{"On land or open water?"}
        S3{"Within 3 km of a trajectory on this image,<br/>or of one a sampled pair will continue,<br/>at its position interpolated to now?"}
        S6["New trajectory: id from seed image and node"]
        SX["No seed"]
        S1 --> S2
        S2 -- no --> S3
        S2 -- yes --> SX
        S3 -- no --> S6
        S3 -- yes --> SX
    end

    S6 --> O1
    SX --> O1
    O1["3. Sample every pair leaving this image<br/>at all positions on it (used at its target)"] --> LOOP

    LOOP -. "after the last image" .-> Q1
    Q1["4. Extension QC: reject links faster than the matcher speed;<br/>flag strong local anomalies for review"]
```

## Continuation

At each image (in UTC order) a trajectory continues from its latest observation, through the primary pair from that
observation's image to this one, so every trajectory is one path in time. Gaps are not stored: a trajectory has no
row on an image that a pair from its latest observation reaches without supporting it, and it may continue later
through another pair from that observation.

Before choosing an incoming pair, composition checks each inferred endpoint against that target image's raster bounds
and invalid-pixel band. An endpoint outside the raster or on a pixel with mask value at least `scene_mask_invalid_from` (production 3: the
scenes' own land mask is not used; land comes from the land raster) cannot become an
observed point; another valid incoming pair may still continue the trajectory. An endpoint that is invalid on the
target frame but valid on another frame of the same acquisition pass (same platform and absolute orbit, seconds apart)
is accepted.

Two exceptions replace observations instead of forking the trajectory. Two overlapping scenes less than an hour apart
are often both reached from the same earlier scene (no pair between them is planned, the minimum is one hour); the
observation on the later one replaces the earlier one. And when the latest observation is a dead end (no pair to this
image or to a later one supports it), a pair from an earlier observation of the trajectory may continue it, and the
observations after that one are dropped. Rows are written only once they can no longer be replaced (after the longest
pair).

## Land and open water

The optional `surface` section adds land and point open-water exclusion. With `land_raster` (an EPSG:3413
inland-distance `.npz`, such as the 1 km OpenStreetMap raster), pixels at least `land_minimum_inland_km` inland are
removed from both matching tiles, and such endpoints are invalid; the coastal band stays matchable so drift is kept up
to the coast. With `point_sic_root` (daily AMSR2 ASI GeoTIFFs, nearest cell, optional coarser fallback), endpoints and
new seeds below `point_open_water_threshold_percent` on the image date are rejected; a missing concentration never
rejects. The same rule applies to seeds and endpoints: a position must be on ice at its own time. The tile-level OSI SAF
open-water gate at matching is separate.

## Seeding and predicted occupancy

New trajectories are seeded at the field nodes of the image's outgoing primary pairs. A node
is not seeded if a trajectory is within `new_point_exclusion_radius_m` (production 3 km) of it at the image time:

- a trajectory observed on the image, or
- a trajectory whose latest position is on an earlier image and which a pair already sampled carries to a later image,
  at its position interpolated in time between the two (predicted occupancy).

A trajectory can be tracked without a position on every image of its ice, for example while it waits for a longer pair
or when two overlapping scenes are less than an hour apart (no such pair is planned). Predicted occupancy keeps those
images from starting a second trajectory on the same ice. Trajectories that no pair continues block nothing.
Trajectories that converge after they were seeded are not affected.

## Field nodes and point samples

Pair products keep their matches, and their fields are re-estimated at composition where the plain node rule (12
nearest within 6 km, 8 agreeing within 1 km) failed: those nodes get the 24 nearest matches with 10 agreeing within
500 m (`fallback_*`); folds are then rejected as at matching. Nodes the plain rule estimated keep their stored values.

A point is normally moved by linear interpolation between three 4 km nodes, which blends the two sides of a lead or
shear line running between them. Where those nodes disagree by more than the point's own point-local estimate (12
matches within 3 km, 8 agreeing within 500 m, `point_*`) disagrees with its matches, that estimate is used instead. A
point with no usable triangle first gets its point-local estimate, then a rigid triangle of accepted nodes up to
`rigid_bridge_edge_m` (12.8 km) apart whose displacements differ by at most `rigid_bridge_spread_m` (300 m).

These settings act at composition only, so they are not in the matching fingerprint and one pair store serves them all
without rematching.

## Quality control

- Extensions faster than the matcher's maximum speed (43.2 km/day in production) are rejected. Matching already
  discards faster matches, so this bound guards interpolated and fallback displacements.
- Leave-one-out diagnostics use only extensions from the exact same source/target image pair (20 km search radius, 8 to
  24 neighbours); strong local anomalies are marked for review, not rejected. Locations with fewer than eight
  neighbours get no local decision.

`trajectory-extensions-qc-v1.parquet` records every extension; `accepted` is false only for speed failures.

## Inputs and outputs

Every pair of the deterministic primary plan must have a product; a shared pair store may hold other runs' pairs as
well, which are ignored. Every marker, NPZ file, array-content checksum, field checksum, matching fingerprint, scene and
SIC checksum, and pair identity is verified. The producer implementation hashes are kept as provenance but do not have
to equal the composing code's hash, so composition and publication code can evolve without invalidating completed GPU
measurements.

## Chunks, checkpoints and resume

Composition runs in chunks of time; one pass over a period is one chunk. Each chunk is written to
`<output>/chunks/<end time, e.g. 20210101T000000Z>/` (the last chunk of a composition: `chunks/end/`):

- `trajectory-points-v1.parquet`, with created and observed rows;
- `trajectory-extensions-qc-v1.parquet`, with only directly measured source-to-target extensions;
- `checkpoint/` (all but the last chunk): what the next chunk continues from, as Parquet tables;
- `composition-manifest-v1.json`, the completion marker.

A chunk is built in a hidden folder and put in place with one rename, so a chunk folder is either complete or absent; a
folder left by a killed run is removed and its chunk composed again. The checkpoint holds the pairs from composed
images to later ones (the positions they were sampled at and their samples), the latest observation, its source and the
recent observations of every trajectory such a pair can still continue, and the rows of the last 96 hours, which a
later observation may still replace (dead-end fallback, same visit). A chunk therefore writes the rows up to about four
days before its end; the next chunk writes the rest. Concatenated in order, the chunks' tables are those of one pass,
row for row.

Rows are held for `routing.candidate_maximum_elapsed_hours` (96 h), the longest pair planning allows. Each chunk plans
its own pairs from its images and those up to 96 h after its end, which gives the pairs of a plan of the whole
catalogue. A trajectory that no planned pair can continue any more is forgotten, so memory follows the trajectories
alive.

A chunk starts only from a checkpoint made with the same composition settings (the configuration without input and
output paths and performance settings), the same composition code (every module composition imports), the same pair
products (matching fingerprint) and the same catalogue before the checkpoint; anything else is refused with the
difference named. The manifest of each chunk records these, the chunk's start and end, the time before which every
extension is written (`rows_complete_before_utc`), the range of its extension end times and the checksum of the
previous chunk's manifest.
