# Operating LiMOSAT

## Catalogue

LiMOSAT accepts CSV or GeoJSON. Every row or feature requires:

| Field | Meaning |
| --- | --- |
| `image_id` | Globally unique stable image identity |
| `path` | Raster path, absolute or relative to the catalogue |
| `time_utc` | ISO-8601 timestamp with an explicit UTC offset |
| `component_id` | Optional compute-planning label; defaults to `default` |
| `platform` | Sentinel platform, for example `S1A`; inferred from standard product IDs |
| `absolute_orbit` | Positive absolute orbit; `orbit_number` and `orbit_num` are aliases |

CSV may include `footprint_wkt` in EPSG:3413. GeoJSON geometry is transformed
from its declared CRS to EPSG:3413. If a footprint is absent, LiMOSAT derives
it from the raster affine transform or ground-control points. Existing
catalogues using `filepath` and `timestamp` are accepted as direct aliases.

Images have one deterministic global UTC chronology. A component label can
group pair computation, but it is not a scientific trajectory boundary.
Parcels can continue through measured image pairs whose images carry different
component labels.

### Stitched acquisition passes

The matched images are acquisition passes, not frames. `limosat stitch-passes
CONFIG FRAMES OUTPUT_DIRECTORY PASS_CATALOGUE` joins the frames of each
platform and absolute orbit into one two-band GeoTIFF in the analysis CRS,
resampled onto the analysis pixel lattice with the matcher's own sampling;
where frames overlap, the earlier frame is kept. Frame seams therefore no
longer cut matching tiles.

The pass catalogue gives each pass its first frame's start as the image time
and lists every frame with its footprint and time (`frames`). A position takes
the time of the first frame covering it, so trajectory point and link times
are as exact as with frames. On Olivia the chain's first stage stitches the
window's frames (see Running); `prepare_chain_olivia.py --frames` matches the
frames as they are.

## Missing inputs

`limosat prepare` checks every scene file, and an OSI SAF SIC and AMSR2 ASI
file for every acquisition day, before planning, and reports everything
missing at once. A missing SIC or ASI day is replaced by the nearest day
within three days; the replacement is logged, recorded in the pair
diagnostics (`source_sic_status` / `target_sic_status` `nearest_day_+N`) and
in the prepare and compose results. Beyond three days the run stops. Nothing
is skipped silently.

## Planning: next observation

Candidate image pairs are frozen deterministically before inference. Defaults
require 1--96 hours elapsed time, at least 0.05 overlap relative to the smaller
footprint, and at least 1,024 km2 direct overlap (the area of 64 nominal 4 km
field cells). When `exclude_same_acquisition_pass` is true, a pair is removed
only if both platform and absolute orbit agree; set `require_orbit_metadata:
true` for production so missing metadata fails during planning, before GPU work.

Primary pairs are chosen by next observation (`planning.py`
`_next_observation_selection`). Each source image's 4 km planning cells that a
later candidate image also images (no drift allowance) go to the earliest such
image, so every piece of ice is carried to its next observation and composition
chains the steps. A pair is kept when it is the next observation for at least
`next_observation_minimum_cells` (25) cells. Cells whose next observation is more
than `next_observation_backup_after_hours` away (production 30 h; longer pairs fail
more often, mostly in fast drift) also go to the following observation, as a
backup. With `plan_surface_cells: true` (production) cells that the surface gate
excludes at the source time (land at least `land_minimum_inland_km` inland, ASI
open water) are dropped first.

`limosat plan CONFIG` prints the plan's counts without loading the matcher; the plan
is cached under `output_directory/plan-cache`, keyed by the catalogue, the routing
settings and the planning code.

## Matching

Every primary pair is matched over its whole overlap. Each independently scheduled production pair estimates coarse phase
correlation. EfficientLoFTR runs on north-up tiles whose non-overlapping source
cores prevent duplicate ownership. Endpoint validity, elapsed-time speed,
local vector consensus, and fold gates are applied in EPSG:3413 metres.

### Tile data and GPU execution

Production does not read input tiles from NPZ files. Rasterio reads each source COG scene into the four-scene RAM cache
on first use. North-up 512x512 tiles are then resampled from those in-memory
arrays and passed directly to the GPU:

```text
source COGs
    |
    v
whole scenes in the RAM cache
    |
    v
north-up 512x512 tile pairs in memory
    |
    v
fixed batches of four on the GPU
    |
    +--> recorded CNN + coarse-attention prefix (CUDA Graph replay)
    |
    +--> variable coarse-match selection + fine refinement (normal PyTorch)
    |
    v
existing metre-space filters, fields, and trajectories
    |
    v
output/resume NPZ pair products
```

Batching does not join tiles scientifically: EfficientLoFTR processes four
independent tile pairs in one GPU invocation, and the results are separated by
tile before the existing filters run. The final short batch is padded to four
internally and padded results are discarded.

A CUDA Graph is a recorded sequence of GPU operations. Replaying the fixed
prefix avoids asking Python to launch the same CNN and coarse-attention
operations for every batch. Match selection cannot be included because each
SAR tile produces a different number of matches; this dynamic suffix therefore
continues to run normally. No matches or attention tokens are padded to a fixed
capacity.

The production CUDA defaults are `tile_batch_size: 4`,
`prefix_cuda_graph: true`, and three warm-up batches. The one-time graph setup
is amortized over a long-lived pair worker. Outer FP32 inference with
matrix-multiply TF32 disabled, the reparameterized optimized checkpoint, SDPA,
skip-softmax, and the existing scientific filters remain unchanged.

The phase-correlation domain is the direct overlap. Its coarse resolution is at
least 1 km/pixel and the translation is clipped by the configured maximum ice
speed. A phase response below `phase_correlation_minimum_response` evaluates
both the phase-shifted and zero-shift same-centre hypotheses. The result with
the most available fold-gated field cells wins, followed by spatial tile
support, agreeing matches, residual, and stable phase preference. All matcher
calls and both candidate-support counts are recorded. Insufficient coarse
support falls back to zero initial shift.

Coarse routing places a 320 m/pixel window (163.84 km) on each 35.84 km fine
tile. The coarse pass is required: one pair-wide translation cannot place every
tile, especially for longer pairs.

Fine tile cores do not overlap, so each location is matched in one tile per
pair.

Inference tiles cover the source footprint intersected with the target
footprint buffered by the elapsed-time physical displacement limit. A validity
gate avoids inference only where source-core and target support cannot contain
a physically reachable endpoint pair. The OSI SAF open-water gate prefers
`ice_conc_unfiltered` and skips a tile only when a complete sample grid is below
the configured SIC threshold on both dates; partial or one-date evidence keeps
the tile (missing days: see Missing inputs). SIC paths and SHA256 checksums and every gate count
are recorded with the completed pair.

Residual field recovery may rerun a tile when a large routing residual and
target-boundary pressure agree.

Field sampling first uses the containing triangle returned by the directed
lookup. If that triangle is unusable, an exact vertex or shared edge can use
another existing incident triangle under the same maximum-edge and orientation
requirements. The fallback preserves successful samples and does not extend
support into holes or extrapolate beyond the field.

## Pair products and resume

`limosat prepare` freezes the catalogue and candidate pair plan in a small SQLite
run database (and writes `scene_checksums` once, in parallel). Pair workers
(`limosat pairs CONFIG --batch-index I --batch-count N`) read the plan from it and
write atomic NPZ data and JSON completion markers. `pair_workers` controls CPU
concurrency within one process; CUDA configurations require `pair_workers: 1` and
one process per batch. A marker binds the product to its matching fingerprint, the
image-pair identity and the checksums of both scene files and their OSI SAF SIC
files. Completed products are verified and never overwritten; when two writers race
on one pair, the first published product wins and the other adopts it.

### Sharing pair products between runs

A pair product does not depend on the run that made it, only on what changes
matching: the matching settings, the model checkpoint and EfficientLoFTR source,
the land raster, the two scene files and their SIC files, and the matching code.
`limosat/pair_identity.py` hashes exactly these (file contents, never paths) into
the matching fingerprint. Every configuration field is classified there as
matching or excluded, and a unit test fails when a new field is left
unclassified. Run IDs, paths, pair selection and all composition settings are
excluded, so changing them never invalidates matched pairs. The production
fingerprint (`1cecfae0...`) is pinned by `tests/unit/test_production_fingerprint.py`.

Set `pair_store_directory` to share products: they are then stored under
`<pair_store_directory>/<matching fingerprint>/primary/` and any run with the same
fingerprint reuses them, on any cluster, provided its scene files are
byte-identical. Without it products stay in `<pair_product_directory>/primary/`.

Code changes invalidate stored products only through `MATCHING_VERSION` in
`limosat/pair_identity.py`. A unit test records a digest of the matching modules;
when it fails, bump `MATCHING_VERSION` if the change alters matching output and
record the new digest either way. The producer code hash stays in each marker as
provenance.

On Olivia the store lives under `/cluster/work`, which Slurm jobs can write, and
is archived to NIRD (`/nird/datapeak/NS2993K/seachu/eloftr-pair-store`) with
`scripts/sync_pair_store_nird.sh archive`, run on the svc01 transfer node; `restore`
copies it back after a work-area cleanup.

## Running

`limosat run CONFIG` runs prepare, every primary pair and composition on one
machine. On Olivia:

```bash
python3 scripts/prepare_chain_olivia.py --run-id RUN --run-root ROOT \
  --start 2020-01-01 --stop 2020-05-01 --sic-root SIC --land-raster LAND.npz --asi-root ASI
RUN_ROOT=ROOT DATA_BINDS=... scripts/submit_chain_olivia.sh
```

The prepare script writes the production configuration (`run_config` in the
script). The chain is stitch (CPU: frames into acquisition passes under
`work/passes`, pass catalogue `control/catalogue.json`; skipped with `--frames`) ->
prepare (CPU: plan, run database, scene checksums) ->
primary-pairs (GPU array, `PROCESSES_PER_GPU` matcher processes per GPU sharing it
through MPS) -> primary-compose (CPU). `STOP_AFTER=primary-pairs` stops after
matching; `--start-at primary-compose` later composes with the then-current
checkout. Stage submissions are logged in `control/chain.log`.

### Composing a long period in chunks

`limosat compose CONFIG OUTPUT` composes the catalogue of `CONFIG` (resuming from the last complete chunk in
`OUTPUT`, if any) to its end. With `--until`, it composes a chunk to each given UTC time not yet reached and stops
there, leaving a checkpoint:

```bash
limosat compose archive.yaml composition --until 2016-02-01 2016-03-01 ... 2017-01-01   # one job: 2016 in months
limosat compose archive.yaml composition --until 2017-02-01 ... 2018-01-01              # the next job: 2017
```

Run the same command again after a job is killed or times out: it continues from the last complete chunk. Never run
two compositions on one output folder at once. The configuration's catalogue covers the whole period (for example all
years' pass catalogues joined) and its pair store holds every pair; matching may still run per year, if each year's
catalogue reaches 96 hours into the next year so that the pairs crossing the year end are matched.

Before each chunk, composition checks that the scenes, OSI SAF SIC and AMSR2 ASI days of the chunk and of the 96 hours
after it are present and that every pair product the chunk needs exists; stage those (and the land raster) before the
job. Scenes outside that window are not read. Scene checksums record size and modification time: after restaging
scenes (with `rsync -r`, so they get fresh modification times), refresh their records in the scene-checksum file
after checking that the contents are unchanged. A chunk refuses a checkpoint made with other composition settings,
code, pair products or catalogue; changing any of these means composing again from the start (or from the last chunk
before the change, after removing the later chunks).

A run database records the configuration and code hashes it was prepared with and
refuses a different checkout, so finish a run with the checkout that prepared it, or
prepare a new run against the same shared pair store to reuse its compatible pair
products. For a restart under a changed configuration choose a new `run_id` and
database/output path; reusing a `run_id` with a different resolved configuration is
rejected. With a shared pair store, the new run reuses every pair whose matching
fingerprint is unchanged. Configuration files written by earlier versions still load when their removed
settings describe the kept method (`config.py` `_REMOVED_SETTINGS`); settings that
select a removed method are refused.
