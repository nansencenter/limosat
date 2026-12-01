# Published trajectory dataset (EfficientLoFTR)

`limosat.publish` converts a primary composition (`limosat compose-parquet`, see `composition.md`) into the public
LiMOSAT-EfficientLoFTR trajectory dataset (schema 1): one CF-1.8 trajectory file in NetCDF4 for a window of the composition (the whole composition, for example January to April 2020, or
one year of a longer one), with a `manifest.json`. The format deliberately follows the public release of the ORB pipeline
(`limosat.publish` on the `olivia` branch, schema 2): the same dimensions, ordering, naming, compression, global attributes, manifest
and build/validate commands, so that users and readers handle both alike. The observation variables differ because the pipelines
record different things. This branch does not import the ORB code; the two publishers are independent.

It reads only `trajectory-extensions-qc-v1.parquet` and `composition-manifest-v1.json` of the composition, never scores, filters or
alters an extension, and leaves out what an ordinary data user does not need: internal trajectory and pair ids, quality-control
bookkeeping, rejected extensions, created-only and dormant points and local paths.

## Build and validate

Use an environment with PyArrow, netCDF4 and pyproj (`pip install "limosat[publish]"`, or the conda environment of
`environment.yaml`):

```bash
python -m limosat.publish build \
  --source /path/to/primary-composition \         # trajectory-extensions-qc-v1.parquet + composition-manifest-v1.json
  --output-dir /path/to/staging/limosat_eloftr_v1 \
  --release-id limosat_eloftr_v1 \
  --metadata netcdf_metadata.json \               # title, summary, creators (ORCID), licence, acknowledgement; optional
  --tmp-dir /path/with/room/for/scratch           # about 80 bytes per observation, removed afterwards
  --window-start 2020-01-01 --window-end 2021-01-01   # optional: the displacements that end in [start, end) (UTC)
```

`build` writes `limosat_eloftr_<period>.nc` (`--period` names the period; the default is the months of the window, or the first and last
start month without one) and
`manifest.json`, then validates the file (`--no-validate` skips that). `--overwrite` replaces an existing file;
`--skip-source-checksum` skips hashing the extensions table against the composition manifest. Internal provenance (source path,
checksums, run id, configuration hash, QC protocol) is written next to, not inside, the output folder as
`<output-dir>.provenance.json`; do not publish it. The README of a release is written by hand.

```bash
python -m limosat.publish validate --source ... --output-dir ... --sample-modulus 50
```

`validate` re-checks the checksum, global attributes, the layout (`rowsize` total, unique ids, `point_index`, `source_point_index`,
start-time order, time order within a trajectory, `time_start`/`time_end`, flag masks) and the manifest counts, and compares every
Nth trajectory (default 50, 1 checks all) with the source extensions: positions, displacement values, match statistics, flags,
scenes and the observation each displacement starts at (with a chain rule it first chooses the chain of each sampled trajectory
again from all its links).

### Memory and disk

The extensions table is far larger than memory (about 175 million rows for January to April 2020), so `build` works in three streaming
passes. Pass 1 reads the trajectory id, start and end time and `accepted` flag, chooses the chain of every trajectory (`select_chain`)
and builds the trajectory index (6 GB peak for the 175 million links of January to April 2020, about 10 minutes). Pass 2 reads every column and spills
the observations to bucket files, each holding whole trajectories (77 bytes per observation, so about 14 GB for 182 million
observations). Pass 3 sorts one bucket at a time in memory (`--bucket-observations`, default 20 million, about 3 GB) and writes it
into the file. The output is about 50 bytes per observation (9 GB for January to April 2020). Plan for the scratch space on a
fast disk.

## File layout

A file is a CF *trajectory* featureType in the contiguous ragged array representation (CF 9.3.3):

- dimensions `trajectory`, `obs` and `scene`; `rowsize(trajectory)` (`sample_dimension = "obs"`) is the number of observations of
  each trajectory, so trajectory *i* is `obs[offset[i] : offset[i] + rowsize[i]]` of every `obs` variable;
- trajectories are ordered by start time (`time_start`, ascending, ties by an internal id) and the observations of a trajectory in time
  order (`point_index`, 0 at the first observation), so a date window reads as a few contiguous runs and one trajectory is a slice;
- `trajectory_id` (`cf_role`; the composition's `trj_` and 20 hexadecimal digits as a character array, see below), `time_start`, `time_end` on the trajectory dimension;
- on the observation dimension: `time` (float64 seconds since 1970-01-01), `lat`/`lon` (WGS 84, computed from the positions),
  `x_m`/`y_m` (EPSG:3413 metres, grid mapping `crs`), `point_index`, `source_point_index`, `dx_m`, `dy_m`, `speed_m_per_day`,
  `selected_matches`, `support_radius_m`, `maximum_residual_m`, `quality_flags` (`flag_masks`/`flag_meanings`), `scene_index`;
- `scene_name(scene)`: the Sentinel-1 product name of every scene that holds an observation, looked up with `scene_index`;
- the displacement variables describe the step from the observation `source_point_index` and are missing (`_FillValue`: NaN, -1
  for `source_point_index`, 255 for `quality_flags`) on a trajectory's first observation.

Nothing is rounded or packed: times, positions and displacements are the internal float64 numbers, the three match statistics a
float32 of the internal float64, and compression is lossless (zlib level 4 with shuffle, 65,536-observation chunks). The global
attributes follow CF and ACDD (title, summary, creators with ORCID, licence, time coverage, bounds, release id, schema version, QC
policy, counts).

### Trajectory identifiers

The identifier is the composition's own, unchanged (for example `trj_4b14cc53262b668578ef`): `trj_` and a hash of the scene and the
millimetre-rounded position where the trajectory was seeded (20 hexadecimal digits, 80 bits). It depends on nothing
else, so a trajectory has the same identifier in every file of the same composition and files of consecutive windows are joined on it
without any lookup table. The chance that two of 160 million trajectories share an identifier is about 1 in 100 million; the build
refuses a file in which two identifiers share their first 16 digits but not the rest. It is stored as a character array, which every NetCDF tool reads (string variables fail the CF checker).

### Windows (one file per year)

A file holds the displacements that **end** in its window (`--window-start`, `--window-end`, UTC, half-open), so every displacement
is published in exactly one file and there is no overlap and no ownership flag. Where a displacement starts before the window, its
source observation is **carried in** as a row without displacement (all displacement variables missing, `quality_flags` 255, `time`
before `window_start`), so every file is complete in itself: a trajectory that continues from the previous year starts with its last
observation(s) of that year, and `source_point_index` and `point_index` refer to rows of this file. A trajectory can start with more
than one such row, because in the tree a displacement may start at an older observation. Nothing is needed from the previous year to
build a year, so years can be built in any order, or rebuilt alone.

To join files, join on `trajectory_id` and keep one row per (`trajectory_id`, `time`), the one with a displacement where there are two
(a carried-in observation also appears, with its displacement, in the file where it ended). A seed whose first displacement ends in
the next window is published only as a carried-in row of that file. `time_coverage_start`/`time_coverage_end` cover the file's own
observations; the global attributes `window_start`, `window_end` (`none` if open) and `carried_in_observations` describe the window,
and the manifest counts the displacements left out because they end outside it.

### Observations, gaps and the tree

An observation is one feature position on one scene. A trajectory is created at a seed point and continues through the scene pairs
that support it; it has no observation on a scene that no pair from its position reaches with support, and it may continue later
through another pair. So the time step between consecutive observations varies, from the 98 minutes of two neighbouring passes to
days.

**The tree (default).** The composition stores a trajectory as a tree. A new scene is reached through the best supported pair from an
observation of the trajectory, preferring the most recent source image; when no pair leads from the latest observation to the new
scene (a pair between two scenes about 50 minutes apart is never planned, the minimum is 1 hour), the new observation continues
from an older one, and the observation that was skipped keeps no continuation (a side observation). In January to April 2020, 14.7%
of the links end in such a side observation, and in 2.8% of the observations two continuations both go on. **The release publishes
the whole tree.** `source_point_index` gives the `point_index` of the observation each displacement starts at (`point_index - 1` in a
simple chain, about 81% of the links in the January 2020 test month; smaller otherwise). Always use it, with the time difference
`time - time[source]`, to get a velocity.

**Chains (option, not the default).** `--chain-rule latest` (or `deepest`) publishes one chain per trajectory instead: the path from
the first observation to the trajectory's latest observation (`select_chain`; `deepest` takes the one with the most links above it
and keeps 0.5 percentage points more links, but can end a trajectory before its latest observation). Every displacement then starts at
the previous row. It drops 19.6% of the 174.5 million links of January to April 2020 (14.7% side observations and 4.9% that belong
to branches abandoned at a fork, with their descendants), counted in the manifest (`links_off_chain_not_published`).

**Open question: does reducing to chains help downstream users?** Not decided, so nothing is removed by default. What is known
(January to April 2020; tests in the limosat-papers analysis `20261125-eloftr-chain-vs-tree`):

- Deformation from 18 to 30 hour links changes little when the dropped links are removed: median 98.5% of the cells survive, r = 0.97 with
  the full tree (0.965 when the same share of links is removed at random). For 1 to 6 hour links the chain is worse than a random
  drop of the same size (r = 0.95 against 0.99, north of Greenland and the Nansen Basin only).
- The dropped links are mostly duplicates: in the Fram Strait 96% of them have a kept observation of the same trajectory within 2 h and
  about 1 km, in the Beaufort Sea 77%, in the Nansen Basin 50%. Links dropped with no kept neighbour are 1.7%, 5.8% and 6.4% of all links
  there.
- To be evaluated before choosing: model integration, drift assessment and deformation estimates with and without the side
  observations, and whether a per-observation variable carrying the dropped twin's information would serve users better than removal.

### Quality flags

`quality_flags` is a bit mask on each displacement: bit 0 `EXCEEDS_CONFIGURED_SPEED` (the speed is above the speed the matcher is
configured for, 43,200 m/day in production) and bit 1 `LOCAL_NEIGHBOUR_REVIEW` (the displacement differs strongly from the other
displacements between the same two scenes within 20 km). Both are review flags: the displacement is published. Displacements above the
hard speed limit (60,000 m/day) are rejected by the composition and are not published (none in the January to April 2020 run).
Flags never split trajectories.

## Reader example

```python
import numpy as np, xarray as xr
ds = xr.open_dataset("limosat_eloftr_202001_202004.nc")        # lazy; dims trajectory, obs, scene
february = (ds.time >= np.datetime64("2020-02-01")) & (ds.time < np.datetime64("2020-03-01"))
x = ds["x_m"].isel(obs=february.values)
```
