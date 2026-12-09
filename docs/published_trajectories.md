# Published trajectory dataset (EfficientLoFTR)

`limosat.publish` converts a primary composition (`limosat compose`, see [composition](composition.md)) into the public
LiMOSAT-EfficientLoFTR trajectory dataset (schema 1): one CF-1.8 trajectory file in NetCDF4 for a window of the composition (the whole composition, for example January to April 2020, or
one year of a longer one), with a `manifest.json`. The format deliberately follows the public release of the ORB pipeline
(`limosat.publish` on the `olivia` branch, schema 2): the same dimensions, ordering, naming, compression, global attributes, manifest
and build/validate commands, so that users and readers handle both alike. The observation variables differ because the pipelines
record different things. This branch does not import the ORB code; the two publishers are independent.

It reads only the `trajectory-extensions-qc-v1.parquet` and `composition-manifest-v1.json` of the composition's chunks that hold
extensions ending in the window, never scores, filters or
alters an extension, and leaves out what an ordinary data user does not need: internal trajectory and pair ids, quality-control
bookkeeping, rejected extensions, created-only and dormant points and local paths.

## Build and validate

Use an environment with netCDF4 (`pip install "limosat[publish]"`, or the conda environment of `environment.yaml`; PyArrow and pyproj
are core dependencies):

```bash
python -m limosat.publish build \
  --source /path/to/primary-composition \         # the composition folder (limosat compose): chunks/<chunk>/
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

`validate` re-checks the checksum, global attributes, the layout (`rowsize` total, unique ids, `point_index`, start-time order,
time order within a trajectory, `time_start`/`time_end`, flag masks) and the manifest counts, and compares every Nth trajectory
(default 50, 1 checks all) with the source extensions: positions, displacement values, match statistics, flags, scenes and the
previous observation, where each displacement starts.

### Memory and disk

The extensions table is far larger than memory (about 175 million rows for January to April 2020), so `build` works in three streaming
passes. Pass 1 reads the trajectory id, start and end time and `accepted` flag and builds the trajectory index (6 GB peak for the
175 million links of January to April 2020, about 10 minutes). Pass 2 reads every column and spills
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
- `trajectory_id` (`cf_role`; the composition's 20 hexadecimal digits as a character array, see below), `time_start`, `time_end` on the trajectory dimension;
- on the observation dimension: `time` (float64 seconds since 1970-01-01), `lat`/`lon` (WGS 84, computed from the positions),
  `x_m`/`y_m` (EPSG:3413 metres, grid mapping `crs`), `point_index`, `dx_m`, `dy_m`, `speed_m_per_day`,
  `selected_matches`, `support_radius_m`, `maximum_residual_m`, `quality_flags` (`flag_masks`/`flag_meanings`), `scene_index`;
- `scene_name(scene)`: the Sentinel-1 product name of every scene that holds an observation, looked up with `scene_index`;
- the displacement variables describe the step from the previous observation of the trajectory and are missing (`_FillValue`:
  NaN, 255 for `quality_flags`) on a trajectory's first observation.

Nothing is rounded or packed: times, positions and displacements are the internal float64 numbers, the three match statistics a
float32 of the internal float64, and compression is lossless (zlib level 4 with shuffle, 65,536-observation chunks). The global
attributes follow CF and ACDD (title, summary, creators with ORCID, licence, time coverage, bounds, release id, schema version, QC
policy, counts).

### Trajectory identifiers

The identifier is the composition's own, unchanged (for example `4b14cc53262b668578ef`): a hash of the scene and the
millimetre-rounded position where the trajectory was seeded (20 hexadecimal digits, 80 bits). It depends on nothing
else, so a trajectory has the same identifier in every file of the same composition and files of consecutive windows are joined on it
without any lookup table. The chance that two of 160 million trajectories share an identifier is about 1 in 100 million; the build
refuses a file in which two identifiers share their first 16 digits but not the rest. It is stored as a character array, which every NetCDF tool reads (string variables fail the CF checker).

### Windows (one file per year)

A file holds the displacements that **end** in its window (`--window-start`, `--window-end`, UTC, half-open), so every displacement
is published in exactly one file and there is no overlap and no ownership flag. Where a trajectory's first displacement in the window
starts before it, that observation is **carried in** as its first row, without displacement (all displacement variables missing,
`quality_flags` 255, `time` before `window_start`), so every file is complete in itself: a trajectory that continues from the
previous year starts with its last observation of that year. Nothing is needed from the previous year to build a year, so years can
be built in any order, or rebuilt alone.

To join files, join on `trajectory_id` and keep one row per (`trajectory_id`, `time`), the one with a displacement where there are two
(a carried-in observation also appears, with its displacement, in the file where it ended). A seed whose first displacement ends in
the next window is published only as a carried-in row of that file. `time_coverage_start`/`time_coverage_end` cover the file's own
observations; the global attributes `window_start`, `window_end` (`none` if open) and `carried_in_observations` describe the window,
and the manifest counts the rejected displacements that end in it.

A year is built from the chunks of the composition that hold displacements ending in it (also the first chunk of the next
year, which writes the last days of this one), so the composition must have reached the window's end: a build stops with an
error while the last chunk's `rows_complete_before_utc` is before `--window-end`. Built from chunks or from one pass, a year's
file is the same.

### Observations and gaps

An observation is one feature position on one scene. A trajectory is created at a seed point and continues through the scene pairs
from its latest observation that support it, so it is one path in time and every displacement starts at the previous row. It has no
observation on a scene that no pair from its latest observation reaches with support, and it may continue later through another pair
from that observation. So the time step between consecutive observations varies, from the 98 minutes of two neighbouring passes to
days; use `time - time[previous row]` with `dx_m`, `dy_m` for a velocity, or `speed_m_per_day`.

### Quality flags

`quality_flags` is a bit mask on each displacement: bit 0 `EXCEEDS_CONFIGURED_SPEED` (the speed is above the speed the matcher is
configured for, 43,200 m/day in production) and bit 1 `LOCAL_NEIGHBOUR_REVIEW` (the displacement differs strongly from the other
displacements between the same two scenes within 20 km). Both are review flags: the displacement is published. Since December 2026 the composition rejects displacements above the
matcher speed, so they are not published and bit 0 is no longer set; files from earlier compositions may carry it.
Flags never split trajectories.

## Reader example

```python
import numpy as np, xarray as xr
ds = xr.open_dataset("limosat_eloftr_202001_202004.nc")        # lazy; dims trajectory, obs, scene
february = (ds.time >= np.datetime64("2020-02-01")) & (ds.time < np.datetime64("2020-03-01"))
x = ds["x_m"].isel(obs=february.values)
```
