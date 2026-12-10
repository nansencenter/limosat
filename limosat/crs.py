"""Analysis coordinate system.

LiMOSAT works in one polar stereographic CRS per process: EPSG:3413 (north,
the default) or EPSG:3976 (south). Set ``LIMOSAT_ANALYSIS_EPSG=3976`` in the
environment before importing limosat for Antarctic runs; the run config's
``analysis_epsg`` must agree with it.
"""

from __future__ import annotations

import os

SUPPORTED_EPSG = {
    3413: dict(
        long_name="NSIDC Sea Ice Polar Stereographic North (EPSG:3413)",
        straight_vertical_longitude_from_pole=-45.0,
        latitude_of_projection_origin=90.0,
        standard_parallel=70.0,
    ),
    3976: dict(
        long_name="NSIDC Sea Ice Polar Stereographic South (EPSG:3976)",
        straight_vertical_longitude_from_pole=0.0,
        latitude_of_projection_origin=-90.0,
        standard_parallel=-70.0,
    ),
}

ANALYSIS_EPSG = int(os.environ.get("LIMOSAT_ANALYSIS_EPSG", "3413"))
if ANALYSIS_EPSG not in SUPPORTED_EPSG:
    raise ValueError(
        f"LIMOSAT_ANALYSIS_EPSG must be one of {sorted(SUPPORTED_EPSG)}, got {ANALYSIS_EPSG}"
    )
ANALYSIS_CRS = f"EPSG:{ANALYSIS_EPSG}"
