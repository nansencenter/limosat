import json
from datetime import datetime, timedelta, timezone

import numpy as np
import rasterio
from rasterio.transform import from_origin

from limosat.catalog import load_catalogue
from limosat.config import RunConfig
from limosat.passes import stitch_catalogue

START = datetime(2020, 3, 1, 0, 18, 4, tzinfo=timezone.utc)
NAMES = (
    "S1B_EW_GRDM_1SDH_20200301T001804_20200301T001908_020491_026D3C_1FE5",
    "S1B_EW_GRDM_1SDH_20200301T001908_20200301T002012_020491_026D3C_2A01",
)


def frames(tmp_path):
    """Two frames of one pass on the 80 m lattice, 40 x 40 pixels, overlapping by 10 rows."""
    features = []
    for index, (name, value) in enumerate(zip(NAMES, (100, 200))):
        path = tmp_path / f"{name}.tiff"
        top = 40_000 - index * 30 * 80
        with rasterio.open(path, "w", driver="GTiff", width=40, height=40, count=2, dtype="uint8",
                           crs="EPSG:3413", transform=from_origin(0, top, 80, 80)) as dataset:
            dataset.write(np.full((40, 40), value, np.uint8), 1)
            dataset.write(np.zeros((40, 40), np.uint8), 2)
        features.append({"type": "Feature", "id": name, "geometry": None, "properties": {
            "scene_id": name, "filepath": str(path),
            "datetime": (START + timedelta(seconds=64 * index)).isoformat()}})
    catalogue = tmp_path / "frames.json"
    catalogue.write_text(json.dumps({"type": "FeatureCollection", "features": features}))
    return catalogue


def test_frames_of_a_pass_become_one_image_and_keep_their_own_times(tmp_path):
    config = RunConfig(run_id="stitch", catalogue=str(frames(tmp_path)), database=str(tmp_path / "s.sqlite"),
                       output_directory=str(tmp_path / "out"))
    result = stitch_catalogue(config, config.catalogue, tmp_path / "passes", tmp_path / "passes.json")
    assert result["frames"] == 2 and result["passes"] == 1

    (record,) = load_catalogue(tmp_path / "passes.json").records
    assert record.image_id == "S1B_EW_GRDM_1SDH_20200301T001804_20200301T002012_020491_026D3C_PASS02"
    assert record.time_utc == START
    assert (record.platform, record.absolute_orbit) == ("S1B", 20491)

    with rasterio.open(record.path) as dataset:
        image, mask = dataset.read(1), dataset.read(2)
        def value(x, y):
            row, col = dataset.index(x, y)
            return image[row, col], mask[row, col]
        # First frame only, the overlap (earlier frame kept), second frame only.
        assert value(1_000, 39_000) == (100, 0)
        assert value(1_000, 37_000) == (100, 0)
        assert value(1_000, 35_000) == (200, 0)

    assert record.time_at((1_000, 39_000)) == START
    assert record.time_at((1_000, 37_000)) == START  # overlap: the earlier frame supplied the pixels
    assert record.time_at((1_000, 35_000)) == START + timedelta(seconds=64)
    assert record.time_at((1_000, 10_000)) == START + timedelta(seconds=64)  # outside: nearest frame


def test_trajectory_points_take_the_time_of_their_frame(tmp_path):
    from shapely.geometry import box

    from limosat.catalog import ImageRecord
    from limosat.trajectory import _point

    second = START + timedelta(seconds=64)
    image = ImageRecord("pass", tmp_path / "pass.tiff", START,
                        frame_times=((box(0, 0, 10, 10), START), (box(0, 10, 10, 20), second)))
    assert _point("t", image, "observed", "primary_pair_field", (5.0, 15.0), "p").time_utc == second
    assert _point("t", image, "observed", "primary_pair_field", (5.0, 5.0), "p").time_utc == START
