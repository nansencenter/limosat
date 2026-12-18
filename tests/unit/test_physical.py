"""Physical frame product: encoding, HV denoising policy and read-time noise removal."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from limosat import mosaic, physical

ROOT = Path(__file__).resolve().parents[2]


def _writer():
    spec = importlib.util.spec_from_file_location("make_physical", ROOT / "scripts/physical/make_physical.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_db_code_round_trip_and_no_value():
    linear = np.array([1e-4, 0.01, 0.5, 0.0, -1.0, np.nan], np.float64)
    code = physical.encode_db(linear)
    assert code.dtype == np.uint16
    assert list(code[3:]) == [0, 0, 0]
    db = physical.decode_db(code)
    np.testing.assert_allclose(db[:3], 10 * np.log10(linear[:3]), atol=physical.DB_STEP / 2 + 1e-5)
    assert np.isnan(db[3:]).all()


def test_ia_code_round_trip():
    ia = np.array([18.7312, 46.0], np.float32)
    np.testing.assert_allclose(physical.decode_ia(physical.encode_ia(ia)), ia, atol=physical.IA_STEP / 2 + 1e-6)


ALL = {"esa": True, "nersc": True, "nersc_tg": True}


@pytest.mark.parametrize("ipf, platform, available, expected", [
    (2.43, "S1A", ALL, "nersc_tg_texture"),
    (2.84, "S1B", ALL, "nersc_texture"),
    (3.31, "S1B", ALL, "nersc_texture"),
    (3.61, "S1A", ALL, "esa_texture"),
    (4.03, "S1C", {"esa": True}, "esa_texture"),
    (4.03, "S1D", {"esa": True}, "esa_texture"),
    # broken ESA/NERSC NESZ (early IPF 2.90, Mar 2018): NERSC_TG before ESA
    (2.90, "S1A", {"esa": False, "nersc": False, "nersc_tg": True}, "nersc_tg_texture"),
    (2.84, "S1A", {"esa": True, "nersc": False, "nersc_tg": False}, "esa_texture"),
    # no plausible NESZ at all (mislabelled IPF 2.82 slices, Jul 2020): raw HV
    (2.82, "S1B", {"esa": False, "nersc": False, "nersc_tg": False}, "none"),
])
def test_hv_policy(ipf, platform, available, expected):
    assert physical.choose_hv_method(ipf, platform, available) == expected
    metadata = {"ipf_version": ipf, "platform": platform, "hv_nesz": {"available": available}}
    assert mosaic.hv_method(mosaic.FIXMIX_DEFAULTS, metadata) == expected


def test_texture_denoising_of_a_uniform_field_keeps_total_power():
    raw = np.full((40, 40), 0.004, np.float32)
    nesz = np.full((40, 40), 0.001, np.float32)
    out = physical.hv_denoised(raw, nesz, "nersc_texture")
    # SNR-weighted mean of two equal fields is the field itself: raw - NESZ + mean(NESZ)
    np.testing.assert_allclose(out, 0.004, rtol=1e-5)


def test_texture_denoising_respects_validity_and_rejects_unknown_methods():
    raw = np.full((20, 20), 0.004, np.float32)
    nesz = np.full((20, 20), 0.001, np.float32)
    valid = np.ones((20, 20), bool)
    valid[:, :5] = False
    out = physical.hv_denoised(raw, nesz, "esa_texture", valid)
    assert np.isnan(out[:, :5]).all() and np.isfinite(out[:, 5:]).all()
    with pytest.raises(ValueError):
        physical.hv_denoised(raw, nesz, "esa_thermal")


def test_frame_inputs_use_the_policy_and_fall_back_to_raw_hv():
    rng = np.random.default_rng(0)
    hv_db = (-30 + rng.normal(0, 3, (32, 32))).astype(np.float32)
    nesz = {"esa": np.full((32, 32), -28.0, np.float32), "nersc": np.full((32, 32), -28.0, np.float32),
            "nersc_tg": None}
    metadata = {"ipf_version": 3.31, "platform": "S1B", "hv_nesz": {"available": {"esa": True, "nersc": True}}}
    frame = physical.PhysicalFrame("x", np.full((32, 32), -15.0, np.float32), hv_db,
                                   np.full((32, 32), 35.0, np.float32), np.zeros((32, 32), np.uint8), metadata, nesz)
    _, hv, method = mosaic.frame_inputs(frame, mosaic.FIXMIX_DEFAULTS)
    assert method == "nersc_texture"
    assert np.isnan(hv).any() and np.isfinite(hv).any()          # pixels below the noise floor -> NaN (range floor)
    raw = physical.PhysicalFrame(frame.path, frame.hh_db, hv_db, frame.ia_deg, frame.mask,
                                 {**metadata, "hv_nesz": {"available": {}}}, nesz)
    _, hv, method = mosaic.frame_inputs(raw, mosaic.FIXMIX_DEFAULTS)
    assert method == "none" and np.array_equal(hv, hv_db)


def test_border_cut_esa_rule():
    w = _writer()
    amp = np.full((3, 10), 5.0)
    amp[0, :3] = 0.2                     # 3 noise samples at the edge
    amp[1, :] = 0.2                      # whole strip below threshold
    amp[2, 0] = np.nan                   # NaN counts as border
    cuts = w._esa_cut(amp, np.zeros_like(amp))
    assert list(cuts) == [3, 10, 1]


def test_border_cut_regularisation():
    w = _writer()
    cuts = np.zeros(200, int)
    cuts[50:150] = 40
    cuts[100] = 400                      # single-line spike is removed by the median
    out = w._regularise(cuts, drop_tiny=False, depth=2000)
    assert out[100] == 40 + 1 + w.BUFFER
    assert out[0] == 0
    tiny = w._regularise(np.full(100, 1), drop_tiny=True, depth=2000)
    assert (tiny == 0).all()


def test_downsample_mean_2x2():
    w = _writer()
    a = np.arange(16, dtype=np.float32).reshape(4, 4)
    out = w.downsample_mean_2x2(a, (2, 2))
    assert out.shape == (2, 2)


def _product(path, x0, y0, size=200, hv_db=-24.0):
    """A small physical product on an EPSG:3413 GCP grid (80 m pixels, north up)."""
    import json as _json

    import rasterio
    from rasterio.control import GroundControlPoint

    name = Path(path).stem
    metadata = {"schema": physical.SCHEMA, "scene": name, "platform": name[:3], "ipf_version": 3.31,
                "hv_nesz": {"available": {"esa": True, "nersc": True, "nersc_tg": False}},
                "ia_slope_db_per_deg": {"hh": -0.2, "hv": {"none": 0.0, "nersc_texture": 0.0}}}
    gcps = [GroundControlPoint(row=r, col=c, x=x0 + c * 80.0, y=y0 - r * 80.0)
            for r in (0, size // 2, size) for c in (0, size // 2, size)]
    yy, xx = np.mgrid[0:size, 0:size]
    hh = physical.encode_db(10 ** ((-15.0 + 2 * np.sin(xx / 7.0) * np.cos(yy / 9.0)) / 10))
    bands = [hh, physical.encode_db(np.full((size, size), 10 ** (hv_db / 10))),
             physical.encode_ia(np.full((size, size), 35.0)), np.zeros((size, size), np.uint16),
             physical.encode_db(np.full((size, size), 10 ** (-30 / 10))),
             physical.encode_db(np.full((size, size), 10 ** (-30 / 10))), np.zeros((size, size), np.uint16)]
    with rasterio.open(path, "w", driver="GTiff", width=size, height=size, count=7, dtype="uint16",
                       gcps=gcps, crs="EPSG:3413") as dataset:
        for k, band in enumerate(bands, 1):
            dataset.write(band, k)
        dataset.update_tags(**{physical.TAG: _json.dumps(metadata)})
    Path(path).with_suffix(".json").write_text(_json.dumps(metadata))


def test_mosaic_passes_from_products(tmp_path):
    from types import SimpleNamespace

    from limosat.catalog import load_catalogue
    from limosat.imagery import _cached_target_validity, north_up_patch
    from limosat.passes import mosaic_catalogue

    first = tmp_path / "S1B_EW_GRDM_1SDH_20180204T200538_20180204T200638_009478_0110C4_AAAA.tif"
    second = tmp_path / "S1B_EW_GRDM_1SDH_20180204T200638_20180204T200738_009478_0110C4_BBBB.tif"
    other = tmp_path / "S1A_EW_GRDM_1SDH_20180205T100000_20180205T100100_020500_0230A0_CCCC.tif"
    _product(first, 100_000.0, -500_000.0)
    _product(second, 100_000.0, -500_000.0 - 190 * 80.0)        # 10 rows of overlap
    _product(other, 104_000.0, -504_000.0)
    config = SimpleNamespace(analysis_epsg=3413, matcher=SimpleNamespace(pixel_size_m=80.0))
    result = mosaic_catalogue(config, [second, other, first], tmp_path / "manifests", tmp_path / "passes.json")
    assert (result["frames"], result["passes"]) == (3, 2)

    catalogue = load_catalogue(tmp_path / "passes.json")
    passes = {record.image_id: record for record in catalogue.records}
    pass_b = passes["S1B_EW_GRDM_1SDH_20180204T200538_20180204T200738_009478_0110C4_PASS02"]
    assert pass_b.path.name.endswith(mosaic.SUFFIX)
    manifest = mosaic.load_manifest(str(pass_b.path))
    assert [Path(p).name for p in manifest.frames] == [first.name, second.name]          # earliest first
    assert manifest.height >= 380 and manifest.width >= 200
    # time of a position comes from the frame that covers it
    assert pass_b.time_at((108_000.0, -510_000.0)).isoformat() == "2018-02-04T20:05:38+00:00"
    assert pass_b.time_at((108_000.0, -525_000.0)).isoformat() == "2018-02-04T20:06:38+00:00"

    patch, valid = north_up_patch(pass_b.path, (108_000.0, -515_000.0), 128, 80.0)   # across the frame seam
    assert valid.all() and patch[valid].std() > 0
    outside = _cached_target_validity(str(pass_b.path), 3413, 2)(np.array([[108_000.0, -515_000.0],
                                                                         [300_000.0, -515_000.0]]))
    assert list(outside) == [True, False]


def test_rendered_pass_image_matches_read_time_rendering(tmp_path):
    from types import SimpleNamespace

    from limosat.catalog import load_catalogue
    from limosat.imagery import north_up_patch
    from limosat.passes import mosaic_catalogue

    first = tmp_path / "S1B_EW_GRDM_1SDH_20180204T200538_20180204T200638_009478_0110C4_AAAA.tif"
    second = tmp_path / "S1B_EW_GRDM_1SDH_20180204T200638_20180204T200738_009478_0110C4_BBBB.tif"
    _product(first, 100_000.0, -500_000.0)
    _product(second, 100_000.0, -500_000.0 - 190 * 80.0)
    config = SimpleNamespace(analysis_epsg=3413, matcher=SimpleNamespace(pixel_size_m=80.0))
    mosaic_catalogue(config, [first, second], tmp_path / "m", tmp_path / "virtual.json")
    mosaic_catalogue(config, [first, second], tmp_path / "r", tmp_path / "rendered.json", render_workers=1)
    virtual = load_catalogue(tmp_path / "virtual.json").records[0]
    rendered = load_catalogue(tmp_path / "rendered.json").records[0]
    assert rendered.path.suffix == ".tiff" and rendered.frame_times == virtual.frame_times
    for centre in ((108_000.0, -515_000.0), (104_000.0, -503_000.0)):           # seam, frame corner
        a, va = north_up_patch(virtual.path, centre, 96, 80.0)
        b, vb = north_up_patch(rendered.path, centre, 96, 80.0)
        assert np.array_equal(va, vb)
        assert np.abs(a.astype(int) - b.astype(int))[va].max() <= 1     # two sampling paths, same lattice values
    # the stored lattice pixels equal the read-time blocks (frame inputs are identical for any window, global
    # transform nodes; OpenCV's float filters may round a value at a uint8 step differently: a few pixels by 1)
    import rasterio
    with rasterio.open(rendered.path) as d:
        stored, flag = d.read(1), d.read(2) == 0
        col0 = round(d.transform.c / 80.0 - 0.5); row0 = round(-d.transform.f / 80.0 - 0.5)
    image, valid = mosaic.render_window(mosaic.load_manifest(str(virtual.path)), col0, row0, stored.shape[1],
                                        stored.shape[0])
    assert np.array_equal(valid, flag)
    diff = np.abs(image.astype(int) - stored.astype(int))
    assert diff.max() <= 1 and (diff > 0).sum() <= 1e-3 * valid.sum()


def test_render_cache_is_reused_across_runs_and_product_moves(tmp_path):
    import shutil
    from types import SimpleNamespace

    from limosat.passes import mosaic_catalogue

    first = tmp_path / "a" / "S1B_EW_GRDM_1SDH_20180204T200538_20180204T200638_009478_0110C4_AAAA.tif"
    second = tmp_path / "a" / "S1B_EW_GRDM_1SDH_20180204T200638_20180204T200738_009478_0110C4_BBBB.tif"
    first.parent.mkdir()
    _product(first, 100_000.0, -500_000.0)
    _product(second, 100_000.0, -500_000.0 - 190 * 80.0)
    config = SimpleNamespace(analysis_epsg=3413, matcher=SimpleNamespace(pixel_size_m=80.0))
    cache = tmp_path / "cache"
    one = mosaic_catalogue(config, [first, second], tmp_path / "m1", tmp_path / "c1.json", render_workers=1,
                           render_cache=cache)
    shutil.copytree(tmp_path / "a", tmp_path / "b")                      # the same products elsewhere
    moved = sorted((tmp_path / "b").glob("*.tif"))
    two = mosaic_catalogue(config, moved, tmp_path / "m2", tmp_path / "c2.json", render_workers=1, render_cache=cache)
    assert (one["rendered"], two["rendered"]) == (1, 0)
    paths = [json.loads((tmp_path / f"c{k}.json").read_text())["features"][0]["properties"]["filepath"]
             for k in (1, 2)]
    assert paths[0] == paths[1] and Path(paths[0]).parent == cache
