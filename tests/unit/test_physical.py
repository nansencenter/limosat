"""Physical frame product: encoding, HV denoising policy and read-time noise removal."""
import importlib.util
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
