from datetime import datetime, timezone

import numpy as np
import pytest

from limosat import FieldConfig, MotionMatches, RunConfig
from limosat.field import estimate_queries, refield, reject_folds, _strong_first_estimates
from limosat.models import DisplacementField
from limosat.pair_identity import matching_sha256

GATED = dict(
    strong_match_score=0.0,
    fallback_neighbour_count=24,
    fallback_minimum_agreeing_matches=10,
    fallback_agreement_distance_m=500.0,
)


def _stored_field(matches):
    """A pair field as stored: the plain node rule on a regular grid."""
    xs, ys = np.meshgrid(np.arange(0.0, 24_001.0, 4_000.0), np.arange(0.0, 24_001.0, 4_000.0))
    query = np.column_stack((xs.ravel(), ys.ravel()))
    time = datetime(2020, 1, 1, tzinfo=timezone.utc)
    field = DisplacementField(
        pair_id="p", source_image_id="a", target_image_id="b",
        source_time_utc=time, target_time_utc=time,
        grid_row=np.repeat(np.arange(7), 7).astype(np.int32),
        grid_column=np.tile(np.arange(7), 7).astype(np.int32),
        source_xy_m=query, **estimate_queries(matches, query, FieldConfig()),
    )
    return reject_folds(field, FieldConfig().maximum_triangle_edge_m)[0]


def _matches(seed=1):
    rng = np.random.default_rng(seed)
    source = rng.uniform(0.0, 24_000.0, (900, 2))
    target = source + np.array([1_500.0, -700.0]) + rng.normal(0.0, 30.0, (900, 2))
    tile = np.zeros(900, dtype=np.int32)
    return MotionMatches(source, target, rng.uniform(0.0, 1.0, 900), tile, tile)


def test_refield_equals_estimating_the_field_with_the_new_rule():
    matches = _matches()
    config = FieldConfig(**GATED)
    baseline = _stored_field(matches)
    expected, _ = reject_folds(
        DisplacementField(**{**baseline.__dict__, **_strong_first_estimates(
            matches, baseline.source_xy_m, config)}),
        config.maximum_triangle_edge_m,
    )
    result = refield(baseline, matches, config)
    for name in ("displacement_m", "available", "selected_matches", "candidate_matches",
                 "support_radius_m", "maximum_residual_m"):
        np.testing.assert_array_equal(getattr(result, name), getattr(expected, name))


def test_refield_with_the_plain_rule_reproduces_the_stored_field():
    matches = _matches(2)
    baseline = _stored_field(matches)
    again = refield(baseline, matches, FieldConfig())
    np.testing.assert_array_equal(again.displacement_m, baseline.displacement_m)
    np.testing.assert_array_equal(again.available, baseline.available)


def test_refield_settings_do_not_change_the_pair_fingerprint(tmp_path):
    plain = RunConfig("run", "c", "d", str(tmp_path), retain_pair_matches=True)
    refielded = RunConfig("run", "c", "d", str(tmp_path), retain_pair_matches=True,
                          field=FieldConfig(refield=True, **GATED))
    matched_gated = RunConfig("run", "c", "d", str(tmp_path), field=FieldConfig(**GATED))
    assert matching_sha256(refielded) == matching_sha256(plain)
    assert matching_sha256(matched_gated) != matching_sha256(plain)
    assert refielded.field.matching_view() == FieldConfig(refield=True)


def test_refield_requires_retained_matches(tmp_path):
    with pytest.raises(ValueError, match="refield requires retain_pair_matches"):
        RunConfig("run", "c", "d", str(tmp_path), retain_pair_matches=False,
                  field=FieldConfig(refield=True))


def test_refield_with_a_strong_score_re_estimates_every_node():
    matches = _matches(3)
    config = FieldConfig(**{**GATED, "strong_match_score": 0.5})
    baseline = _stored_field(matches)
    expected, _ = reject_folds(
        DisplacementField(**{**baseline.__dict__, **_strong_first_estimates(
            matches, baseline.source_xy_m, config)}),
        config.maximum_triangle_edge_m,
    )
    result = refield(baseline, matches, config)
    np.testing.assert_array_equal(result.available, expected.available)
    np.testing.assert_array_equal(result.displacement_m, expected.displacement_m)


def test_refield_without_matches_keeps_the_stored_field():
    matches = _matches(4)
    baseline = _stored_field(matches)
    empty = MotionMatches(np.empty((0, 2)), np.empty((0, 2)), np.empty(0),
                          np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32))
    result = refield(baseline, empty, FieldConfig(**GATED))
    np.testing.assert_array_equal(result.available, baseline.available)
