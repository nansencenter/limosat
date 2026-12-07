from datetime import datetime, timezone

import numpy as np

from limosat import FieldConfig, MotionMatches, RunConfig
from limosat.field import estimate_queries, refield, reject_folds
from limosat.models import DisplacementField
from limosat.pair_identity import matching_sha256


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


def test_refield_keeps_stored_nodes_and_fills_failed_ones_with_the_fallback_rule():
    rng = np.random.default_rng(3)
    source = rng.uniform(0.0, 24_000.0, (3_000, 2))
    target = source + np.array([1_500.0, -700.0]) + rng.normal(0.0, 30.0, (3_000, 2))
    # In one corner every other match is an outlier: 12 nearest have too few agreeing for
    # the node rule (8), 24 nearest have enough for the fallback (10 within 500 m).
    corner = np.flatnonzero((source < 9_000.0).all(axis=1))[::2]
    target[corner] = source[corner] + rng.uniform(-5_000.0, 5_000.0, (len(corner), 2))
    tile = np.zeros(len(source), dtype=np.int32)
    matches = MotionMatches(source, target, np.ones(len(source)), tile, tile)
    config = FieldConfig()
    baseline = _stored_field(matches)
    result = refield(baseline, matches, config)
    np.testing.assert_array_equal(result.displacement_m[baseline.available],
                                  baseline.displacement_m[baseline.available])
    added = result.available & ~baseline.available
    assert added.any()
    fallback = estimate_queries(matches, baseline.source_xy_m[added], config.fallback)
    np.testing.assert_allclose(result.displacement_m[added], fallback["displacement_m"])
    np.testing.assert_allclose(result.displacement_m[added], [[1_500.0, -700.0]] * added.sum(), atol=60.0)


def test_composition_rules_do_not_change_the_pair_fingerprint(tmp_path):
    plain = RunConfig("run", "c", "d", str(tmp_path))
    other = RunConfig("run", "c", "d", str(tmp_path), field=FieldConfig(
        fallback_neighbour_count=32, fallback_agreement_distance_m=750.0, point_neighbour_count=16))
    assert matching_sha256(other) == matching_sha256(plain)


def test_refield_without_matches_keeps_the_stored_field():
    matches = _matches(4)
    baseline = _stored_field(matches)
    empty = MotionMatches(np.empty((0, 2)), np.empty((0, 2)), np.empty(0),
                          np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32))
    result = refield(baseline, empty, FieldConfig())
    np.testing.assert_array_equal(result.available, baseline.available)
