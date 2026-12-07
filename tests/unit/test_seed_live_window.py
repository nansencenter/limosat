from datetime import timedelta

import numpy as np
import pytest

from limosat import FieldEdge, ImageRecord, TrajectoryConfig
from limosat.trajectory import iter_global_trajectory_batches
from test_trajectories import START, _field, _settings
from pathlib import Path


def _seeds(second_after_hours, window):
    """Images a and b overlap and are `second_after_hours` apart, with no pair between them (pairs under
    1 h are never planned); both have a pair to c a day later, so both offer the same seed nodes."""
    b_day = second_after_hours / 24.0
    images = [ImageRecord("a", Path("/tmp/unused.tif"), START, "c"),
              ImageRecord("b", Path("/tmp/unused.tif"), START + timedelta(days=b_day), "c"),
              ImageRecord("c", Path("/tmp/unused.tif"), START + timedelta(days=1), "c")]
    edges = [FieldEdge(_field("a", "c", 0, [10.0, 0.0], target_step=1)),
             FieldEdge(_field("b", "c", b_day, [10.0, 0.0], target_step=1))]
    batches = list(iter_global_trajectory_batches(
        edges, images, _settings(),
        TrajectoryConfig(new_point_exclusion_radius_m=500.0, merge_radius_m=None, seed_live_window_hours=window),
    ))
    return [sum(p.state == "created" for p in batch.points) for batch in batches]


def test_without_live_window_a_scene_50_minutes_later_seeds_the_same_nodes_again():
    assert _seeds(50 / 60, None)[:2] == [4, 4]


def test_live_window_skips_seeds_near_trajectories_seen_on_an_earlier_image():
    assert _seeds(50 / 60, 6.0)[:2] == [4, 0]


def test_live_window_ignores_positions_older_than_the_window():
    assert _seeds(7.0, 6.0)[:2] == [4, 4]


def test_live_window_is_on_by_default():
    assert TrajectoryConfig().seed_live_window_hours == 6.0


def test_live_window_configuration():
    with pytest.raises(ValueError, match="seed_live_window_hours"):
        TrajectoryConfig(seed_live_window_hours=0.0)


def _pending_seeds(pending):
    """a seeds; its only pair goes to c two days later. b, a day after a, offers the same nodes: the trajectories
    from a are not on b but can still be continued to c."""
    images = [ImageRecord("a", Path("/tmp/unused.tif"), START, "c"),
              ImageRecord("b", Path("/tmp/unused.tif"), START + timedelta(days=1), "c"),
              ImageRecord("c", Path("/tmp/unused.tif"), START + timedelta(days=2), "c")]
    edges = [FieldEdge(_field("a", "c", 0, [10.0, 0.0], target_step=2)),
             FieldEdge(_field("b", "c", 1, [10.0, 0.0], target_step=2))]
    batches = list(iter_global_trajectory_batches(
        edges, images, _settings(),
        TrajectoryConfig(new_point_exclusion_radius_m=500.0, merge_radius_m=None, seed_live_window_hours=6.0,
                         seed_pending_hours=pending),
    ))
    return [sum(p.state == "created" for p in batch.points) for batch in batches]


def test_pending_trajectories_block_reseeding_a_day_later():
    assert _pending_seeds(None)[:2] == [4, 4]
    assert _pending_seeds(48.0)[:2] == [4, 0]
    assert _pending_seeds(12.0)[:2] == [4, 4]


def test_pending_seed_without_velocity_moves_with_its_neighbours():
    from limosat.trajectory import _recent_positions
    t0 = START
    recent = [(t0, 0, np.array(["moving", "seed"]), np.array([[0.0, 0.0], [10_000.0, 0.0]]),
               np.array([[0.1, 0.0], [0.0, 0.0]]))]
    later = t0 + timedelta(hours=10)          # 3.6 km at 0.1 m/s
    got = _recent_positions(recent, later, 6.0, {}, np.array([[13_600.0, 0.0], [3_600.0, 0.0]]), 3_000.0,
                            pending_hours=48.0, pending=lambda earlier: True)
    np.testing.assert_allclose(sorted(got[:, 0]), [3_600.0, 13_600.0])
    assert _recent_positions(recent, later, 6.0, {}, np.array([[13_600.0, 0.0]]), 3_000.0,
                             pending_hours=48.0, pending=lambda earlier: False).shape == (0, 2)
