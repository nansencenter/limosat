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


def _lookahead_seeds(lookahead, window=None):
    """a seeds; its only pair goes to c two days later. b, a day after a, offers the same nodes: the trajectories
    from a are not on b but the pair a -> c will continue them."""
    images = [ImageRecord("a", Path("/tmp/unused.tif"), START, "c"),
              ImageRecord("b", Path("/tmp/unused.tif"), START + timedelta(days=1), "c"),
              ImageRecord("c", Path("/tmp/unused.tif"), START + timedelta(days=2), "c")]
    edges = [FieldEdge(_field("a", "c", 0, [10.0, 0.0], target_step=2)),
             FieldEdge(_field("b", "c", 1, [10.0, 0.0], target_step=2))]
    batches = list(iter_global_trajectory_batches(
        edges, images, _settings(),
        TrajectoryConfig(new_point_exclusion_radius_m=500.0, merge_radius_m=None, seed_live_window_hours=window,
                         seed_lookahead=lookahead),
    ))
    return [sum(p.state == "created" for p in batch.points) for batch in batches]


def test_lookahead_blocks_reseeding_ice_that_a_pair_will_continue():
    assert _lookahead_seeds(False, 6.0)[:2] == [4, 4]
    assert _lookahead_seeds(True)[:2] == [4, 0]


def test_lookahead_ignores_trajectories_no_pair_supports():
    images = [ImageRecord("a", Path("/tmp/unused.tif"), START, "c"),
              ImageRecord("b", Path("/tmp/unused.tif"), START + timedelta(days=1), "c"),
              ImageRecord("c", Path("/tmp/unused.tif"), START + timedelta(days=2), "c")]
    edges = [FieldEdge(_field("a", "c", 0, [10.0, 0.0], available=[False] * 4, target_step=2)),
             FieldEdge(_field("b", "c", 1, [10.0, 0.0], target_step=2))]
    batches = list(iter_global_trajectory_batches(
        edges, images, _settings(),
        TrajectoryConfig(new_point_exclusion_radius_m=500.0, merge_radius_m=None, seed_live_window_hours=None,
                         seed_lookahead=True),
    ))
    assert sum(p.state == "created" for p in batches[1].points) == 4


def test_latest_only_continuation_does_not_branch():
    """a -> b and a -> c; b -> c is not planned. Without the rule c continues the trajectories from a (their
    position before b), making a tree; with it they have no row on c."""
    images = [ImageRecord("a", Path("/tmp/unused.tif"), START, "c"),
              ImageRecord("b", Path("/tmp/unused.tif"), START + timedelta(days=1), "c"),
              ImageRecord("c", Path("/tmp/unused.tif"), START + timedelta(days=2), "c")]
    edges = [FieldEdge(_field("a", "b", 0, [10.0, 0.0])),
             FieldEdge(_field("a", "c", 0, [20.0, 0.0], target_step=2))]
    def observed_on_c(latest_only):
        batches = list(iter_global_trajectory_batches(
            edges, images, _settings(),
            TrajectoryConfig(new_point_exclusion_radius_m=500.0, merge_radius_m=None,
                             continue_from_latest_only=latest_only),
        ))
        return sum(p.state == "observed" for p in batches[2].points)
    assert observed_on_c(False) == 4
    assert observed_on_c(True) == 0
