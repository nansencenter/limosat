import json
from datetime import timedelta
from pathlib import Path

import pytest

from limosat import FieldEdge, ImageRecord, TrajectoryConfig
from limosat.config import load_config
from limosat.trajectory import iter_global_trajectory_batches
from test_trajectories import START, _field, _settings


def _images(b_hours, c_hours):
    return [ImageRecord("a", Path("/tmp/unused.tif"), START, "c"),
            ImageRecord("b", Path("/tmp/unused.tif"), START + timedelta(hours=b_hours), "c"),
            ImageRecord("c", Path("/tmp/unused.tif"), START + timedelta(hours=c_hours), "c")]


def _created(edges, images, **settings):
    batches = list(iter_global_trajectory_batches(
        edges, images, _settings(), TrajectoryConfig(new_point_exclusion_radius_m=500.0, **settings)))
    return [sum(p.state == "created" for p in batch.points) for batch in batches]


def test_scene_50_minutes_later_does_not_reseed_ice_a_pair_will_continue():
    """a and b overlap ~50 min apart (no pair under 1 h is planned); both have a pair to c a day later."""
    edges = [FieldEdge(_field("a", "c", 0, [10.0, 0.0], target_step=1)),
             FieldEdge(_field("b", "c", 50 / 60 / 24, [10.0, 0.0], target_step=1))]
    assert _created(edges, _images(50 / 60, 24))[:2] == [4, 0]


def test_trajectory_waiting_for_a_longer_pair_blocks_reseeding_a_day_later():
    """a's only pair goes to c two days later; b, a day after a, offers the same nodes."""
    edges = [FieldEdge(_field("a", "c", 0, [10.0, 0.0], target_step=2)),
             FieldEdge(_field("b", "c", 1, [10.0, 0.0], target_step=2))]
    assert _created(edges, _images(24, 48))[:2] == [4, 0]


def test_trajectories_no_pair_will_continue_do_not_block_seeds():
    """Trajectories seeded on a continue to d (2 h later), which has no pairs; a's pair to c supports nothing.
    b, a day later, may seed the same ice: nothing will continue the old trajectories."""
    images = [ImageRecord("a", Path("/tmp/unused.tif"), START, "c"),
              ImageRecord("d", Path("/tmp/unused.tif"), START + timedelta(hours=2), "c"),
              ImageRecord("b", Path("/tmp/unused.tif"), START + timedelta(hours=24), "c"),
              ImageRecord("c", Path("/tmp/unused.tif"), START + timedelta(hours=48), "c")]
    edges = [FieldEdge(_field("a", "d", 0, [10.0, 0.0], target_step=2 / 24)),
             FieldEdge(_field("a", "c", 0, [10.0, 0.0], available=[False] * 4, target_step=2)),
             FieldEdge(_field("b", "c", 1, [10.0, 0.0], target_step=2))]
    assert _created(edges, images)[:3] == [4, 0, 4]


def test_latest_only_continuation_does_not_branch():
    """a -> b and a -> c; b -> c is not planned. Without the rule c continues the trajectories from a (their
    position before b), making a tree; with it they have no row on c."""
    edges = [FieldEdge(_field("a", "b", 0, [10.0, 0.0])),
             FieldEdge(_field("a", "c", 0, [20.0, 0.0], target_step=2))]

    def observed_on_c(latest_only):
        batches = list(iter_global_trajectory_batches(
            edges, _images(24, 48), _settings(),
            TrajectoryConfig(new_point_exclusion_radius_m=500.0, continue_from_latest_only=latest_only)))
        return sum(p.state == "observed" for p in batches[2].points)

    assert observed_on_c(False) == 4
    assert observed_on_c(True) == 0


def _config(tmp_path, trajectories):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"run_id": "r", "catalogue": "c.json", "database": "d.sqlite",
                                "output_directory": "out", "trajectories": trajectories}))
    return load_config(path)


def test_configurations_with_merging_or_the_seed_window_are_refused(tmp_path):
    assert _config(tmp_path, {"merge_radius_m": None, "merge_maximum_younger_age_hours": None,
                              "seed_live_window_hours": None, "seed_lookahead": True}).trajectories == TrajectoryConfig()
    for removed in ({"merge_radius_m": 250.0}, {"seed_live_window_hours": 6.0}, {"seed_lookahead": False}):
        with pytest.raises(ValueError, match="removed method"):
            _config(tmp_path, removed)
