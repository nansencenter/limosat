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


def _rows(images, edges, latest_only):
    batches = list(iter_global_trajectory_batches(
        edges, images, _settings(),
        TrajectoryConfig(new_point_exclusion_radius_m=500.0, continue_from_latest_only=latest_only)))
    points = [p for batch in batches for p in batch.points]
    extensions = [e for batch in batches for e in batch.extensions]
    return points, extensions


def test_latest_only_continuation_does_not_continue_from_an_older_position():
    """a -> b and a -> c, c a day after b; b -> c is not planned. Without the rule c continues the trajectories
    from a (their position before b), so they fork; with it they have no row on c."""
    edges = [FieldEdge(_field("a", "b", 0, [10.0, 0.0])),
             FieldEdge(_field("a", "c", 0, [20.0, 0.0], target_step=2))]
    images = _images(24, 48)
    assert sum(p.image_id == "c" for p in _rows(images, edges, False)[0]) == 4
    assert sum(p.image_id == "c" for p in _rows(images, edges, True)[0]) == 0


def test_observation_under_an_hour_later_replaces_the_latest_one():
    """b and c overlap 50 min apart (no pair between them); both are reached from a. With latest-only
    continuation each trajectory keeps one observation of that visit, the later (c), reached from a."""
    edges = [FieldEdge(_field("a", "b", 0, [10.0, 0.0])),
             FieldEdge(_field("a", "c", 0, [20.0, 0.0], target_step=1 + 50 / 60 / 24))]
    images = _images(24, 24 + 50 / 60)
    points, extensions = _rows(images, edges, True)
    assert [p.image_id for p in points if p.state == "observed"] == ["c"] * 4
    assert {(e.source_image_id, e.target_image_id) for e in extensions} == {("a", "c")}
    points, _ = _rows(images, edges, False)
    assert sum(p.state == "observed" for p in points) == 8


def test_replacement_needs_the_same_source():
    """b is reached from a; c, 50 min after b, only from s (before a): c would fork the trajectory, so it is
    not continued there."""
    images = [ImageRecord(n, Path("/tmp/unused.tif"), START + timedelta(hours=h), "c")
              for n, h in (("s", 0), ("a", 12), ("b", 36), ("c", 36 + 50 / 60))]
    edges = [FieldEdge(_field("s", "a", 0, [10.0, 0.0], target_step=0.5)),
             FieldEdge(_field("a", "b", 0.5, [10.0, 0.0], target_step=1.5)),
             FieldEdge(_field("s", "c", 0, [30.0, 0.0], target_step=1.5 + 50 / 60 / 24))]
    points, _ = _rows(images, edges, True)
    assert not [p for p in points if p.image_id == "c"]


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
