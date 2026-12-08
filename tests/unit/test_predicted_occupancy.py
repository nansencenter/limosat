import json
from dataclasses import replace
from datetime import timedelta
from pathlib import Path

import numpy as np
import pytest

from limosat import FieldEdge, ImageRecord, TrajectoryConfig
from limosat.config import load_config
from limosat.trajectory import iter_global_trajectory_batches
from test_trajectories import GRID, START, _field, _settings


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


def _rows(images, edges, **settings):
    batches = list(iter_global_trajectory_batches(
        edges, images, _settings(), TrajectoryConfig(new_point_exclusion_radius_m=500.0, **settings)))
    points = [p for batch in batches for p in batch.points]
    extensions = [e for batch in batches for e in batch.extensions]
    return points, extensions


def test_trajectory_continues_from_an_earlier_observation_only_past_a_dead_end():
    """a -> b and a -> c, c a day after b; b -> c is not planned. If no pair leaves b, the trajectories
    continue from a to c and their observation on b (a dead end) is dropped; if a pair from b to d (after c)
    will continue them, they stay on b and have no row on c."""
    images = [ImageRecord(n, Path("/tmp/unused.tif"), START + timedelta(hours=h), "c")
              for n, h in (("a", 0), ("b", 24), ("c", 48), ("d", 72))]
    a_b = FieldEdge(_field("a", "b", 0, [10.0, 0.0]))
    a_c = FieldEdge(_field("a", "c", 0, [20.0, 0.0], target_step=2))
    points, extensions = _rows(images, [a_b, a_c])
    assert [p.image_id for p in points if p.state == "observed"] == ["c"] * 4
    assert {(e.source_image_id, e.target_image_id) for e in extensions} == {("a", "c")}
    b_d = FieldEdge(_field("b", "d", 1, [10.0, 0.0], points=_field("a", "b", 0, [0, 0]).source_xy_m + [10.0, 0.0],
                           target_step=3))
    points, extensions = _rows(images, [a_b, a_c, b_d])
    assert sorted({p.image_id for p in points if p.state == "observed"}) == ["b", "d"]
    assert {(e.source_image_id, e.target_image_id) for e in extensions} == {("a", "b"), ("b", "d")}


def test_observation_under_an_hour_later_replaces_the_latest_one():
    """b and c overlap 50 min apart (no pair between them); both are reached from a. Each
    trajectory keeps one observation of that visit, the later (c), reached from a."""
    edges = [FieldEdge(_field("a", "b", 0, [10.0, 0.0])),
             FieldEdge(_field("a", "c", 0, [20.0, 0.0], target_step=1 + 50 / 60 / 24))]
    images = _images(24, 24 + 50 / 60)
    points, extensions = _rows(images, edges)
    assert [p.image_id for p in points if p.state == "observed"] == ["c"] * 4
    assert {(e.source_image_id, e.target_image_id) for e in extensions} == {("a", "c")}


def _config(tmp_path, trajectories):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"run_id": "r", "catalogue": "c.json", "database": "d.sqlite",
                                "output_directory": "out", "trajectories": trajectories}))
    return load_config(path)


def test_configurations_with_removed_trajectory_methods_are_refused(tmp_path):
    assert _config(tmp_path, {"merge_radius_m": None, "merge_maximum_younger_age_hours": None,
                              "seed_live_window_hours": None, "seed_lookahead": True}).trajectories == TrajectoryConfig()
    assert _config(tmp_path, {"continue_from_latest_only": True}).trajectories == TrajectoryConfig()
    for removed in ({"merge_radius_m": 250.0}, {"seed_live_window_hours": 6.0}, {"seed_lookahead": False},
                    {"continue_from_latest_only": False}):
        with pytest.raises(ValueError, match="removed method"):
            _config(tmp_path, removed)


def test_back_projected_sighting_places_the_trajectory_on_the_image_in_between():
    """a -> c and b -> c (no a -> b). With back-projected sightings each trajectory seeded on a, which a -> c
    will continue, is placed on b where b -> c leads to its endpoint on c, and continues from b to c."""
    images = [ImageRecord(n, Path("/tmp/unused.tif"), START + timedelta(hours=h), "c")
              for n, h in (("a", 0), ("b", 24), ("c", 48))]
    a_c = _field("a", "c", 0, [20.0, 0.0], target_step=2)
    b_c = _field("b", "c", 1, [0.0, 0.0], target_step=2)
    b_c = replace(b_c, displacement_m=np.c_[10.0 + 0.01 * GRID[:, 0], np.zeros(len(GRID))])   # varies across the field
    edges = [FieldEdge(a_c), FieldEdge(b_c)]
    batches = list(iter_global_trajectory_batches(edges, images, _settings(), TrajectoryConfig(
        new_point_exclusion_radius_m=500.0, back_projected_sightings=True)))
    points = [p for batch in batches for p in batch.points]
    on_b = {p.trajectory_id: p for p in points if p.image_id == "b"}
    on_c = {p.trajectory_id: p for p in points if p.image_id == "c"}
    # the two at x = 0 m (x_B = 9.9 m); at x = 1000 m x_B = 1000 m lies on the field's edge, the first guess outside
    assert len(on_b) == 2 and {p.position_basis for p in on_b.values()} == {"pair_back_projection"}
    for identity, p in on_b.items():
        assert abs(p.x_m + 10.0 + 0.01 * p.x_m - on_c[identity].x_m) < 1e-6    # x_B + d_BC(x_B) = x_C
    extensions = [e for batch in batches for e in batch.extensions]
    assert sorted((e.source_image_id, e.target_image_id) for e in extensions) == [("a", "b")] * 2 + [("a", "c")] * 2 + [("b", "c")] * 2
    assert {e.pair_id for e in extensions if e.target_image_id == "b"} == {"a__c+b__c"}
    plain = list(iter_global_trajectory_batches(edges, images, _settings(),
                                                TrajectoryConfig(new_point_exclusion_radius_m=500.0)))
    assert not [p for batch in plain for p in batch.points if p.image_id == "b"]
    assert np.allclose(sorted(p.x_m for batch in plain for p in batch.points if p.image_id == "c"),
                       sorted(p.x_m for p in on_c.values()))
