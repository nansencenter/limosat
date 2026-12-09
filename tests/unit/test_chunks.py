"""Composing in chunks (checkpoint, resume) gives exactly what one pass gives."""

from datetime import timedelta
from pathlib import Path

import numpy as np
import pytest

from limosat import FieldEdge, ImageRecord, TrajectoryConfig
from limosat.checkpoint import read_checkpoint, write_checkpoint
from limosat.trajectory import iter_global_trajectory_batches
from test_trajectories import START, _field, _settings

HOLD = 96 * 3600.0


def _images(*named_hours):
    return [ImageRecord(name, Path("/tmp/unused.tif"), START + timedelta(hours=hours), "c")
            for name, hours in named_hours]


def _drain(composition, points, extensions):
    while True:
        try:
            batch = next(composition)
        except StopIteration as stop:
            return stop.value
        points.extend(batch.points)
        extensions.extend(batch.extensions)


def one_pass(edges, images, radius=500.0):
    points, extensions = [], []
    _drain(iter_global_trajectory_batches(edges, images, _settings(), TrajectoryConfig(radius),
                                          hold_seconds=HOLD), points, extensions)
    return points, extensions


def chunked(edges, images, boundaries_hours, tmp_path, radius=500.0):
    """Compose chunk by chunk, writing and reading the checkpoint between chunks."""
    points, extensions, carried, states = [], [], None, []
    times = {image.image_id: image.time_utc for image in images}
    for index, hours in enumerate(list(boundaries_hours) + [None]):
        until = None if hours is None else START + timedelta(hours=hours)
        chunk = [edge for edge in edges
                 if (carried is None or times[edge.field.source_image_id] >= carried.until)
                 and (until is None or times[edge.field.source_image_id] < until)]
        carried = _drain(iter_global_trajectory_batches(
            chunk, images, _settings(), TrajectoryConfig(radius), hold_seconds=HOLD, carried=carried, until=until),
            points, extensions)
        if carried is not None:
            states.append(carried)
            record = write_checkpoint(carried, tmp_path / f"checkpoint-{index}")
            carried = read_checkpoint(tmp_path / f"checkpoint-{index}", record)
    return points, extensions, states


def _same(edges, images, boundaries, tmp_path, radius=500.0):
    expected = one_pass(edges, images, radius)
    points, extensions, states = chunked(edges, images, boundaries, tmp_path, radius)
    assert points == expected[0]
    assert extensions == expected[1]
    return expected, states


def test_boundary_inside_a_same_visit(tmp_path):
    """b and c are 50 min apart, both reached from a; c replaces b. The boundary falls between them."""
    edges = [FieldEdge(_field("a", "b", 0, [10.0, 0.0])),
             FieldEdge(_field("a", "c", 0, [20.0, 0.0], target_step=1 + 50 / 60 / 24))]
    (points, extensions), states = _same(edges, _images(("a", 0), ("b", 24), ("c", 24 + 50 / 60)), [24.5], tmp_path)
    assert [p.image_id for p in points if p.state == "observed"] == ["c"] * 4
    # the rows on b were still held at the boundary
    assert [image_id for image_id, _p, _e in states[0].held] == ["a", "b"]


def test_boundary_while_a_dead_end_fallback_is_possible(tmp_path):
    """a -> b, a -> c (two days); no pair leaves b, so the trajectories continue a -> c past the boundary at 36 h
    and their rows on b (in the checkpoint) are dropped."""
    images = _images(("a", 0), ("b", 24), ("c", 48), ("d", 72))
    edges = [FieldEdge(_field("a", "b", 0, [10.0, 0.0])), FieldEdge(_field("a", "c", 0, [20.0, 0.0], target_step=2))]
    (points, extensions), _states = _same(edges, images, [36], tmp_path)
    assert {(e.source_image_id, e.target_image_id) for e in extensions} == {("a", "c")}


def test_pair_longer_than_the_chunks(tmp_path):
    """a -> c spans four 12-hour chunks; b -> c competes with it."""
    edges = [FieldEdge(_field("a", "c", 0, [10.0, 0.0], target_step=2)),
             FieldEdge(_field("b", "c", 1, [20.0, 0.0], target_step=2))]
    _same(edges, _images(("a", 0), ("b", 24), ("c", 48)), [12, 24.5, 30, 42], tmp_path)


def test_boundary_between_a_seed_and_its_first_continuation(tmp_path):
    edges = [FieldEdge(_field("a", "b", 0, [10.0, 0.0]))]
    (points, extensions), states = _same(edges, _images(("a", 0), ("b", 24)), [1], tmp_path)
    assert len(extensions) == 4
    assert len(states[0].pairs) == 1 and len(states[0].trajectories) == 4


def test_predicted_occupancy_across_a_boundary(tmp_path):
    """a's only pair goes to c two days later; b, a day after a, must not reseed that ice, also when a was in
    the previous chunk."""
    edges = [FieldEdge(_field("a", "c", 0, [10.0, 0.0], target_step=2)),
             FieldEdge(_field("b", "c", 1, [10.0, 0.0], target_step=2))]
    (points, _extensions), _states = _same(edges, _images(("a", 0), ("b", 24), ("c", 48)), [12], tmp_path)
    assert sum(p.state == "created" and p.image_id == "b" for p in points) == 0


def test_a_carried_state_from_other_settings_is_refused(tmp_path):
    edges = [FieldEdge(_field("a", "b", 0, [10.0, 0.0]))]
    images = _images(("a", 0), ("b", 24))
    _p, _e, states = chunked(edges, images, [1], tmp_path)
    with pytest.raises(ValueError, match="holds rows"):
        list(iter_global_trajectory_batches([], images, _settings(), TrajectoryConfig(500.0), hold_seconds=3600.0,
                                            carried=states[0]))


def _world(seed, n_images=14):
    """Random images over about five days (some under an hour apart), random pairs up to 96 h with
    random gaps in their fields (dead ends), on a 5 x 5 node grid."""
    rng = np.random.default_rng(seed)
    hours = np.sort(rng.uniform(0, 120, n_images))
    hours[rng.integers(1, n_images)] = hours[0] + 0.6        # a same-visit pair
    hours = np.sort(hours)
    names = [f"i{k:02d}" for k in range(n_images)]
    images = _images(*zip(names, hours))
    grid = np.array([[x, y] for x in range(0, 5_000, 1_000) for y in range(0, 5_000, 1_000)], dtype=float)
    edges = []
    for s in range(n_images):
        for t in range(s + 1, n_images):
            elapsed = hours[t] - hours[s]
            if elapsed < 1 or elapsed > 96 or rng.random() > 0.35:
                continue
            available = rng.random(len(grid)) > rng.choice([0.0, 0.2, 0.6, 1.0])
            edges.append(FieldEdge(_field(names[s], names[t], hours[s] / 24, rng.normal(0, 40, 2), available=available,
                                          points=grid + rng.normal(0, 30, 2), target_step=hours[t] / 24)))
    return images, edges, hours


@pytest.mark.parametrize("seed", range(12))
def test_random_worlds_every_boundary(seed, tmp_path):
    images, edges, hours = _world(seed)
    expected = one_pass(edges, images, radius=700.0)
    assert expected[1], "the world composes some extensions"
    middles = [(a + b) / 2 for a, b in zip(hours[:-1], hours[1:])]
    for k, boundary in enumerate(middles):
        points, extensions, _states = chunked(edges, images, [boundary], tmp_path / f"one-{k}", radius=700.0)
        assert (points, extensions) == expected, f"boundary {boundary:.2f} h"
    # one chunk per image: every pair crosses several boundaries
    points, extensions, states = chunked(edges, images, middles, tmp_path / "all", radius=700.0)
    assert (points, extensions) == expected
    # the state holds only trajectories a carried pair can still continue
    for state in states:
        sampled = {identity for pair in state.pairs for identity in pair.identities}
        assert set(state.trajectories) <= sampled


def test_hold_longer_than_the_longest_pair_changes_nothing():
    for seed in range(6):
        images, edges, _hours = _world(seed)
        longest = []
        for hold in (None, HOLD, 10 * HOLD):
            points, extensions = [], []
            _drain(iter_global_trajectory_batches(edges, images, _settings(), TrajectoryConfig(700.0), hold_seconds=hold),
                   points, extensions)
            longest.append((points, extensions))
        assert longest[0] == longest[1] == longest[2]


def test_state_stays_bounded_by_the_trajectories_alive(tmp_path):
    """Forty daily images, each pair to the next only, with fresh ice (new nodes) every day: the trajectories
    of earlier days end, and the state at the end holds only those on the last image."""
    names = [f"d{k:02d}" for k in range(40)]
    images = _images(*[(name, 24 * k) for k, name in enumerate(names)])
    edges = [FieldEdge(_field(names[k], names[k + 1], k, [10.0, 0.0],
                              points=np.array([[0., 0.], [1000., 0.], [0., 1000.], [1000., 1000.]]) + [5_000.0 * k, 0]))
             for k in range(39)]
    _p, _e, states = chunked(edges, images, [24 * 38 + 12], tmp_path)
    state = states[0]
    assert {latest for latest, _source, _observed in state.trajectories.values()} == {"d38"}
    assert len(state.trajectories) == 8      # 4 continued from d37, 4 seeded on d38
