"""Global observed Lagrangian identities composed from completed pair fields."""

from __future__ import annotations

import hashlib
import math
from bisect import bisect_right
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from datetime import datetime, timezone
from collections.abc import Callable, Iterator
from typing import Sequence

import numpy as np
from scipy.spatial import cKDTree

from .catalog import ImageRecord
from .config import FieldConfig, TrajectoryConfig
from .field import sample_points
from .models import FieldEdge


TargetValidity = Callable[[np.ndarray], np.ndarray]
_VALIDITY_LOOKAHEAD = 8
TargetValidityFactory = Callable[[ImageRecord], TargetValidity]
# ``image -> (xy -> keep mask)`` for new seeds, e.g. excluding land and open water.
SeedFilterFactory = Callable[[ImageRecord], Callable[[np.ndarray], np.ndarray]]


@dataclass(frozen=True)
class TrajectoryPoint:
    trajectory_id: str
    image_id: str
    time_utc: datetime
    state: str
    position_basis: str
    x_m: float
    y_m: float
    source_pair_id: str | None
    selected_matches: float | None = None
    support_radius_m: float | None = None
    maximum_residual_m: float | None = None

    def __post_init__(self) -> None:
        if self.time_utc.tzinfo is not timezone.utc:
            if self.time_utc.tzinfo is None or self.time_utc.utcoffset() is None:
                raise ValueError("trajectory times must be timezone-aware")
            object.__setattr__(self, "time_utc", self.time_utc.astimezone(timezone.utc))
        if self.state not in {"created", "observed"}:
            raise ValueError(f"unknown trajectory state: {self.state}")
        if not (math.isfinite(self.x_m) and math.isfinite(self.y_m)):
            raise ValueError("trajectory coordinates must be finite")


@dataclass(frozen=True)
class TrajectoryExtension:
    """One directly measured source-to-target trajectory extension."""

    trajectory_id: str
    pair_id: str
    source_image_id: str
    target_image_id: str
    start_time_utc: datetime
    end_time_utc: datetime
    x0_m: float
    y0_m: float
    x1_m: float
    y1_m: float
    target_state: str
    target_position_basis: str
    selected_matches: float
    support_radius_m: float
    maximum_residual_m: float

    def __post_init__(self) -> None:
        start = _utc(self.start_time_utc, "start_time_utc")
        end = _utc(self.end_time_utc, "end_time_utc")
        object.__setattr__(self, "start_time_utc", start)
        object.__setattr__(self, "end_time_utc", end)
        if end <= start:
            raise ValueError("trajectory extension time must increase")
        if not all(math.isfinite(value) for value in (self.x0_m, self.y0_m, self.x1_m, self.y1_m)):
            raise ValueError("trajectory extension coordinates must be finite")

    @property
    def elapsed_seconds(self) -> float:
        return (self.end_time_utc - self.start_time_utc).total_seconds()

    @property
    def displacement_m(self) -> np.ndarray:
        return np.asarray(
            [self.x1_m - self.x0_m, self.y1_m - self.y0_m],
            dtype=np.float64,
        )


@dataclass(frozen=True)
class TrajectoryBatch:
    """Per-image points and their directly measured incoming extensions."""

    points: tuple[TrajectoryPoint, ...]
    extensions: tuple[TrajectoryExtension, ...]


@dataclass(frozen=True)
class _Continuation:
    source_step: int
    pair_id: str
    source_time_utc: datetime
    displacement_m: np.ndarray
    selected_matches: float
    support_radius_m: float
    maximum_residual_m: float
    edge: FieldEdge | None = None


@dataclass(frozen=True)
class PairSpec:
    """A primary pair as composition schedules it (no field data)."""

    pair_id: str
    source_image_id: str
    target_image_id: str
    source_time_utc: datetime


@dataclass(frozen=True)
class PairSamples:
    """One pair's field sampled at the positions of its source image: the tracks it can
    continue (ascending identity, target validity applied) and their step values."""

    pair_id: str
    identities: tuple[str, ...]
    displacement_m: np.ndarray
    selected_matches: np.ndarray
    support_radius_m: np.ndarray
    maximum_residual_m: np.ndarray
    product: dict | None = None


def sample_edge(
    edge: FieldEdge,
    identities: Sequence[str],
    queries: np.ndarray,
    field_config: FieldConfig,
    target_validity: TargetValidity | None = None,
) -> PairSamples:
    """Sample a pair field at ``queries`` (the positions of ``identities``, ascending)."""
    empty = PairSamples(edge.field.pair_id, (), np.empty((0, 2)), np.empty(0), np.empty(0), np.empty(0))
    if not len(identities):
        return empty
    sampled = sample_points(edge.field, queries, field_config, edge.matches)
    indices = np.flatnonzero(sampled.available)
    if target_validity is not None and len(indices):
        target_xy = queries[indices] + sampled.displacement_m[indices]
        valid = np.asarray(target_validity(target_xy), dtype=bool)
        if valid.shape != (len(indices),):
            raise ValueError("target validity must return one flag per endpoint")
        indices = indices[valid]
    return PairSamples(
        edge.field.pair_id,
        tuple(identities[i] for i in indices),
        np.asarray(sampled.displacement_m[indices], dtype=np.float64),
        np.asarray(sampled.selected_matches[indices], dtype=np.float64),
        np.asarray(sampled.support_radius_m[indices], dtype=np.float64),
        np.asarray(sampled.maximum_residual_m[indices], dtype=np.float64),
    )


def _valid_targets(values: PairSamples, source_positions, target_validity) -> PairSamples:
    """Keep the samples whose endpoint is valid in the target image."""
    if not values.identities:
        return values
    start = np.vstack([source_positions[identity] for identity in values.identities])
    valid = np.asarray(target_validity(start + values.displacement_m), dtype=bool)
    if valid.shape != (len(values.identities),):
        raise ValueError("target validity must return one flag per endpoint")
    keep = np.flatnonzero(valid)
    return PairSamples(
        values.pair_id, tuple(values.identities[i] for i in keep), values.displacement_m[keep],
        values.selected_matches[keep], values.support_radius_m[keep], values.maximum_residual_m[keep],
        values.product,
    )


def _choose(
    samples: Sequence[tuple[int, datetime, PairSamples, FieldEdge | None]],
    excluded: set[str] | frozenset[str] = frozenset(),
) -> dict[str, _Continuation]:
    """The best supported continuation per track over the incoming pairs: the largest
    ``_continuation_key`` (most recent source, most matches, smallest residual, smallest
    support radius, then pair ID), computed on arrays."""
    used = [item for item in samples if item[2].identities]
    if not used:
        return {}
    identities = np.concatenate([np.asarray(values.identities, dtype=object) for _s, _t, values, _e in used])
    which = np.concatenate([np.full(len(values.identities), k) for k, (_s, _t, values, _e) in enumerate(used)])
    row = np.concatenate([np.arange(len(values.identities)) for _s, _t, values, _e in used])
    time_key = np.array([item[1].timestamp() for item in used])[which]
    # _reverse_text orders pair IDs so that the lexicographically smaller one wins.
    pair_rank = {pair_id: -order for order, pair_id in enumerate(sorted({values.pair_id for _s, _t, values, _e in used}))}
    pair_key = np.array([pair_rank[values.pair_id] for _s, _t, values, _e in used])[which]
    selected = np.concatenate([values.selected_matches for _s, _t, values, _e in used])
    residual = np.concatenate([values.maximum_residual_m for _s, _t, values, _e in used])
    radius = np.concatenate([values.support_radius_m for _s, _t, values, _e in used])
    residual_key = np.where(np.isfinite(residual), -residual, -np.inf)
    radius_key = np.where(np.isfinite(radius), -radius, -np.inf)
    order = np.lexsort((pair_key, radius_key, residual_key, selected, time_key))
    identity_order = identities[order]
    # The last candidate of each identity in key order is its best.
    _unique, last_reversed = np.unique(identity_order[::-1], return_index=True)
    best = order[len(order) - 1 - last_reversed]
    chosen: dict[str, _Continuation] = {}
    for index in best:
        identity = identities[index]
        if identity in excluded:
            continue
        source_step, source_time, values, edge = used[which[index]]
        k = row[index]
        chosen[identity] = _Continuation(
            source_step, values.pair_id, source_time,
            values.displacement_m[k],
            float(values.selected_matches[k]),
            float(values.support_radius_m[k]),
            float(values.maximum_residual_m[k]),
            edge,
        )
    return chosen


def iter_global_trajectory_batches(
    edges: Sequence[FieldEdge],
    images: Sequence[ImageRecord],
    field_config: FieldConfig,
    trajectory_config: TrajectoryConfig,
    *,
    target_validity_factory: TargetValidityFactory | None = None,
    seed_filter_factory: SeedFilterFactory | None = None,
) -> Iterator[TrajectoryBatch]:
    """Compose in-memory pair fields (see ``compose_batches``), sampling each pair in this
    process as soon as its source image is complete."""
    by_id = {edge.field.pair_id: edge for edge in edges}

    def submit(pair_id, identities, queries, target_step):
        return _Done(sample_edge(by_id[pair_id], identities, queries, field_config))

    def nodes(pair_id):
        field = by_id[pair_id].field
        return field.source_xy_m[field.available]

    specs = [
        PairSpec(edge.field.pair_id, edge.field.source_image_id, edge.field.target_image_id,
                 edge.field.source_time_utc)
        for edge in edges
    ]
    yield from compose_batches(specs, images, trajectory_config, nodes=nodes, submit=submit,
                               target_validity_factory=target_validity_factory,
                               seed_filter_factory=seed_filter_factory, edges=by_id)


class _Done:
    """A completed result with the ``Future.result()`` interface."""

    def __init__(self, value):
        self._value = value

    def result(self):
        return self._value


def compose_batches(
    pairs: Sequence[PairSpec],
    images: Sequence[ImageRecord],
    trajectory_config: TrajectoryConfig,
    *,
    nodes: Callable[[str], np.ndarray],
    submit: Callable[[str, tuple[str, ...], np.ndarray, int], object],
    target_validity_factory: TargetValidityFactory | None = None,
    seed_filter_factory: SeedFilterFactory | None = None,
    edges: dict[str, FieldEdge] | None = None,
) -> Iterator[TrajectoryBatch]:
    """Yield deterministic points and direct extensions for each image.

    At each image a trajectory continues from its latest observation (past a dead end, from an
    earlier one, dropping the later ones), so it is one path in time. Gaps are not stored: a
    trajectory simply has no row on an image that a pair from its latest observation reaches
    without supporting it.

    Pair fields are not held here. Once an image is complete (continuations and
    new seeds), each pair leaving it is handed to ``submit(pair_id, identities, queries,
    target_step)``, which returns a future of the pair's ``PairSamples`` at those
    positions; the futures are collected when the pair's target image is composed. So
    sampling can run in other processes, ahead of the sequential choice of continuations.
    Target validity (endpoints on valid target pixels, not land or open water) is applied
    here, once per target image, since its rasters are large.
    ``nodes(pair_id)`` gives a pair's field nodes with a displacement (new seeds).
    """
    ordered_images = tuple(
        sorted(images, key=lambda image: (image.time_utc, image.image_id))
    )
    if not ordered_images:
        raise ValueError("trajectory composition requires catalogue images")
    image_keys = [image.image_id for image in ordered_images]
    if len(image_keys) != len(set(image_keys)):
        raise ValueError("trajectory image identity must be globally unique")
    image_index = {image_id: index for index, image_id in enumerate(image_keys)}
    indexed: list[tuple[int, int, PairSpec]] = []
    for spec in pairs:
        source = image_index.get(spec.source_image_id)
        target = image_index.get(spec.target_image_id)
        if source is None or target is None or source >= target:
            raise ValueError("every pair field must point forward between listed images")
        indexed.append((source, target, spec))
    indexed.sort(key=lambda item: (item[1], item[0], item[2].pair_id))
    incoming_by_target: dict[int, list[tuple[int, int, PairSpec]]] = {}
    outgoing_by_source: dict[int, list[tuple[int, int, PairSpec]]] = {}
    for item in indexed:
        incoming_by_target.setdefault(item[1], []).append(item)
        outgoing_by_source.setdefault(item[0], []).append(item)

    positions: list[dict[str, np.ndarray]] = [dict() for _ in ordered_images]
    pending: dict[str, object] = {}
    identities: set[str] = set()
    # The image of each trajectory's latest position.
    latest_step: dict[str, int] = {}
    # The image each trajectory's latest observation was reached from.
    latest_source: dict[str, int] = {}
    # Pairs leaving finished images, until their target: source step, target step, the
    # identities and positions they were sampled at, and (once read) the supported ones.
    outgoing_samples: dict[str, list] = {}
    # Finished images whose rows are not yielded yet: (step, points, extensions).
    held: deque[tuple[int, list, list]] = deque()
    # Trajectories whose observation on a held image was replaced: step -> identities.
    dropped: dict[int, set[str]] = {}
    # The images each trajectory is observed on, within hold_seconds.
    observed_steps: dict[str, list[int]] = {}
    last_use: dict[int, int] = {}
    longest = 0.0
    for source, target, _spec in indexed:
        last_use[source] = max(last_use.get(source, target), target)
        longest = max(longest, (ordered_images[target].time_utc - ordered_images[source].time_utc).total_seconds())
    # Rows are held until no later observation can replace them: for the longest pair (past a dead
    # end a trajectory goes back to an earlier observation).
    image_seconds = np.array([image.time_utc.timestamp() for image in ordered_images])
    hold_seconds = max(_SAME_VISIT_SECONDS, longest)

    # Target validity reads the target scene's rasters: build it ahead on threads.
    validity_pool = ThreadPoolExecutor(4) if target_validity_factory is not None else None
    validity_ahead: dict[int, object] = {}
    validity_targets = sorted(incoming_by_target)

    for step, image in enumerate(ordered_images):
        points: list[TrajectoryPoint] = []
        extensions: list[TrajectoryExtension] = []
        if validity_pool is not None:
            start = bisect_right(validity_targets, step - 1)
            for ahead in validity_targets[start:start + _VALIDITY_LOOKAHEAD]:
                if ahead not in validity_ahead:
                    validity_ahead[ahead] = validity_pool.submit(target_validity_factory, ordered_images[ahead])
        ahead = validity_ahead.pop(step, None)
        step_validity: list = []

        def validity_here():
            # This image's target validity (endpoints on it), built once.
            if not step_validity:
                step_validity.append(ahead.result() if ahead is not None else target_validity_factory(image))
            return step_validity[0]

        if step:
            samples = [
                (source_step, spec.source_time_utc, pending.pop(spec.pair_id).result(),
                 edges.get(spec.pair_id) if edges else None)
                for source_step, _target_step, spec in incoming_by_target.get(step, ())
            ]
            # One path per trajectory: continue from the latest observation (or replace it).
            dead_end = _DeadEnds(outgoing_by_source, outgoing_samples, latest_step, step)
            samples = [
                (source_step, source_time,
                 _latest_only(values, source_step, latest_step, latest_source, observed_steps, dead_end,
                              image_seconds, image_seconds[step]),
                 edge)
                for source_step, source_time, values, edge in samples
            ]
            if target_validity_factory is not None and any(values.identities for _s, _t, values, _e in samples):
                target_validity = validity_here()
                samples = [
                    (source_step, source_time,
                     _valid_targets(values, positions[source_step], target_validity), edge)
                    for source_step, source_time, values, edge in samples
                ]
            chosen = _choose(samples)
            for identity in sorted(chosen):
                continuation = chosen[identity]
                earlier = latest_step.get(identity)
                if earlier is not None and earlier != continuation.source_step:
                    # The trajectory continues from an earlier observation: its observations after
                    # that one (a visit under an hour ago, or a dead end) are replaced.
                    steps = observed_steps[identity]
                    for later in [k for k in steps if k > continuation.source_step]:
                        _withdraw(held, dropped, later, identity)
                        positions[later].pop(identity, None)
                    observed_steps[identity] = [k for k in steps if k <= continuation.source_step]
                source_xy = positions[continuation.source_step][identity]
                xy = source_xy + continuation.displacement_m
                positions[step][identity] = xy
                latest_step[identity] = step
                latest_source[identity] = continuation.source_step
                _observed(observed_steps, identity, step, ordered_images, hold_seconds)
                points.append(
                    _point(
                        identity,
                        image,
                        "observed",
                        "primary_pair_field",
                        xy,
                        continuation.pair_id,
                        continuation.selected_matches,
                        continuation.support_radius_m,
                        continuation.maximum_residual_m,
                    )
                )
                source_image = ordered_images[continuation.source_step]
                extensions.append(
                    TrajectoryExtension(
                        trajectory_id=identity,
                        pair_id=continuation.pair_id,
                        source_image_id=source_image.image_id,
                        target_image_id=image.image_id,
                        start_time_utc=source_image.time_utc,
                        end_time_utc=image.time_utc,
                        x0_m=float(source_xy[0]),
                        y0_m=float(source_xy[1]),
                        x1_m=float(xy[0]),
                        y1_m=float(xy[1]),
                        target_state="observed",
                        target_position_basis="primary_pair_field",
                        selected_matches=continuation.selected_matches,
                        support_radius_m=continuation.support_radius_m,
                        maximum_residual_m=continuation.maximum_residual_m,
                    )
                )

        step_nodes = {spec.pair_id: nodes(spec.pair_id) for _s, _t, spec in outgoing_by_source.get(step, ())} \
            if trajectory_config.add_as_coverage_enters or trajectory_config.back_projected_sightings else {}
        if trajectory_config.back_projected_sightings and step:
            for identity, source_step, xy, pair_id, stats in _back_projections(
                    step, outgoing_samples, outgoing_by_source, step_nodes, latest_step, positions[step],
                    image_seconds, submit, validity_here if target_validity_factory is not None else None):
                source_image = ordered_images[source_step]
                source_xy = positions[source_step][identity]
                positions[step][identity] = xy
                latest_step[identity] = step
                latest_source[identity] = source_step
                _observed(observed_steps, identity, step, ordered_images, hold_seconds)
                points.append(_point(identity, image, "observed", "pair_back_projection", xy, pair_id, *stats))
                extensions.append(TrajectoryExtension(
                    trajectory_id=identity, pair_id=pair_id, source_image_id=source_image.image_id,
                    target_image_id=image.image_id, start_time_utc=source_image.time_utc, end_time_utc=image.time_utc,
                    x0_m=float(source_xy[0]), y0_m=float(source_xy[1]), x1_m=float(xy[0]), y1_m=float(xy[1]),
                    target_state="observed", target_position_basis="pair_back_projection",
                    selected_matches=stats[0], support_radius_m=stats[1], maximum_residual_m=stats[2]))

        if trajectory_config.add_as_coverage_enters:
            candidates = _outgoing_points(step_nodes.values())
            if seed_filter_factory is not None and len(candidates):
                candidates = candidates[
                    np.asarray(seed_filter_factory(image)(candidates), dtype=bool)
                ]
            occupancy = _active_positions(positions[step])
            if len(candidates):
                occupancy = np.vstack([occupancy, _predicted_positions(
                    outgoing_samples, step, ordered_images, latest_step, positions[step],
                    candidates, trajectory_config.new_point_exclusion_radius_m,
                )])
            for xy in _exclude_occupied(
                candidates,
                occupancy,
                trajectory_config.new_point_exclusion_radius_m,
            ):
                identity = trajectory_id(image.image_id, xy)
                if identity in identities:
                    continue
                identities.add(identity)
                positions[step][identity] = xy
                latest_step[identity] = step
                _observed(observed_steps, identity, step, ordered_images, hold_seconds)
                points.append(
                    _point(identity, image, "created", "seed_grid", xy, None)
                )
        # The image is complete: sample every pair leaving it at its positions.
        if outgoing_by_source.get(step):
            identities_here = tuple(sorted(positions[step]))
            queries = (
                np.vstack([positions[step][identity] for identity in identities_here])
                if identities_here else np.empty((0, 2), dtype=np.float64)
            )
            for _source_step, target_step, spec in outgoing_by_source[step]:
                pending[spec.pair_id] = submit(spec.pair_id, identities_here, queries, target_step)
                outgoing_samples[spec.pair_id] = [step, target_step, identities_here, queries,
                                                  pending[spec.pair_id]]
        held.append((step, points, extensions))
        # Hold an image's rows until a later observation can no longer replace them.
        while held and (image.time_utc - ordered_images[held[0][0]].time_utc).total_seconds() > hold_seconds:
            held_step, held_points, held_extensions = held.popleft()
            yield _batch(held_points, held_extensions, dropped.pop(held_step, ()))

        for _source_step, _target_step, spec in incoming_by_target.get(step, ()):
            outgoing_samples.pop(spec.pair_id, None)
        for source_step, target_step in tuple(last_use.items()):
            if target_step == step:
                positions[source_step].clear()
        if step not in last_use:
            positions[step].clear()
    while held:
        held_step, held_points, held_extensions = held.popleft()
        yield _batch(held_points, held_extensions, dropped.pop(held_step, ()))
    if validity_pool is not None:
        validity_pool.shutdown(wait=False, cancel_futures=True)


def trajectory_id(seed_image_id: str, xy_m: np.ndarray) -> str:
    """The identifier of a trajectory: 20 hexadecimal digits (80 bits) of a hash of its seed image and millimetre-rounded position.

    It depends on nothing else (no counters), so the same seed has the same identifier in every run and every published file."""
    xy = np.asarray(xy_m, dtype=np.float64)
    encoded = f"{seed_image_id}|{xy[0]:.3f}|{xy[1]:.3f}".encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:20]


def _supported_continuations(
    incoming: Sequence[tuple[int, int, FieldEdge]],
    positions: Sequence[dict[str, np.ndarray]],
    identities: Sequence[str],
    field_config: FieldConfig,
    *,
    target_validity: TargetValidity | None = None,
) -> dict[str, _Continuation]:
    """Best continuation per identity over in-memory incoming pair fields."""
    identity_set = set(identities)
    samples = []
    for source_step, _target_step, edge in incoming:
        eligible = tuple(sorted(identity_set.intersection(positions[source_step])))
        if not eligible:
            continue
        queries = np.vstack([positions[source_step][identity] for identity in eligible])
        samples.append((source_step, edge.field.source_time_utc,
                        sample_edge(edge, eligible, queries, field_config, target_validity), edge))
    return _choose(samples)


def _continuation_key(candidate: _Continuation) -> tuple:
    residual = candidate.maximum_residual_m
    radius = candidate.support_radius_m
    return (
        candidate.source_time_utc,
        candidate.selected_matches,
        -residual if np.isfinite(residual) else -np.inf,
        -radius if np.isfinite(radius) else -np.inf,
        _reverse_text(candidate.pair_id),
    )


@lru_cache(maxsize=65536)
def _reverse_text(value: str) -> tuple[int, ...]:
    return tuple(-ord(character) for character in value)


def _utc(value: datetime, name: str) -> datetime:
    if value.tzinfo is timezone.utc:
        return value
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{name} must be timezone-aware")
    return value.astimezone(timezone.utc)


def _outgoing_points(values) -> np.ndarray:
    values = [value for value in values if len(value)]
    return (
        np.unique(np.vstack(values), axis=0)
        if values
        else np.empty((0, 2), dtype=np.float64)
    )


def _active_positions(positions: dict[str, np.ndarray]) -> np.ndarray:
    return (
        np.vstack([positions[identity] for identity in sorted(positions)])
        if positions
        else np.empty((0, 2), dtype=np.float64)
    )


def _predicted_positions(outgoing_samples, step, ordered_images, latest_step, current, candidates,
                         radius_m: float) -> np.ndarray:
    """Predicted occupancy: where trajectories that are not on this image but will be continued are
    now. For every pair
    leaving an earlier image towards a later one, the positions it supports of trajectories whose
    latest position is on its source image, interpolated in time between that position and the
    pair's endpoint."""
    low, high = candidates.min(axis=0) - radius_m, candidates.max(axis=0) + radius_m
    now = ordered_images[step].time_utc
    kept = [np.empty((0, 2), dtype=np.float64)]
    for entry in outgoing_samples.values():
        source_step, target_step, identities, queries, _future = entry
        if target_step <= step or source_step >= step or not len(identities):
            continue
        ids, start, displacement, _values = _resolved(entry)
        if not len(ids):
            continue
        source_time = ordered_images[source_step].time_utc
        fraction = (now - source_time).total_seconds() / (
            ordered_images[target_step].time_utc - source_time).total_seconds()
        where = start + displacement * fraction
        near = np.all((where >= low) & (where <= high), axis=1)
        if not near.any():
            continue
        keep = [i for i in np.flatnonzero(near)
                if latest_step.get(ids[i]) == source_step and ids[i] not in current]
        if keep:
            kept.append(where[keep])
    return np.vstack(kept)


# Pairs shorter than this are never planned (routing.candidate_minimum_elapsed_hours), so two
# observations of a trajectory closer in time cannot be linked to each other.
_SAME_VISIT_SECONDS = 3_600.0


def _resolved(entry):
    """An outgoing-pair entry's supported samples: (identities, start positions, displacements, samples)."""
    if not isinstance(entry[4], tuple):
        _source, _target, identities, queries, future = entry
        values = future.result()
        index = np.searchsorted(np.asarray(identities), np.asarray(values.identities)) \
            if values.identities else np.empty(0, dtype=int)
        entry[4] = (np.asarray(values.identities), queries[index] if len(index) else np.empty((0, 2)),
                    values.displacement_m, values)
    return entry[4]


class _DeadEnds:
    """Whether a trajectory's latest observation has no pair left to continue it: none of the pairs
    from its image to an image after ``step`` supports it."""

    def __init__(self, outgoing_by_source, outgoing_samples, latest_step, step):
        self.outgoing_by_source, self.outgoing_samples = outgoing_by_source, outgoing_samples
        self.latest_step, self.step, self.continued = latest_step, step, {}

    def __call__(self, identity: str) -> bool:
        latest = self.latest_step[identity]
        continued = self.continued.get(latest)
        if continued is None:
            # Everything a pair from that image to a later one supports.
            continued = set()
            for _source, target, spec in self.outgoing_by_source.get(latest, ()):
                entry = self.outgoing_samples.get(spec.pair_id)
                if target > self.step and entry is not None:
                    continued.update(_resolved(entry)[0].tolist())
            self.continued[latest] = continued
        return identity not in continued


def _observed(observed_steps, identity, step, ordered_images, hold_seconds) -> None:
    """Record an observation; forget those older than rows are held."""
    steps = observed_steps.setdefault(identity, [])
    steps.append(step)
    now = ordered_images[step].time_utc
    while steps and (now - ordered_images[steps[0]].time_utc).total_seconds() > hold_seconds:
        steps.pop(0)


# A back-projected position is accepted when two iterations agree to within this.
_BACK_PROJECTION_TOLERANCE_M = 50.0
# Pairs B -> C are searched for trajectories predicted within this of one of their field nodes.
_BACK_PROJECTION_NODE_DISTANCE_M = 6_000.0


def _back_projections(step, outgoing_samples, outgoing_by_source, step_nodes, latest_step, current,
                      image_seconds, submit, validity):
    """Sightings on this image (B) of trajectories that are not on it but that a sampled pair A -> C
    (A before B, C after) will continue: the position x_B with x_B + d_BC(x_B) = x_C through the
    pair B -> C, x_C the A -> C endpoint. Fixed-point iteration from the position interpolated in time,
    accepted when two iterations agree. Yields (identity, source step A, x_B, link id, (selected
    matches, support radius, maximum residual): the worse of the two pairs)."""
    now = image_seconds[step]
    leaving = {target: spec for _source, target, spec in outgoing_by_source.get(step, ())}
    trees = {target: cKDTree(step_nodes[spec.pair_id]) for target, spec in leaving.items()
             if len(step_nodes.get(spec.pair_id, ()))}
    best: dict[str, tuple] = {}
    for pair_id, entry in outgoing_samples.items():
        source_step, target_step = entry[0], entry[1]
        if not (source_step < step < target_step) or target_step not in trees \
                or now - image_seconds[source_step] < _SAME_VISIT_SECONDS:
            continue
        ids, start, displacement, values = _resolved(entry)
        if not len(ids):
            continue
        fraction = (now - image_seconds[source_step]) / (image_seconds[target_step] - image_seconds[source_step])
        guess = start + displacement * fraction
        near, _ = trees[target_step].query(guess, distance_upper_bound=_BACK_PROJECTION_NODE_DISTANCE_M)
        for k in np.flatnonzero(np.isfinite(near)):
            identity = str(ids[k])
            if latest_step.get(identity) != source_step or identity in current:
                continue
            key = (target_step, pair_id)
            if identity not in best or key < best[identity][0]:
                best[identity] = (key, source_step, guess[k], start[k] + displacement[k],
                                  (values.selected_matches[k], values.support_radius_m[k], values.maximum_residual_m[k]))
    by_target: dict[int, list[str]] = {}
    for identity, item in best.items():
        by_target.setdefault(item[0][0], []).append(identity)
    for target_step in sorted(by_target):
        spec = leaving[target_step]
        chosen = sorted(by_target[target_step])
        end = np.vstack([best[identity][3] for identity in chosen])
        xy = np.vstack([best[identity][2] for identity in chosen])
        ok = np.ones(len(chosen), dtype=bool)
        previous = xy.copy()
        stats = None
        for _iteration in range(2):
            ids = tuple(identity for identity, keep in zip(chosen, ok) if keep)
            if not ids:
                break
            values = submit(spec.pair_id, ids, xy[ok], target_step).result()
            supported = np.isin(np.asarray(chosen), np.asarray(values.identities, dtype=object)) & ok
            index = np.searchsorted(np.asarray(values.identities, dtype=object), np.asarray(chosen, dtype=object)[supported])
            previous = xy.copy()
            xy[supported] = end[supported] - values.displacement_m[index]
            ok = supported
            stats = (values, index)
        if stats is None or not ok.any():
            continue
        ok &= np.hypot(*(xy - previous).T) < _BACK_PROJECTION_TOLERANCE_M
        if validity is not None and ok.any():
            ok[ok] = np.asarray(validity()(xy[ok]), dtype=bool)
        values, index = stats
        at = np.full(len(chosen), -1)
        at[np.isin(np.asarray(chosen), np.asarray(values.identities, dtype=object))] = index
        for k in np.flatnonzero(ok):
            identity = chosen[k]
            (_t, ac_pair_id), source_step, _guess, _end, (sel, rad, res) = best[identity]
            stats_bc = (values.selected_matches[at[k]], values.support_radius_m[at[k]], values.maximum_residual_m[at[k]])
            yield (identity, source_step, xy[k].copy(), f"{ac_pair_id}+{spec.pair_id}",
                   (float(min(sel, stats_bc[0])), float(max(rad, stats_bc[1])), float(max(res, stats_bc[2]))))


def _latest_only(values: PairSamples, source_step: int, latest_step: dict[str, int],
                 latest_source: dict[str, int], observed_steps, dead_end, image_seconds, now_seconds) -> PairSamples:
    """The samples that continue a trajectory from its latest observation or replace observations
    after the pair's source: the latest observation is less than an hour before now and was reached
    from the same source image, or it is a dead end (no pair continues it) and the source is an
    earlier observation of the trajectory."""
    if not values.identities:
        return values
    ids = values.identities
    latest = np.fromiter((latest_step.get(identity, -1) for identity in ids), dtype=np.int64, count=len(ids))
    keep = latest == source_step
    if not keep.all():
        # Only trajectories seen after the pair's source can be replaced from it.
        for k in np.flatnonzero(~keep & (latest > source_step)):
            identity = ids[k]
            if latest_source.get(identity) == source_step and \
                    now_seconds - image_seconds[latest[k]] < _SAME_VISIT_SECONDS:
                keep[k] = True
            elif source_step in observed_steps.get(identity, ()) and dead_end(identity):
                keep[k] = True
    if keep.all():
        return values
    return PairSamples(
        values.pair_id, tuple(np.asarray(ids, dtype=object)[keep]),
        values.displacement_m[keep], values.selected_matches[keep], values.support_radius_m[keep],
        values.maximum_residual_m[keep], values.product,
    )


def _withdraw(held, dropped, step: int, identity: str) -> None:
    """Mark a trajectory's observation (and the extension ending there) on a held image as replaced."""
    if not held or step < held[0][0]:
        raise RuntimeError(f"observation to replace was already written: {identity} on image {step}")
    dropped.setdefault(step, set()).add(identity)


def _batch(points, extensions, dropped=()) -> "TrajectoryBatch":
    if dropped:
        points = [point for point in points if point.trajectory_id not in dropped]
        extensions = [extension for extension in extensions if extension.trajectory_id not in dropped]
    return TrajectoryBatch(
        points=tuple(sorted(points, key=lambda point: point.trajectory_id)),
        extensions=tuple(sorted(extensions, key=lambda extension: (extension.trajectory_id, extension.pair_id))),
    )


def _exclude_occupied(candidates, occupancy, radius_m: float) -> np.ndarray:
    if not len(candidates) or not len(occupancy):
        return candidates
    distance, _ = cKDTree(occupancy).query(candidates, k=1)
    return candidates[distance > radius_m]


def _point(
    identity,
    image,
    state,
    basis,
    xy,
    source_pair_id,
    selected=None,
    radius=None,
    residual=None,
) -> TrajectoryPoint:
    return TrajectoryPoint(
        trajectory_id=identity,
        image_id=image.image_id,
        time_utc=image.time_utc,
        state=state,
        position_basis=basis,
        x_m=float(xy[0]),
        y_m=float(xy[1]),
        source_pair_id=source_pair_id,
        selected_matches=selected,
        support_radius_m=radius,
        maximum_residual_m=residual,
    )
