"""Global observed Lagrangian identities composed from completed pair fields."""

from __future__ import annotations

import hashlib
import math
from bisect import bisect_left, bisect_right
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from collections.abc import Callable, Generator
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
    samples: Sequence[tuple[int, datetime, PairSamples]],
    excluded: set[str] | frozenset[str] = frozenset(),
) -> dict[str, _Continuation]:
    """The best supported continuation per track over the incoming pairs: most recent source,
    then most matches, smallest residual, smallest support radius, then the lexicographically
    smaller pair ID."""
    used = [item for item in samples if item[2].identities]
    if not used:
        return {}
    identities = np.concatenate([np.asarray(values.identities, dtype=object) for _s, _t, values in used])
    which = np.concatenate([np.full(len(values.identities), k) for k, (_s, _t, values) in enumerate(used)])
    row = np.concatenate([np.arange(len(values.identities)) for _s, _t, values in used])
    time_key = np.array([item[1].timestamp() for item in used])[which]
    # Ranked so that the lexicographically smaller pair ID wins.
    pair_rank = {pair_id: -order for order, pair_id in enumerate(sorted({values.pair_id for _s, _t, values in used}))}
    pair_key = np.array([pair_rank[values.pair_id] for _s, _t, values in used])[which]
    selected = np.concatenate([values.selected_matches for _s, _t, values in used])
    residual = np.concatenate([values.maximum_residual_m for _s, _t, values in used])
    radius = np.concatenate([values.support_radius_m for _s, _t, values in used])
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
        source_step, source_time, values = used[which[index]]
        k = row[index]
        chosen[identity] = _Continuation(
            source_step, values.pair_id, source_time,
            values.displacement_m[k],
            float(values.selected_matches[k]),
            float(values.support_radius_m[k]),
            float(values.maximum_residual_m[k]),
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
    hold_seconds: float | None = None,
    carried: "CarriedState | None" = None,
    until: datetime | None = None,
) -> Generator[TrajectoryBatch, None, "CarriedState | None"]:
    """Compose in-memory pair fields (see ``compose_batches``), sampling each pair in this
    process as soon as its source image is complete. ``hold_seconds`` defaults to the longest
    pair (at least an hour)."""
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
    if hold_seconds is None:
        times = {image.image_id: image.time_utc for image in images}
        hold_seconds = max([_SAME_VISIT_SECONDS] + [
            (times[spec.target_image_id] - times[spec.source_image_id]).total_seconds() for spec in specs])
    return (yield from compose_batches(specs, images, trajectory_config, nodes=nodes, submit=submit,
                                       hold_seconds=hold_seconds, carried=carried, until=until,
                                       target_validity_factory=target_validity_factory,
                                       seed_filter_factory=seed_filter_factory))


class _Done:
    """A completed result with the ``Future.result()`` interface."""

    def __init__(self, value):
        self._value = value

    def result(self):
        return self._value


@dataclass(frozen=True)
class CarriedPair:
    """A pair whose source image is composed and whose target is not: the identities and positions
    it was sampled at (every trajectory on its source image) and its samples."""

    spec: PairSpec
    target_image_id: str
    identities: tuple[str, ...]
    queries: np.ndarray
    samples: PairSamples


@dataclass(frozen=True)
class CarriedState:
    """What composition carries past ``until`` (every image before it is composed), so that it
    continues exactly as one pass would.

    ``pairs``: the pairs from composed images to later ones; the positions on their source images
    are their sample positions. ``trajectories``: every trajectory a carried pair can still continue,
    with its latest image, the image that observation was reached from and the images it is observed
    on within ``hold_seconds``; no other trajectory can continue. ``held``: the rows of the last
    images, per image, which a later observation may still replace; ``dropped``: the trajectories
    whose row on a held image is already replaced."""

    until: datetime
    hold_seconds: float
    pairs: tuple[CarriedPair, ...]
    trajectories: dict[str, tuple[str, str | None, tuple[str, ...]]]
    held: tuple[tuple[str, tuple[TrajectoryPoint, ...], tuple[TrajectoryExtension, ...]], ...]
    dropped: dict[str, frozenset[str]]

    def image_ids(self) -> set[str]:
        """Every image the state refers to."""
        ids = {image_id for image_id, _points, _extensions in self.held} | set(self.dropped)
        for pair in self.pairs:
            ids.update((pair.spec.source_image_id, pair.target_image_id))
        for latest, source, observed in self.trajectories.values():
            ids.add(latest)
            ids.update(observed)
            if source is not None:
                ids.add(source)
        return ids


def compose_batches(
    pairs: Sequence[PairSpec],
    images: Sequence[ImageRecord],
    trajectory_config: TrajectoryConfig,
    *,
    nodes: Callable[[str], np.ndarray],
    submit: Callable[[str, tuple[str, ...], np.ndarray, int], object],
    hold_seconds: float,
    carried: CarriedState | None = None,
    until: datetime | None = None,
    target_validity_factory: TargetValidityFactory | None = None,
    seed_filter_factory: SeedFilterFactory | None = None,
) -> Generator[TrajectoryBatch, None, CarriedState | None]:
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

    Composition goes in chunks: it starts from ``carried`` (the state the previous chunk returned,
    or nothing) and composes the images from ``carried.until`` to before ``until``. With ``until``
    it returns the state to continue from, which keeps the rows that may still change; without, it
    composes to the last image and yields every row. ``images`` must list every image the state
    and ``pairs`` refer to; ``pairs`` are the pairs leaving the images composed here. Rows are held
    ``hold_seconds`` (at least the longest pair) before they are yielded, since a later observation
    can replace them. Trajectories no pair can continue any more are forgotten, so memory follows
    the trajectories alive, not all those ever made.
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
    if carried is not None and carried.hold_seconds != hold_seconds:
        raise ValueError(f"the carried state holds rows {carried.hold_seconds} s, not {hold_seconds} s")
    if carried is not None and until is not None and until <= carried.until:
        raise ValueError("a chunk must end after it starts")
    image_times = [image.time_utc for image in ordered_images]
    first = 0 if carried is None else bisect_left(image_times, carried.until)
    end = len(ordered_images) if until is None else bisect_left(image_times, until)
    image_seconds = np.array([image.time_utc.timestamp() for image in ordered_images])

    def step_of(image_id: str) -> int:
        if image_id not in image_index:
            raise ValueError(f"image {image_id} of the carried state is not listed")
        return image_index[image_id]

    indexed: list[tuple[int, int, PairSpec]] = []
    for spec in pairs:
        source = image_index.get(spec.source_image_id)
        target = image_index.get(spec.target_image_id)
        if source is None or target is None or source >= target:
            raise ValueError("every pair field must point forward between listed images")
        if not first <= source < end:
            raise ValueError(f"pair {spec.pair_id} does not leave an image composed here")
        indexed.append((source, target, spec))
    for pair in carried.pairs if carried is not None else ():
        indexed.append((step_of(pair.spec.source_image_id), step_of(pair.target_image_id), pair.spec))
    for source, target, spec in indexed:
        if (image_times[target] - image_times[source]).total_seconds() > hold_seconds:
            raise ValueError(f"pair {spec.pair_id} is longer than rows are held ({hold_seconds} s)")
    indexed.sort(key=lambda item: (item[1], item[0], item[2].pair_id))
    incoming_by_target: dict[int, list[tuple[int, int, PairSpec]]] = {}
    outgoing_by_source: dict[int, list[tuple[int, int, PairSpec]]] = {}
    for item in indexed:
        incoming_by_target.setdefault(item[1], []).append(item)
        outgoing_by_source.setdefault(item[0], []).append(item)

    positions: list[dict[str, np.ndarray]] = [dict() for _ in ordered_images]
    pending: dict[str, object] = {}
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
    # How many pairs not yet composed were sampled at each trajectory: at zero no pair can continue
    # it any more, and it is forgotten.
    alive: Counter[str] = Counter()
    if carried is not None:
        for pair in carried.pairs:
            source, target = step_of(pair.spec.source_image_id), step_of(pair.target_image_id)
            positions[source].update(zip(pair.identities, pair.queries))
            pending[pair.spec.pair_id] = _Done(pair.samples)
            outgoing_samples[pair.spec.pair_id] = [source, target, pair.identities, pair.queries,
                                                   pending[pair.spec.pair_id]]
            alive.update(pair.identities)
        for identity, (latest, source, observed) in carried.trajectories.items():
            latest_step[identity] = step_of(latest)
            if source is not None:
                latest_source[identity] = step_of(source)
            observed_steps[identity] = [step_of(image_id) for image_id in observed]
        for image_id, held_points, held_extensions in carried.held:
            held.append((step_of(image_id), list(held_points), list(held_extensions)))
        dropped = {step_of(image_id): set(values) for image_id, values in carried.dropped.items()}
    last_use: dict[int, int] = {}
    for source, target, _spec in indexed:
        last_use[source] = max(last_use.get(source, target), target)
    # Each source image's positions are cleared once its last outgoing pair's target is done.
    sources_done: dict[int, list[int]] = {}
    for source, target in last_use.items():
        sources_done.setdefault(target, []).append(source)

    # Target validity reads the target scene's rasters: build it ahead on threads.
    validity_pool = ThreadPoolExecutor(4) if target_validity_factory is not None else None
    validity_ahead: dict[int, object] = {}
    validity_targets = sorted(target for target in incoming_by_target if target < end)

    for step in range(first, end):
        image = ordered_images[step]
        points: list[TrajectoryPoint] = []
        extensions: list[TrajectoryExtension] = []
        if validity_pool is not None:
            start = bisect_right(validity_targets, step - 1)
            for ahead in validity_targets[start:start + _VALIDITY_LOOKAHEAD]:
                if ahead not in validity_ahead:
                    validity_ahead[ahead] = validity_pool.submit(target_validity_factory, ordered_images[ahead])
        if step:
            samples = [
                (source_step, spec.source_time_utc, pending.pop(spec.pair_id).result())
                for source_step, _target_step, spec in incoming_by_target.get(step, ())
            ]
            # One path per trajectory: continue from the latest observation (or replace it).
            dead_end = _DeadEnds(outgoing_by_source, outgoing_samples, latest_step, step)
            samples = [
                (source_step, source_time,
                 _latest_only(values, source_step, latest_step, latest_source, observed_steps, dead_end,
                              image_seconds, image_seconds[step]))
                for source_step, source_time, values in samples
            ]
            ahead = validity_ahead.pop(step, None)
            if target_validity_factory is not None and any(values.identities for _s, _t, values in samples):
                target_validity = ahead.result() if ahead is not None else target_validity_factory(image)
                samples = [
                    (source_step, source_time,
                     _valid_targets(values, positions[source_step], target_validity))
                    for source_step, source_time, values in samples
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
                        start_time_utc=source_image.time_at(source_xy),
                        end_time_utc=image.time_at(xy),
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

        candidates = _outgoing_points(outgoing_by_source.get(step, ()), nodes)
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
        # Identities hash the seed image, so only seeds on this image can share one (positions
        # within half a millimetre).
        seeded: set[str] = set()
        for xy in _exclude_occupied(
            candidates,
            occupancy,
            trajectory_config.new_point_exclusion_radius_m,
        ):
            identity = trajectory_id(image.image_id, xy)
            if identity in seeded:
                continue
            seeded.add(identity)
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
                alive.update(identities_here)
        held.append((step, points, extensions))
        # Hold an image's rows until a later observation can no longer replace them.
        while held and (image.time_utc - ordered_images[held[0][0]].time_utc).total_seconds() > hold_seconds:
            held_step, held_points, held_extensions = held.popleft()
            yield _batch(held_points, held_extensions, dropped.pop(held_step, ()))

        # Forget the trajectories no pair can continue any more.
        ended = list(positions[step])
        for _source_step, _target_step, spec in incoming_by_target.get(step, ()):
            entry = outgoing_samples.pop(spec.pair_id, None)
            if entry is not None:
                ended.extend(entry[2])
                for identity in entry[2]:
                    alive[identity] -= 1
        for identity in ended:
            if alive.get(identity, 0) <= 0:
                alive.pop(identity, None)
                latest_step.pop(identity, None)
                latest_source.pop(identity, None)
                observed_steps.pop(identity, None)
        for source_step in sources_done.pop(step, ()):
            positions[source_step].clear()
        if step not in last_use:
            positions[step].clear()
    if validity_pool is not None:
        validity_pool.shutdown(wait=False, cancel_futures=True)
    if until is None:
        while held:
            held_step, held_points, held_extensions = held.popleft()
            yield _batch(held_points, held_extensions, dropped.pop(held_step, ()))
        return None
    key = image_keys.__getitem__
    specs = {spec.pair_id: spec for _source, _target, spec in indexed}
    carried_pairs = [
        CarriedPair(specs[pair_id], key(target), tuple(identities), queries, pending[pair_id].result())
        for pair_id, (_source, target, identities, queries, _samples) in outgoing_samples.items()
    ]
    if set(latest_step) != set(alive):
        raise RuntimeError("composition state lost track of the trajectories alive")
    return CarriedState(
        until=until,
        hold_seconds=hold_seconds,
        pairs=tuple(sorted(carried_pairs, key=lambda pair: pair.spec.pair_id)),
        trajectories={
            identity: (key(latest_step[identity]),
                       key(latest_source[identity]) if identity in latest_source else None,
                       tuple(key(k) for k in observed_steps.get(identity, ())))
            for identity in sorted(latest_step)
        },
        held=tuple((key(held_step), tuple(held_points), tuple(held_extensions))
                   for held_step, held_points, held_extensions in held),
        dropped={key(held_step): frozenset(values) for held_step, values in dropped.items()},
    )


def trajectory_id(seed_image_id: str, xy_m: np.ndarray) -> str:
    """The identifier of a trajectory: 20 hexadecimal digits (80 bits) of a hash of its seed image and millimetre-rounded position.

    It depends on nothing else (no counters), so the same seed has the same identifier in every run and every published file."""
    xy = np.asarray(xy_m, dtype=np.float64)
    encoded = f"{seed_image_id}|{xy[0]:.3f}|{xy[1]:.3f}".encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:20]


def _utc(value: datetime, name: str) -> datetime:
    if value.tzinfo is timezone.utc:
        return value
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{name} must be timezone-aware")
    return value.astimezone(timezone.utc)


def _outgoing_points(outgoing, nodes) -> np.ndarray:
    values = [nodes(spec.pair_id) for _source, _target, spec in outgoing]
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
        ids, start, displacement = _resolved(entry)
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
    """An outgoing-pair entry's supported samples: (identities, start positions, displacements)."""
    if not isinstance(entry[4], tuple):
        _source, _target, identities, queries, future = entry
        values = future.result()
        index = np.searchsorted(np.asarray(identities), np.asarray(values.identities)) \
            if values.identities else np.empty(0, dtype=int)
        entry[4] = (np.asarray(values.identities), queries[index] if len(index) else np.empty((0, 2)),
                    values.displacement_m)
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
        time_utc=image.time_at(xy),
        state=state,
        position_basis=basis,
        x_m=float(xy[0]),
        y_m=float(xy[1]),
        source_pair_id=source_pair_id,
        selected_matches=selected,
        support_radius_m=radius,
        maximum_residual_m=residual,
    )
