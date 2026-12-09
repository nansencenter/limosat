"""Compose immutable pair products into internal trajectory artifacts."""

from __future__ import annotations

import hashlib
import json
import multiprocessing
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from .catalog import load_catalogue
from .config import RunConfig
from .field import field_edge, refield
from .imagery import pass_pixel_validity_factory
from .surface import seed_filter_factory, surface_gate, surface_validity_factory
from .pair_products import PAIR_PRODUCT_SCHEMA_VERSION, PairProductStore
from .planning import run_plan
from .qc import QC_PROTOCOL_ID, ExtensionQCConfig, ScoredExtension, score_extensions
from .store import file_sha256
from .trajectory import PairSpec, TrajectoryPoint, _Done, compose_batches, sample_edge


COMPOSITION_SCHEMA_VERSION = 1
TRAJECTORY_POINT_SCHEMA_VERSION = 1
TRAJECTORY_EXTENSION_SCHEMA_VERSION = 1
TARGET_PIXEL_VALIDITY_POLICY = "same_pass_raster_bounds_and_band2_lt2"


def compose_primary(
    config: RunConfig,
    destination: str | Path,
    *,
    qc_config: ExtensionQCConfig | None = None,
) -> dict:
    """Write primary trajectory points and extensions without modifying SQLite."""
    output = Path(destination)
    output.mkdir(parents=True, exist_ok=True)
    points_path = output / "trajectory-points-v1.parquet"
    extensions_path = output / "trajectory-extensions-qc-v1.parquet"
    manifest_path = output / "composition-manifest-v1.json"
    for path in (points_path, extensions_path, manifest_path):
        if path.exists():
            raise FileExistsError(path)

    # One physical bound: the matcher's maximum speed (43.2 km/day in production). Matching
    # already discards faster matches, so this only catches interpolation or fallback outliers
    # (none in 1-8 Mar 2020); the former second limit of 60 km/day never applied.
    speed = config.matcher.maximum_speed_m_per_day
    qc = qc_config or ExtensionQCConfig(configured_speed_m_per_day=speed, hard_speed_m_per_day=speed)
    catalogue = load_catalogue(config.catalogue, config.analysis_epsg)
    plan = run_plan(config, catalogue)
    primary = tuple(item for item in plan.pairs if item.selection == "primary")
    # A shared store may hold other runs' pairs too; every planned pair must load
    # (a missing one raises when it is sampled), extra ones are ignored.
    products = PairProductStore(config)
    images = catalogue.chronological()
    by_pair_id = {item.pair.pair_id: item for item in primary}
    specs = [
        PairSpec(item.pair.pair_id, item.pair.source.image_id, item.pair.target.image_id,
                 item.pair.source.time_utc)
        for item in primary
    ]
    validity_factory = surface_validity_factory(
        pass_pixel_validity_factory(images, config.analysis_epsg, config.matcher.scene_mask_invalid_from),
        surface_gate(config),
    )
    digests: dict[str, tuple[str, str, str]] = {}
    workers = _compose_workers()
    # Workers are started with forkserver, not fork: composition runs threads (target
    # validity), and forking a threaded process can deadlock.
    executor = _RecyclingPool(workers, config) if workers > 1 else None
    if executor is None:
        _start_worker(config, products)

    def submit(pair_id, identities, queries, target_step):
        pair = by_pair_id[pair_id].pair
        if executor is None:
            return _Done(_sample_pair(pair, identities, queries))
        return executor.submit(_sample_pair, pair, identities, queries)

    # Seed candidates are the nodes of each pair's re-estimated field, needed when its source image
    # is composed. Re-estimating reads and checks the product, so the workers do it ahead, in the
    # order the sources come.
    node_order = [item.pair.pair_id for item in sorted(primary, key=lambda item: (item.pair.source.time_utc,
                                                                                   item.pair.pair_id))]
    node_rank = {pair_id: rank for rank, pair_id in enumerate(node_order)}
    node_futures: dict[str, object] = {}
    node_ahead = [0]

    def nodes(pair_id):
        if executor is None:
            return _pair_nodes(by_pair_id[pair_id].pair)
        until = min(len(node_order), node_rank[pair_id] + 1 + _NODES_AHEAD_PER_WORKER * workers)
        for ahead in node_order[node_ahead[0]:until]:
            node_futures[ahead] = executor.submit(_pair_nodes, by_pair_id[ahead].pair)
        node_ahead[0] = max(node_ahead[0], until)
        return node_futures.pop(pair_id).result()

    point_schema = _point_schema(pa, config)
    extension_schema = _extension_schema(pa, config, qc)
    points_temporary = _temporary(points_path)
    extensions_temporary = _temporary(extensions_path)
    point_writer = pq.ParquetWriter(points_temporary, point_schema, compression="zstd")
    extension_writer = pq.ParquetWriter(
        extensions_temporary, extension_schema, compression="zstd"
    )
    point_count = 0
    extension_count = 0
    point_states: Counter[str] = Counter()
    qc_statuses: Counter[str] = Counter()
    try:
        for batch in compose_batches(
            specs,
            images,
            config.trajectories,
            nodes=nodes,
            submit=_recording(submit, digests),
            target_validity_factory=validity_factory,
            seed_filter_factory=seed_filter_factory(surface_gate(config)),
        ):
            if batch.points:
                point_writer.write_table(
                    pa.Table.from_pylist(
                        [_point_row(point) for point in batch.points],
                        schema=point_schema,
                    )
                )
                point_count += len(batch.points)
                point_states.update(point.state for point in batch.points)
            scored = score_extensions(batch.extensions, qc)
            if scored:
                extension_writer.write_table(
                    pa.Table.from_pylist(
                        [_extension_row(value) for value in scored],
                        schema=extension_schema,
                    )
                )
                extension_count += len(scored)
                qc_statuses.update(value.qc_status for value in scored)
        point_writer.close()
        point_writer = None
        extension_writer.close()
        extension_writer = None
        os.replace(points_temporary, points_path)
        os.replace(extensions_temporary, extensions_path)
    finally:
        if executor is not None:
            executor.shutdown(wait=False, cancel_futures=True)
        _COMPOSE.clear()
        if point_writer is not None:
            point_writer.close()
        if extension_writer is not None:
            extension_writer.close()
        points_temporary.unlink(missing_ok=True)
        extensions_temporary.unlink(missing_ok=True)

    missing = [item.pair.pair_id for item in primary if item.pair.pair_id not in digests]
    if missing:
        raise RuntimeError(f"primary pair products were never sampled: {missing[:3]}")
    producer_hashes = {digests[item.pair.pair_id][2] for item in primary}
    product_set = hashlib.sha256()
    for item in primary:
        sha256, content_sha256, _producer = digests[item.pair.pair_id]
        product_set.update(item.pair.pair_id.encode("utf-8"))
        product_set.update(sha256.encode("ascii"))
        product_set.update(content_sha256.encode("ascii"))
    manifest = {
        "composition_schema_version": COMPOSITION_SCHEMA_VERSION,
        "trajectory_point_schema_version": TRAJECTORY_POINT_SCHEMA_VERSION,
        "trajectory_extension_schema_version": TRAJECTORY_EXTENSION_SCHEMA_VERSION,
        "qc_protocol_id": QC_PROTOCOL_ID,
        "target_pixel_validity": TARGET_PIXEL_VALIDITY_POLICY,
        # Gaps are implied by primary pairs, not stored (see iter_global_trajectory_batches).
        "gap_rows": "derived",
        "run_id": config.run_id,
        "config_sha256": config.sha256,
        "producer_implementation_sha256": (
            next(iter(producer_hashes)) if len(producer_hashes) == 1 else None
        ),
        "producer_implementation_sha256s": sorted(producer_hashes),
        "matching_sha256": products.matching_sha256,
        "consumer_implementation_note": (
            "consumer code may differ; every pair-product checksum was verified"
        ),
        "pair_product_schema_version": PAIR_PRODUCT_SCHEMA_VERSION,
        "primary_pair_products": len(primary),
        "pair_product_set_sha256": product_set.hexdigest(),
        "qc": asdict(qc),
        "qc_policy": {
            "hard_speed": "reject",
            "configured_speed": "review",
            "nearest_neighbour": "review_only",
            "neighbour_scope": "exact image pair, leave one out",
        },
        "counts": {
            "trajectory_points": point_count,
            "trajectory_point_states": dict(sorted(point_states.items())),
            "trajectory_extensions": extension_count,
            "extension_qc_status": dict(sorted(qc_statuses.items())),
        },
        "products": {
            "trajectory_points": _file_record(points_path),
            "trajectory_extensions": _file_record(extensions_path),
        },
    }
    temporary_manifest = _temporary(manifest_path)
    temporary_manifest.write_text(
        json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary_manifest, manifest_path)
    return {
        "manifest": str(manifest_path),
        "trajectory_points": str(points_path),
        "trajectory_extensions": str(extensions_path),
        "counts": manifest["counts"],
        # Missing AMSR2 ASI days replaced by a nearby day (also logged as warnings).
        "asi_substituted_days": _asi_substituted_days(config),
    }


def _asi_substituted_days(config: RunConfig) -> dict[str, int]:
    gate = surface_gate(config)
    concentration = None if gate is None else gate.concentration
    return {} if concentration is None else dict(concentration.substituted_days)


class _RecyclingPool:
    """A forkserver process pool replaced by a fresh one every ``tasks_per_worker`` tasks per
    worker, because a worker's freed memory is not returned to the system. The replaced pool
    finishes the tasks it already has and then exits. (ProcessPoolExecutor's own
    max_tasks_per_child can leave the pool with no workers and the caller waiting forever:
    seen on Olivia in November 2026, a 1-14 July 2020 composition hung for hours with every
    worker gone.)"""

    def __init__(self, workers: int, config: RunConfig, tasks_per_worker: int = 200):
        self._workers = workers
        self._config = config
        self._limit = workers * tasks_per_worker
        self._pool = self._new()
        self._submitted = 0

    def _new(self) -> ProcessPoolExecutor:
        return ProcessPoolExecutor(
            self._workers, mp_context=multiprocessing.get_context("forkserver"),
            initializer=_start_worker, initargs=(self._config,),
        )

    def submit(self, *arguments):
        if self._submitted >= self._limit:
            self._pool.shutdown(wait=False)
            self._pool = self._new()
            self._submitted = 0
        self._submitted += 1
        return self._pool.submit(*arguments)

    def shutdown(self, wait: bool = True, cancel_futures: bool = False) -> None:
        self._pool.shutdown(wait=wait, cancel_futures=cancel_futures)


# Composition state of a sampling worker (set by _start_worker).
_COMPOSE: dict = {}


def _compose_workers() -> int:
    """Sampling processes: LIMOSAT_COMPOSE_WORKERS, else the CPUs this process may use."""
    value = os.environ.get("LIMOSAT_COMPOSE_WORKERS")
    if value:
        return max(1, int(value))
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except AttributeError:  # pragma: no cover - macOS
        return max(1, os.cpu_count() or 1)


def _start_worker(config: RunConfig, products: PairProductStore | None = None) -> None:
    global _COMPOSE
    _COMPOSE = {"config": config, "products": products or PairProductStore(config)}


def _sample_pair(pair, identities, queries):
    """Load and verify one pair product, sample it at its source positions and return
    the samples with the product's checksums (target validity is applied by the caller)."""
    state = _COMPOSE
    config = state["config"]
    product = state["products"].load(pair)
    if product is None:
        raise RuntimeError(f"primary pair product is missing: {pair.pair_id}")
    field = refield(product.result.field, product.result.matches, config.field)
    edge = field_edge(field, product.result.matches)
    samples = sample_edge(edge, identities, queries, config.field)
    return replace(samples, product=(product.sha256, product.content_sha256,
                                     product.producer_implementation_sha256))


# How many pairs per worker to re-estimate ahead for seed candidates.
_NODES_AHEAD_PER_WORKER = 2


def _pair_nodes(pair):
    """The available nodes of a pair's re-estimated field (seed candidates)."""
    config = _COMPOSE["config"]
    product = _COMPOSE["products"].load(pair)
    if product is None:
        raise RuntimeError(f"primary pair product is missing: {pair.pair_id}")
    field = refield(product.result.field, product.result.matches, config.field)
    return field.source_xy_m[field.available]


def _recording(submit, digests):
    """Wrap ``submit`` so each result's product checksums are kept for the manifest."""
    class _Recorded:
        def __init__(self, future, pair_id):
            self.future, self.pair_id = future, pair_id

        def result(self):
            value = self.future.result()
            digests[self.pair_id] = value.product
            return value

    return lambda pair_id, *args: _Recorded(submit(pair_id, *args), pair_id)


def _point_row(point: TrajectoryPoint) -> dict:
    return {
        "trajectory_id": point.trajectory_id,
        "image_id": point.image_id,
        "time_utc": point.time_utc,
        "state": point.state,
        "position_basis": point.position_basis,
        "x_m": point.x_m,
        "y_m": point.y_m,
        "source_pair_id": point.source_pair_id,
        "selected_matches": point.selected_matches,
        "support_radius_m": point.support_radius_m,
        "maximum_residual_m": point.maximum_residual_m,
    }


def _extension_row(value: ScoredExtension) -> dict:
    extension = value.extension
    return {
        "trajectory_id": extension.trajectory_id,
        "pair_id": extension.pair_id,
        "pair_kind": "primary",
        "source_image_id": extension.source_image_id,
        "target_image_id": extension.target_image_id,
        "start_time_utc": extension.start_time_utc,
        "end_time_utc": extension.end_time_utc,
        "elapsed_seconds": value.elapsed_seconds,
        "x0_m": extension.x0_m,
        "y0_m": extension.y0_m,
        "x1_m": extension.x1_m,
        "y1_m": extension.y1_m,
        "dx_m": value.dx_m,
        "dy_m": value.dy_m,
        "distance_m": value.distance_m,
        "speed_m_per_day": value.speed_m_per_day,
        "target_state": extension.target_state,
        "target_position_basis": extension.target_position_basis,
        "selected_matches": extension.selected_matches,
        "support_radius_m": extension.support_radius_m,
        "maximum_residual_m": extension.maximum_residual_m,
        "local_neighbour_count": value.local_neighbour_count,
        "local_support_radius_m": value.local_support_radius_m,
        "local_median_dx_m": value.local_median_dx_m,
        "local_median_dy_m": value.local_median_dy_m,
        "local_residual_m": value.local_residual_m,
        "local_robust_z": value.local_robust_z,
        "exceeds_configured_speed": value.exceeds_configured_speed,
        "hard_speed_reject": value.hard_speed_reject,
        "local_neighbour_review": value.local_neighbour_review,
        "qc_status": value.qc_status,
        "qc_reasons": value.qc_reasons,
        "accepted": not value.hard_speed_reject,
    }


def _point_schema(
    pa, config: RunConfig, name: str = "trajectory_points_v1"
):
    return pa.schema(
        [
            ("trajectory_id", pa.string()),
            ("image_id", pa.string()),
            ("time_utc", pa.timestamp("us", tz="UTC")),
            ("state", pa.string()),
            ("position_basis", pa.string()),
            ("x_m", pa.float64()),
            ("y_m", pa.float64()),
            ("source_pair_id", pa.string()),
            ("selected_matches", pa.float64()),
            ("support_radius_m", pa.float64()),
            ("maximum_residual_m", pa.float64()),
        ],
        metadata=_metadata(
            name,
            config,
            {},
        ),
    )


def _extension_schema(
    pa,
    config: RunConfig,
    qc: ExtensionQCConfig,
    name: str = "trajectory_extensions_qc_v1",
):
    fields = [
        ("trajectory_id", pa.string()),
        ("pair_id", pa.string()),
        ("pair_kind", pa.string()),
        ("source_image_id", pa.string()),
        ("target_image_id", pa.string()),
        ("start_time_utc", pa.timestamp("us", tz="UTC")),
        ("end_time_utc", pa.timestamp("us", tz="UTC")),
        ("elapsed_seconds", pa.float64()),
        ("x0_m", pa.float64()),
        ("y0_m", pa.float64()),
        ("x1_m", pa.float64()),
        ("y1_m", pa.float64()),
        ("dx_m", pa.float64()),
        ("dy_m", pa.float64()),
        ("distance_m", pa.float64()),
        ("speed_m_per_day", pa.float64()),
        ("target_state", pa.string()),
        ("target_position_basis", pa.string()),
        ("selected_matches", pa.float64()),
        ("support_radius_m", pa.float64()),
        ("maximum_residual_m", pa.float64()),
        ("local_neighbour_count", pa.int32()),
        ("local_support_radius_m", pa.float64()),
        ("local_median_dx_m", pa.float64()),
        ("local_median_dy_m", pa.float64()),
        ("local_residual_m", pa.float64()),
        ("local_robust_z", pa.float64()),
        ("exceeds_configured_speed", pa.bool_()),
        ("hard_speed_reject", pa.bool_()),
        ("local_neighbour_review", pa.bool_()),
        ("qc_status", pa.string()),
        ("qc_reasons", pa.string()),
        ("accepted", pa.bool_()),
    ]
    return pa.schema(
        fields,
        metadata=_metadata(
            name,
            config,
            {
                "limosat.qc_protocol": QC_PROTOCOL_ID,
                "limosat.qc_config": json.dumps(
                    asdict(qc), sort_keys=True, separators=(",", ":")
                ),
            },
        ),
    )


def _metadata(
    name: str,
    config: RunConfig,
    extra: dict[str, str],
) -> dict[bytes, bytes]:
    values = {
        "limosat.schema": name,
        "limosat.run_id": config.run_id,
        "limosat.config_sha256": config.sha256,
        "limosat.crs": "EPSG:3413",
        "limosat.coordinate_units": "metres",
        "limosat.time_zone": "UTC",
        **extra,
    }
    return {key.encode(): value.encode() for key, value in values.items()}


def _temporary(path: Path) -> Path:
    return path.with_name(f".{path.name}.writing.{os.getpid()}")


def _file_record(path: Path) -> dict[str, str | int]:
    return {
        "path": str(path),
        "size_bytes": path.stat().st_size,
        "sha256": file_sha256(path),
    }
