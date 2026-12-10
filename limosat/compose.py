"""Compose immutable pair products into internal trajectory artifacts."""

from __future__ import annotations

import hashlib
import json
import multiprocessing
import os
import resource
import pickle
import shutil
import sys
import tempfile
import time
from bisect import bisect_left, bisect_right
from collections import Counter
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from .catalog import ImageCatalogue, load_catalogue
from .checkpoint import read_checkpoint, write_checkpoint
from .config import RunConfig
from .field import field_edge, refield
from .imagery import pass_pixel_validity_factory
from .inputs import check_inputs
from .surface import seed_filter_factory, surface_gate, surface_validity_factory
from .pair_products import PAIR_PRODUCT_SCHEMA_VERSION, PairProductStore
from .planning import run_plan
from .qc import QC_PROTOCOL_ID, ExtensionQCConfig, ScoredExtension, score_extensions
from .store import file_sha256
from .trajectory import (
    _SAME_VISIT_SECONDS, CarriedState, PairSpec, TrajectoryPoint, _Done, compose_batches, sample_edge,
)


COMPOSITION_SCHEMA_VERSION = 1
TRAJECTORY_POINT_SCHEMA_VERSION = 1
TRAJECTORY_EXTENSION_SCHEMA_VERSION = 1


def compose_primary(
    config: RunConfig,
    destination: str | Path,
    *,
    until: Sequence[datetime] = (),
    qc_config: ExtensionQCConfig | None = None,
) -> dict:
    """Compose the primary trajectories of the catalogue in chunks, without modifying SQLite.

    Each chunk goes to ``destination/chunks/<label>/``: points, extensions and, unless it is the last,
    the checkpoint the next chunk starts from; its manifest is written last and the folder is put in
    place in one rename, so a chunk is either complete or absent. Composition resumes from the last
    complete chunk: with ``until`` it composes a chunk to each of those times not yet reached and stops
    there; without, it composes the rest of the catalogue as the last chunk. Concatenated in order,
    the chunks' tables equal those of one pass, row for row. A checkpoint made with other composition
    settings, code, pair products or catalogue is refused.
    """
    output = Path(destination)
    (output / CHUNKS).mkdir(parents=True, exist_ok=True)
    for partial in (output / CHUNKS).glob(".*.partial"):
        shutil.rmtree(partial)          # left by a killed run: never used
    speed = config.matcher.maximum_speed_m_per_day
    qc = qc_config or ExtensionQCConfig(configured_speed_m_per_day=speed, hard_speed_m_per_day=speed)
    catalogue = load_catalogue(config.catalogue, config.analysis_epsg)
    images = catalogue.chronological()
    # Rows are held for the longest pair planning allows, whatever the chunk's own longest pair, so
    # that every chunk holds them alike (see compose_batches).
    hold_seconds = max(_SAME_VISIT_SECONDS, config.routing.candidate_maximum_elapsed_hours * 3_600.0)
    products = PairProductStore(config)
    fingerprint = {
        "composition_settings_sha256": composition_settings_sha256(config),
        "composition_code_sha256": composition_code_sha256(),
        "matching_sha256": products.matching_sha256,
        "hold_seconds": hold_seconds,
    }
    chunks = completed_chunks(output)
    previous = chunks[-1] if chunks else None
    if previous is not None and previous[1]["chunk"]["until_utc"] is None:
        raise FileExistsError(f"the composition in {output} is complete (last chunk {previous[0].name})")
    carried = None
    if previous is not None:
        carried = _resume(previous, fingerprint, images)
    start = None if carried is None else carried.until
    ends = sorted({_utc(value) for value in until if start is None or _utc(value) > start})
    if until and not ends:
        return {"chunks": [], "resumed_from": previous[0].name, "note": "every chunk is already composed"}
    results = []
    for end in (ends or [None]):
        result, carried, previous = _compose_chunk(
            config, output, images, products, qc, fingerprint, carried, end, previous)
        results.append(result)
        print(json.dumps(result, sort_keys=True), flush=True)
    return {
        "composition": str(output),
        "chunks": results,
        # Missing AMSR2 ASI days replaced by a nearby day (also logged as warnings).
        "asi_substituted_days": _asi_substituted_days(config),
    }


CHUNKS = "chunks"
CHECKPOINT = "checkpoint"
POINTS_FILE = "trajectory-points-v1.parquet"
EXTENSIONS_FILE = "trajectory-extensions-qc-v1.parquet"
MANIFEST_FILE = "composition-manifest-v1.json"
FINAL_LABEL = "end"


def completed_chunks(output: Path) -> list[tuple[Path, dict]]:
    """The complete chunks of a composition in order, with their manifests; checks that each starts
    where the one before ended and names its manifest."""
    chunks = []
    for directory in sorted((Path(output) / CHUNKS).glob("[!.]*")):
        manifest_path = directory / MANIFEST_FILE
        if not manifest_path.is_file():
            raise ValueError(f"chunk folder without manifest (not written by compose): {directory}")
        chunks.append((directory, json.loads(manifest_path.read_text(encoding="utf-8"))))
    previous_sha256, previous_until = None, None
    for directory, manifest in chunks:
        chunk = manifest["chunk"]
        if chunk["previous_manifest_sha256"] != previous_sha256 or chunk["start_utc"] != previous_until:
            raise ValueError(f"chunk {directory.name} does not continue the chunk before it")
        if previous_until == "end":
            raise ValueError(f"chunk {directory.name} follows the last chunk")
        previous_sha256 = file_sha256(directory / MANIFEST_FILE)
        previous_until = chunk["until_utc"] or "end"
    return chunks


def _resume(previous: tuple[Path, dict], fingerprint: dict, images) -> CarriedState:
    directory, manifest = previous
    different = [name for name, value in fingerprint.items() if manifest.get(name) != value]
    record = manifest["chunk"]
    until = datetime.fromisoformat(record["until_utc"])
    catalogue = _catalogue_sha256(images, until + timedelta(seconds=fingerprint["hold_seconds"]))
    if record["catalogue_sha256"] != catalogue:
        different.append("catalogue (images before the checkpoint and the pairs leaving them)")
    if different:
        raise ValueError(
            f"checkpoint {directory.name} was made with a different " + ", ".join(different)
            + f"; compose from scratch in a new folder (or from an earlier chunk, after removing the later ones)")
    return read_checkpoint(directory / CHECKPOINT, manifest["checkpoint"])


def _compose_chunk(config, output, images, products, qc, fingerprint, carried, until, previous):
    """Compose one chunk from ``carried`` to ``until`` (None: to the end) and put it in place."""
    started = time.monotonic()
    hold = timedelta(seconds=fingerprint["hold_seconds"])
    start = None if carried is None else carried.until
    times = [image.time_utc for image in images]
    # Planning a source looks at most hold (the longest pair) ahead, so a plan of the chunk's images and
    # those up to hold after it has every pair leaving the chunk, as a plan of the whole catalogue does.
    low = 0 if start is None else bisect_left(times, start)
    high = len(images) if until is None else bisect_right(times, until + hold)
    primary = ()
    if high > low:          # a chunk without images (an acquisition gap) only carries the state on
        window = ImageCatalogue(images[low:high])
        check_inputs(config, window)
        plan = run_plan(config, window)
        primary = tuple(item for item in plan.pairs if item.selection == "primary"
                        and (until is None or item.pair.source.time_utc < until))
    missing = products.missing([item.pair for item in primary])
    if missing:
        raise FileNotFoundError(f"{len(missing)} of {len(primary)} primary pair products of the chunk are missing, "
                                f"e.g. {missing[:3]}")
    # The images composition refers to: those of the carried state and of the chunk with its pairs.
    if carried is None:
        first = low
    else:
        index = {image.image_id: k for k, image in enumerate(images)}
        unknown = carried.image_ids() - set(index)
        if unknown:
            raise ValueError(f"images of the checkpoint are not in the catalogue: {sorted(unknown)[:3]}")
        first = min([low] + [bisect_left(times, images[index[image_id]].time_utc) for image_id in carried.image_ids()])
    composed_images = images[first:high]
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

    # A pair's re-estimated field (with its product's checksums) is kept in a scratch file from
    # finding its seed nodes until it is sampled, on the same image: sampling then only samples, and
    # the field does not pass through this process.
    scratch = tempfile.TemporaryDirectory(prefix="limosat-compose-", dir=_scratch_root())
    edges: dict[str, str] = {}

    def submit(pair_id, identities, queries, target_step):
        pair, edge = by_pair_id[pair_id].pair, edges.pop(pair_id, None)
        if executor is None:
            return _Done(_sample_pair(pair, identities, queries, edge))
        return executor.submit(_sample_pair, pair, identities, queries, edge)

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
            found, edges[pair_id] = _pair_nodes(by_pair_id[pair_id].pair, scratch.name)
            return found
        until_rank = min(len(node_order), node_rank[pair_id] + 1 + _NODES_AHEAD_PER_WORKER * workers)
        for ahead in node_order[node_ahead[0]:until_rank]:
            node_futures[ahead] = executor.submit(_pair_nodes, by_pair_id[ahead].pair, scratch.name)
        node_ahead[0] = max(node_ahead[0], until_rank)
        found, edges[pair_id] = node_futures.pop(pair_id).result()
        return found

    label = FINAL_LABEL if until is None else until.strftime("%Y%m%dT%H%M%SZ")
    partial = output / CHUNKS / f".{label}.partial"
    partial.mkdir()
    points_path, extensions_path = partial / POINTS_FILE, partial / EXTENSIONS_FILE
    point_schema = _point_schema(pa, config)
    extension_schema = _extension_schema(pa, config, qc)
    point_writer = pq.ParquetWriter(points_path, point_schema, compression="zstd")
    extension_writer = pq.ParquetWriter(extensions_path, extension_schema, compression="zstd")
    point_count = 0
    extension_count = 0
    point_states: Counter[str] = Counter()
    qc_statuses: Counter[str] = Counter()
    end_times = [None, None]
    try:
        composition = compose_batches(
            specs,
            composed_images,
            config.trajectories,
            nodes=nodes,
            submit=_recording(submit, digests),
            hold_seconds=fingerprint["hold_seconds"],
            carried=carried,
            until=until,
            target_validity_factory=validity_factory,
            seed_filter_factory=seed_filter_factory(surface_gate(config)),
        )
        while True:
            try:
                batch = next(composition)
            except StopIteration as stop:
                state = stop.value
                break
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
                ends = [value.extension.end_time_utc for value in scored]
                end_times = [min(filter(None, [end_times[0], *ends])), max(filter(None, [end_times[1], *ends]))]
        point_writer.close()
        point_writer = None
        extension_writer.close()
        extension_writer = None
        checkpoint = None if state is None else write_checkpoint(state, partial / CHECKPOINT)
    except BaseException:
        shutil.rmtree(partial, ignore_errors=True)
        raise
    finally:
        if executor is not None:
            executor.shutdown(wait=False, cancel_futures=True)
        _COMPOSE.clear()
        scratch.cleanup()
        if point_writer is not None:
            point_writer.close()
        if extension_writer is not None:
            extension_writer.close()

    unsampled = [item.pair.pair_id for item in primary if item.pair.pair_id not in digests]
    if unsampled:
        shutil.rmtree(partial)
        raise RuntimeError(f"primary pair products were never sampled: {unsampled[:3]}")
    producer_hashes = {digests[item.pair.pair_id][2] for item in primary}
    product_set = hashlib.sha256()
    plan_digest = hashlib.sha256()
    for item in primary:
        sha256, content_sha256, _producer = digests[item.pair.pair_id]
        product_set.update(item.pair.pair_id.encode("utf-8"))
        product_set.update(sha256.encode("ascii"))
        product_set.update(content_sha256.encode("ascii"))
        plan_digest.update(f"{item.pair.pair_id}\n".encode("utf-8"))
    # Every row ending before this time is written by this chunk or an earlier one.
    held_times = [point.time_utc for _image, points, _extensions in (state.held if state else ()) for point in points]
    complete_before = None if state is None else min(held_times + [until])
    manifest = {
        "composition_schema_version": COMPOSITION_SCHEMA_VERSION,
        "trajectory_point_schema_version": TRAJECTORY_POINT_SCHEMA_VERSION,
        "trajectory_extension_schema_version": TRAJECTORY_EXTENSION_SCHEMA_VERSION,
        "qc_protocol_id": QC_PROTOCOL_ID,
        "target_pixel_validity": f"same_pass_raster_bounds_and_band2_lt{config.matcher.scene_mask_invalid_from}",
        # Gaps are implied by primary pairs, not stored (see compose_batches).
        "gap_rows": "derived",
        "run_id": config.run_id,
        "config_sha256": config.sha256,
        **fingerprint,
        "chunk": {
            "start_utc": None if start is None else start.isoformat(),
            "until_utc": None if until is None else until.isoformat(),
            "previous_manifest_sha256": None if previous is None else file_sha256(previous[0] / MANIFEST_FILE),
            "catalogue_sha256": None if until is None else _catalogue_sha256(images, until + hold),
            "plan_sha256": plan_digest.hexdigest(),
            "rows_complete_before_utc": None if complete_before is None else complete_before.isoformat(),
            "extension_end_time_utc": [None if value is None else value.isoformat() for value in end_times],
        },
        "producer_implementation_sha256": (
            next(iter(producer_hashes)) if len(producer_hashes) == 1 else None
        ),
        "producer_implementation_sha256s": sorted(producer_hashes),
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
            "trajectory_points": _file_record(points_path, POINTS_FILE),
            "trajectory_extensions": _file_record(extensions_path, EXTENSIONS_FILE),
        },
        "checkpoint": checkpoint,
    }
    (partial / MANIFEST_FILE).write_text(
        json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    final = output / CHUNKS / label
    os.replace(partial, final)
    usage = resource.getrusage(resource.RUSAGE_SELF)
    result = {
        "chunk": label,
        "start_utc": manifest["chunk"]["start_utc"],
        "until_utc": manifest["chunk"]["until_utc"],
        "images": bisect_left(times, until) - low if until is not None else len(images) - low,
        "primary_pairs": len(primary),
        "carried_pairs": 0 if checkpoint is None else checkpoint["counts"]["pairs"],
        "carried_trajectories": 0 if checkpoint is None else checkpoint["counts"]["trajectories"],
        "counts": manifest["counts"],
        "wall_seconds": round(time.monotonic() - started, 1),
        # Peak resident memory of this process so far (macOS reports bytes, Linux KiB).
        "peak_rss_gib": round(usage.ru_maxrss / (2**30 if sys.platform == "darwin" else 2**20), 2),
    }
    return result, state, (final, manifest)


# Settings that do not change a composition: where inputs and outputs are (contents are checked
# separately: pair products, scenes, the land raster) and performance knobs.
_NOT_COMPOSITION_SETTINGS = {
    "run": ("catalogue", "database", "output_directory", "pair_product_directory", "pair_store_directory",
            "scene_checksums", "pair_workers"),
    "matcher": ("repository", "checkpoint", "device", "tile_batch_size", "prefix_cuda_graph",
                "cuda_graph_warmup_batches"),
    "open_water": ("sic_root",),
    "surface": ("land_raster", "point_sic_root", "point_sic_fallback_root"),
}

# The modules composition runs (compose's imports within the package, recursively; a unit test
# keeps the list complete). A checkpoint made with other code in any of them is refused.
COMPOSITION_MODULES = (
    "catalog", "checkpoint", "compose", "config", "field", "imagery", "inputs", "models", "pair_identity",
    "pair_products", "planning", "qc", "store", "surface", "tile_gates", "trajectory",
)


def composition_settings_sha256(config: RunConfig) -> str:
    values = config.to_dict()
    for section, names in _NOT_COMPOSITION_SETTINGS.items():
        target = values if section == "run" else values[section]
        for name in names:
            target.pop(name)
    encoded = json.dumps(values, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def composition_code_sha256() -> str:
    package = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    for name in COMPOSITION_MODULES:
        digest.update(name.encode("utf-8"))
        digest.update((package / f"{name}.py").read_bytes())
    return digest.hexdigest()


def _catalogue_sha256(images, before: datetime) -> str:
    """Digest of the catalogue records before ``before``, without file paths (scenes may be restaged)."""
    digest = hashlib.sha256()
    for image in images:
        if image.time_utc >= before:
            break
        frames = [(footprint.wkb_hex, time_utc.isoformat()) for footprint, time_utc in image.frame_times]
        digest.update(json.dumps([
            image.image_id, image.time_utc.isoformat(), image.component_id,
            image.footprint.wkb_hex if image.footprint is not None else None,
            image.platform, image.absolute_orbit, frames,
        ]).encode("utf-8"))
    return digest.hexdigest()


def _utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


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


def _sample_pair(pair, identities, queries, edge_path=None):
    """Sample a pair's re-estimated field at its source positions and return the samples with the
    product's checksums (target validity is applied by the caller). ``edge_path`` is the file
    ``_pair_nodes`` kept that field and those checksums in; without it the product is loaded and
    re-estimated here."""
    if edge_path is None:
        edge, product = _edge(pair)
    else:
        with open(edge_path, "rb") as stream:
            edge, product = pickle.load(stream)
        os.unlink(edge_path)
    samples = sample_edge(edge, identities, queries, _COMPOSE["config"].field)
    return replace(samples, product=product)


# How many pairs per worker to re-estimate ahead for seed candidates.
_NODES_AHEAD_PER_WORKER = 2


def _pair_nodes(pair, scratch):
    """The available nodes of a pair's re-estimated field (seed candidates), and the file in
    ``scratch`` that keeps that field with the product's checksums, for sampling the pair."""
    edge, product = _edge(pair)
    path = os.path.join(scratch, f"{pair.pair_id}.pickle")
    with open(path, "wb") as stream:
        pickle.dump((edge, product), stream, protocol=pickle.HIGHEST_PROTOCOL)
    return edge.field.source_xy_m[edge.field.available], path


def _scratch_root() -> str | None:
    """Memory-backed /dev/shm where there is one, else the default temporary directory."""
    return "/dev/shm" if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK) else None


def _edge(pair):
    """Load and verify a pair product and re-estimate its field: (field with raw matches, checksums)."""
    product = _COMPOSE["products"].load(pair)
    if product is None:
        raise RuntimeError(f"primary pair product is missing: {pair.pair_id}")
    field = refield(product.result.field, product.result.matches, _COMPOSE["config"].field)
    return field_edge(field, product.result.matches), (
        product.sha256, product.content_sha256, product.producer_implementation_sha256)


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


def _file_record(path: Path, name: str) -> dict[str, str | int]:
    return {
        "path": name,
        "size_bytes": path.stat().st_size,
        "sha256": file_sha256(path),
    }
