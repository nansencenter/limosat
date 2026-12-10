"""Write and read the composition state carried from one chunk to the next (``CarriedState``) as
Parquet tables, value for value: positions, samples and held rows are float64 and times microseconds,
exactly as composition holds them."""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .store import file_sha256
from .trajectory import (
    CarriedPair, CarriedState, PairSamples, PairSpec, TrajectoryExtension, TrajectoryPoint,
)

CHECKPOINT_SCHEMA_VERSION = 1

_TIME = pa.timestamp("us", tz="UTC")
_POINT_FIELDS = (
    ("trajectory_id", pa.string()), ("image_id", pa.string()), ("time_utc", _TIME), ("state", pa.string()),
    ("position_basis", pa.string()), ("x_m", pa.float64()), ("y_m", pa.float64()),
    ("source_pair_id", pa.string()), ("selected_matches", pa.float64()), ("support_radius_m", pa.float64()),
    ("maximum_residual_m", pa.float64()),
)
_EXTENSION_FIELDS = (
    ("trajectory_id", pa.string()), ("pair_id", pa.string()), ("source_image_id", pa.string()),
    ("target_image_id", pa.string()), ("start_time_utc", _TIME), ("end_time_utc", _TIME),
    ("x0_m", pa.float64()), ("y0_m", pa.float64()), ("x1_m", pa.float64()), ("y1_m", pa.float64()),
    ("target_state", pa.string()), ("target_position_basis", pa.string()), ("selected_matches", pa.float64()),
    ("support_radius_m", pa.float64()), ("maximum_residual_m", pa.float64()),
)
SCHEMAS = {
    "pairs": pa.schema([
        ("pair_id", pa.string()), ("source_image_id", pa.string()), ("target_image_id", pa.string()),
        ("source_time_utc", _TIME), ("product_sha256", pa.string()), ("product_content_sha256", pa.string()),
        ("producer_implementation_sha256", pa.string()),
    ]),
    # Every trajectory on the pair's source image, in the order it was sampled.
    "pair-positions": pa.schema([("pair_id", pa.string()), ("trajectory_id", pa.string()),
                                 ("x_m", pa.float64()), ("y_m", pa.float64())]),
    # The supported samples (target validity not yet applied), in identity order.
    "pair-samples": pa.schema([
        ("pair_id", pa.string()), ("trajectory_id", pa.string()), ("dx_m", pa.float64()), ("dy_m", pa.float64()),
        ("selected_matches", pa.float64()), ("support_radius_m", pa.float64()), ("maximum_residual_m", pa.float64()),
    ]),
    "trajectories": pa.schema([
        ("trajectory_id", pa.string()), ("latest_image_id", pa.string()), ("latest_source_image_id", pa.string()),
        ("observed_image_ids", pa.list_(pa.string())),
    ]),
    "held-points": pa.schema([("held_image_id", pa.string()), *_POINT_FIELDS]),
    "held-extensions": pa.schema([("held_image_id", pa.string()), *_EXTENSION_FIELDS]),
    "dropped": pa.schema([("image_id", pa.string()), ("trajectory_id", pa.string())]),
}


def write_checkpoint(state: CarriedState, directory: Path) -> dict:
    """Write the state's tables into ``directory`` (new); returns their record for the chunk manifest."""
    directory.mkdir(parents=True)
    pairs = state.pairs
    tables = {
        "pairs": {
            "pair_id": [p.spec.pair_id for p in pairs],
            "source_image_id": [p.spec.source_image_id for p in pairs],
            "target_image_id": [p.target_image_id for p in pairs],
            "source_time_utc": [p.spec.source_time_utc for p in pairs],
            **{name: [(p.samples.product or (None, None, None))[k] for p in pairs]
               for k, name in enumerate(("product_sha256", "product_content_sha256", "producer_implementation_sha256"))},
        },
        "pair-positions": {
            "pair_id": [p.spec.pair_id for p in pairs for _ in p.identities],
            "trajectory_id": [identity for p in pairs for identity in p.identities],
            "x_m": _column([p.queries[:, 0] for p in pairs]),
            "y_m": _column([p.queries[:, 1] for p in pairs]),
        },
        "pair-samples": {
            "pair_id": [p.spec.pair_id for p in pairs for _ in p.samples.identities],
            "trajectory_id": [identity for p in pairs for identity in p.samples.identities],
            "dx_m": _column([p.samples.displacement_m[:, 0] for p in pairs]),
            "dy_m": _column([p.samples.displacement_m[:, 1] for p in pairs]),
            "selected_matches": _column([p.samples.selected_matches for p in pairs]),
            "support_radius_m": _column([p.samples.support_radius_m for p in pairs]),
            "maximum_residual_m": _column([p.samples.maximum_residual_m for p in pairs]),
        },
        "trajectories": {
            "trajectory_id": list(state.trajectories),
            "latest_image_id": [value[0] for value in state.trajectories.values()],
            "latest_source_image_id": [value[1] for value in state.trajectories.values()],
            "observed_image_ids": [list(value[2]) for value in state.trajectories.values()],
        },
        "dropped": {
            "image_id": [image_id for image_id in sorted(state.dropped) for _ in state.dropped[image_id]],
            "trajectory_id": [identity for image_id in sorted(state.dropped) for identity in sorted(state.dropped[image_id])],
        },
    }
    files = {}
    for name, columns in tables.items():
        path = directory / f"{name}.parquet"
        pq.write_table(pa.Table.from_pydict(columns, schema=SCHEMAS[name]), path, compression="zstd")
        files[path.name] = file_sha256(path)
    # The held rows (about a million) are written image by image, so they are never all copied at once.
    for name, index, fields in (("held-points", 1, _POINT_FIELDS), ("held-extensions", 2, _EXTENSION_FIELDS)):
        path = directory / f"{name}.parquet"
        with pq.ParquetWriter(path, SCHEMAS[name], compression="zstd") as writer:
            for held in state.held:
                if held[index]:
                    writer.write_table(pa.Table.from_pydict(
                        _rows([(held[0], row) for row in held[index]], fields), schema=SCHEMAS[name]))
        files[path.name] = file_sha256(path)
    return {
        "checkpoint_schema_version": CHECKPOINT_SCHEMA_VERSION,
        "until_utc": state.until.isoformat(),
        "hold_seconds": state.hold_seconds,
        "held_images": [image_id for image_id, _points, _extensions in state.held],
        "counts": {"pairs": len(pairs), "trajectories": len(state.trajectories),
                   "held_points": sum(len(points) for _i, points, _e in state.held),
                   "held_extensions": sum(len(extensions) for _i, _p, extensions in state.held)},
        "files": files,
    }


def read_checkpoint(directory: Path, record: dict) -> CarriedState:
    """Read a checkpoint written by ``write_checkpoint``, checking every table against its record."""
    if record.get("checkpoint_schema_version") != CHECKPOINT_SCHEMA_VERSION:
        raise ValueError(f"unsupported checkpoint schema in {directory}")
    tables = {}
    for name, schema in SCHEMAS.items():
        path = directory / f"{name}.parquet"
        if file_sha256(path) != record["files"].get(path.name):
            raise ValueError(f"checkpoint table {path} differs from its manifest")
        # The held rows (about a million per chunk) are read batch by batch below.
        tables[name] = pq.ParquetFile(path) if name.startswith("held-") else pq.read_table(path)
        if not tables[name].schema_arrow.equals(schema) if name.startswith("held-") else \
                not tables[name].schema.equals(schema):
            raise ValueError(f"checkpoint table {path} has an unexpected schema")

    def groups(table):
        """pair_id -> slice of the table's rows (rows are grouped by pair)."""
        ids = table["pair_id"].to_pylist()
        bounds: dict[str, list[int]] = {}
        for row, pair_id in enumerate(ids):
            bounds.setdefault(pair_id, [row, row])[1] = row + 1
        return bounds

    positions, samples = tables["pair-positions"], tables["pair-samples"]
    position_rows, sample_rows = groups(positions), groups(samples)
    position_ids = positions["trajectory_id"].to_pylist()
    sample_ids = samples["trajectory_id"].to_pylist()
    xy = np.column_stack([positions["x_m"].to_numpy(), positions["y_m"].to_numpy()]) if positions.num_rows \
        else np.empty((0, 2))
    values = {name: samples[name].to_numpy() for name in
              ("dx_m", "dy_m", "selected_matches", "support_radius_m", "maximum_residual_m")}
    pairs = []
    for row in tables["pairs"].to_pylist():
        pair_id = row["pair_id"]
        p0, p1 = position_rows.get(pair_id, (0, 0))
        s0, s1 = sample_rows.get(pair_id, (0, 0))
        product = (row["product_sha256"], row["product_content_sha256"], row["producer_implementation_sha256"])
        pairs.append(CarriedPair(
            PairSpec(pair_id, row["source_image_id"], row["target_image_id"], _utc(row["source_time_utc"])),
            row["target_image_id"], tuple(position_ids[p0:p1]), xy[p0:p1].copy(),
            PairSamples(
                pair_id, tuple(sample_ids[s0:s1]),
                np.column_stack([values["dx_m"][s0:s1], values["dy_m"][s0:s1]]).reshape(-1, 2),
                values["selected_matches"][s0:s1].copy(), values["support_radius_m"][s0:s1].copy(),
                values["maximum_residual_m"][s0:s1].copy(),
                None if product == (None, None, None) else product,
            ),
        ))
    trajectories = {
        row["trajectory_id"]: (row["latest_image_id"], row["latest_source_image_id"], tuple(row["observed_image_ids"]))
        for row in tables["trajectories"].to_pylist()
    }
    held_points: dict[str, list] = {image_id: [] for image_id in record["held_images"]}
    held_extensions: dict[str, list] = {image_id: [] for image_id in record["held_images"]}
    for row in _rows_of(tables["held-points"]):
        image_id = row.pop("held_image_id")
        row["time_utc"] = _utc(row["time_utc"])
        held_points[image_id].append(TrajectoryPoint(**row))
    for row in _rows_of(tables["held-extensions"]):
        image_id = row.pop("held_image_id")
        row["start_time_utc"], row["end_time_utc"] = _utc(row["start_time_utc"]), _utc(row["end_time_utc"])
        held_extensions[image_id].append(TrajectoryExtension(**row))
    dropped: dict[str, set[str]] = {}
    for row in tables["dropped"].to_pylist():
        dropped.setdefault(row["image_id"], set()).add(row["trajectory_id"])
    return CarriedState(
        until=datetime.fromisoformat(record["until_utc"]),
        hold_seconds=float(record["hold_seconds"]),
        pairs=tuple(pairs),
        trajectories=trajectories,
        held=tuple((image_id, tuple(held_points[image_id]), tuple(held_extensions[image_id]))
                   for image_id in record["held_images"]),
        dropped={image_id: frozenset(values) for image_id, values in dropped.items()},
    )


def state_sha256(record: dict) -> str:
    """Digest of a checkpoint's tables (their file checksums)."""
    digest = hashlib.sha256()
    for name in sorted(record["files"]):
        digest.update(f"{name}:{record['files'][name]}".encode("utf-8"))
    return digest.hexdigest()


def _rows_of(parquet: pq.ParquetFile, batch_rows: int = 65_536):
    for batch in parquet.iter_batches(batch_size=batch_rows):
        yield from batch.to_pylist()


def _column(parts) -> np.ndarray:
    parts = [np.asarray(part, dtype=np.float64) for part in parts]
    return np.concatenate(parts) if parts else np.empty(0, dtype=np.float64)


def _rows(items, fields) -> dict:
    names = [name for name, _type in fields]
    columns = {"held_image_id": [image_id for image_id, _row in items]}
    for name in names:
        columns[name] = [getattr(row, name) for _image_id, row in items]
    return columns


def _utc(value: datetime) -> datetime:
    return value.astimezone(timezone.utc)
