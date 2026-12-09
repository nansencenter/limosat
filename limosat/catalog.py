"""Catalogue-driven image identity and UTC chronology."""

from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import shapely
from pyproj import Transformer
from shapely import from_wkt
from shapely.geometry import Point, shape
from shapely.geometry.base import BaseGeometry
from shapely.ops import transform


@dataclass(frozen=True)
class ImageRecord:
    """One immutable catalogue image."""

    image_id: str
    path: Path
    time_utc: datetime
    component_id: str = "default"
    footprint: BaseGeometry | None = None
    platform: str | None = None
    absolute_orbit: int | None = None
    # Stitched passes: (footprint, acquisition time) of each frame, earliest first. A position
    # takes the time of the first frame that covers it (the frame its pixels came from), so
    # point times stay as exact as with frames; an empty tuple means one time for the image.
    frame_times: tuple[tuple[BaseGeometry, datetime], ...] = ()

    def __post_init__(self) -> None:
        if not self.image_id.strip():
            raise ValueError("image_id cannot be empty")
        if not self.component_id.strip():
            raise ValueError("component_id cannot be empty")
        if self.time_utc.tzinfo is None or self.time_utc.utcoffset() is None:
            raise ValueError("image chronology must be timezone-aware")
        object.__setattr__(self, "time_utc", self.time_utc.astimezone(timezone.utc))
        object.__setattr__(self, "path", Path(self.path).expanduser().resolve())
        if self.frame_times:
            frames = []
            for footprint, time_utc in self.frame_times:
                if time_utc.tzinfo is None or time_utc.utcoffset() is None:
                    raise ValueError("frame times must be timezone-aware")
                shapely.prepare(footprint)
                frames.append((footprint, time_utc.astimezone(timezone.utc)))
            frames.sort(key=lambda item: item[1])
            object.__setattr__(self, "frame_times", tuple(frames))
        if self.platform is not None:
            platform = str(self.platform).strip().upper()
            if not platform:
                raise ValueError("platform cannot be blank")
            object.__setattr__(self, "platform", platform)
        if self.absolute_orbit is not None:
            orbit = int(self.absolute_orbit)
            if orbit <= 0:
                raise ValueError("absolute_orbit must be positive")
            object.__setattr__(self, "absolute_orbit", orbit)

    def time_at(self, xy_m) -> datetime:
        """Acquisition time at a position: the image time, or for a stitched pass the time of
        the first frame covering the position (the nearest frame if none does)."""
        if not self.frame_times:
            return self.time_utc
        x, y = float(xy_m[0]), float(xy_m[1])
        for footprint, time_utc in self.frame_times:
            if shapely.intersects_xy(footprint, x, y):
                return time_utc
        point = Point(x, y)
        return min(self.frame_times, key=lambda item: item[0].distance(point))[1]

    def same_acquisition_pass(self, other: "ImageRecord") -> bool:
        """Return true only for an identified platform and absolute orbit."""
        return (
            self.platform is not None
            and self.absolute_orbit is not None
            and self.platform == other.platform
            and self.absolute_orbit == other.absolute_orbit
        )


@dataclass(frozen=True)
class ImagePair:
    source: ImageRecord
    target: ImageRecord

    def __post_init__(self) -> None:
        if self.target.time_utc <= self.source.time_utc:
            raise ValueError("pair chronology must be strictly increasing")

    @property
    def elapsed_seconds(self) -> float:
        return (self.target.time_utc - self.source.time_utc).total_seconds()

    @property
    def pair_id(self) -> str:
        return f"{self.source.image_id}__{self.target.image_id}"


class ImageCatalogue:
    """Validated global chronology with optional compute-planning labels."""

    def __init__(self, records: Iterable[ImageRecord]) -> None:
        ordered = sorted(records, key=lambda item: (item.time_utc, item.image_id))
        if not ordered:
            raise ValueError("catalogue contains no images")
        ids = [item.image_id for item in ordered]
        if len(ids) != len(set(ids)):
            raise ValueError("catalogue image_id values must be globally unique")
        self.records = tuple(ordered)
        for component in self.components().values():
            times = [item.time_utc for item in component]
            if any(right <= left for left, right in zip(times, times[1:])):
                raise ValueError("component image times must be strictly increasing")

    def chronological(self) -> tuple[ImageRecord, ...]:
        return self.records

    def components(self) -> dict[str, tuple[ImageRecord, ...]]:
        grouped: dict[str, list[ImageRecord]] = {}
        for record in self.records:
            grouped.setdefault(record.component_id, []).append(record)
        return {name: tuple(values) for name, values in grouped.items()}

    def adjacent_pairs(self, component_id: str) -> tuple[ImagePair, ...]:
        images = self.components()[component_id]
        return tuple(ImagePair(a, b) for a, b in zip(images, images[1:]))


def load_catalogue(path: str | Path, analysis_epsg: int = 3413) -> ImageCatalogue:
    """Read CSV or GeoJSON with image_id, path, time_utc, and component_id."""
    catalogue_path = Path(path).resolve()
    if catalogue_path.suffix.lower() in {".json", ".geojson"}:
        document = json.loads(catalogue_path.read_text(encoding="utf-8"))
        source_epsg = _geojson_epsg(document)
        rows = []
        for feature in document.get("features", []):
            row = dict(feature.get("properties") or {})
            row["feature_id"] = feature.get("id")
            geometry = feature.get("geometry")
            row["footprint"] = None if geometry is None else shape(geometry)
            rows.append(row)
    else:
        source_epsg = analysis_epsg
        with catalogue_path.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        for row in rows:
            row["footprint"] = (
                from_wkt(row["footprint_wkt"]) if row.get("footprint_wkt") else None
            )
    projector = (
        None
        if source_epsg == analysis_epsg
        else Transformer.from_crs(
            source_epsg, analysis_epsg, always_xy=True
        ).transform
    )
    records = []
    for row in rows:
        row = dict(row)
        row["image_id"] = (
            row.get("scene_id") or row.get("image_id") or row.get("feature_id")
        )
        row["path"] = row.get("path") or row.get("filepath")
        row["time_utc"] = (
            row.get("time_utc") or row.get("timestamp") or row.get("datetime")
        )
        missing = [
            name for name in ("image_id", "path", "time_utc") if not row.get(name)
        ]
        if missing:
            raise ValueError(f"catalogue row is missing values: {missing}")
        image_path = Path(str(row["path"])).expanduser()
        if not image_path.is_absolute():
            image_path = catalogue_path.parent / image_path
        footprint = row.get("footprint")
        if footprint is not None and projector is not None:
            footprint = transform(projector, footprint)
        frame_times = []
        for frame in row.get("frames") or ():
            if not isinstance(frame, dict):
                continue  # a bare list of frame ids carries no timing
            frame_footprint = shape(frame["footprint"])
            if projector is not None:
                frame_footprint = transform(projector, frame_footprint)
            frame_times.append((frame_footprint, _parse_utc(str(frame["time_utc"]))))
        records.append(
            ImageRecord(
                image_id=str(row["image_id"]),
                path=image_path,
                time_utc=_parse_utc(str(row["time_utc"])),
                component_id=str(row.get("component_id") or "default"),
                footprint=footprint,
                platform=_platform(row),
                absolute_orbit=_absolute_orbit(row),
                frame_times=tuple(frame_times),
            )
        )
    return ImageCatalogue(records)


def _parse_utc(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"timestamp must include a UTC offset: {value}")
    return parsed.astimezone(timezone.utc)


def _geojson_epsg(document: dict) -> int:
    name = str(
        (document.get("crs") or {}).get("properties", {}).get("name", "EPSG:3413")
    )
    try:
        return int(name.rsplit(":", 1)[-1])
    except ValueError as error:
        raise ValueError(f"unsupported GeoJSON CRS: {name}") from error


_SENTINEL1_ID = re.compile(
    r"^(S1[A-D])_.*_\d{8}T\d{6}_\d{8}T\d{6}_(\d{6})_"
)


def _scene_identity(row: dict) -> tuple[str | None, int | None]:
    values = (
        row.get("scene_id"),
        row.get("filename"),
        row.get("image_id"),
        Path(str(row.get("path") or row.get("filepath") or "")).name,
    )
    for value in values:
        match = _SENTINEL1_ID.match(str(value or ""))
        if match is not None:
            return match.group(1), int(match.group(2))
    return None, None


def _platform(row: dict) -> str | None:
    explicit = row.get("platform") or row.get("satellite")
    return str(explicit) if explicit else _scene_identity(row)[0]


def _absolute_orbit(row: dict) -> int | None:
    explicit = (
        row.get("absolute_orbit")
        or row.get("orbit_number")
        or row.get("orbit_num")
    )
    if explicit not in (None, ""):
        return int(explicit)
    return _scene_identity(row)[1]
