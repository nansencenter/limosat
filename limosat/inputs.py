"""Check a run's inputs before planning: every scene file, and an OSI SAF SIC and AMSR2 ASI
file for every acquisition day (a nearby day within ``ANCILLARY_FALLBACK_DAYS`` is accepted
and reported). Everything missing is reported at once, before any pair is planned or matched,
so a purged input stops the run instead of being skipped."""

from __future__ import annotations

from datetime import datetime, time
from pathlib import Path

from .surface import surface_gate
from .tile_gates import SicFileIndex

_LISTED = 20


def check_inputs(config, catalogue) -> dict:
    records = catalogue.records
    missing_scenes = [str(record.path) for record in records if not Path(record.path).is_file()]
    days = sorted({record.time_utc.date() for record in records})
    problems: list[str] = []
    sic_substituted: dict[str, int] = {}
    if config.open_water.enabled:
        index = SicFileIndex(config.open_water.sic_root)
        age = config.open_water.maximum_age_days
        for day in days:
            try:
                _path, offset = index.resolve_with_offset(datetime.combine(day, time(12)), age)
            except FileNotFoundError as error:
                problems.append(str(error))
                continue
            if not -age <= offset <= 0:
                sic_substituted[day.isoformat()] = offset
    asi_substituted: dict[str, int] = {}
    gate = surface_gate(config)
    concentration = None if gate is None else gate.concentration
    if concentration is not None:
        wanted = {day.isoformat() for day in days}
        for day in days:
            try:
                concentration.file_for(datetime.combine(day, time(12)))
            except FileNotFoundError as error:
                problems.append(str(error))
        asi_substituted = {
            day: offset for day, offset in concentration.substituted_days.items() if day in wanted
        }
    if missing_scenes or problems:
        lines = [f"{len(missing_scenes)} of {len(records)} scene files missing"]
        lines += [f"  {path}" for path in missing_scenes[:_LISTED]]
        if len(missing_scenes) > _LISTED:
            lines.append(f"  ... and {len(missing_scenes) - _LISTED} more")
        lines += problems
        raise FileNotFoundError("run inputs incomplete:\n" + "\n".join(lines))
    return {
        "scenes": len(records),
        "days": len(days),
        "sic_substituted_days": sic_substituted,
        "asi_substituted_days": asi_substituted,
    }
