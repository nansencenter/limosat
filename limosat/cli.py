"""LiMOSAT command-line interface."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

from .catalog import load_catalogue
from .compose import compose_primary
from .config import load_config
from .pair_products import PairProductStore
from .planning import run_plan
from .stages import RunStages
from .store import RunStore


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="limosat")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser(
        "run", help="prepare, match every primary pair and compose, on one machine"
    )
    run.add_argument("config", type=Path)
    prepare = commands.add_parser(
        "prepare", help="register the catalogue and candidate image-pair plan"
    )
    prepare.add_argument("config", type=Path)
    pairs = commands.add_parser(
        "pairs", help="match one deterministic batch of primary image pairs"
    )
    pairs.add_argument("config", type=Path)
    pairs.add_argument("--batch-index", type=int, default=0)
    pairs.add_argument("--batch-count", type=int, default=1)
    compose = commands.add_parser(
        "compose",
        help="compose primary trajectories from the pair products into Parquet tables",
    )
    compose.add_argument("config", type=Path)
    compose.add_argument("output_directory", type=Path)
    compose.add_argument(
        "--until", nargs="+", type=_utc_time, default=(), metavar="TIME",
        help="compose a chunk to each of these UTC times (YYYY-MM-DD[THH:MM]) not yet reached and stop, "
        "leaving a checkpoint; without it, compose the rest of the catalogue",
    )
    stitch = commands.add_parser(
        "stitch-passes",
        help="join the frames of each acquisition pass into one image and write a pass catalogue",
    )
    stitch.add_argument("config", type=Path, help="run configuration (matcher sampling settings)")
    stitch.add_argument("frame_catalogue", type=Path)
    stitch.add_argument("output_directory", type=Path, help="directory for the pass images")
    stitch.add_argument("pass_catalogue", type=Path, help="GeoJSON pass catalogue to write")
    stitch.add_argument("--workers", type=int, default=1)
    mosaics = commands.add_parser(
        "mosaic-passes",
        help="write one virtual mosaic manifest per acquisition pass of physical frame products, and a pass catalogue",
    )
    mosaics.add_argument("config", type=Path, help="run configuration (analysis CRS, matcher pixel size)")
    mosaics.add_argument("manifest_directory", type=Path)
    mosaics.add_argument("pass_catalogue", type=Path, help="GeoJSON pass catalogue to write")
    mosaics.add_argument("products", type=Path, nargs="+",
                         help="physical products (.tif), directories searched recursively, or .txt lists of paths")
    status = commands.add_parser("status", help="show durable local run state")
    status.add_argument("config", type=Path)
    plan = commands.add_parser(
        "plan", help="inspect candidate image pairs without loading the matcher"
    )
    plan.add_argument("config", type=Path)
    return parser


def _utc_time(text: str) -> datetime:
    value = datetime.fromisoformat(text)
    return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)


def main(argv: Sequence[str] | None = None) -> int:
    arguments = build_parser().parse_args(argv)
    config = load_config(arguments.config)
    if arguments.command == "run":
        result = RunStages(config).run_all()
    elif arguments.command == "prepare":
        result = RunStages(config).prepare()
    elif arguments.command == "pairs":
        result = RunStages(config).process_pairs(
            batch_index=arguments.batch_index, batch_count=arguments.batch_count
        )
    elif arguments.command == "compose":
        result = compose_primary(config, arguments.output_directory, until=arguments.until)
    elif arguments.command == "stitch-passes":
        from .passes import stitch_catalogue

        result = stitch_catalogue(config, arguments.frame_catalogue, arguments.output_directory,
                                  arguments.pass_catalogue, arguments.workers)
    elif arguments.command == "mosaic-passes":
        from .passes import mosaic_catalogue

        products = []
        for item in arguments.products:
            if item.is_dir():
                products += sorted(p for p in item.rglob("*.tif") if p.with_suffix(".json").is_file())
            elif item.suffix == ".txt":
                products += [Path(line) for line in item.read_text().split()]
            else:
                products.append(item)
        result = mosaic_catalogue(config, products, arguments.manifest_directory, arguments.pass_catalogue)
    elif arguments.command == "status":
        result = RunStore(config, read_only=True).status()
        result["pair_products"] = PairProductStore(config).count()
    else:
        catalogue = load_catalogue(config.catalogue, config.analysis_epsg)
        candidate_plan = run_plan(config, catalogue)
        pairs = candidate_plan.pairs
        primary_per_target: dict[str, int] = {}
        for item in pairs:
            if item.selection == "primary":
                target_id = item.pair.target.image_id
                primary_per_target[target_id] = primary_per_target.get(target_id, 0) + 1
        primary_count_distribution: dict[str, int] = {}
        for count in primary_per_target.values():
            key = str(count)
            primary_count_distribution[key] = (
                primary_count_distribution.get(key, 0) + 1
            )
        result = {
            "catalogue_images": len(catalogue.records),
            "candidate_pairs": len(pairs),
            "primary_pairs": sum(item.selection == "primary" for item in pairs),
            "targets_with_primary_pairs": len(primary_per_target),
            "maximum_primary_pairs_per_target": max(
                primary_per_target.values(), default=0
            ),
            "primary_pairs_per_target_distribution": primary_count_distribution,
            "planning_counts": candidate_plan.exclusion_counts,
        }
    print(json.dumps(result, indent=2, sort_keys=True, default=str))
    return 0

