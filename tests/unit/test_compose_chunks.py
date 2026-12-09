"""``limosat compose`` in chunks: the same tables as one pass, resume after a kill, refused checkpoints,
and published files identical to those of one pass."""

import json
import shutil
from datetime import datetime, timedelta, timezone

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import rasterio
from rasterio.transform import from_origin

from limosat import (
    DisplacementField, FieldConfig, MotionMatches, PairProductStore, PairResult, RoutingConfig, RunConfig,
    TrajectoryConfig,
)
from limosat import compose
from limosat.catalog import load_catalogue
from limosat.compose import compose_primary
from limosat.planning import run_plan

START = datetime(2020, 1, 1, tzinfo=timezone.utc)
# Two images 40 minutes apart (one visit), gaps of a few hours to two days.
HOURS = [0, 13, 13.67, 30, 41, 66, 80, 97, 120, 125, 150]
NODES = np.array([[x, y] for x in range(4_000, 36_001, 2_000) for y in range(4_000, 36_001, 2_000)], dtype=float)


def _world(tmp_path, radius=3_000.0):
    rng = np.random.default_rng(3)
    rows = ["image_id,path,time_utc,footprint_wkt"]
    for k, hours in enumerate(HOURS):
        path = tmp_path / f"s{k}.tif"
        mask = np.ones((40, 40), dtype=np.uint8)
        mask[rng.random((40, 40)) < 0.05] = 2
        with rasterio.open(path, "w", driver="GTiff", width=40, height=40, count=2, dtype="uint8", crs="EPSG:3413",
                           transform=from_origin(0, 40_000, 1_000, 1_000)) as dataset:
            dataset.write(np.full((40, 40), 100, dtype=np.uint8), 1)
            dataset.write(mask, 2)
        time = (START + timedelta(hours=hours)).isoformat()
        rows.append(f's{k},{path},{time},"POLYGON ((0 0, 40000 0, 40000 40000, 0 40000, 0 0))"')
    catalogue = tmp_path / "catalogue.csv"
    catalogue.write_text("\n".join(rows) + "\n", encoding="utf-8")
    config = RunConfig(
        run_id="chunks", catalogue=str(catalogue), database=str(tmp_path / "unused.sqlite"),
        output_directory=str(tmp_path / "run"), pair_product_directory=str(tmp_path / "pairs"),
        field=FieldConfig(grid_spacing_m=2_000.0, neighbour_count=4, minimum_agreeing_matches=3,
                          maximum_neighbour_distance_m=4_000.0, agreement_distance_m=100.0,
                          maximum_triangle_edge_m=3_000.0),
        routing=RoutingConfig(next_observation_minimum_cells=10),
        trajectories=TrajectoryConfig(new_point_exclusion_radius_m=radius),
    )
    store = PairProductStore(config)
    plan = run_plan(config, load_catalogue(catalogue))
    for item in plan.pairs:
        if item.selection != "primary":
            continue
        pair = item.pair
        available = rng.random(len(NODES)) > rng.choice([0.0, 0.3, 0.7])
        displacement = np.tile(rng.normal(0, 300, 2), (len(NODES), 1)) + rng.normal(0, 20, (len(NODES), 2))
        field = DisplacementField(
            pair_id=pair.pair_id, source_image_id=pair.source.image_id, target_image_id=pair.target.image_id,
            source_time_utc=pair.source.time_utc, target_time_utc=pair.target.time_utc,
            grid_row=np.arange(len(NODES)), grid_column=np.zeros(len(NODES)), source_xy_m=NODES,
            displacement_m=np.where(available[:, None], displacement, np.nan), available=available,
            selected_matches=np.full(len(NODES), 8), candidate_matches=np.full(len(NODES), 12),
            support_radius_m=np.full(len(NODES), 500.0), maximum_residual_m=np.full(len(NODES), 20.0),
        )
        matches = MotionMatches(np.array([[0.0, 0.0]]), np.array([[10.0, 0.0]]), np.array([0.9]), np.array([0]),
                                np.array([0]))
        store.save(pair, PairResult(matches, field, np.empty(0, dtype=np.int32), {"total": 1.0}, 1))
    return config


def _at(hours):
    return START + timedelta(hours=hours)


def _tables(output):
    chunks = sorted(path for path in (output / "chunks").iterdir() if not path.name.startswith("."))
    return [pa.concat_tables([pq.read_table(chunk / name) for chunk in chunks])
            for name in ("trajectory-points-v1.parquet", "trajectory-extensions-qc-v1.parquet")]


@pytest.fixture
def world(tmp_path, monkeypatch):
    monkeypatch.setenv("LIMOSAT_COMPOSE_WORKERS", "1")
    config = _world(tmp_path)
    compose_primary(config, tmp_path / "one")
    return config, _tables(tmp_path / "one")


def _equal(output, expected):
    points, extensions = _tables(output)
    assert points.num_rows and extensions.num_rows
    assert points.equals(expected[0]) and extensions.equals(expected[1])


def test_chunks_give_the_tables_of_one_pass(world, tmp_path):
    config, expected = world
    # chunk ends: inside the 40-minute visit, during long pairs, and one chunk shorter than any pair
    compose_primary(config, tmp_path / "chunked", until=[_at(13.3)])
    result = compose_primary(config, tmp_path / "chunked", until=[_at(13.3), _at(31), _at(31.5), _at(90)])
    assert [chunk["chunk"] for chunk in result["chunks"]] == ["20200102T070000Z", "20200102T073000Z",
                                                              "20200104T180000Z"]
    assert result["chunks"][0]["carried_pairs"] > 0 and result["chunks"][0]["carried_trajectories"] > 0
    assert result["chunks"][1]["images"] == 0      # no image between 07:00 and 07:30: the state is carried on
    compose_primary(config, tmp_path / "chunked")
    _equal(tmp_path / "chunked", expected)
    with pytest.raises(FileExistsError, match="is complete"):
        compose_primary(config, tmp_path / "chunked")


def test_a_killed_chunk_is_discarded_and_resumed(world, tmp_path, monkeypatch):
    config, expected = world
    output = tmp_path / "killed"
    compose_primary(config, output, until=[_at(40)])
    real, calls = compose.score_extensions, [0]

    def dying(*arguments):
        calls[0] += 1
        if calls[0] == 1:
            raise KeyboardInterrupt("killed")
        return real(*arguments)

    monkeypatch.setattr(compose, "score_extensions", dying)
    with pytest.raises(KeyboardInterrupt):
        compose_primary(config, output, until=[_at(100)])
    assert sorted(path.name for path in (output / "chunks").iterdir()) == ["20200102T160000Z"]
    # a folder left by a killed process (SIGKILL: no clean-up) is never used either
    shutil.copytree(output / "chunks" / "20200102T160000Z", output / "chunks" / ".20200105T040000Z.partial")
    (output / "chunks" / ".20200105T040000Z.partial" / "composition-manifest-v1.json").unlink()
    monkeypatch.setattr(compose, "score_extensions", real)
    compose_primary(config, output, until=[_at(100)])
    compose_primary(config, output)
    _equal(output, expected)


def test_a_checkpoint_from_other_settings_code_or_catalogue_is_refused(world, tmp_path, monkeypatch):
    config, _expected = world
    output = tmp_path / "refused"
    compose_primary(config, output, until=[_at(40)])
    other = RunConfig(**{**config.__dict__, "trajectories": TrajectoryConfig(new_point_exclusion_radius_m=2_000.0)})
    with pytest.raises(ValueError, match="different composition_settings_sha256"):
        compose_primary(other, output)
    moved = RunConfig(**{**config.__dict__, "output_directory": str(tmp_path / "elsewhere")})
    compose_primary(moved, tmp_path / "paths-do-not-matter", until=[_at(40)])
    compose_primary(moved, tmp_path / "paths-do-not-matter", until=[_at(60)])
    with monkeypatch.context() as patch:
        patch.setattr(compose, "composition_code_sha256", lambda: "0" * 64)
        with pytest.raises(ValueError, match="different composition_code_sha256"):
            compose_primary(config, output)
    catalogue = config.catalogue
    text = open(catalogue).read()
    open(catalogue, "w").write(text.replace("2020-01-01T13:00:00", "2020-01-01T12:00:00"))
    with pytest.raises(ValueError, match="different catalogue"):
        compose_primary(config, output)


def test_published_years_from_chunks_equal_those_from_one_pass(world, tmp_path):
    netCDF4 = pytest.importorskip("netCDF4")
    from limosat import publish

    config, _expected = world
    output = tmp_path / "chunked"
    compose_primary(config, output, until=[_at(24), _at(48), _at(72), _at(96), _at(130)])
    windows = [("2020-01-01", "2020-01-03"), ("2020-01-03", "2020-01-05"), ("2020-01-05", "2020-01-06")]
    # the composition must have reached the window's end
    with pytest.raises(ValueError, match="not complete to the window end"):
        publish.build(output, tmp_path / "early", "v1", window_start="2020-01-05", window_end="2020-01-07",
                      tmp_dir=tmp_path / "spill")
    compose_primary(config, output)
    for start, end in windows:
        files = []
        for name, source in (("one", tmp_path / "one"), ("chunked", output)):
            manifest = publish.build(source, tmp_path / f"{name}-{start}", "v1", window_start=start, window_end=end,
                                     tmp_dir=tmp_path / "spill", sample_modulus=1)
            files.append((tmp_path / f"{name}-{start}" / manifest["files"][0]["file"], manifest["files"][0]))
        (one, one_entry), (chunked, chunked_entry) = files
        assert one_entry["sha256"] == chunked_entry["sha256"], (start, end)
        assert one_entry["links_rejected_not_published"] == chunked_entry["links_rejected_not_published"]
        with netCDF4.Dataset(one) as a, netCDF4.Dataset(chunked) as b:
            assert a.displacements > 0 and a.displacements == b.displacements


def test_the_composition_code_digest_covers_every_module_composition_imports():
    import ast
    from pathlib import Path

    package = Path(compose.__file__).parent
    seen, todo = set(), ["compose"]
    while todo:
        name = todo.pop()
        if name in seen:
            continue
        seen.add(name)
        for node in ast.walk(ast.parse((package / f"{name}.py").read_text())):
            if isinstance(node, ast.ImportFrom) and node.level == 1 and node.module:
                todo.append(node.module.split(".")[0])
    assert set(compose.COMPOSITION_MODULES) == seen
