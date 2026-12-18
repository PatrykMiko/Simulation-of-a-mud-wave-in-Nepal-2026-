"""Verify the published terrain inputs without running any dam scenarios."""
import csv
import sqlite3
from contextlib import closing

import numpy as np

from ravaflow_tools.compare import DATA, ROOT, read_grid

DAMS = ROOT / "data/nepal/dams/copernicus"


def test_scenario_inventory_and_sites():
    with (DAMS / "scenariusze.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 10
    assert {row["scenariusz"] for row in rows} == {f"S{i}" for i in range(1, 11)}
    uri = (DAMS / "zapory_obszary.gpkg").as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        sites = dict(db.execute("SELECT dam_id, odcinek FROM zapory"))
        areas = {row[0] for row in db.execute("SELECT nazwa FROM obszary_oceny")}
    reaches = {"gorny", "srodkowy", "dolny"}
    assert reaches | {"wspolny_odcinek_ponizej_zapor", "przejscie_Gyirong_Rasuwagadhi"} <= areas
    members = {}
    for row in rows:
        name = row["scenariusz"]
        members[name] = set(row["dam_id"].split())
        assert len(members[name]) == int(row["razem"])
        for reach in reaches:
            assert sum(sites[key] == reach for key in members[name]) == int(row[reach])
        assert set(row["pliki"].split()) == {f"{name}_{h}m.tif" for h in (10, 12)}
    assert members["S3"] < members["S7"] < members["S9"]
    assert members["S6"] < members["S8"] < members["S10"]


def test_all_terrain_pairs_share_the_baseline_grid():
    base, grid = read_grid(DATA / "elevation.tif")
    np.testing.assert_array_equal(read_grid(DAMS / "S0.tif", grid)[0], base)
    for scenario in range(1, 11):
        previous = base
        for height in (10, 12):
            path = DAMS / f"S{scenario}_{height}m.tif"
            terrain, _ = read_grid(path, grid)
            assert np.all(terrain >= previous), path.name
            assert np.isclose((terrain - base).max(), height, atol=0.001), path.name
            previous = terrain
