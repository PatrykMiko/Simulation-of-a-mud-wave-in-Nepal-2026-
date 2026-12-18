"""Reproduce the two archived footprint tables on the common 30 m grid."""
import csv
import json
from pathlib import Path
import sys

import numpy as np
import rasterio

from .metrics import confusion

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/nepal/derived/v2/copernicus"
RAVAFLOW = ROOT / "ravaflow/results/final_30m_15480s"
SCIDDICA = ROOT / "sciddica_ss3/results/calibrated_30m_eq"


def read_grid(path, grid=None):
    with rasterio.open(path) as src:
        if (src.crs != rasterio.crs.CRS.from_epsg(32645)
                or src.transform[:2] != (30, 0) or src.transform[3:5] != (0, -30)):
            raise ValueError(f"Expected a north-up 30 m UTM 45N grid in {path}")
        if grid is not None and (src.shape, src.transform) != grid:
            raise ValueError(f"Raster is not aligned with the reference extent: {path}")
        return src.read(1, masked=True).filled(-9999), (src.shape, src.transform)


def comparison_rows():
    ref, grid = read_grid(DATA / "reference_extent.tif")
    source, _ = read_grid(DATA / "release_height.tif", grid)
    valid = (ref >= 0) & (source == 0)
    mapped = ref > 0
    report = json.loads((RAVAFLOW / "report.json").read_text())
    x = grid[1].c + (np.arange(ref.shape[1]) + 0.5) * grid[1].a
    west = x < report["holdout_west_of_x"]
    sectors = {"Eastern": valid & ~west, "Western": valid & west, "Entire": valid}
    cell_km2 = grid[1].a ** 2 / 1e6
    for model, path in (("r.avaflow", RAVAFLOW / "hflow_max.tif"),
                        ("SCIDDICA-SS3", SCIDDICA / "max_depth_frames.tif")):
        depth, _ = read_grid(path, grid)
        # Keep the same evaluation mask even at the edge of the hexagonal domain.
        wet = depth >= 0.10
        for sector, mask in sectors.items():
            counts = confusion(wet, mapped, mask)
            tp, fp, fn = counts["tp"], counts["fp"], counts["fn"]
            yield {
                "model": model, "sector": sector,
                "mapped_km2": round((tp + fn) * cell_km2, 4),
                "simulated_km2": round((tp + fp) * cell_km2, 4),
                "overlap_km2": round(tp * cell_km2, 4),
                "excess_km2": round(fp * cell_km2, 4),
                "missed_km2": round(fn * cell_km2, 4),
                "iou": round(tp / (tp + fp + fn), 6),
            }


if __name__ == "__main__":
    rows = list(comparison_rows())
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
