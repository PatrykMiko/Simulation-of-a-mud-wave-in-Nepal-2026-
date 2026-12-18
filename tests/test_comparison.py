"""Cross-check the manuscript tables against both model archives."""
import json

import pytest

from ravaflow_tools import compare


def test_common_grid_footprints():
    rows = {(r["model"], r["sector"]): r for r in compare.comparison_rows()}
    reports = {
        "r.avaflow": json.loads((compare.RAVAFLOW / "report.json").read_text())["metrics"]["all"],
        "SCIDDICA-SS3": json.loads((compare.SCIDDICA / "metrics.json").read_text())[
            "comparison_square_30m_outside_source"
        ],
    }
    for model, report in reports.items():
        total = rows[model, "Entire"]
        assert total["iou"] == pytest.approx(report["jaccard"], abs=5e-7)
        for area, key in (("overlap_km2", "tp"), ("excess_km2", "fp"), ("missed_km2", "fn")):
            assert total[area] == pytest.approx(report[key] * 0.0009)
            assert total[area] == pytest.approx(rows[model, "Eastern"][area] + rows[model, "Western"][area])
        assert rows[model, "Eastern"]["mapped_km2"] == 20.4948
        assert rows[model, "Western"]["mapped_km2"] == 6.8166
