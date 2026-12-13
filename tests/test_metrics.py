"""Evaluation helpers: footprint area, Wilson intervals, cluster bootstrap on a tiny synthetic set."""
import gzip
import json

import pytest

from aerial.sar_metrics import footprint_km2, wilson


def test_nadir_footprint_matches_field_of_view():
    # 25 x 20 degree field of view at 60 m straight down: 26.6 m x 21.2 m
    assert footprint_km2(60, 90) * 1e6 == pytest.approx(26.6 * 21.16, rel=0.02)


def test_footprint_grows_with_altitude_and_tilt():
    assert footprint_km2(120, 90) == pytest.approx(4 * footprint_km2(60, 90), rel=0.02)
    assert footprint_km2(60, 45) > footprint_km2(60, 90)


def test_wilson_interval():
    lo, hi = wilson(50, 100)
    assert lo < 0.5 < hi and hi - lo == pytest.approx(0.19, abs=0.01)
    assert wilson(0, 0) is None


def test_bootstrap_perfect_detector(tmp_path):
    from aerial import bootstrap

    images = [{"id": i, "file_name": f"img{i}.jpg", "width": 100, "height": 100} for i in range(12)]
    anns = [{"id": i, "image_id": i, "category_id": 0, "bbox": [10, 10, 20, 20], "area": 400, "iscrowd": 0} for i in range(12)]
    gt = tmp_path / "gt.json"
    gt.write_text(json.dumps({"images": images, "annotations": anns, "categories": [{"id": 0, "name": "person"}]}))
    dets = [{"image_id": i, "category_id": 0, "score": 0.9, "bbox": [10, 10, 20, 20]} for i in range(12)]
    p = tmp_path / "x.dets.json.gz"
    with gzip.open(p, "wt") as f:
        json.dump({"gt": str(gt), "classes": ["person"], "image_ids": list(range(12)), "dets": dets}, f)
    bootstrap.main([str(p), "--n", "20", "--workers", "1"])
    out = json.loads((tmp_path / "x.bootstrap.json").read_text())
    assert out["mAP50"] == pytest.approx(1.0) and out["mAP50_ci95"] == [1.0, 1.0]
