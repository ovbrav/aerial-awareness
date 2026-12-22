"""The release export must refuse any model whose origin would make a permissive license wrong."""
from aerial.export_release import origin_problems, slim


def ckpt(start="/Users/x/weights/rf-detr-large-2026.pth", data="/Users/x/coco/hituav_only"):
    return {"model": {"w": 1}, "optimizer": {"big": 1}, "epoch": 3, "model_name": "RFDETRLarge", "rfdetr_version": "1.13.1",
            "args": {"dataset_dir": data, "output_dir": "/Users/x/runs", "class_names": ["person", "bicycle"]},
            "model_config": {"pretrain_weights": start, "device": "mps", "resolution": 896, "num_queries": 300}}


def run(start="/Users/x/weights/rf-detr-large-2026.pth", data="/Users/x/coco/hituav_only"):
    return {"start_weights": start, "dataset_dir": data}


def test_public_start_and_hituav_data_pass():
    assert origin_problems(ckpt(), run()) == []


def test_non_commercial_start_is_refused():
    bad = "/Users/x/models/core_v1-rfdetr-large.pth"
    assert len(origin_problems(ckpt(start=bad), run(start=bad))) == 2
    assert len(origin_problems(ckpt(start=bad), run())) == 1  # the two records disagree


def test_other_training_data_and_missing_records_are_refused():
    assert origin_problems(ckpt(data="/Users/x/coco/thermal_v1"), run())
    assert len(origin_problems({"model": {}}, {})) == 4


def test_slim_keeps_weights_and_drops_paths():
    out = slim(ckpt())
    assert out["model"] == {"w": 1} and out["args"] == {"class_names": ["person", "bicycle"]}
    assert "/Users" not in str(out) and "optimizer" not in out and out["model_config"]["resolution"] == 896
