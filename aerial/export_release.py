"""Turn a training checkpoint into the file that gets published, and refuse if its origin is wrong.

    python -m aerial.export_release SRC.pth OUT.pth --run-json RUN.json

The published license depends on what the model was fine-tuned from: only a model started from the
public Apache-2.0 RF-DETR checkpoint may be released for any use (thermal_v1 and thermal_v2 inherit
VisDrone's non-commercial limit through core_v1). So the starting weights recorded inside the checkpoint
and in the run's run.json must both be the public file, and the training data must be HIT-UAV only.
The output keeps the weights and the settings needed to load them, and drops everything else
(optimizer state, training settings, file paths). Runs on the CPU.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PureWindowsPath

PUBLIC_BASE = "rf-detr-large-2026.pth"
DATASET = "hituav_only"


def basename(p) -> str:
    return PureWindowsPath(str(p)).name  # handles / and \


def origin_problems(ckpt: dict, run: dict) -> list[str]:
    """Reasons this checkpoint must not be published under a permissive license; empty means none found."""
    out = []
    for where, start in (("checkpoint", (ckpt.get("model_config") or {}).get("pretrain_weights")),
                         ("run.json", run.get("start_weights"))):
        if basename(start) != PUBLIC_BASE:
            out.append(f"{where}: started from {start!r}, expected {PUBLIC_BASE}")
    for where, data in (("checkpoint", (ckpt.get("args") or {}).get("dataset_dir")),
                        ("run.json", run.get("dataset_dir"))):
        if basename(data) != DATASET:
            out.append(f"{where}: trained on {data!r}, expected {DATASET}")
    return out


def slim(ckpt: dict) -> dict:
    """The published checkpoint: same weights, no paths and no training state."""
    args, cfg = ckpt.get("args") or {}, dict(ckpt.get("model_config") or {})
    cfg.pop("device", None)
    cfg["pretrain_weights"] = None
    return {"model": ckpt["model"], "args": {"class_names": list(args["class_names"])}, "model_config": cfg,
            "model_name": ckpt.get("model_name"), "rfdetr_version": ckpt.get("rfdetr_version")}


def main(argv=None) -> None:
    import torch

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--run-json", type=Path, required=True)
    a = ap.parse_args(argv)

    # weights_only=False can run code from the file: only use this on checkpoints you trained yourself
    ckpt = torch.load(a.src, map_location="cpu", weights_only=False)
    problems = origin_problems(ckpt, json.loads(a.run_json.read_text()))
    if problems:
        raise SystemExit("NOT exported:\n  " + "\n  ".join(problems))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(slim(ckpt), a.out)
    back = torch.load(a.out, map_location="cpu", weights_only=True)
    same = back["model"].keys() == ckpt["model"].keys() and all(
        torch.equal(v, ckpt["model"][k]) for k, v in back["model"].items())
    if not same:
        a.out.unlink()
        raise SystemExit("NOT exported: the saved weights differ from the source")
    print(json.dumps({"file": a.out.name, "bytes": a.out.stat().st_size,
                      "sha256": hashlib.sha256(a.out.read_bytes()).hexdigest(),
                      "classes": back["args"]["class_names"], "resolution": back["model_config"].get("resolution"),
                      "weights_identical_to_source": True}, indent=2))


if __name__ == "__main__":
    main()
