"""Train the shared core detector (RF-DETR, Apache-2.0 sizes only).

    python -m aerial.train_core                       # full run on core_v1
    python -m aerial.train_core --data .../core_v1_tierA --name tierA
    python -m aerial.train_core --resume              # continue the last run from its newest checkpoint

Defaults favour accuracy over speed: RF-DETR Large at 704 px (small objects seen from 60-130 m need
pixels), COCO-pretrained weights (they already know person, car, truck, bus, bicycle, motorcycle and
animals), long patience so a dip in validation does not end the run early (that cut drone-detector v2
short), a checkpoint every epoch so a crash or reboot loses at most one epoch.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import time
from pathlib import Path

ROOT = Path(os.environ.get("AA_DATA", Path.home() / "datasets/aerial-awareness"))
SIZES = ("nano", "small", "medium", "large")  # Apache-2.0 only; never rfdetr[plus]


def newest_checkpoint(run_dir: Path) -> Path | None:
    cks = sorted(run_dir.glob("checkpoint*.ckpt"), key=lambda p: p.stat().st_mtime)
    return cks[-1] if cks else None


# Thermal-style photometric augmentation (frozen 2026-12-13, DECISIONS.md). No inversion: every person in
# AIResQ, WiSARD and the training sets is warmer than its surroundings. The test sets are darker overall
# (mean grey 87 vs 128), so brightness and gamma ranges lean dark.
THERMAL_AUG = {
    "HorizontalFlip": {"p": 0.5},
    "VerticalFlip": {"p": 0.5},
    "RandomBrightnessContrast": {"brightness_limit": [-0.35, 0.15], "contrast_limit": 0.3, "p": 0.6},
    "RandomGamma": {"gamma_limit": [70, 150], "p": 0.3},
    "GaussianBlur": {"blur_limit": [3, 5], "p": 0.15},
    "Downscale": {"scale_range": [0.5, 0.9], "p": 0.15},
    "GaussNoise": {"std_range": [0.01, 0.05], "p": 0.2},
    "ImageCompression": {"quality_range": [50, 95], "p": 0.2},
}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=ROOT / "coco/core_v1")
    ap.add_argument("--name", default="core_v1")
    ap.add_argument("--size", default="large", choices=SIZES)
    ap.add_argument("--resolution", type=int, default=704)
    ap.add_argument("--weights", type=Path, default=ROOT / "weights/rf-detr-large-2026.pth",
                    help="starting weights (default: COCO-pretrained RF-DETR Large)")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--run-root", default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--multi-scale", default="per-batch", choices=("off", "per-batch", "per-sample"),
                    help="off on Apple MPS: every new input shape adds MPS graphs that are never freed")
    ap.add_argument("--scheduler", default="step", choices=("step", "cosine"))
    ap.add_argument("--lr-drop", type=int, default=0, help="step schedule: cut the lr 10x at this epoch (RF-DETR default 100)")
    ap.add_argument("--skip-best", type=int, default=0, help="ignore the first N epochs when picking the best")
    ap.add_argument("--clear-cache-every", type=int, default=0,
                    help="run torch.mps.empty_cache() every N optimizer steps (PyTorch >= 2.13 also frees the graph cache)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--aug", default=None, choices=(None, "thermal"),
                    help="thermal: flips plus brightness, gamma, contrast, blur, downscale, noise and JPEG (DECISIONS.md)")
    ap.add_argument("--final", default="best", choices=("best", "last_ema"),
                    help="best (default): best validation EMA checkpoint, early stopping on. last_ema: no early "
                    "stopping; the model is last_ema.pth, the averaged (EMA) weights after the last epoch")
    a = ap.parse_args(argv)

    import rfdetr
    import torch

    if a.clear_cache_every and torch.backends.mps.is_available():
        from torch.optim.optimizer import register_optimizer_step_post_hook
        steps = [0]

        def _clear(opt, args, kwargs):
            steps[0] += 1
            if steps[0] % a.clear_cache_every == 0:
                torch.mps.synchronize()
                torch.mps.empty_cache()
                if hasattr(torch.mps, "clear_graph_cache"):
                    torch.mps.clear_graph_cache()

        register_optimizer_step_post_hook(_clear)

    device = a.device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    classes = json.loads((a.data / "stats.json").read_text())["classes"]
    run_dir = (Path(a.run_root) if a.run_root else ROOT / "runs") / a.name
    run_dir.mkdir(parents=True, exist_ok=True)
    cls = getattr(rfdetr, f"RFDETR{a.size.capitalize()}")
    model = cls(resolution=a.resolution, pretrain_weights=str(a.weights), num_classes=len(classes))
    resume = newest_checkpoint(run_dir) if a.resume else None
    settings = dict(
        dataset_dir=str(a.data), output_dir=str(run_dir), class_names=classes,
        epochs=a.epochs, batch_size=a.batch, grad_accum_steps=a.grad_accum, lr=a.lr,
        warmup_epochs=1.0, device=device, num_workers=a.workers,
        early_stopping=a.final == "best", early_stopping_patience=a.patience, early_stopping_use_ema=True,
        checkpoint_interval=1, eval_max_dets=500, log_per_class_metrics=True,
        tensorboard=False, progress_bar="tqdm", seed=a.seed,
        multi_scale=a.multi_scale, lr_scheduler=a.scheduler, skip_best_epochs=a.skip_best,
    )
    if a.aug == "thermal":
        settings["aug_config"] = THERMAL_AUG
        settings["augmentation_backend"] = "albumentations"
    if a.lr_drop:
        settings["lr_scheduler_kwargs"] = {"lr_drop": a.lr_drop}
    if resume:
        settings["resume"] = str(resume)
        print(f"resuming from {resume}")
    meta = {k: v for k, v in settings.items()} | {
        "architecture": f"RF-DETR {a.size}", "licence": "Apache-2.0 (code and base weights)",
        "resolution": a.resolution, "start_weights": str(a.weights), "torch": torch.__version__,
        "clear_cache_every": a.clear_cache_every, "final": a.final, "started": time.strftime("%F %T"),
    }
    h = hashlib.sha256()
    with open(a.weights, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    meta["start_weights_sha256"] = h.hexdigest()
    old = json.loads((run_dir / "run.json").read_text()) if resume and (run_dir / "run.json").exists() else {}
    if old:  # keep the first start and every resume, instead of overwriting them
        meta["first_started"] = old.get("first_started", old.get("started"))
        meta["resumes"] = old.get("resumes", []) + [{"at": meta["started"], "from": str(resume)}]
    (run_dir / "run.json").write_text(json.dumps(meta, indent=2, default=str) + "\n")
    t0 = time.time()
    model.train(**settings)
    hours = round((time.time() - t0) / 3600, 2)
    if a.final == "last_ema":
        best = run_dir / "last_ema.pth"
        if not best.exists():
            raise SystemExit(f"--final last_ema: {best} was not written")
    else:
        best = next((p for p in (run_dir / "checkpoint_best_ema.pth", run_dir / "checkpoint_best_total.pth") if p.exists()), None)
    out = ROOT / "models" / f"{a.name}-rfdetr-{a.size}.pth"
    out.parent.mkdir(parents=True, exist_ok=True)
    if best:
        shutil.copy2(best, out)
    meta |= {"train_hours": hours, "best_checkpoint": str(best), "model": str(out), "finished": time.strftime("%F %T")}
    (run_dir / "run.json").write_text(json.dumps(meta, indent=2, default=str) + "\n")
    print(f"TRAINING DONE {out} ({hours} h on {device})")


if __name__ == "__main__":
    main()
