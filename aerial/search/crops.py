"""Second opinion on every place: is this crop a person, an animal or background?

Two-look voting removes random blips but not steady decoys (a sun-warmed rock, a bedded-down deer)
that show up on every pass. This small classifier looks at a crop three times the box size (context
helps), resized to 96 x 96, plus the box's size and aspect ratio, and answers person / animal /
background. An "animal" verdict goes on the map as wildlife, not in the bin.

    PY=".../drone-detector/.venv-rfdetr/bin/python"
    $PY -m aerial.search.crops build        # crops from core_v1_tierA, split by flight / video
    $PY -m aerial.search.crops train        # ResNet-18 (ImageNet weights), CPU is fine
    $PY -m aerial.search.crops eval         # confusion matrix on the held-out thermal test videos

Data: person crops from HIT-UAV and BIRDSAI, animal crops from BIRDSAI, background crops from
vehicles and from random patches with no labelled object. Splits follow core_v1_tierA, whose BIRDSAI
validation and test sets are whole videos the training set never saw. Detector false alarms (hard
negatives) get added to "background" once the thermal model has finished training.
"""

from __future__ import annotations

import json
import os
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(os.environ.get("AA_DATA", Path.home() / "datasets/aerial-awareness"))
DATA = ROOT / "coco/core_v1_tierA"
OUT = ROOT / "crops/v1"
REPO = Path(__file__).resolve().parents[2]
LABELS = ("person", "animal", "background")
SIZE, CONTEXT = 96, 3.0
CAP = {"train": 15000, "valid": 3000, "test_thermal": 6000}


def crop(img, box, context=CONTEXT, size=SIZE):
    x, y, w, h = box
    s = max(w, h) * context
    s = max(s, 24)
    cx, cy = x + w / 2, y + h / 2
    return img.crop((int(cx - s / 2), int(cy - s / 2), int(cx + s / 2), int(cy + s / 2))).resize((size, size), Image.BILINEAR)


def build():
    rng = random.Random(0)
    for split, cap in CAP.items():
        j = json.loads((DATA / split / "_annotations.coco.json").read_text())
        classes = json.loads((DATA / "stats.json").read_text())["classes"]
        by_img = {}
        for a in j["annotations"]:
            by_img.setdefault(a["image_id"], []).append(a)
        items = {k: [] for k in LABELS}
        for im in j["images"]:
            anns = by_img.get(im["id"], [])
            for a in anns:
                c = classes[a["category_id"]]
                lab = c if c in ("person", "animal") else "background"
                items[lab].append((im, a["bbox"]))
            # one random empty patch per image, sized like a typical person box
            if anns or rng.random() < 0.5:
                for _ in range(5):
                    w = h = rng.uniform(6, 30)
                    x, y = rng.uniform(0, im["width"] - w), rng.uniform(0, im["height"] - h)
                    if all(_iou((x, y, w, h), a["bbox"]) == 0 and _dist((x, y, w, h), a["bbox"]) > 2 * max(w, a["bbox"][2]) for a in anns):
                        items["background"].append((im, [x, y, w, h])); break
        meta = []
        out = OUT / split
        for lab in LABELS:
            (out / lab).mkdir(parents=True, exist_ok=True)
            rng.shuffle(items[lab])
            for k, (im, box) in enumerate(items[lab][:cap]):
                with Image.open(DATA / split / im["file_name"]) as f:
                    c = crop(f.convert("L"), box)
                name = f"{lab}/{k:06d}.png"
                c.save(out / name)
                meta.append({"file": name, "label": lab, "w": box[2], "h": box[3], "source": im.get("source")})
        (out / "meta.json").write_text(json.dumps(meta))
        print(split, {lab: min(cap, len(items[lab])) for lab in LABELS}, flush=True)


def _iou(a, b):
    ax0, ay0, aw, ah = a; bx0, by0, bw, bh = b
    iw = max(0, min(ax0 + aw, bx0 + bw) - max(ax0, bx0)); ih = max(0, min(ay0 + ah, by0 + bh) - max(ay0, by0))
    return iw * ih / (aw * ah + bw * bh - iw * ih + 1e-9)


def _dist(a, b):
    return np.hypot(a[0] + a[2] / 2 - b[0] - b[2] / 2, a[1] + a[3] / 2 - b[1] - b[3] / 2)


# ------------------------------------------------------------------ model
def _model():
    import torch
    import torchvision

    class Net(torch.nn.Module):
        def __init__(self, pretrained=True):
            super().__init__()
            w = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
            self.body = torchvision.models.resnet18(weights=w)
            self.body.fc = torch.nn.Identity()
            self.head = torch.nn.Sequential(torch.nn.Linear(512 + 3, 128), torch.nn.ReLU(), torch.nn.Linear(128, 3))

        def forward(self, x, geo):
            return self.head(torch.cat([self.body(x), geo], 1))
    return Net


def _load(split, aug=False):
    import torch
    meta = json.loads((OUT / split / "meta.json").read_text())
    X = np.stack([np.asarray(Image.open(OUT / split / m["file"]), np.float32) / 255 for m in meta])
    geo = np.array([[np.log1p(m["w"]), np.log1p(m["h"]), np.log(max(m["w"], 1) / max(m["h"], 1))] for m in meta], np.float32)
    y = np.array([LABELS.index(m["label"]) for m in meta])
    return torch.tensor(X)[:, None].repeat(1, 3, 1, 1), torch.tensor(geo), torch.tensor(y), meta


def train(epochs=8, device="cpu"):
    import torch
    torch.manual_seed(0)
    torch.set_num_threads(6)
    Xtr, Gtr, ytr, _ = _load("train")
    Xva, Gva, yva, _ = _load("valid")
    mean, std = torch.tensor([0.485, 0.456, 0.406])[None, :, None, None], torch.tensor([0.229, 0.224, 0.225])[None, :, None, None]
    net = _model()().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * (len(ytr) // 128 + 1))
    counts = torch.bincount(ytr, minlength=3).float()
    lossf = torch.nn.CrossEntropyLoss(weight=(counts.sum() / counts / 3))
    best = 0
    for ep in range(epochs):
        net.train(); perm = torch.randperm(len(ytr))
        for i in range(0, len(perm), 128):
            b = perm[i:i + 128]
            x = Xtr[b]
            if True:  # thermal-safe augmentation: horizontal flip, polarity inversion, brightness/contrast
                flip = torch.rand(len(b)) < 0.5; x[flip] = x[flip].flip(3)
                inv = torch.rand(len(b)) < 0.3; x[inv] = 1 - x[inv]
                x = (x * (0.8 + 0.4 * torch.rand(len(b), 1, 1, 1)) + 0.1 * (torch.rand(len(b), 1, 1, 1) - 0.5)).clamp(0, 1)
            out = net(((x - mean) / std).to(device), Gtr[b].to(device))
            loss = lossf(out, ytr[b].to(device)); opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        acc = _eval(net, Xva, Gva, yva, mean, std, device)["balanced_accuracy"]
        print(f"epoch {ep} loss {loss.item():.3f} valid balanced acc {acc:.3f}", flush=True)
        if acc >= best:
            best = acc; torch.save(net.state_dict(), ROOT / "models/crop_classifier_v1.pth")
    print("best valid balanced accuracy", round(best, 4))


def _eval(net, X, G, y, mean, std, device):
    import torch
    net.eval(); P = []
    with torch.no_grad():
        for i in range(0, len(y), 256):
            P.append(torch.softmax(net(((X[i:i + 256] - mean) / std).to(device), G[i:i + 256].to(device)), 1).cpu())
    P = torch.cat(P).numpy(); pred = P.argmax(1); yy = y.numpy()
    cm = np.zeros((3, 3), int)
    for t, p in zip(yy, pred):
        cm[t, p] += 1
    rec = cm.diagonal() / cm.sum(1).clip(1)
    return {"balanced_accuracy": float(rec.mean()), "confusion": cm.tolist(), "recall": dict(zip(LABELS, rec.round(4).tolist())), "P": P}


def evaluate(device="cpu"):
    import torch
    Xte, Gte, yte, meta = _load("test_thermal")
    mean, std = torch.tensor([0.485, 0.456, 0.406])[None, :, None, None], torch.tensor([0.229, 0.224, 0.225])[None, :, None, None]
    net = _model()(pretrained=False); net.load_state_dict(torch.load(ROOT / "models/crop_classifier_v1.pth")); net.to(device)
    r = _eval(net, Xte, Gte, yte, mean, std, device)
    P, yy = r.pop("P"), yte.numpy()
    # the alarm rule: keep a place if p(person) >= 0.5
    keep = P[:, 0] >= 0.5
    r["alarm_rule_p_person_ge_0.5"] = {
        "people_kept": round(float(keep[yy == 0].mean()), 4),
        "animals_kept_as_person": round(float(keep[yy == 1].mean()), 4),
        "background_kept_as_person": round(float(keep[yy == 2].mean()), 4)}
    src = np.array([m.get("source") for m in meta])
    r["per_source_people_kept"] = {s: round(float(keep[(yy == 0) & (src == s)].mean()), 4) for s in sorted(set(src)) if ((yy == 0) & (src == s)).any()}
    r["labels"] = LABELS
    out = REPO / "results/search"; out.mkdir(parents=True, exist_ok=True)
    (out / "crop_classifier_test_thermal.json").write_text(json.dumps(r, indent=1))
    print(json.dumps(r, indent=1))


if __name__ == "__main__":
    {"build": build, "train": train, "eval": evaluate}[sys.argv[1]]()
