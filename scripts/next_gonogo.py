"""Go / no-go numbers before POP (DECISIONS.md, "Go or no-go before POP is opened"). Reads the evaluate.py outputs of
the new models; nothing is retrained or rescored. -> results/next/gonogo.json

Go only if both hold, averaged over seeds 0, 1, 2:
  * next_new person AP50 on the HIT-UAV official split >= 0.93
  * mean(next_new on AIResQ, MONET) >= mean(next_ctrl on AIResQ, MONET) - 0.03   (both tile320)
The rules do not say whether the HIT-UAV score is whole-image or tile320, so both are written; "go_whole" and
"go_tile320" use the whole-image and the tile320 HIT-UAV score. Which one counts is decided before this runs.
MONET scores of every new model are also listed beside hituav_only.
"""
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ICLOUD = Path.home() / "Library/Mobile Documents/com~apple~CloudDocs/drone test /aerial-awareness/results"


def ap(model, split):
    for base in (REPO / "results", ICLOUD):
        f = base / model / f"{split}.json"
        if f.exists():
            return json.loads(f.read_text())["person"]["mAP50"]
    return None


def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 4) if xs else None


models = [f"next_new_s{k}" for k in range(3)] + [f"next_ctrl_s{k}" for k in range(3)] + ["next_ablA_s0", "next_ablB_s0"]
rows = {m: {"hituav_whole": ap(m, "test_hituav_official"), "hituav_tile320": ap(m, "test_hituav_official-tile320"),
            "airesq_tile320": ap(m, "test_airesq-tile320"), "monet_tile320": ap(m, "standin_monet-tile320")} for m in models}
rows["hituav_only"] = {"hituav_whole": ap("hituav_only", "test_hituav_official"), "monet_tile320": ap("hituav_only", "standin_monet-tile320"),
                       "airesq_tile320": ap("hituav_only", "test_airesq-tile320")}
new = [rows[f"next_new_s{k}"] for k in range(3)]
ctrl = [rows[f"next_ctrl_s{k}"] for k in range(3)]
am = lambda r: mean([r["airesq_tile320"], r["monet_tile320"]])
out = {"per_model": rows,
       "next_new_hituav_whole": mean([r["hituav_whole"] for r in new]),
       "next_new_hituav_tile320": mean([r["hituav_tile320"] for r in new]),
       "next_new_airesq_monet": mean([am(r) for r in new]), "next_ctrl_airesq_monet": mean([am(r) for r in ctrl])}
gap_ok = (out["next_new_airesq_monet"] is not None and out["next_ctrl_airesq_monet"] is not None
          and out["next_new_airesq_monet"] >= out["next_ctrl_airesq_monet"] - 0.03)
out["go_whole"] = bool(gap_ok and (out["next_new_hituav_whole"] or 0) >= 0.93)
out["go_tile320"] = bool(gap_ok and (out["next_new_hituav_tile320"] or 0) >= 0.93)
(REPO / "results/next/gonogo.json").write_text(json.dumps(out, indent=1) + "\n")
print(json.dumps(out, indent=1))
