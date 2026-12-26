#!/usr/bin/env python3
"""Transfer to Zenodo 10433023 with random-init and hand-crafted feature baselines.

Merges results into canonical/results.json under 'transfer'.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from model import SmallAudioCNN
from qat import enable_qat

ROOT = Path(os.environ.get("ZENODO_B_DIR", str(Path.home() / "pikachu-data" / "zenodo10433023")))
CAN = Path("canonical")


@torch.no_grad()
def embed(model: torch.nn.Module, feats: np.ndarray, idx: np.ndarray, batch: int = 128):
    model.eval()
    emb, logits = [], []
    for i in range(0, len(idx), batch):
        x = torch.from_numpy(feats[idx[i : i + batch]].astype(np.float32))[:, None, :, :]
        h = model.stem(x)
        h = model.block1(h)
        h = model.block2(h)
        h = model.block3(h)
        z = F.adaptive_avg_pool2d(h, 1).flatten(1)
        emb.append(z.numpy())
        logits.append(model.head(h).numpy())
    return np.concatenate(emb, axis=0), np.concatenate(logits, axis=0)


def boot_auc(y: np.ndarray, p: np.ndarray, n: int = 500, seed: int = 42) -> list[float]:
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        vals.append(float(roc_auc_score(y[idx], p[idx])))
    vals.sort()
    return [vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals))]]


def eval_probe(X: np.ndarray, y: np.ndarray, tr: np.ndarray, te: np.ndarray) -> dict:
    clf = LogisticRegression(max_iter=1000, C=1.0, class_weight="balanced")
    clf.fit(X[tr], y[tr])
    p = clf.predict_proba(X[te])[:, 1]
    return {
        "auc": float(roc_auc_score(y[te], p)),
        "auc_ci95": boot_auc(y[te], p),
        "balanced_accuracy": float(balanced_accuracy_score(y[te], p >= 0.5)),
    }


def main() -> int:
    R = json.loads((CAN / "results.json").read_text())
    chosen = R["model_selection"]["chosen"]
    width = int(chosen.split("_")[0].replace("width", ""))
    qat = "qat" in chosen
    feats = np.load(ROOT / "features_b.npy", mmap_mode="r")
    meta = json.loads((ROOT / "meta_b.json").read_text())
    y = np.array([m["label"] for m in meta])
    weeks = np.array([m["week"] for m in meta])
    groups = np.array([m["group"] for m in meta])

    model = SmallAudioCNN(n_classes=3, width=width)
    if qat:
        enable_qat(model)
    model.load_state_dict(torch.load(CAN / "selected_state.pt", map_location="cpu", weights_only=True))
    emb_trained, logits = embed(model, feats, np.arange(len(meta)))

    torch.manual_seed(1234)
    rnd = SmallAudioCNN(n_classes=3, width=width)
    if qat:
        enable_qat(rnd)
    emb_random, _ = embed(rnd, feats, np.arange(len(meta)))

    arr = np.asarray(feats, dtype=np.float32)
    emb_stats = np.concatenate([arr.mean(axis=2), arr.std(axis=2)], axis=1)  # 64+64 = 128

    sources = {"trained_embedding": emb_trained, "random_init_embedding": emb_random, "logmel_mean_std": emb_stats}
    splits = {
        "heldout_week5": (np.where(weeks < 5)[0], np.where(weeks == 5)[0]),
        "heldout_Trt2": (np.where(groups != "Trt2")[0], np.where(groups == "Trt2")[0]),
        "heldout_Trt1": (np.where(groups != "Trt1")[0], np.where(groups == "Trt1")[0]),
    }
    out = {
        "n_clips": int(len(meta)), "n_files": int(len(set(m["file"] for m in meta))),
        "zero_shot_sick_rate": {"PrS": float((logits[y == 0].argmax(axis=1) == 1).mean()), "PoS": float((logits[y == 1].argmax(axis=1) == 1).mean())},
        "splits": {},
    }
    for sname, (tr, te) in splits.items():
        out["splits"][sname] = {vname: eval_probe(X, y, tr, te) for vname, X in sources.items()}
        print(sname, {k: round(v["auc"], 3) for k, v in out["splits"][sname].items()}, flush=True)
    R["transfer"] = out
    (CAN / "results.json").write_text(json.dumps(R, indent=1))
    print("merged transfer into canonical/results.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
