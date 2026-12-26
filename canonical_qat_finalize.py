#!/usr/bin/env python3
"""Merge deployment + fixed transfer baselines into canonical/results_qat.json."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from model import SmallAudioCNN
from qat import enable_qat

CAN = Path("canonical")
REL = Path("releases")
ZENODO = Path.home() / "pikachu-data" / "zenodo10433023"


@torch.no_grad()
def embed(model: torch.nn.Module, feats: np.ndarray, idx: np.ndarray, batch: int = 128):
    model.eval()
    emb, logits = [], []
    for i in range(0, len(idx), batch):
        x = torch.from_numpy(feats[idx[i : i + batch]].astype(np.float32))[:, None, :, :]
        h = model.block3(model.block2(model.block1(model.stem(x))))
        z = F.adaptive_avg_pool2d(h, 1).flatten(1)
        emb.append(z.numpy())
        logits.append(model.head(h).numpy())
    return np.concatenate(emb, axis=0), np.concatenate(logits, axis=0)


def boot_auc(y: np.ndarray, p: np.ndarray, n: int = 500, seed: int = 42):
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
    clf = LogisticRegression(max_iter=1000, C=1.0, class_weight="balanced").fit(X[tr], y[tr])
    p = clf.predict_proba(X[te])[:, 1]
    return {"auc": float(roc_auc_score(y[te], p)), "auc_ci95": boot_auc(y[te], p),
            "balanced_accuracy": float(balanced_accuracy_score(y[te], p >= 0.5)),
            "pred_std": float(p.std())}


def main() -> int:
    R = json.loads((CAN / "results_qat.json").read_text())
    pi5 = json.loads((REL / "results" / "pi5_benchmark.json").read_text())
    tfl = json.loads((REL / "smartears_qat_w48_report.json").read_text())
    esp_txt = (REL / "results" / "esp32_s3_benchmark.txt").read_text()
    mean_m = re.search(r"mean ([\d.]+) ms", esp_txt)
    p95_m = re.search(r"p95 ([\d.]+) ms", esp_txt)
    flash_m = re.search(r"Flash used: ([\d,]+) B", esp_txt)
    dram_m = re.search(r"Static DRAM: ([\d,]+) B", esp_txt)
    arena_m = re.search(r"arena: ([\d,]+) B", esp_txt)
    assert all((mean_m, p95_m, flash_m, dram_m, arena_m))
    mean_ms = float(mean_m.group(1))
    R["deployment"] = {
        "tflite": {"bytes": tfl["tflite_bytes"], "kb": tfl["tflite_kb"],
                   "input_scale": tfl["input_quantization"]["scale"], "input_zero_point": tfl["input_quantization"]["zero_point"],
                   "desktop_x86_mean_ms": tfl["latency_ms"]["mean"], "desktop_x86_p95_ms": tfl["latency_ms"]["p95"]},
        "raspberry_pi5": {"mean_ms": pi5["latency_ms"]["mean"], "p95_ms": pi5["latency_ms"]["p95"], "peak_rss_kb": pi5["peak_rss_kb"]},
        "esp32_s3_sense": {"mean_ms": mean_ms, "p95_ms": float(p95_m.group(1)),
                           "throughput_windows_per_second": round(1.0 / (mean_ms / 1000.0), 3),
                           "realtime_factor": round(5.0 / (mean_ms / 1000.0), 2),
                           "firmware_flash_bytes": int(flash_m.group(1).replace(",", "")),
                           "static_dram_bytes": int(dram_m.group(1).replace(",", "")),
                           "tensor_arena_bytes": int(arena_m.group(1).replace(",", "")),
                           "model_tflite_bytes": tfl["tflite_bytes"], "samples": 3},
        "notes": "ESP32 latency is int8 model inference on 3 precomputed quantized log-mel windows; on-device I2S frontend and energy not measured.",
    }

    # Transfer with a non-degenerate random-projection baseline
    feats = np.load(ZENODO / "features_b.npy", mmap_mode="r")
    meta = json.loads((ZENODO / "meta_b.json").read_text())
    y = np.array([m["label"] for m in meta])
    weeks = np.array([m["week"] for m in meta])
    groups = np.array([m["group"] for m in meta])
    arr = np.asarray(feats, dtype=np.float32)
    stats_feat = np.concatenate([arr.mean(axis=2), arr.std(axis=2)], axis=1)
    stats_z = (stats_feat - stats_feat.mean(0)) / (stats_feat.std(0) + 1e-6)
    rng = np.random.default_rng(1234)
    proj = rng.normal(0, 1.0 / np.sqrt(stats_z.shape[1]), size=(stats_z.shape[1], 192)).astype(np.float32)
    random_proj = stats_z @ proj

    model = SmallAudioCNN(n_classes=3, width=48)
    enable_qat(model)
    model.load_state_dict(torch.load(CAN / "primary_state.pt", map_location="cpu", weights_only=True))
    emb_trained, logits = embed(model, feats, np.arange(len(meta)))

    sources = {"trained_int8_embedding": emb_trained, "random_projection": random_proj, "logmel_mean_std": stats_feat}
    splits = {"heldout_week5": (np.where(weeks < 5)[0], np.where(weeks == 5)[0]),
              "heldout_Trt2": (np.where(groups != "Trt2")[0], np.where(groups == "Trt2")[0]),
              "heldout_Trt1": (np.where(groups != "Trt1")[0], np.where(groups == "Trt1")[0])}
    out = {"n_clips": int(len(meta)), "n_files": int(len(set(m["file"] for m in meta))),
           "zero_shot_sick_rate": {"PrS": float((logits[y == 0].argmax(1) == 1).mean()), "PoS": float((logits[y == 1].argmax(1) == 1).mean())},
           "random_baseline_note": "Untrained CNN features collapsed to near-constant values under BatchNorm+ReLU and were replaced by a fixed random Gaussian projection of z-scored log-mel summary statistics.",
           "splits": {s: {k: eval_probe(X, y, tr, te) for k, X in sources.items()} for s, (tr, te) in splits.items()}}
    R["transfer"] = out
    (CAN / "results_qat.json").write_text(json.dumps(R, indent=1))
    print("merged deployment + fixed transfer baselines", flush=True)
    for s, v in out["splits"].items():
        print(s, {k: round(x["auc"], 3) for k, x in v.items()}, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
