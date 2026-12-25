#!/usr/bin/env python3
"""Benchmark int8 TFLite model on Raspberry Pi 5 (ARM64, ai-edge-litert)."""

from __future__ import annotations

import argparse
import json
import resource
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, recall_score


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--features", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--quant", required=True)
    ap.add_argument("--out", default="pi_benchmark.json")
    args = ap.parse_args()

    from ai_edge_litert.interpreter import Interpreter

    interp = Interpreter(model_path=args.model)
    interp.allocate_tensors()
    in_d, out_d = interp.get_input_details()[0], interp.get_output_details()[0]
    scale, zp = in_d["quantization"]
    feats = np.load(args.features)
    y = np.load(args.labels)
    if feats.ndim == 3:
        feats = feats[:, :, :, None]
    q = np.clip(np.round(feats / scale + zp), -128, 127).astype(np.int8)

    logits = []
    for i in range(len(q)):
        interp.set_tensor(in_d["index"], q[i : i + 1])
        interp.invoke()
        logits.append(interp.get_tensor(out_d["index"])[0])
    logits = np.asarray(logits)
    pred = logits.argmax(axis=1)
    non_sick = y != 1
    metrics = {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro")),
        "sick_recall": float(recall_score(y == 1, pred == 1, zero_division=0)),
        "false_alarms_per_hour_proxy": float(np.mean(pred[non_sick] == 1) * 720.0),
    }

    # Warm-up then 300 timed invokes
    for _ in range(30):
        interp.set_tensor(in_d["index"], q[:1])
        interp.invoke()
    lat = []
    for i in range(300):
        t0 = time.perf_counter()
        interp.set_tensor(in_d["index"], q[i % len(q) : i % len(q) + 1])
        interp.invoke()
        lat.append((time.perf_counter() - t0) * 1000.0)

    report = {
        "hardware": "Raspberry Pi 5 (aarch64, Cortex-A76, 4 vCPU, 8GB RAM)",
        "runtime": "ai-edge-litert",
        "model_bytes": Path(args.model).stat().st_size,
        "input_shape": in_d["shape"].__str__(),
        "input_scale": float(scale),
        "input_zero_point": int(zp),
        "n_samples": int(len(y)),
        "metrics": metrics,
        "latency_ms": {"mean": float(np.mean(lat)), "p50": float(np.percentile(lat, 50)), "p95": float(np.percentile(lat, 95)), "max": float(np.max(lat))},
        "peak_rss_kb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }
    Path(args.out).write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
