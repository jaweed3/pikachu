#!/usr/bin/env python3
"""Port trained PyTorch QAT SmallAudioCNN(width=48) to int8 TFLite and evaluate.

Run on pc-putih with the export venv:
    ~/pikachu-export/.venv/bin/python export_tflite.py \
        --state /path/to/model_node_grouped.pt --out outputs/smartears_qat_w48.tflite
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, f1_score, recall_score, roc_auc_score, confusion_matrix

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

# PyTorch model definition lives in the committed training tree; import only the pure modules.
import torch
import torch.nn as nn

from model import SmallAudioCNN
from qat import QConv2d, QLinear, enable_qat, fake_quant_int8
from smartears_data import CLIP_SECONDS, LABELS, build_splits, ensure_features, load_manifest

WIDTH = 48


def pt_conv_w(w: torch.Tensor, depthwise: bool = False) -> np.ndarray:
    arr = w.detach().cpu().numpy()
    if depthwise:
        return np.transpose(arr, (2, 3, 0, 1))  # (cin,1,kH,kW) -> (kH,kW,cin,1)
    return np.transpose(arr, (2, 3, 1, 0))  # (cout,cin,kH,kW) -> (kH,kW,cin,cout)


def pt_bn_params(bn: nn.BatchNorm2d) -> list[np.ndarray]:
    return [bn.weight.detach().cpu().numpy(), bn.bias.detach().cpu().numpy(), bn.running_mean.detach().cpu().numpy(), bn.running_var.detach().cpu().numpy()]


def collect_pt_modules(model: nn.Module) -> list:
    seq = [model.stem[0], model.stem[1]]
    for blk in (model.block1, model.block2, model.block3):
        seq.extend([blk.dw, blk.bn1, blk.pw, blk.bn2])
    seq.append(model.head[3])
    return seq


def build_keras_model(pt_seq: list, width: int = WIDTH):
    inp = tf.keras.Input(shape=(64, 313, 1), name="logmel")
    x = inp
    k_layers = []

    def add_conv(name, filt, kernel, depthwise=False, pw=False):
        nonlocal x
        if depthwise:
            lay = tf.keras.layers.DepthwiseConv2D(kernel, padding="same", use_bias=False, name=name)
        else:
            lay = tf.keras.layers.Conv2D(filt, kernel, padding="same" if kernel > 1 else "valid", use_bias=False, name=name)
        x = lay(x)
        k_layers.append(lay)
        pt = pt_seq[len(k_layers) - 1]
        w_q = fake_quant_int8(pt.conv.weight, per_channel=True)
        if depthwise:
            lay.set_weights([pt_conv_w(w_q, depthwise=True)])
        else:
            lay.set_weights([pt_conv_w(w_q)])

    def add_bn(name):
        nonlocal x
        lay = tf.keras.layers.BatchNormalization(epsilon=1e-5, name=name)
        x = lay(x)
        k_layers.append(lay)
        pt = pt_seq[len(k_layers) - 1]
        lay.set_weights(pt_bn_params(pt))

    # stem
    add_conv("stem_conv", width, 3)
    add_bn("stem_bn")
    x = tf.keras.layers.ReLU()(x)
    x = tf.keras.layers.MaxPool2D(2, 2)(x)
    # blocks
    specs = [(width, width * 2, True), (width * 2, width * 4, True), (width * 4, width * 4, False)]
    for i, (cin, cout, pool) in enumerate(specs, 1):
        add_conv(f"b{i}_dw", cin, 3, depthwise=True)
        add_bn(f"b{i}_bn1")
        x = tf.keras.layers.ReLU()(x)
        add_conv(f"b{i}_pw", cout, 1)
        add_bn(f"b{i}_bn2")
        x = tf.keras.layers.ReLU()(x)
        if pool:
            x = tf.keras.layers.MaxPool2D(2, 2)(x)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    dense = tf.keras.layers.Dense(len(LABELS), name="logits")
    x = dense(x)
    k_layers.append(dense)
    pt = pt_seq[len(k_layers) - 1]
    w_q = fake_quant_int8(pt.linear.weight, per_channel=True).detach().cpu().numpy()
    dense.set_weights([np.transpose(w_q, (1, 0)), pt.linear.bias.detach().cpu().numpy()])
    return tf.keras.Model(inp, x, name="smartears_qat_w48")


@torch.no_grad()
def pt_logits(model: nn.Module, feats: np.ndarray, idx: np.ndarray, batch: int = 128) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(idx), batch):
        x = torch.from_numpy(feats[idx[i : i + batch]].astype(np.float32))[:, None, :, :]
        out.append(model(x).numpy())
    return np.concatenate(out, axis=0)


def classify_metrics(y: np.ndarray, logits: np.ndarray) -> dict:
    pred = logits.argmax(axis=1)
    non_sick = y != 1
    fpr = float(np.mean(pred[non_sick] == 1))
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro")),
        "sick_recall": float(recall_score(y == 1, pred == 1, zero_division=0)),
        "sick_auc": float(roc_auc_score((y == 1).astype(int), logits[:, 1])),
        "false_alarms_per_hour_proxy": fpr * (3600.0 / CLIP_SECONDS),
        "confusion_matrix": confusion_matrix(y, pred, labels=list(range(len(LABELS)))).tolist(),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required=True)
    ap.add_argument("--cache", default=os.path.expanduser("~/.cache/smartears"))
    ap.add_argument("--out", default="outputs/smartears_qat_w48.tflite")
    ap.add_argument("--representative", type=int, default=512)
    args = ap.parse_args()

    root = Path(args.cache)
    load_manifest(root)
    feats, labels, nodes, dates, _ = ensure_features(root=root)
    split = build_splits(labels, nodes, seed=42, dates=dates)
    tr, te = split["node_grouped"]["train"], split["node_grouped"]["test"]

    pt = SmallAudioCNN(n_classes=len(LABELS), width=WIDTH)
    enable_qat(pt)
    pt.load_state_dict(torch.load(args.state, map_location="cpu", weights_only=True))
    pt.seq = collect_pt_modules(pt)
    kmodel = build_keras_model(pt.seq, WIDTH)

    check_idx = te[:64]
    pt_z = pt_logits(pt, feats, check_idx)
    tf_z = kmodel.predict(feats[check_idx].astype(np.float32)[:, :, :, None], verbose=0)
    max_diff = float(np.max(np.abs(pt_z - tf_z)))
    agree = float(np.mean(pt_z.argmax(axis=1) == tf_z.argmax(axis=1)))
    print(f"float port check: max_abs_logit_diff={max_diff:.6f} argmax_agreement={agree:.3f}", flush=True)
    if agree < 0.95:
        raise RuntimeError(f"TF port mismatch: max_diff={max_diff}, agree={agree}")

    def rep():
        for i in range(min(args.representative, len(tr))):
            yield [feats[tr[i]].astype(np.float32)[None, :, :, None]]

    conv = tf.lite.TFLiteConverter.from_keras_model(kmodel)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = rep
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.float32
    tflite_bytes = conv.convert()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(tflite_bytes)

    interp = tf.lite.Interpreter(model_content=tflite_bytes)
    interp.allocate_tensors()
    in_d, out_d = interp.get_input_details()[0], interp.get_output_details()[0]
    scale, zp = in_d["quantization"]
    tflite_z = []
    for i in range(0, len(te), 128):
        chunk = feats[te[i : i + 128]].astype(np.float32)[:, :, :, None]
        q = np.clip(np.round(chunk / scale + zp), -128, 127).astype(np.int8)
        for j in range(len(chunk)):
            interp.set_tensor(in_d["index"], q[j : j + 1])
            interp.invoke()
            tflite_z.append(interp.get_tensor(out_d["index"])[0])
    tflite_z = np.asarray(tflite_z)
    pt_te = pt_logits(pt, feats, te)
    m_pt = classify_metrics(labels[te], pt_te)
    m_tf = classify_metrics(labels[te], tflite_z)

    # latency on this host CPU (x86_64), warm-up then 200 invokes
    q_sample = np.clip(np.round(feats[te[:1]].astype(np.float32)[:, :, :, None] / scale + zp), -128, 127).astype(np.int8)
    for _ in range(20):
        interp.set_tensor(in_d["index"], q_sample)
        interp.invoke()
    lat = []
    for _ in range(200):
        t0 = time.perf_counter()
        interp.set_tensor(in_d["index"], q_sample)
        interp.invoke()
        lat.append((time.perf_counter() - t0) * 1000.0)

    report = {
        "tflite_path": str(out_path),
        "tflite_bytes": len(tflite_bytes),
        "tflite_kb": len(tflite_bytes) / 1024.0,
        "input_quantization": {"scale": float(scale), "zero_point": int(zp), "shape": in_d["shape"].__str__()},
        "output_quantization": {"scale": float(out_d["quantization"][0]), "zero_point": int(out_d["quantization"][1])},
        "float_port_max_logit_diff": max_diff,
        "pytorch_qat_test": m_pt,
        "tflite_int8_test": m_tf,
        "latency_ms": {"mean": float(np.mean(lat)), "p50": float(np.percentile(lat, 50)), "p95": float(np.percentile(lat, 95)), "host": "pc-putih x86_64 CPU"},
    }
    print(json.dumps(report, indent=1), flush=True)
    (out_path.parent / (out_path.stem + "_report.json")).write_text(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
