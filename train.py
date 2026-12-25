#!/usr/bin/env python3
"""Baseline: same compact CNN on SmartEars under random clip-level vs node-disjoint splits.

Run command (fixed contract): uv run --locked python train.py
"""

from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support, roc_auc_score

try:
    import orx_run as orx
except Exception:  # noqa: BLE001
    import sys

    sys.stderr.write("orx_run.py is missing, so this run reports no progress\n")

    class _Off:
        def __getattr__(self, name):
            return self

        def __call__(self, *args, **kwargs):
            return self

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    sys.modules["orx_run"] = _Off()
    import orx_run as orx

import calibrate as cal
from model import SmallAudioCNN, count_params
from qat import enable_qat
from smartears_data import CLIP_SECONDS, LABELS, build_splits, ensure_features, load_manifest, split_summary

SEED = 42
EPOCHS = 12
BATCH_SIZE = 64
LR = 1e-3
WEIGHT_DECAY = 1e-4
WIDTH = 48
QAT = True
OUT_DIR = Path("outputs")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def predict(model: nn.Module, features: np.ndarray, idx: np.ndarray, device: torch.device, batch: int = 128) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    logits_all = []
    for i in range(0, len(idx), batch):
        chunk = idx[i : i + batch]
        x = torch.from_numpy(features[chunk].astype(np.float32))[:, None, :, :].to(device)
        logits_all.append(model(x).float().cpu())
    logits = torch.cat(logits_all).numpy()
    prob = torch.softmax(torch.from_numpy(logits), dim=1).numpy()
    return logits, prob


def metrics_from_probs(y: np.ndarray, prob: np.ndarray) -> dict:
    pred = prob.argmax(axis=1)
    acc = float(accuracy_score(y, pred))
    macro_f1 = float(f1_score(y, pred, average="macro"))
    precision, recall, f1, support = precision_recall_fscore_support(y, pred, labels=list(range(len(LABELS))), zero_division=0)
    cm = confusion_matrix(y, pred, labels=list(range(len(LABELS))))
    y_sick = (y == 1).astype(int)
    try:
        sick_auc = float(roc_auc_score(y_sick, prob[:, 1]))
    except ValueError:
        sick_auc = float("nan")
    # false-alarm proxy: non-sick clips predicted as sick; clips are 5 s, 720 clips/hour
    non_sick = y != 1
    false_alarm_rate = float(np.mean(pred[non_sick] == 1)) if non_sick.any() else float("nan")
    out = {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "sick_recall": float(recall[1]),
        "healthy_recall": float(recall[0]),
        "none_recall": float(recall[2]),
        "sick_precision": float(precision[1]),
        "sick_auc": sick_auc,
        "false_alarm_rate_non_sick": false_alarm_rate,
        "false_alarms_per_hour_proxy": float(false_alarm_rate * (3600.0 / CLIP_SECONDS)),
        "confusion_matrix": cm.tolist(),
        "per_class": {
            LABELS[c]: {
                "precision": float(precision[c]),
                "recall": float(recall[c]),
                "f1": float(f1[c]),
                "support": int(support[c]),
            }
            for c in range(len(LABELS))
        },
    }
    return out


def train_one(name: str, split: dict, features: np.ndarray, labels: np.ndarray, device: torch.device, run) -> dict:
    set_seed(SEED)
    tr, va, te = split["train"], split["val"], split["test"]
    model = SmallAudioCNN(n_classes=len(LABELS), width=WIDTH).to(device)
    if QAT:
        enable_qat(model)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=1e-5)
    criterion = nn.CrossEntropyLoss()
    n_params = count_params(model)
    print(f"[{name}] params={n_params} qat={QAT} train={len(tr)} val={len(va)} test={len(te)} device={device}", flush=True)

    rng = np.random.default_rng(SEED)
    best_val = -1.0
    best_state = None
    best_epoch = -1
    history = []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        perm = rng.permutation(tr)
        total_loss, correct, seen = 0.0, 0, 0
        for i in range(0, len(perm), BATCH_SIZE):
            idx = perm[i : i + BATCH_SIZE]
            x = torch.from_numpy(features[idx].astype(np.float32))[:, None, :, :].to(device)
            y = torch.from_numpy(labels[idx]).long().to(device)
            logits = model(x)
            loss = criterion(logits, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total_loss += float(loss.item()) * len(idx)
            correct += int((logits.argmax(dim=1) == y).sum().item())
            seen += len(idx)
        sched.step()
        _, val_prob = predict(model, features, va, device)
        val_m = metrics_from_probs(labels[va], val_prob)
        train_loss = total_loss / max(seen, 1)
        train_acc = correct / max(seen, 1)
        history.append({"epoch": epoch, "train_loss": train_loss, "train_acc": train_acc, "val_macro_f1": val_m["macro_f1"], "val_sick_recall": val_m["sick_recall"]})
        print(f"[{name}] epoch {epoch:02d}/{EPOCHS} loss={train_loss:.3f} train_acc={train_acc:.3f} val_macro_f1={val_m['macro_f1']:.3f} val_sick_recall={val_m['sick_recall']:.3f}", flush=True)
        run.step(epoch, **{
            f"{name}_loss": train_loss,
            f"{name}_val_macro_f1": val_m["macro_f1"],
            f"{name}_val_sick_recall": val_m["sick_recall"],
        })
        if val_m["macro_f1"] > best_val:
            best_val = val_m["macro_f1"]
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    val_logits, val_prob = predict(model, features, va, device)
    test_logits, test_prob = predict(model, features, te, device)
    test_m = metrics_from_probs(labels[te], test_prob)
    np.save(OUT_DIR / f"logits_val_{name}.npy", val_logits)
    np.save(OUT_DIR / f"probs_val_{name}.npy", val_prob)
    np.save(OUT_DIR / f"y_val_{name}.npy", labels[va])
    np.save(OUT_DIR / f"logits_{name}.npy", test_logits)
    np.save(OUT_DIR / f"probs_{name}.npy", test_prob)
    np.save(OUT_DIR / f"y_true_{name}.npy", labels[te])
    torch.save(best_state, OUT_DIR / f"model_{name}.pt")
    return {
        "name": name,
        "params": n_params,
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_val,
        "test": test_m,
        "history": history,
    }


def main() -> int:
    OUT_DIR.mkdir(exist_ok=True)
    run = orx.progress(total=6000, unit="files", phase="preprocess")
    orx.plan(
        [
            {"phase": "preprocess", "of": 6000, "unit": "files"},
            {"phase": "train_random", "of": EPOCHS, "unit": "epochs"},
            {"phase": "train_node_grouped", "of": EPOCHS, "unit": "epochs"},
            {"phase": "train_date_grouped", "of": EPOCHS, "unit": "epochs"},
            {"phase": "eval", "of": 3, "unit": "splits"},
        ]
    )
    t_start = time.time()
    load_manifest()
    run.phase("preprocess", total=6000, unit="files")
    last = {"n": 0}

    def progress_cb(n: int) -> None:
        if n >= last["n"] + 64 or n == 6000:
            run.step(n)
            last["n"] = n

    features, labels, nodes, dates, info = ensure_features(progress_cb=progress_cb)
    run.step(6000)
    print(f"features: shape={features.shape} dtype={features.dtype} cached={info['cached']}", flush=True)

    split = build_splits(labels, nodes, seed=SEED, dates=dates)
    summary = split_summary(split, labels, nodes)
    (OUT_DIR / "splits.json").write_text(json.dumps(summary, indent=1))
    print(f"splits: {json.dumps({k: {s: summary[k][s]['n'] for s in ('train','val','test')} for k in ('random','node_grouped','date_grouped')})}", flush=True)
    print(f"date_ranges: {json.dumps(split.get('date_ranges'))}", flush=True)

    device = pick_device()
    print(f"device={device} torch={torch.__version__}", flush=True)

    results = {}
    for phase_name, mode in (
        ("train_random", "random"),
        ("train_node_grouped", "node_grouped"),
        ("train_date_grouped", "date_grouped"),
    ):
        run.phase(phase_name, total=EPOCHS, unit="epochs")
        results[mode] = train_one(mode, split[mode], features, labels, device, run)

    run.phase("eval", total=3, unit="splits")
    rnd, grp, dat = results["random"]["test"], results["node_grouped"]["test"], results["date_grouped"]["test"]
    final = {
        "macro_f1_random": rnd["macro_f1"],
        "macro_f1_grouped": grp["macro_f1"],
        "macro_f1_date": dat["macro_f1"],
        "leakage_gap_macro_f1": rnd["macro_f1"] - grp["macro_f1"],
        "date_gap_macro_f1": rnd["macro_f1"] - dat["macro_f1"],
        "accuracy_random": rnd["accuracy"],
        "accuracy_grouped": grp["accuracy"],
        "accuracy_date": dat["accuracy"],
        "sick_recall_random": rnd["sick_recall"],
        "sick_recall_grouped": grp["sick_recall"],
        "sick_recall_date": dat["sick_recall"],
        "sick_auc_random": rnd["sick_auc"],
        "sick_auc_grouped": grp["sick_auc"],
        "sick_auc_date": dat["sick_auc"],
        "false_alarms_per_hour_random": rnd["false_alarms_per_hour_proxy"],
        "false_alarms_per_hour_grouped": grp["false_alarms_per_hour_proxy"],
        "false_alarms_per_hour_date": dat["false_alarms_per_hour_proxy"],
        "params": results["node_grouped"]["params"],
        "float32_kb": results["node_grouped"]["params"] * 4 / 1024.0,
        "int8_kb_approx": results["node_grouped"]["params"] / 1024.0,
        "elapsed_seconds": time.time() - t_start,
    }
    run.step(1, **{k: v for k, v in final.items() if isinstance(v, (int, float))})
    for mode in ("random", "node_grouped", "date_grouped"):
        for cname, cm in results[mode]["test"]["per_class"].items():
            run.row("per_class", split=mode, class_name=cname, recall=cm["recall"], precision=cm["precision"], f1=cm["f1"])

    # RQ3: fit temperature and sick threshold on validation only, for node- and date-grouped splits
    cal_signals = {}
    results["calibration"] = {}
    for mode in ("node_grouped", "date_grouped"):
        lv = np.load(OUT_DIR / f"logits_val_{mode}.npy")
        yv = np.load(OUT_DIR / f"y_val_{mode}.npy")
        lt = np.load(OUT_DIR / f"logits_{mode}.npy")
        yt = np.load(OUT_DIR / f"y_true_{mode}.npy")
        temp = cal.fit_temperature(lv, yv)
        prob_val_t = cal.softmax(lv, temp)
        prob_test_t = cal.softmax(lt, temp)
        ece_before = cal.ece(cal.softmax(lt, 1.0), yt)
        ece_after = cal.ece(prob_test_t, yt)
        target_fpr = 0.02
        tau = cal.choose_threshold(prob_val_t[:, 1], yv, target_fpr)
        cal_m = cal.threshold_metrics(prob_test_t[:, 1], yt, tau)
        cal_m["macro_f1"] = float(f1_score(yt, prob_test_t.argmax(axis=1), average="macro"))
        cal_m["accuracy"] = float((prob_test_t.argmax(axis=1) == yt).mean())
        selective = cal.selective_curve(prob_test_t, yt)
        for tfpr in (0.01, 0.02, 0.05, 0.10):
            t = cal.choose_threshold(prob_val_t[:, 1], yv, tfpr)
            m = cal.threshold_metrics(prob_test_t[:, 1], yt, t)
            run.row("calibration", split=mode, target_fpr=tfpr, tau=t, sick_recall=m["sick_recall"], false_alarms_per_hour=m["false_alarms_per_hour"], alarm_rate_per_hour=m["alarm_rate_per_hour"])
        for row in selective:
            run.row("selective", split=mode, coverage=row["coverage"], accuracy_covered=row["accuracy_covered"], sick_recall_covered=row["sick_recall_covered"])
        suffix = "" if mode == "node_grouped" else "_date"
        cal_signals.update({
            f"temp{suffix}": temp,
            f"threshold{suffix}": tau,
            f"ece_before{suffix}": ece_before,
            f"ece_after{suffix}": ece_after,
            "sick_recall_grouped_cal" if mode == "node_grouped" else "sick_recall_date_cal": cal_m["sick_recall"],
            "false_alarms_per_hour_cal" if mode == "node_grouped" else "false_alarms_per_hour_date_cal": cal_m["false_alarms_per_hour"],
            "coverage80_accuracy" if mode == "node_grouped" else "coverage80_accuracy_date": selective[2]["accuracy_covered"],
        })
        results["calibration"][mode] = {
            "temp": temp, "tau": tau, "target_fpr_val": target_fpr,
            "ece_before": ece_before, "ece_after": ece_after,
            "test": cal_m, "selective": selective,
        }
    run.step(2, **cal_signals)
    results["summary"] = final
    results["splits"] = summary
    results["date_ranges"] = split.get("date_ranges")
    results["config"] = {
        "seed": SEED, "epochs": EPOCHS, "batch_size": BATCH_SIZE,
        "lr": LR, "weight_decay": WEIGHT_DECAY, "width": WIDTH, "qat": QAT, "labels": list(LABELS),
    }
    (OUT_DIR / "results.json").write_text(json.dumps(results, indent=1))
    print(json.dumps(final, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
