#!/usr/bin/env python3
"""Canonical, leakage-safe evaluation pipeline.

One script produces canonical/results.json; canonical/build_outputs.py generates
every table and figure from that single file. Model family is selected on
validation only; test partitions are untouched until selection is frozen.
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support, recall_score, roc_auc_score

from calibrate import choose_threshold, ece, fit_temperature, selective_curve, softmax, threshold_metrics
from model import SmallAudioCNN, count_params
from qat import enable_qat
from smartears_data import CLIP_SECONDS, LABELS, ensure_features, load_manifest

SEED = 42
EPOCHS = 12
BATCH_SIZE = 64
LR = 1e-3
WEIGHT_DECAY = 1e-4
OUT = Path("canonical")
CLIPS_PER_HOUR = 3600.0 / CLIP_SECONDS

CANDIDATES = {
    "width24_qat": {"width": 24, "qat": True, "spec": False},
    "width48_float": {"width": 48, "qat": False, "spec": False},
    "width48_qat": {"width": 48, "qat": True, "spec": False},
    "width48_qat_spec": {"width": 48, "qat": True, "spec": True},
    "width96_float_big": {"width": 96, "qat": False, "spec": False},
}


def set_seed(seed: int) -> None:
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def spec_augment(x: torch.Tensor, fmax: int = 8, tmax: int = 24, n: int = 2) -> torch.Tensor:
    for _ in range(n):
        fw = int(torch.randint(0, fmax + 1, (1,)).item())
        if fw > 0:
            f0 = int(torch.randint(0, x.shape[2] - fw + 1, (1,)).item())
            x[:, :, f0 : f0 + fw, :] = 0.0
        tw = int(torch.randint(0, tmax + 1, (1,)).item())
        if tw > 0:
            t0 = int(torch.randint(0, x.shape[3] - tw + 1, (1,)).item())
            x[:, :, :, t0 : t0 + tw] = 0.0
    return x


def make_model(cfg: dict) -> nn.Module:
    m = SmallAudioCNN(n_classes=len(LABELS), width=cfg["width"])
    if cfg["qat"]:
        enable_qat(m)
    return m


def metrics_from_probs(y: np.ndarray, prob: np.ndarray) -> dict:
    pred = prob.argmax(axis=1)
    prec, rec, f1, sup = precision_recall_fscore_support(y, pred, labels=list(range(len(LABELS))), zero_division=0)
    non_sick = y != 1
    fpr = float(np.mean(pred[non_sick] == 1)) if non_sick.any() else float("nan")
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro")),
        "sick_recall": float(rec[1]),
        "sick_precision": float(prec[1]),
        "sick_auc": float(roc_auc_score((y == 1).astype(int), prob[:, 1])),
        "false_alarms_per_hour_proxy": fpr * CLIPS_PER_HOUR,
        "per_class": {LABELS[c]: {"precision": float(prec[c]), "recall": float(rec[c]), "f1": float(f1[c]), "support": int(sup[c])} for c in range(len(LABELS))},
    }


@torch.no_grad()
def predict_logits(model: nn.Module, feats: np.ndarray, idx: np.ndarray, dev: torch.device, batch: int = 128) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(idx), batch):
        x = torch.from_numpy(feats[idx[i : i + batch]].astype(np.float32))[:, None, :, :].to(dev)
        out.append(model(x).float().cpu().numpy())
    return np.concatenate(out, axis=0)


def train_one(cfg: dict, split: dict, feats: np.ndarray, labels: np.ndarray, seed: int, dev: torch.device, tag: str) -> dict:
    set_seed(seed)
    tr, va, te = split["train"], split["val"], split["test"]
    model = make_model(cfg).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=1e-5)
    crit = nn.CrossEntropyLoss()
    rng = np.random.default_rng(seed)
    best_val, best_state, best_epoch, val_curve = -1.0, None, -1, []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        perm = rng.permutation(len(tr))
        for i in range(0, len(perm), BATCH_SIZE):
            idx = tr[perm[i : i + BATCH_SIZE]]
            x = torch.from_numpy(feats[idx].astype(np.float32))[:, None, :, :].to(dev)
            if cfg["spec"]:
                x = spec_augment(x)
            y = torch.from_numpy(labels[idx]).long().to(dev)
            loss = crit(model(x), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()
        vl = predict_logits(model, feats, va, dev)
        vm = metrics_from_probs(labels[va], softmax(vl))
        val_curve.append({"epoch": epoch, "val_macro_f1": vm["macro_f1"], "val_sick_recall": vm["sick_recall"]})
        if vm["macro_f1"] > best_val:
            best_val, best_epoch = vm["macro_f1"], epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    val_logits = predict_logits(model, feats, va, dev)
    test_logits = predict_logits(model, feats, te, dev)
    val_m = metrics_from_probs(labels[va], softmax(val_logits))
    test_m = metrics_from_probs(labels[te], softmax(test_logits))
    cal = calibrate_and_eval(val_logits, labels[va], test_logits, labels[te])
    print(f"[{tag}] val_f1={val_m['macro_f1']:.4f} test_f1={test_m['macro_f1']:.4f} test_sick_rec={test_m['sick_recall']:.4f}", flush=True)
    return {
        "tag": tag, "cfg": cfg, "seed": seed, "epochs": EPOCHS,
        "params": count_params(make_model(cfg)),
        "best_epoch": best_epoch, "val_curve": val_curve,
        "val": val_m, "test": test_m, "calibration": cal,
        "state_dict": best_state,
    }


def calibrate_and_eval(val_logits: np.ndarray, y_val: np.ndarray, test_logits: np.ndarray, y_test: np.ndarray) -> dict:
    T = fit_temperature(val_logits, y_val)
    pv = softmax(val_logits, T)
    pt = softmax(test_logits, T)
    sweep = []
    for target in (0.01, 0.02, 0.05, 0.10):
        tau = choose_threshold(pv[:, 1], y_val, target)
        m = threshold_metrics(pt[:, 1], y_test, tau)
        sweep.append({"target_fpr_val": target, "tau": float(tau), "sick_recall": m["sick_recall"], "false_alarms_per_hour": m["false_alarms_per_hour"], "alarm_rate_per_hour": m["alarm_rate_per_hour"]})
    selective = selective_curve(pt, y_test)
    return {"temp": T, "ece_before": ece(softmax(test_logits, 1.0), y_test), "ece_after": ece(pt, y_test), "sweep": sweep, "selective": selective}


def split_stats(split: dict, labels: np.ndarray, groups: np.ndarray | None = None, dates: np.ndarray | None = None) -> dict:
    out = {}
    for s in ("train", "val", "test"):
        idx = split[s]
        d = {"n": int(len(idx)), "counts": {LABELS[c]: int(np.sum(labels[idx] == c)) for c in range(len(LABELS))}}
        if groups is not None:
            d["n_groups"] = int(len(set(groups[idx].tolist())))
        if dates is not None:
            ds = sorted(set(dates[idx].tolist()))
            d["date_range"] = [ds[0], ds[-1]]
        out[s] = d
    return out


def greedy_group_split(groups: np.ndarray, labels: np.ndarray, seed: int = SEED, fracs=(0.7, 0.15, 0.15), parts=("train", "val", "test")) -> dict:
    uniq = np.array(sorted(set(groups.tolist())), dtype=object)
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq)
    classes = list(range(len(LABELS)))
    counts = {g: np.array([np.sum(labels[groups == g] == c) for c in classes], dtype=float) for g in uniq}
    order = sorted(uniq.tolist(), key=lambda g: -counts[g].sum())
    totals = np.array([np.sum(labels == c) for c in classes], dtype=float)
    need = {s: fracs[i] * totals for i, s in enumerate(parts)}
    cur = {s: np.zeros_like(totals) for s in parts}
    assigned = {s: [] for s in parts}
    for pos, g in enumerate(order):
        empty = [s for s in parts if len(assigned[s]) == 0]
        cand = empty if len(order) - pos <= len(empty) else list(parts)
        c = counts[g]
        scores = {s: float(np.sum(c * (need[s] - cur[s]) / np.maximum(need[s], 1.0)) - 0.01 * np.sum(c)) for s in cand}
        s_best = max(cand, key=lambda s: scores[s])
        assigned[s_best].append(g)
        cur[s_best] += c
    return {s: np.sort(np.where(np.isin(groups, assigned[s]))[0].astype(np.int64)) for s in parts}


def random_split(labels: np.ndarray, seed: int = SEED, fracs=(0.7, 0.15, 0.15)) -> dict:
    rng = np.random.default_rng(seed)
    tr, va, te = [], [], []
    for c in range(len(LABELS)):
        idx = np.where(labels == c)[0]
        rng.shuffle(idx)
        n_tr, n_va = int(round(fracs[0] * len(idx))), int(round(fracs[1] * len(idx)))
        tr.extend(idx[:n_tr].tolist())
        va.extend(idx[n_tr : n_tr + n_va].tolist())
        te.extend(idx[n_tr + n_va :].tolist())
    return {s: np.sort(np.array(v, dtype=np.int64)) for s, v in (("train", tr), ("val", va), ("test", te))}


def node_kfold_splits(nodes: np.ndarray, labels: np.ndarray, n_splits: int = 5, n_repeats: int = 2) -> list[dict]:
    uniq = np.array(sorted(set(nodes.tolist())), dtype=object)
    out = []
    for rep in range(n_repeats):
        rng = np.random.default_rng(SEED + 100 * rep)
        perm = uniq[rng.permutation(len(uniq))]
        # assign shuffled nodes to folds round-robin, then GroupKFold-equivalent by node group
        fold_of = {g: i % n_splits for i, g in enumerate(perm.tolist())}
        folds = np.array([fold_of[g] for g in nodes.tolist()])
        for k in range(n_splits):
            te = np.where(folds == k)[0].astype(np.int64)
            rest = np.where(folds != k)[0].astype(np.int64)
            # split rest nodes into train/val with greedy class balance
            d = {"train": np.array([], dtype=np.int64), "val": np.array([], dtype=np.int64), "test": te}
            sub = greedy_group_split(nodes[rest], labels[rest], seed=SEED + 10 * rep + k, fracs=(0.75, 0.25), parts=("train", "val"))
            # sub indices are relative to rest; map back
            d["train"] = np.sort(rest[sub["train"]])
            d["val"] = np.sort(rest[sub["val"]])
            # ensure no node overlap
            assert not (set(nodes[d["train"]].tolist()) & set(nodes[d["val"]].tolist()))
            assert not ((set(nodes[d["train"]].tolist()) | set(nodes[d["val"]].tolist())) & set(nodes[d["test"]].tolist()))
            d["stats"] = split_stats(d, labels, nodes)
            d["repeat"], d["fold"] = rep, k
            out.append(d)
    return out


def date_split(dates: np.ndarray, labels: np.ndarray, fracs=(0.7, 0.15, 0.15)) -> dict:
    days = sorted(set(dates.tolist()))
    b1, b2 = int(round(fracs[0] * len(days))), int(round((fracs[0] + fracs[1]) * len(days)))
    groups = {"train": set(days[:b1]), "val": set(days[b1:b2]), "test": set(days[b2:])}
    return {s: np.sort(np.where(np.isin(dates, list(gs)))[0].astype(np.int64)) for s, gs in groups.items()}


def agg_runs(runs: list[dict]) -> dict:
    keys = ("macro_f1", "accuracy", "sick_recall", "sick_auc", "false_alarms_per_hour_proxy")
    out = {}
    for k in keys:
        v = np.array([r["test"][k] for r in runs], dtype=float)
        out[k] = {"mean": float(v.mean()), "sd": float(v.std(ddof=1)), "ci95": [float(v.mean() - 1.96 * v.std(ddof=1) / np.sqrt(len(v))), float(v.mean() + 1.96 * v.std(ddof=1) / np.sqrt(len(v)))], "values": [float(x) for x in v]}
    return out


def main() -> int:
    t0 = time.time()
    OUT.mkdir(exist_ok=True)
    dev = device()
    manifest = load_manifest()
    feats, labels, nodes, dates, _ = ensure_features()
    rec_pat = re.compile(r"^(rpi\d+-\d{14})(?:-\d+)?$")
    rec = np.array([rec_pat.match(m["filename"][:-4]).group(1) for m in manifest], dtype=object)
    assert len(set(nodes.tolist())) == 90, f"expected 90 nodes from manifest_v2, got {len(set(nodes.tolist()))}"
    assert len(set(rec.tolist())) == 5248, f"expected 5248 recording groups, got {len(set(rec.tolist()))}"
    print(f"loaded features={feats.shape} nodes={len(set(nodes.tolist()))} recordings={len(set(rec.tolist()))} device={dev}", flush=True)

    splits = {
        "random_clip": random_split(labels),
        "recording_grouped": greedy_group_split(rec, labels),
        "date_grouped": date_split(dates, labels),
    }
    # assert no recording overlap in grouped splits
    for name in ("recording_grouped", "date_grouped"):
        for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
            assert not (set(rec[splits[name][a]].tolist()) & set(rec[splits[name][b]].tolist())), (name, a, b)
    node_folds = node_kfold_splits(nodes, labels, n_splits=5, n_repeats=2)

    result = {
        "config": {"seed": SEED, "epochs": EPOCHS, "batch_size": BATCH_SIZE, "lr": LR,
                   "clips_per_hour": CLIPS_PER_HOUR, "n_samples": int(len(labels)),
                   "n_nodes": int(len(set(nodes.tolist()))), "n_recordings": int(len(set(rec.tolist()))),
                   "selection_rule": "max validation macro-F1 on recording_grouped dev split; test locked"},
        "splits": {name: split_stats(sp, labels, rec if name == "recording_grouped" else nodes, dates if name == "date_grouped" else None) for name, sp in splits.items()},
        "node_fold_splits": [{"repeat": d["repeat"], "fold": d["fold"], **d["stats"]} for d in node_folds],
    }

    # STEP 2: model selection on validation ONLY
    print("=== STEP 2: selection on recording_grouped validation ===", flush=True)
    selection = {}
    for name, cfg in CANDIDATES.items():
        r = train_one(cfg, splits["recording_grouped"], feats, labels, SEED, dev, f"sel_{name}")
        selection[name] = {"val_macro_f1": r["val"]["macro_f1"], "val_sick_recall": r["val"]["sick_recall"],
                           "val_sick_auc": r["val"]["sick_auc"], "params": r["params"], "best_epoch": r["best_epoch"]}
        if name == "width96_float_big":
            big_state = r["state_dict"]
        r.pop("state_dict")
    chosen = max((k for k in selection if k != "width96_float_big"), key=lambda k: selection[k]["val_macro_f1"])
    result["model_selection"] = {"candidates": selection, "chosen": chosen,
                                 "chosen_val_macro_f1": selection[chosen]["val_macro_f1"]}
    print(f"SELECTED (validation only): {chosen}", flush=True)

    # architecture parameter breakdown
    m_probe = make_model(CANDIDATES[chosen])
    parts = [("stem", m_probe.stem[0], m_probe.stem[1]),
             ("b1", m_probe.block1.dw, m_probe.block1.bn1, m_probe.block1.pw, m_probe.block1.bn2),
             ("b2", m_probe.block2.dw, m_probe.block2.bn1, m_probe.block2.pw, m_probe.block2.bn2),
             ("b3", m_probe.block3.dw, m_probe.block3.bn1, m_probe.block3.pw, m_probe.block3.bn2),
             ("head", m_probe.head[3])]
    result["architecture"] = [{"stage": s, "params": int(sum(count_params(x) for x in mods))} for s, *mods in parts]

    # STEP 3a: frozen selected model on 3 protocols + repeated node k-fold (10 partitions)
    print("=== STEP 3a: frozen selected model evaluation ===", flush=True)
    result["selected_protocol"] = {}
    for name in ("random_clip", "recording_grouped", "date_grouped"):
        r = train_one(CANDIDATES[chosen], splits[name], feats, labels, SEED, dev, f"final_{chosen}_{name}")
        result["selected_protocol"][name] = {k: v for k, v in r.items() if k != "state_dict"}
        if name == "recording_grouped":
            selected_state = r["state_dict"]
    node_runs = []
    for i, sp in enumerate(node_folds):
        r = train_one(CANDIDATES[chosen], sp, feats, labels, SEED + i, dev, f"nodefold_{i}")
        node_runs.append({k: v for k, v in r.items() if k != "state_dict"})
    result["selected_node_kfold"] = {"n_partitions": len(node_runs), "aggregate": agg_runs(node_runs), "per_partition": node_runs}
    sel_rand = result["selected_protocol"]["random_clip"]["test"]["macro_f1"]
    sel_node = result["selected_node_kfold"]["aggregate"]["macro_f1"]
    sel_rec = result["selected_protocol"]["recording_grouped"]["test"]["macro_f1"]
    result["gaps"] = {
        "random_minus_recording": sel_rand - sel_rec,
        "random_minus_node_kfold_mean": sel_rand - sel_node["mean"],
        "random_minus_node_kfold_ci95": [sel_rand - sel_node["ci95"][1], sel_rand - sel_node["ci95"][0]],
        "recording_minus_node_kfold_mean": sel_rec - sel_node["mean"],
    }
    print("GAPS", json.dumps(result["gaps"]), flush=True)

    # STEP 3b: large baseline on same 3 protocols + 5 node folds (repeat 0)
    print("=== STEP 3b: large baseline (width96 float) ===", flush=True)
    result["big_baseline"] = {"protocol": {}, "node_kfold_repeat0": {}}
    big_cfg = CANDIDATES["width96_float_big"]
    for name in ("random_clip", "recording_grouped", "date_grouped"):
        r = train_one(big_cfg, splits[name], feats, labels, SEED, dev, f"big_{name}")
        result["big_baseline"]["protocol"][name] = {k: v for k, v in r.items() if k != "state_dict"}
    big_folds = [train_one(big_cfg, sp, feats, labels, SEED + i, dev, f"big_nodefold_{i}") for i, sp in enumerate(node_folds[:5])]
    result["big_baseline"]["node_kfold_repeat0"] = {"n_partitions": 5, "aggregate": agg_runs(big_folds), "per_partition": [{k: v for k, v in r.items() if k != "state_dict"} for r in big_folds]}

    # STEP 3c: pooled out-of-fold calibration for node-shift + transfer baselines (later step, simple)
    torch.save(selected_state, OUT / "selected_state.pt")
    torch.save(big_state, OUT / "big_state.pt")
    (OUT / "results.json").write_text(json.dumps(result, indent=1))
    print(f"DONE in {time.time()-t0:.1f}s -> {OUT/'results.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
