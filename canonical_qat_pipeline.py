#!/usr/bin/env python3
"""Primary QAT-int8 canonical pipeline (single source: canonical/results_qat.json).

Selection rule (fixed explicitly): among int8-deployable candidates (<=100 KB),
choose highest validation macro-F1 on recording-grouped dev data; test locked.
The rule was formalised after initial exploration and is disclosed in the paper.
All reported protocols, including per-node-fold calibration, use this frozen model.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

import numpy as np
import torch
from scipy import stats

from canonical_pipeline import (
    BATCH_SIZE, CLIPS_PER_HOUR, EPOCHS, LABELS, LR, SEED, WEIGHT_DECAY,
    CANDIDATES, OUT, calibrate_and_eval, date_split, device, greedy_group_split,
    node_kfold_splits, random_split, split_stats, train_one,
)
from smartears_data import ensure_features, load_manifest

ZENODO = Path.home() / "pikachu-data" / "zenodo10433023"
RESULT = OUT / "results_qat.json"


def nb_ci(values: list[float], n_test: int, n_total: int) -> dict:
    """Nadeau-Bengio corrected interval for k-fold / repeated grouped partitions."""
    v = np.asarray(values, dtype=float)
    n = len(v)
    mean, sd = float(v.mean()), float(v.std(ddof=1))
    factor = np.sqrt(1.0 / n + n_test / n_total)
    half = float(stats.t.ppf(0.975, n - 1) * sd * factor)
    return {"mean": mean, "sd": sd, "ci95_nb": [mean - half, mean + half], "correction_factor": float(factor), "values": [float(x) for x in v]}


def balanced_subsample(idx: np.ndarray, labels: np.ndarray, per_class: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.sort(np.concatenate([rng.choice(idx[labels[idx] == c], size=per_class, replace=False) for c in range(len(LABELS))]).astype(np.int64))


def main() -> int:
    t0 = time.time()
    dev = device()
    manifest = load_manifest()
    feats, labels, nodes, dates, _ = ensure_features()
    rec_pat = re.compile(r"^(rpi\d+-\d{14})(?:-\d+)?$")
    rec = np.array([rec_pat.match(m["filename"][:-4]).group(1) for m in manifest], dtype=object)
    assert len(set(nodes.tolist())) == 90 and len(set(rec.tolist())) == 5248
    days = sorted(set(dates.tolist()))
    assert len(days) == 251

    def day_range(a: int, b: int) -> np.ndarray:
        lo, hi = days[a], (days[b] if b < len(days) else "99999999")
        return np.sort(np.where((dates >= lo) & (dates < hi))[0].astype(np.int64))

    splits = {
        "random_clip": random_split(labels),
        "recording_grouped": greedy_group_split(rec, labels),
        "date_grouped": date_split(dates, labels),
        "date_balanced": {
            "train": balanced_subsample(day_range(0, 100), labels, 900, SEED),
            "val": balanced_subsample(day_range(100, 160), labels, 300, SEED),
            "test": balanced_subsample(day_range(160, 251), labels, 300, SEED),
        },
        "date_size_balanced": {
            "train": balanced_subsample(day_range(0, 140), labels, 1400, SEED),
            "val": balanced_subsample(day_range(140, 160), labels, 71, SEED),
            "test": balanced_subsample(day_range(160, 251), labels, 300, SEED),
        },
    }
    node_folds = node_kfold_splits(nodes, labels, n_splits=5, n_repeats=2)
    n_total = len(labels)
    R = {
        "config": {
            "seed": SEED, "epochs": EPOCHS, "batch_size": BATCH_SIZE, "lr": LR,
            "clips_per_hour": CLIPS_PER_HOUR, "n_samples": n_total, "n_nodes": 90,
            "n_recordings": 5248, "n_days": len(days),
            "selection_rule": "int8-deployable (<=100 KB), max validation macro-F1 on recording-grouped dev; test locked; formalised after initial exploration",
            "ci_method": "Nadeau-Bengio corrected t-interval for repeated grouped folds",
        },
        "splits": {name: {"day_ranges": [days[0], days[99], days[100], days[159], days[160], days[-1]] if "balanced" in name else ([days[0], days[175], days[176], days[212], days[213], days[-1]] if name == "date_grouped" else None),
                          **split_stats(sp, labels, rec if name == "recording_grouped" else nodes, dates)} for name, sp in splits.items()},
        "node_fold_splits": [{"repeat": d["repeat"], "fold": d["fold"], "n_test": d["stats"]["test"]["n"], **d["stats"]} for d in node_folds],
    }

    # STEP 1: int8-deployable candidate selection on validation ONLY
    int8_cands = {k: CANDIDATES[k] for k in ("width24_qat", "width48_qat", "width48_qat_spec")}
    print("=== STEP 1: int8 selection on recording-grouped validation ===", flush=True)
    selection = {}
    for name, cfg in int8_cands.items():
        r = train_one(cfg, splits["recording_grouped"], feats, labels, SEED, dev, f"int8_sel_{name}")
        selection[name] = {"val_macro_f1": r["val"]["macro_f1"], "val_sick_recall": r["val"]["sick_recall"], "val_sick_auc": r["val"]["sick_auc"], "params": r["params"], "best_epoch": r["best_epoch"]}
        r.pop("state_dict")
    chosen = max(selection, key=lambda k: selection[k]["val_macro_f1"])
    cfg = int8_cands[chosen]
    R["model_selection"] = {"rule": R["config"]["selection_rule"], "candidates": selection, "chosen": chosen}
    print(f"PRIMARY INT8 MODEL: {chosen} (val_f1={selection[chosen]['val_macro_f1']:.4f})", flush=True)

    # architecture breakdown (including BN)
    m_probe = __import__("canonical_pipeline", fromlist=["make_model"]).make_model(cfg)
    cp = lambda x: __import__("model", fromlist=["count_params"]).count_params(x)
    parts = [("stem", m_probe.stem[0], m_probe.stem[1]),
             ("b1", m_probe.block1.dw, m_probe.block1.bn1, m_probe.block1.pw, m_probe.block1.bn2),
             ("b2", m_probe.block2.dw, m_probe.block2.bn1, m_probe.block2.pw, m_probe.block2.bn2),
             ("b3", m_probe.block3.dw, m_probe.block3.bn1, m_probe.block3.pw, m_probe.block3.bn2),
             ("head", m_probe.head[3])]
    R["architecture"] = [{"stage": s, "params": int(sum(cp(x) for x in mods))} for s, *mods in parts]
    assert sum(x["params"] for x in R["architecture"]) == selection[chosen]["params"]

    # STEP 2: primary int8 model on all protocols
    print("=== STEP 2: primary int8 model on all protocols ===", flush=True)
    R["primary_protocol"] = {}
    for name in splits:
        r = train_one(cfg, splits[name], feats, labels, SEED, dev, f"primary_{chosen}_{name}")
        R["primary_protocol"][name] = {k: v for k, v in r.items() if k != "state_dict"}
        if name == "recording_grouped":
            torch.save(r["state_dict"], OUT / "primary_state.pt")

    # 10 node folds WITH per-fold calibration
    print("=== STEP 2b: 10 node folds with per-fold calibration ===", flush=True)
    folds = [train_one(cfg, sp, feats, labels, SEED + i, dev, f"primary_nodefold_{i}") for i, sp in enumerate(node_folds)]
    R["primary_node_kfold"] = {
        "n_partitions": len(folds),
        "n_test_per_partition": int(node_folds[0]["stats"]["test"]["n"]),
        "aggregate_nb": {k: nb_ci([r["test"][k] for r in folds], node_folds[0]["stats"]["test"]["n"], n_total) for k in ("macro_f1", "accuracy", "sick_recall", "sick_auc", "false_alarms_per_hour_proxy")},
        "calibration_nb": {
            f"{int(t*100)}pct": {
                "sick_recall": nb_ci([next(s for s in r["calibration"]["sweep"] if s["target_fpr_val"] == t)["sick_recall"] for r in folds], node_folds[0]["stats"]["test"]["n"], n_total),
                "false_alarms_per_hour": nb_ci([next(s for s in r["calibration"]["sweep"] if s["target_fpr_val"] == t)["false_alarms_per_hour"] for r in folds], node_folds[0]["stats"]["test"]["n"], n_total),
            } for t in (0.01, 0.02, 0.05, 0.10)
        },
        "per_partition": [{k: v for k, v in r.items() if k != "state_dict"} for r in folds],
    }
    rand_f1 = R["primary_protocol"]["random_clip"]["test"]["macro_f1"]
    node_agg = R["primary_node_kfold"]["aggregate_nb"]
    rec_f1 = R["primary_protocol"]["recording_grouped"]["test"]["macro_f1"]
    R["gaps"] = {
        "random_minus_recording_f1": rand_f1 - rec_f1,
        "random_minus_node_nb": nb_ci([rand_f1 - r["test"]["macro_f1"] for r in folds], node_folds[0]["stats"]["test"]["n"], n_total),
        "recording_minus_node_nb": nb_ci([rec_f1 - r["test"]["macro_f1"] for r in folds], node_folds[0]["stats"]["test"]["n"], n_total),
    }
    print("GAPS", json.dumps({k: (v if not isinstance(v, dict) else v["ci95_nb"]) for k, v in R["gaps"].items()}), flush=True)

    # STEP 2c: multi-seed FA/hour variability for random & recording (3 seeds)
    print("=== STEP 2c: 3-seed variability for random & recording ===", flush=True)
    R["seed_variability"] = {}
    for name in ("random_clip", "recording_grouped"):
        runs = [train_one(cfg, splits[name], feats, labels, SEED + 100 * s, dev, f"seed{SEED+100*s}_{name}") for s in (1, 2)]
        vals = [R["primary_protocol"][name]["test"]] + [r["test"] for r in runs]
        R["seed_variability"][name] = {k: {"mean": float(np.mean([m[k] for m in vals])), "sd": float(np.std([m[k] for m in vals], ddof=1)), "values": [float(m[k]) for m in vals]} for k in ("macro_f1", "sick_recall", "false_alarms_per_hour_proxy")}
        print(name, "FA/h", R["seed_variability"][name]["false_alarms_per_hour_proxy"], flush=True)

    # STEP 2d: large baseline (width96 float) on 3 protocols + 5 node folds
    print("=== STEP 2d: large baseline ===", flush=True)
    big_cfg = CANDIDATES["width96_float_big"]
    R["big_baseline"] = {"protocol": {}, "node_kfold_repeat0": {}}
    for name in ("random_clip", "recording_grouped", "date_size_balanced"):
        r = train_one(big_cfg, splits[name], feats, labels, SEED, dev, f"big_{name}")
        R["big_baseline"]["protocol"][name] = {k: v for k, v in r.items() if k != "state_dict"}
        if name == "recording_grouped":
            torch.save(r["state_dict"], OUT / "big_state.pt")
    big_folds = [train_one(big_cfg, sp, feats, labels, SEED + i, dev, f"big_nodefold_{i}") for i, sp in enumerate(node_folds[:5])]
    R["big_baseline"]["node_kfold_repeat0"] = {"n_partitions": 5, "aggregate_nb": {k: nb_ci([r["test"][k] for r in big_folds], node_folds[0]["stats"]["test"]["n"], n_total) for k in ("macro_f1", "sick_recall")}, "per_partition": [{k: v for k, v in r.items() if k != "state_dict"} for r in big_folds]}

    (RESULT).write_text(json.dumps(R, indent=1))
    print(f"DONE in {time.time()-t0:.1f}s -> {RESULT}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
