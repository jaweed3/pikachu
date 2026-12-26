#!/usr/bin/env python3
"""Size-/prior-matched chronological protocols to separate date shift from confounds.

Adds two strict day-ordered, class-balanced protocols to canonical/results.json:
  - date_balanced: 2700/900/900 (900/300/300 per class), day blocks [0,100)/[100,160)/[160,251)
  - date_size_balanced: 4200/213/900 (1400/71/300 per class), day blocks [0,140)/[140,160)/[160,251)
Trains the validation-selected model and the large baseline; merges calibration,
selective and metrics into canonical/results.json (single source of truth).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from canonical_pipeline import CANDIDATES, LABELS, SEED, calibrate_and_eval, device, metrics_from_probs, predict_logits, split_stats, train_one
from smartears_data import ensure_features, load_manifest

CAN = Path("canonical")


def balanced_subsample(idx: np.ndarray, labels: np.ndarray, per_class: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    parts = []
    for c in range(len(LABELS)):
        pool = idx[labels[idx] == c]
        assert len(pool) >= per_class, f"class {LABELS[c]} has {len(pool)} < {per_class}"
        parts.append(rng.choice(pool, size=per_class, replace=False))
    return np.sort(np.concatenate(parts).astype(np.int64))


def main() -> int:
    R = json.loads((CAN / "results.json").read_text())
    chosen = R["model_selection"]["chosen"]
    dev = device()
    manifest = load_manifest()
    feats, labels, nodes, dates, _ = ensure_features()
    days = sorted(set(dates.tolist()))
    assert len(days) == 251

    def day_idx_range(a: int, b: int) -> np.ndarray:
        lo, hi = days[a], (days[b] if b < len(days) else "99999999")
        return np.sort(np.where((dates >= lo) & (dates < hi))[0].astype(np.int64))

    protocols = {
        "date_balanced": {
            "train": balanced_subsample(day_idx_range(0, 100), labels, 900, SEED),
            "val": balanced_subsample(day_idx_range(100, 160), labels, 300, SEED),
            "test": balanced_subsample(day_idx_range(160, 251), labels, 300, SEED),
            "day_ranges": [days[0], days[99], days[100], days[159], days[160], days[-1]],
        },
        "date_size_balanced": {
            "train": balanced_subsample(day_idx_range(0, 140), labels, 1400, SEED),
            "val": balanced_subsample(day_idx_range(140, 160), labels, 71, SEED),
            "test": balanced_subsample(day_idx_range(160, 251), labels, 300, SEED),
            "day_ranges": [days[0], days[139], days[140], days[159], days[160], days[-1]],
        },
    }
    R["date_matched_splits"] = {k: {"day_ranges": v["day_ranges"], **split_stats(v, labels, None, dates)} for k, v in protocols.items()}
    for name, sp in protocols.items():
        for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
            assert not (set(dates[sp[a]].tolist()) & set(dates[sp[b]].tolist())), (name, a, b)
        for part in ("train", "val", "test"):
            assert len(set(labels[sp[part]].tolist())) == 3

    for name, sp in protocols.items():
        r_sel = train_one(CANDIDATES[chosen], sp, feats, labels, SEED, dev, f"date_matched_{chosen}_{name}")
        r_big = train_one(CANDIDATES["width96_float_big"], sp, feats, labels, SEED, dev, f"date_matched_big_{name}")
        R["selected_protocol"][name] = {k: v for k, v in r_sel.items() if k != "state_dict"}
        R["big_baseline"]["protocol"][name] = {k: v for k, v in r_big.items() if k != "state_dict"}
        print(f"[{name}] selected test_f1={r_sel['test']['macro_f1']:.4f} big test_f1={r_big['test']['macro_f1']:.4f}", flush=True)

    (CAN / "results.json").write_text(json.dumps(R, indent=1))
    print("merged date-matched protocols into canonical/results.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
