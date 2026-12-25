#!/usr/bin/env python3
"""RQ4: zero-shot / linear-probe transfer from SmartEars QAT student to Zenodo 10433023 (laying-hen stress).

Decodes MP3 recordings with ffmpeg into 5 s log-mel clips using the exact SmartEars
frontend, then evaluates held-out week and held-out treatment-group splits on the
binary stress-induction task (PrS vs PoS from filenames).
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import zipfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from model import SmallAudioCNN
from qat import enable_qat
from smartears_data import SR, array_to_logmel

NAME_RE = re.compile(r"^(Ctrl|Trt1|Trt2)_W(\d+)_D(\d+)_(PrS|PoS)(?:_(\d+))?\.(mp3|wav)$", re.I)


def ensure_extracted(root: Path) -> Path:
    """Extract the three Zenodo archives (aria2c appends continuation parts itself)."""
    ext = root / "extracted"
    ext.mkdir(exist_ok=True)
    for name in ("control.zip", "analysis.zip", "treatment.zip"):
        zpath = root / name
        if zpath.exists() and zipfile.is_zipfile(zpath):
            with zipfile.ZipFile(zpath) as z:
                z.extractall(ext)
        else:
            print(f"waiting for valid archive: {zpath.name}", flush=True)
    return ext


def decode_first_60s(path: Path) -> np.ndarray:
    cmd = ["ffmpeg", "-v", "error", "-i", str(path), "-t", "60", "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"]
    raw = subprocess.check_output(cmd)
    return np.frombuffer(raw, dtype=np.float32)


def build_features(root: Path, clips_per_file: int = 12) -> tuple[np.ndarray, list[dict]]:
    feat_path = root / "features_b.npy"
    meta_path = root / "meta_b.json"
    if feat_path.exists() and meta_path.exists():
        return np.load(feat_path, mmap_mode="r"), json.loads(meta_path.read_text())
    ext = ensure_extracted(root)
    files = sorted([p for p in ext.rglob("*") if p.suffix.lower() in (".mp3", ".wav") and NAME_RE.match(p.name) and not p.name.startswith("Sample Audio File")])
    print(f"found {len(files)} named audio files under {ext}", flush=True)
    feats, meta = [], []
    for p in files:
        mo = NAME_RE.match(p.name)
        group, week, day, phase, bird = mo.group(1), int(mo.group(2)), int(mo.group(3)), mo.group(4), int(mo.group(5) or 0)
        try:
            x = decode_first_60s(p)
        except Exception as e:  # noqa: BLE001
            print(f"skip {p.name}: {e}", flush=True)
            continue
        for k in range(clips_per_file):
            chunk = x[k * 5 * SR : (k + 1) * 5 * SR]
            if len(chunk) < 4 * SR:
                continue
            feats.append(array_to_logmel(np.array(chunk, copy=True), SR))
            meta.append({"file": p.name, "group": group, "week": week, "day": day, "phase": phase, "bird": bird, "segment": k, "label": 1 if phase == "PoS" else 0})
    arr = np.stack(feats).astype(np.float16)
    np.save(feat_path, arr)
    meta_path.write_text(json.dumps(meta, indent=1))
    print(f"features={arr.shape} labels={{0:{sum(1 for m in meta if m['label']==0)},1:{sum(1 for m in meta if m['label']==1)}}}", flush=True)
    return np.load(feat_path, mmap_mode="r"), meta


@torch.no_grad()
def embed_and_predict(model: torch.nn.Module, feats: np.ndarray, idx: np.ndarray, batch: int = 128):
    model.eval()
    emb, logits = [], []
    for i in range(0, len(idx), batch):
        x = torch.from_numpy(feats[idx[i : i + batch]].astype(np.float32))[:, None, :, :]
        h = model.stem(x)
        h = model.block1(h)
        h = model.block2(h)
        h = model.block3(h)
        emb.append(F.adaptive_avg_pool2d(h, 1).flatten(1))
        logits.append(model.head(h))
    return torch.cat(emb).numpy(), torch.cat(logits).numpy()


def eval_split(emb: np.ndarray, y: np.ndarray, tr: np.ndarray, te: np.ndarray) -> dict:
    clf = LogisticRegression(max_iter=1000, C=1.0, class_weight="balanced")
    clf.fit(emb[tr], y[tr])
    p = clf.predict_proba(emb[te])[:, 1]
    pred = p >= 0.5
    return {
        "n_train": int(len(tr)),
        "n_test": int(len(te)),
        "test_pos_rate": float(y[te].mean()),
        "auc": float(roc_auc_score(y[te], p)),
        "balanced_accuracy": float(balanced_accuracy_score(y[te], pred)),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(Path.home() / "pikachu-data" / "zenodo10433023"))
    ap.add_argument("--state", required=True)
    ap.add_argument("--out", default="outputs/transfer_b.json")
    args = ap.parse_args()
    root = Path(args.root)
    feats, meta = build_features(root)
    y = np.array([m["label"] for m in meta])
    weeks = np.array([m["week"] for m in meta])
    groups = np.array([m["group"] for m in meta])

    model = SmallAudioCNN(n_classes=3, width=48)
    enable_qat(model)
    model.load_state_dict(torch.load(args.state, map_location="cpu", weights_only=True))
    all_idx = np.arange(len(meta))
    emb, logits = embed_and_predict(model, feats, all_idx)

    report = {
        "source_model": args.state,
        "n_clips": int(len(meta)),
        "n_files": int(len(set(m["file"] for m in meta))),
        "groups": {g: int(np.sum(groups == g)) for g in sorted(set(groups))},
        "weeks": {str(int(w)): int(np.sum(weeks == w)) for w in sorted(set(weeks))},
        "zero_shot_sick_rate": {
            "PrS": float((logits[y == 0].argmax(axis=1) == 1).mean()),
            "PoS": float((logits[y == 1].argmax(axis=1) == 1).mean()),
        },
        "splits": {},
    }
    # held-out week (>=5), held-out treatment group (Trt2), and day-blocked random
    week_cut = max(weeks) if max(weeks) >= 4 else 3
    splits = {
        "heldout_week": (np.where(weeks < week_cut)[0], np.where(weeks == week_cut)[0]),
        "heldout_group_Trt2": (np.where(groups != "Trt2")[0], np.where(groups == "Trt2")[0]),
        "heldout_group_Trt1": (np.where(groups != "Trt1")[0], np.where(groups == "Trt1")[0]),
    }
    for name, (tr, te) in splits.items():
        if len(tr) and len(te) and len(np.unique(y[te])) == 2:
            report["splits"][name] = eval_split(emb, y, tr, te)
            print(name, report["splits"][name], flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
