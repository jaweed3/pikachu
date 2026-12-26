"""SmartEars data access, log-mel feature cache and leakage-safe splits."""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

SR = 16000
SRC_SR = 44100
CLIP_SECONDS = 5.0
CLIP_SAMPLES = int(SR * CLIP_SECONDS)  # 80000
N_FFT = 1024
HOP = 256
N_MELS = 64
N_FRAMES = 313  # 1 + CLIP_SAMPLES // HOP (center=True)
EPS = 1e-8

LABELS = ("healthy", "sick", "none")


def default_root() -> Path:
    return Path(os.environ.get("SMARTEARS_DIR", str(Path.home() / ".cache" / "smartears"))).expanduser()


def _hz_to_mel(f: float) -> float:
    return 2595.0 * np.log10(1.0 + f / 700.0)


def _mel_to_hz(m: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (m / 2595.0) - 1.0)


def mel_filterbank(sr: int = SR, n_fft: int = N_FFT, n_mels: int = N_MELS, fmin: float = 50.0, fmax: float = 8000.0) -> np.ndarray:
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    mel_pts = np.linspace(_hz_to_mel(fmin), _hz_to_mel(fmax), n_mels + 2)
    hz_pts = _mel_to_hz(mel_pts)
    fb = np.zeros((n_mels, freqs.size), dtype=np.float32)
    for i in range(n_mels):
        lo, ce, hi = hz_pts[i], hz_pts[i + 1], hz_pts[i + 2]
        up = (freqs - lo) / max(ce - lo, 1e-9)
        down = (hi - freqs) / max(hi - ce, 1e-9)
        fb[i] = np.clip(np.minimum(up, down), 0.0, None)
        # Slaney-style area normalisation (keeps low-frequency bands from dominating)
        fb[i] *= 2.0 / max(hi - lo, 1e-9)
    return fb


_FB_CACHE: dict[int, torch.Tensor] = {}


def _fb(pid: int) -> torch.Tensor:
    if pid not in _FB_CACHE:
        _FB_CACHE[pid] = torch.from_numpy(mel_filterbank())
    return _FB_CACHE[pid]


def wav_to_logmel(path: str) -> np.ndarray:
    """Return (64, 313) float16 log-mel for a 5-second SmartEars WAV."""
    x, sr = sf.read(path, dtype="float32", always_2d=False)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != SR:
        # 44100 -> 16000
        g = np.gcd(SR, sr)
        x = resample_poly(x, SR // g, sr // g).astype(np.float32)
    if x.size < CLIP_SAMPLES:
        x = np.pad(x, (0, CLIP_SAMPLES - x.size))
    else:
        x = x[:CLIP_SAMPLES]
    xt = torch.from_numpy(np.ascontiguousarray(x))
    window = torch.hann_window(N_FFT)
    spec = torch.stft(
        xt,
        n_fft=N_FFT,
        hop_length=HOP,
        win_length=N_FFT,
        window=window,
        center=True,
        return_complex=True,
    ).abs().pow(2)  # (513, 313)
    mel = _fb(os.getpid()) @ spec  # (64, 313)
    logmel = torch.log(torch.clamp(mel, min=EPS))
    logmel = (logmel - logmel.mean()) / (logmel.std(unbiased=False) + 1e-5)
    if logmel.shape[1] < N_FRAMES:
        logmel = torch.nn.functional.pad(logmel, (0, N_FRAMES - logmel.shape[1]))
    else:
        logmel = logmel[:, :N_FRAMES]
    return logmel.to(torch.float16).numpy()


def _extract_chunk(args: tuple[list[str], int, int, str]) -> tuple[int, np.ndarray]:
    paths, start, total, out_path = args
    out = np.lib.format.open_memmap(out_path, mode="r+", dtype=np.float16, shape=(total, N_MELS, N_FRAMES))
    for j, p in enumerate(paths):
        out[start + j] = wav_to_logmel(p)
    out.flush()
    del out
    return start, np.array([len(paths)])


MANIFEST_NAME = os.environ.get("SMARTEARS_MANIFEST", "manifest_v2.json")


def load_manifest(root: Path | None = None) -> list[dict]:
    root = root or default_root()
    manifest = json.loads((root / MANIFEST_NAME).read_text())
    missing = [m["filename"] for m in manifest if not (root / "wav" / m["filename"]).exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} WAV files missing under {root/'wav'} (first: {missing[:3]}). Run scripts/download_smartears.py")
    return manifest


def ensure_features(root: Path | None = None, workers: int = 8, progress_cb=None) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Load or build the cached log-mel feature tensor.

    Returns (features float16 memmap [N,64,313], labels int64 [N], groups node strings [N], info dict).
    """
    root = root or default_root()
    manifest = load_manifest(root)
    n = len(manifest)
    feat_path = root / "features_64x313_f16.npy"
    label_path = root / "labels.npy"
    node_path = root / "nodes.npy"
    date_path = root / "dates.npy"
    names_path = root / "names.json"
    info = {"n": n, "cached": False}
    # Always derive labels/groups/dates from the authoritative manifest (v2), never
    # from stale cached .npy files created under an older parser.
    labels = np.array([m["label_id"] for m in manifest], dtype=np.int64)
    nodes = np.array([m["node"] for m in manifest], dtype=object)
    dates = np.array([m["date"] for m in manifest], dtype=object)
    names = [m["filename"] for m in manifest]
    names_ok = names_path.exists() and json.loads(names_path.read_text()) == names
    if not names_ok or not all(p.exists() for p in (label_path, node_path, date_path)):
        np.save(label_path, labels, allow_pickle=False)
        np.save(node_path, nodes, allow_pickle=True)
        np.save(date_path, dates, allow_pickle=True)
        names_path.write_text(json.dumps(names))

    if feat_path.exists():
        try:
            mm = np.load(feat_path, mmap_mode="r", allow_pickle=False)
            if mm.shape == (n, N_MELS, N_FRAMES):
                info["cached"] = True
                return mm, labels, nodes, dates, info
        except Exception:
            pass

    t0 = time.time()
    out_path = str(feat_path)
    mm = np.lib.format.open_memmap(out_path, mode="w+", dtype=np.float16, shape=(n, N_MELS, N_FRAMES))
    del mm
    paths = [str(root / "wav" / m["filename"]) for m in manifest]
    chunk = 32
    tasks = [(paths[i : i + chunk], i, n, out_path) for i in range(0, n, chunk)]
    done = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for _ in ex.map(_extract_chunk, tasks):
            done += chunk
            if progress_cb is not None:
                progress_cb(min(done, n))
    info["preprocess_seconds"] = time.time() - t0
    mm = np.load(feat_path, mmap_mode="r", allow_pickle=False)
    return mm, labels, nodes, dates, info


def build_splits(labels: np.ndarray, nodes: np.ndarray, seed: int = 42, fractions: tuple[float, float, float] = (0.7, 0.15, 0.15), dates: np.ndarray | None = None) -> dict:
    """Return {'random': ..., 'node_grouped': ..., 'date_grouped': ...}."""
    n = len(labels)
    classes = np.unique(labels)
    rng = np.random.default_rng(seed)

    # 1) random clip-level stratified split (the leaky protocol)
    tr, va, te = [], [], []
    for c in classes:
        idx = np.where(labels == c)[0]
        rng.shuffle(idx)
        n_tr = int(round(fractions[0] * len(idx)))
        n_va = int(round(fractions[1] * len(idx)))
        tr.extend(idx[:n_tr].tolist())
        va.extend(idx[n_tr : n_tr + n_va].tolist())
        te.extend(idx[n_tr + n_va :].tolist())
    random_split = {k: np.array(sorted(v), dtype=np.int64) for k, v in (("train", tr), ("val", va), ("test", te))}

    # 2) node-disjoint split: assign whole rpi nodes to splits, greedily matching per-class targets
    uniq_nodes = np.array(sorted(set(nodes.tolist())), dtype=object)
    rng.shuffle(uniq_nodes)
    counts = {}
    for node in uniq_nodes:
        m = nodes == node
        counts[node] = np.array([np.sum(labels[m] == c) for c in classes], dtype=np.float64)
    # process larger nodes first, with shuffled order as tie-break
    order = sorted(uniq_nodes.tolist(), key=lambda nd: -counts[nd].sum())
    targets_by_class = np.array([np.sum(labels == c) for c in classes], dtype=np.float64)
    need = {s: fractions[i] * targets_by_class for i, s in enumerate(("train", "val", "test"))}
    cur = {s: np.zeros_like(targets_by_class) for s in ("train", "val", "test")}
    assigned = {s: [] for s in ("train", "val", "test")}
    # keep one node for each split until all have at least one
    for pos, nd in enumerate(order):
        remaining = len(order) - pos
        empty = [s for s in ("train", "val", "test") if len(assigned[s]) == 0]
        if remaining <= len(empty):
            candidates = empty
        else:
            candidates = ["train", "val", "test"]
        c = counts[nd]
        best_s, best_score = None, -1e18
        for s in candidates:
            denom = np.maximum(need[s], 1.0)
            # how much of the remaining per-class need this node fills, plus a small balance term
            score = float(np.sum(c * (need[s] - cur[s]) / denom) - 0.01 * np.sum(c))
            if score > best_score:
                best_score, best_s = score, s
        assigned[best_s].append(nd)
        cur[best_s] += c
    node_split = {}
    for s in ("train", "val", "test"):
        node_split[s] = np.where(np.isin(nodes, assigned[s]))[0].astype(np.int64)
    # sort indices for determinism
    node_split = {k: np.sort(v) for k, v in node_split.items()}

    # 3) chronological date-disjoint split: earliest days train, later days val/test
    date_split = {}
    day_list = []
    if dates is not None:
        day_list = sorted(set(dates.tolist()))
        n_days = len(day_list)
        bounds = (int(round(fractions[0] * n_days)), int(round((fractions[0] + fractions[1]) * n_days)))
        date_groups = {
            "train": set(day_list[: bounds[0]]),
            "val": set(day_list[bounds[0] : bounds[1]]),
            "test": set(day_list[bounds[1] :]),
        }
        date_split = {s: np.sort(np.where(np.isin(dates, list(day_list_g)))[0].astype(np.int64)) for s, day_list_g in date_groups.items()}

    out = {
        "random": random_split,
        "node_grouped": node_split,
        "nodes": {s: sorted(assigned[s]) for s in ("train", "val", "test")},
    }
    if date_split:
        out["date_grouped"] = date_split
        out["date_ranges"] = {"train": [day_list[0], day_list[bounds[0] - 1]], "val": [day_list[bounds[0]], day_list[bounds[1] - 1]], "test": [day_list[bounds[1]], day_list[-1]]}
    return out


def split_summary(split: dict, labels: np.ndarray, nodes: np.ndarray) -> dict:
    out = {}
    for name in ("random", "node_grouped", "date_grouped"):
        if name not in split:
            continue
        d = {}
        for s in ("train", "val", "test"):
            idx = split[name][s]
            d[s] = {
                "n": int(len(idx)),
                "counts": {LABELS[int(c)]: int(np.sum(labels[idx] == c)) for c in range(len(LABELS))},
                "n_nodes": int(len(set(nodes[idx].tolist()))),
            }
        out[name] = d
    out["node_lists"] = split.get("nodes")
    return out
