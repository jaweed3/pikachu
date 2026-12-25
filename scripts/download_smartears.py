#!/usr/bin/env python3
"""Download the SmartEars dataset (Mendeley Data dy6gtvt4mk v2) into a local cache.

Mendeley serves public files through a Cloudflare-protected endpoint. The JSON
API endpoint `/public-api/datasets/dy6gtvt4mk/files/{file_id}/file_downloaded`
returns a signed S3 URL that can be fetched directly, so we use that.

Usage:
    python scripts/download_smartears.py [--root ~/.cache/smartears] [--workers 24]
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

DATASET_ID = "dy6gtvt4mk"
VERSION = 2
# Note: adding ?version=2 makes the API omit the `files` list, so use the base endpoint.
API_DATASET = f"https://data.mendeley.com/public-api/datasets/{DATASET_ID}"
API_FILE = (
    f"https://data.mendeley.com/public-api/datasets/{DATASET_ID}/files/"
    "{file_id}/file_downloaded"
)
UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124 Safari/537.36"

# Folder IDs -> class labels, identified by inspecting the Mendeley web UI
# (folder names Healthy / None / Sick) and matching their first filenames.
FOLDER_TO_LABEL = {
    "5ce54fa3-3a4a-4edc-b8c8-9f22128a3eba": ("healthy", 0),
    "07693853-6beb-4c74-9f93-2ba6f2fb3cb7": ("sick", 1),
    "1ef1d9ac-1414-4ddc-8187-a87a2800f97b": ("none", 2),
}


def http_json(url: str, retries: int = 5) -> dict:
    last = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.loads(r.read().decode())
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"GET {url} failed: {last}")


def download_file(file_id: str, filename: str, dest_dir: Path, expected_size: int | None, retries: int = 5) -> tuple[str, int]:
    dest = dest_dir / filename
    if dest.exists() and expected_size and dest.stat().st_size == expected_size:
        return filename, dest.stat().st_size
    tmp = dest.with_suffix(".part")
    last = None
    for attempt in range(retries):
        try:
            meta = http_json(API_FILE.format(file_id=file_id))
            url = meta["url"]
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
            if expected_size and tmp.stat().st_size != expected_size:
                raise RuntimeError(f"size mismatch {tmp.stat().st_size} != {expected_size}")
            os.replace(tmp, dest)
            return filename, dest.stat().st_size
        except Exception as e:  # noqa: BLE001
            last = e
            try:
                tmp.unlink(missing_ok=True)
            except Exception:
                pass
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"download {filename} failed: {last}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("SMARTEARS_DIR", str(Path.home() / ".cache" / "smartears")))
    ap.add_argument("--workers", type=int, default=24)
    args = ap.parse_args()

    root = Path(args.root)
    wav_dir = root / "wav"
    wav_dir.mkdir(parents=True, exist_ok=True)

    ds = http_json(API_DATASET)
    files = ds.get("files") or []
    if len(files) != 6000:
        print(f"warning: expected 6000 files, API returned {len(files)}", file=sys.stderr)
    manifest = []
    for f in files:
        folder = f.get("folder_id")
        if folder not in FOLDER_TO_LABEL:
            print(f"warning: unknown folder_id {folder} for {f.get('filename')}", file=sys.stderr)
            continue
        label, label_id = FOLDER_TO_LABEL[folder]
        name = f["filename"]
        # filename patterns: rpi0001-20240101090100.wav or rpi0101-20240102114100-10.wav
        mo = re.match(r"^(rpi\d+)-(\d{14})(?:-(\d+))?\.wav$", name)
        if mo is None:
            print(f"warning: unparsed filename {name}", file=sys.stderr)
            node, stamp, seg = "unknown", "unknown", -1
        else:
            node, stamp, seg = mo.group(1), mo.group(2), int(mo.group(3) or 0)
        manifest.append(
            {
                "filename": name,
                "file_id": f["id"],
                "folder_id": folder,
                "label": label,
                "label_id": label_id,
                "node": node,
                "date": stamp[:8],
                "datetime": stamp,
                "segment": seg,
                "size": (f.get("content_details") or {}).get("size"),
                "sha256": (f.get("content_details") or {}).get("sha256_hash"),
            }
        )
    manifest.sort(key=lambda x: x["filename"])
    (root / "manifest_v2.json").write_text(json.dumps(manifest, indent=1))
    print(f"manifest: {len(manifest)} files; labels={ {k: sum(1 for m in manifest if m['label']==k) for k in ('healthy','sick','none')} }")

    # Resume: skip existing complete files before spawning workers.
    done = 0
    total = len(manifest)
    t0 = time.time()
    failures = []
    with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
        fut = {
            ex.submit(download_file, m["file_id"], m["filename"], wav_dir, m["size"]): m["filename"]
            for m in manifest
        }
        for i, f in enumerate(cf.as_completed(fut), 1):
            try:
                f.result()
                done += 1
            except Exception as e:  # noqa: BLE001
                failures.append((fut[f], str(e)))
            if i % 100 == 0 or i == total:
                dt = time.time() - t0
                print(f"{i}/{total} done ({dt:.1f}s, {i/max(dt,1e-6):.1f} files/s, failures={len(failures)})", flush=True)

    if failures:
        print(f"{len(failures)} failures, first 5: {failures[:5]}", file=sys.stderr)
        return 1
    print("all files downloaded")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
