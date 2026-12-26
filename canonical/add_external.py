#!/usr/bin/env python3
"""Merge measured deployment artifacts into canonical/results.json."""

from __future__ import annotations

import json
import re
from pathlib import Path

CAN = Path("canonical")
REL = Path("releases/results")


def main() -> int:
    R = json.loads((CAN / "results.json").read_text())
    pi5 = json.loads((REL / "pi5_benchmark.json").read_text())
    tfl = json.loads((Path("releases") / "smartears_qat_w48_report.json").read_text())
    esp_txt = (REL / "esp32_s3_benchmark.txt").read_text()
    mean_m = re.search(r"mean ([\d.]+) ms", esp_txt)
    p95_m = re.search(r"p95 ([\d.]+) ms", esp_txt)
    flash_m = re.search(r"Flash used: ([\d,]+) B", esp_txt)
    dram_m = re.search(r"Static DRAM: ([\d,]+) B", esp_txt)
    arena_m = re.search(r"arena: ([\d,]+) B", esp_txt)
    assert all((mean_m, p95_m, flash_m, dram_m, arena_m)), "ESP32 benchmark text parse failed"
    esp = {
        "mean_ms": float(mean_m.group(1)), "p95_ms": float(p95_m.group(1)),
        "throughput_windows_per_second": round(1.0 / (float(mean_m.group(1)) / 1000.0), 3),
        "realtime_factor": round(5.0 / (float(mean_m.group(1)) / 1000.0), 2),
        "firmware_flash_bytes": int(flash_m.group(1).replace(",", "")),
        "static_dram_bytes": int(dram_m.group(1).replace(",", "")),
        "tensor_arena_bytes": int(arena_m.group(1).replace(",", "")),
        "model_tflite_bytes": tfl["tflite_bytes"],
        "samples": 3,
    }
    R["deployment"] = {
        "tflite": {"bytes": tfl["tflite_bytes"], "kb": tfl["tflite_kb"], "input_scale": tfl["input_quantization"]["scale"], "input_zero_point": tfl["input_quantization"]["zero_point"], "desktop_x86_mean_ms": tfl["latency_ms"]["mean"], "desktop_x86_p95_ms": tfl["latency_ms"]["p95"]},
        "raspberry_pi5": {"mean_ms": pi5["latency_ms"]["mean"], "p95_ms": pi5["latency_ms"]["p95"], "peak_rss_kb": pi5["peak_rss_kb"], "n_samples": pi5["n_samples"]},
        "esp32_s3_sense": esp,
        "notes": "ESP32 inference uses precomputed quantized log-mel input (no on-device I2S frontend); energy not measured.",
    }
    (CAN / "results.json").write_text(json.dumps(R, indent=1))
    print("merged deployment into canonical/results.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
