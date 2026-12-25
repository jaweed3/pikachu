# Release v1.0 — Leakage-Safe TinyML Poultry Respiratory Audio

Companion artifacts for `paper.tex` / `paper.pdf` (branch `main`).
All files are CC BY 4.0 (code/model) unless noted; datasets retain their original
licences (SmartEars Mendeley `dy6gtvt4mk.2` CC BY 4.0; Zenodo 10433023 CC BY 4.0).

## Contents
- `smartears_qat_w48.tflite` — final int8 TFLite model (95,016 bytes / 92.8 KB),
  input `int8 [1,64,313,1]` (scale 0.034536, zero point -16), output dequantised
  float32 logits `[1,3]` (Healthy, Sick, None). Exported from the seed-42
  QAT `model_node_grouped.pt` via `export_tflite.py`.
- `smartears_qat_w48_report.json` — desktop TFLite int8 metrics on node-disjoint
  v2 test (macro-F1 0.6782, sick recall 0.7682, FA/h 137.0), quantisation params
  and host latency.
- `checkpoints/seed{42,43,44}_model_{random,node_grouped,date_grouped}.pt` —
  PyTorch QAT state dicts (`SmallAudioCNN(width=48)`, 65,667 params) for the
  three seeds and three split regimes. Note: the seed-42 checkpoint was
  regenerated after local run retention evicted the original run dir; CUDA
  nondeterminism causes small (~0.01–0.02) metric differences versus the logged
  seed-42 run, while the exported `.tflite` is from the original seed-42 weights.
- `results/seed{42,43,44}_results.json`, `results/seed42_splits.json` — full
  metrics, calibration rows, selective curves and split manifests.
- `results/transfer_b.json` — RQ4 transfer to Zenodo 10433023 (1,224 clips).
- `results/pi5_benchmark.json` — Raspberry Pi 5 ARM64 latency/RAM.
- `results/esp32_s3_benchmark.txt` — ESP32-S3-Sense real on-device measurements.
- `data/manifest_v2.json` — corrected SmartEars metadata (6,000 files, 90 `rpi`
  nodes, parsed segment indices and dates); required to reproduce the splits.
- `SHA256SUMS` — sha256 of every artifact above.

## Reproduce from scratch
1. Download SmartEars v2 (`10.17632/dy6gtvt4mk.2`) to `~/.cache/smartears`:
   `python scripts/download_smartears.py --workers 32` (produces `manifest_v2.json`
   and `wav/`, ~2.65 GB).
2. Train/evaluate (Python 3.12, torch 2.5.1+cu121, numpy, scipy, soundfile,
   scikit-learn): `bash run.sh` (runs `train.py`, seed 42; edit `SEED` for 43/44).
3. Export int8 TFLite: `export_tflite.py --state <seed42_model_node_grouped.pt>`
   with `tensorflow-cpu 2.19` + `torch 2.5.1+cpu` (output `smartears_qat_w48.tflite`).
4. MCU benchmark: flash `firmware/esp32_bench` with PlatformIO `espressif32 9.0.0`,
   `ESP_TF 2.1.2`, `qio_opi` PSRAM; monitor serial at 115200 for latency/RAM.
   Pi 5 benchmark: `pi_benchmark.py` with `ai-edge-litert`.

## Key measured results (3 seeds, width=48 QAT int8)
| Split | Macro-F1 | Sick recall | FA/hour (5 s proxy) |
|---|---:|---:|---:|
| Random clip-level | 0.809 ± 0.015 | 0.847 ± 0.038 | 61.2 ± 17.4 |
| Node-disjoint | 0.678 ± 0.021 | 0.775 ± 0.012 | 145.4 ± 3.2 |
| Date-disjoint | 0.564 ± 0.027 | 0.509 ± 0.032 | 117.2 ± 7.3 |

Raspberry Pi 5: 3.24 ms mean / 3.25 ms p95 per 5 s window.
ESP32-S3-Sense (ESP-NN, 1.21 MB PSRAM arena): 1,545 ms mean / 1,545 ms p95;
517,677 B flash, 23,308 B static DRAM; 3/3 prediction parity with desktop TFLite.
