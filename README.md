# Leakage-Safe TinyML for Poultry Respiratory Audio

Code, firmware, and manuscript for the paper by Fatih Jawwad Al Mumtaz:
node- and date-disjoint evaluation of a 92.8 KB int8 TinyML model on the
SmartEars poultry respiratory dataset (6,000 five-second clips, 90 nodes).

| Split protocol | Macro-F1 | Sick recall |
| --- | ---: | ---: |
| Random clip | 0.809 | 0.847 |
| Node-disjoint | 0.678 | 0.775 |
| Date-disjoint | 0.564 | 0.509 |

Three seeds each. The gap is the point: random splits overstate field
performance. Latency: 3.24 ms per 5 s window on Raspberry Pi 5, 1.55 s on
ESP32-S3-Sense (offline log-mel input, no on-device frontend yet).

## Reproduce

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync                       # training environment
uv run python scripts/download_smartears.py   # dataset + manifest_v2.json
uv run python train.py        # three split protocols, seeds 42/43/44
```

Fresh outputs land in `outputs/` (not committed); the exact artifacts behind
the paper are in `releases/` (checkpoints, int8 model, results, manifest). Then, with the export extra:

```bash
uv sync --extra export
uv run python export_tflite.py --state outputs/model_node_grouped.pt
uv run python pi_benchmark.py --model outputs/smartears_qat_w48.tflite \
    --features <features.npy> --labels <labels.npy> --quant <quant.json>
uv run python transfer_b.py --state outputs/model_node_grouped.pt
```

`transfer_b.py` expects the laying-hen stress data (Zenodo 10433023) under
`~/pikachu-data/zenodo10433023`. Firmware: open `firmware/esp32_bench/` in
PlatformIO and flash an ESP32-S3-Sense; the int8 model is embedded in
`src/model_data.h`, sample inputs in `src/sample_inputs.h`.

## Layout

- `acta/` manuscript in the Acta Polytechnica template (`main.tex`, `refs.bib`)
- `paper.tex` original manuscript draft
- `train.py`, `qat.py`, `model.py` training and quantization-aware training
- `smartears_data.py`, `scripts/` dataset download, parser audit, splits
- `export_tflite.py`, `calibrate.py`, `pi_benchmark.py`, `transfer_b.py`
- `firmware/esp32_bench/` ESP32-S3-Sense benchmark (PlatformIO)
- `figs/` figures and generation scripts
- `releases/` paper artifacts with checksums, see `releases/README.md`
- `notes/` research and venue notes

## Citation

See `CITATION.cff`. Archived release v1.0.0:
[10.5281/zenodo.25643076](https://doi.org/10.5281/zenodo.25643076)
(concept DOI: [10.5281/zenodo.25643075](https://doi.org/10.5281/zenodo.25643075)).

## License

MIT, see `LICENSE`. Datasets keep their own licenses.
