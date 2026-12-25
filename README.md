# Leakage-Safe TinyML for Poultry Respiratory Audio

Code, firmware, figures, and manuscript for the paper "Leakage-Safe TinyML for Poultry Respiratory Audio: Node- and Date-Disjoint Evaluation of a 93-KB Quantized Edge Model" by Fatih Jawwad Al Mumtaz.

The study evaluates a 65,667-parameter depthwise-separable log-mel CNN, exported as a 92.8 KB int8 TFLite model, on the SmartEars poultry respiratory audio dataset (6,000 five-second clips, 90 acquisition nodes). It compares three evaluation protocols across three seeds:

- Random clip split: macro-F1 0.809
- Node-disjoint split: macro-F1 0.678
- Date-disjoint split: macro-F1 0.564

The gap between random and disjoint splits quantifies how much random splitting overstates field performance. The model is benchmarked on a Raspberry Pi 5 (3.24 ms per five-second window) and an ESP32-S3-Sense (1.55 s per five-second window, offline log-mel input).

## Layout

- `paper.tex`, `paper.pdf`: manuscript
- `train.py`, `qat.py`, `export_tflite.py`, `calibrate.py`: training, quantization-aware training, export, calibration
- `smartears_data.py`, `scripts/download_smartears.py`: dataset handling
- `pi_benchmark.py`: Raspberry Pi 5 benchmark
- `firmware/esp32_bench/`: ESP32-S3-Sense benchmark firmware (PlatformIO)
- `figs/`: paper figures and generation scripts
- `notes/`: research notes

## Citation

See `CITATION.cff`. A Zenodo DOI for the archived release will be added here once minted.
