# Gap note — INT8 PTQ calibration set composition under class imbalance (edge vision)

Algoritma umum: INT8 post-training quantization (PTQ) dengan kalibrasi rentang aktivasi
(min-max / percentile / MSE). Dipakai di TFLite, ONNX Runtime, ESP-DL, Edge Impulse.

## Klaim/status di literatur

- Kalibrasi kecil dan acak "cukup": Hubara et al. 2021 (AdaQuant) pakai 1000 gambar
  unlabeled (1 per kelas) untuk vision; optimasi per-layer tahan overfit bahkan 1 gambar.
  — https://proceedings.mlr.press/v139/hubara21a/hubara21a.pdf
- Tapi: Yuan et al. 2023 — kalibrasi tidak seimbang (satu kelas 50%) mengubah akurasi
  per-kelas secara signifikan walau rata-rata hampir tetap; kelas tertentu turun tajam;
  menambah sampel satu kelas tidak selalu menaikkan akurasi kelas itu. Ukuran set >32
  tidak banyak menurunkan varians per-kelas. — https://www.alphaxiv.org/abs/2303.13003
- SelectQ 2025 — pemilihan acak tidak optimal; di 4-bit akurasi ResNet18 berayun 6-15%
  tergantung set kalibrasi; seleksi berbasis statistik aktivasi membantu.
  — https://doi.org/10.1007/s11633-024-1518-0
- ClimbQ (NeurIPS 2022) — di data class-imbalanced, kelas mayoritas (2-bit) kehilangan ~2%,
  kelas minoritas ~14%; perbaikannya lewat QAT (HomoVar loss).
  — https://proceedings.neurips.cc/paper_files/paper/2022/file/f0b1515be276f6ba82b4f2b25e50bef0-Paper-Conference.pdf
- Liu et al. ICML 2025 "Understanding the Unfairness in Network Quantization" — PTQ dan QAT
  sama-sama bikin akurasi tidak adil antar grup/kelas; QAT bahkan lebih buruk dalam fairness;
  augmentasi sederhana membantu; diuji di UTK-Face, FER2013, CIFAR-10, MNIST (ResNet/VGG).
  — https://proceedings.mlr.press/v267/liu25au.html
- Ozdemir et al. 2026 — INT8 PTQ memperbesar degradasi diskriminasi dan miscalibration
  di medical imaging; QAT memulihkan. — https://proceedings.mlr.press/v333/ozdemir26a.html
- Studi YOLO + kalibrasi (Des 2026) — desain studi komposisi kalibrasi (Random vs
  Class-balanced vs Rare-quota) untuk data long-tail; smoke test-nya inconclusive;
  "what is not established is the research hypothesis itself".
  — https://doi.org/10.71317/jgst.2.12.2026.1270
- CAR-Calib (2026) — subset kalibrasi sadar-kelas/aspect/scale untuk YOLO-OBB di MaixCAM;
  gain kecil dari satu subset, "deployment observation rather than a statistically
  established improvement". — https://pmc.ncbi.nlm.nih.gov/articles/PMC13469000/

## Solusi yang sudah ada (dan belum menjawab)

- QAT class-imbalance (ClimbQ): butuh training ulang + label.
- Calibration-data selection (SelectQ): fokus 4-bit ImageNet balanced, bukan imbalance.
- Training-time PTQ readiness (SCULPT 2026): https://www.alphaxiv.org/abs/2609.01743
- Mixed-precision / sub-4-bit recovery: https://www.alphaxiv.org/abs/2611.23445
- Test-time recalibration di bawah shift (LeanTTA, QuAR, QCore): fokus shift domain,
  bukan komposisi kelas.

## Problem statement (draft)

"Pada klasifikasi citra edge dengan distribusi kelas tidak seimbang (penyakit tanaman /
penyakit unggas), apakah komposisi set kalibrasi INT8 PTQ (random vs class-stratified vs
rare-quota vs activation-diversity) menentukan degradasi akurasi per-kelas dan worst-class,
dan bisakah aturan seleksi kalibrasi class-aware berbiaya rendah (tanpa retraining) menutup
celah itu saat model dijalankan di Raspberry Pi 5 dan ESP32-S3?"

## Research questions

RQ1. Seberapa besar degradasi per-kelas & worst-class INT8 PTQ sebagai fungsi komposisi
     kalibrasi pada budget tetap (mis. 100/256/512 sampel), beberapa seed?
RQ2. Apakah entropi kelas set kalibrasi / jarak distribusi aktivasi antar-kelas
     memprediksi kelas mana yang kolaps?
RQ3. Patch: class-stratified / rare-quota / power-law sampling (dan/atau per-class
     percentile) — berapa perbaikan macro-F1, worst-class recall, ECE?
RQ4. Apakah hasilnya bertahan di runtime nyata (TFLite Pi 5, ESP-DL/TFLite-Micro ESP32-S3):
     latency, memori, ukuran model? Apakah kalibrasi ulang di gateway (Pi 5) membantu?

## Catatan tumpang tindih dengan paper sendiri

- #2: Structured Pruning + Percentile INT8 Calibration, imbalanced agricultural edge vision
- #3: PTQ collapse + structured pruning trade-offs, poultry surveillance
- #10: Localizing INT8 quantization collapse in EfficientNet-B0, poultry

Faktor independen baru = KOMPOSISI SET KALIBRASI (bukan metode percentile, bukan pruning,
bukan lokalisasi layer). Cek apakah #2 sudah memuat faktor ini; kalau ya, ambil field lain
(mis. bioakustik long-tail: InsectSet459/InsectSound1000) atau gap alternatif.
