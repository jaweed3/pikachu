# Shortlist domain edge-AI terapan — ESP32-S3 Sense + Raspberry Pi 5

Kriteria: (1) domain non-IT dengan data berlabel dari Nature (Scientific Data) / ScienceDirect,
(2) bisa jalan di ESP32-S3 Sense (kamera + mic) dan/atau Pi 5, (3) ada celah untuk makalah terapan
(bukan benchmark, bukan algoritma baru).

## 1. Bioakustik / ekologi (burung, serangga, nyamuk)

Data (Scientific Data):
- BioSoundSCape, Fynbos Afrika Selatan — 825.832 menit rekaman, 521 situs (2025) — nature.com/articles/s41597-025-05685-3
- Ecoacoustic Cyprus — 313.000 file, >5.200 jam (2025) — nature.com/articles/s41597-025-04807-1
- Gothenburg urban bird occurrence — 10.691 jam, 61 spesies (2025) — nature.com/articles/s41597-025-05481-z
- InsectSound1000 — 169.000 sampel, 12 serangga (2024) — nature.com/articles/s41597-024-03301-4
- InsectSet459 — 26.298 file, 459 spesies (2026) — nature.com/articles/s41597-026-07123-4
- mosquiTUNER — 330.369 rekaman, 53 spesies nyamuk (2026) — nature.com/articles/s41597-026-09047-5

Paper referensi (alphaXiv):
- Solar-powered TinyML bird node on ESP32-S3 + LoRaWAN, 18 spesies, CNN INT8 74,8 kB — alphaxiv.org/abs/2612.26533
- PolyChirp, multi-species TinyML — alphaxiv.org/abs/2608.23101
- DrongoNet, CNN ultra-kompak deteksi burung tropis (SEABAD) — alphaxiv.org/abs/2607.19721
- AudioMoth embedded classifier — alphaxiv.org/abs/2605.03412
- TinyChirp — alphaxiv.org/abs/2407.21453

Peran hardware: ESP32-S3 Sense (mic I2S) = detektor always-on; Pi 5 = verifier model besar + agregasi/dashboard.
Risiko: bidang ramai; perlu delta lokal (spesies Indonesia) atau arsitektur dua-tier.

## 2. Pertanian: penyakit daun pisang / kematangan kelapa sawit

Data (Scientific Data):
- Banana Leaves Imagery Dataset — 11.767 citra lapangan (Tanzania), 3 kelas: sehat, Black Sigatoka, Fusarium Wilt Race 1 (2025) — nature.com/articles/s41597-025-04456-4
- Palm Oil FFB RGB+Depth — 400 citra RGB + depth, Johor (2025) — nature.com/articles/s41597-025-04953-6
- Oil Palm FFB piles — 7.171 citra, 56 video, 6 kelas matang (2023) — nature.com/articles/s41597-023-01958-x
- ToxiFruit — 7.200 citra formalin pada buah (2026) — nature.com/articles/s41597-026-08185-0

Paper referensi:
- TinyCNN 193K parameter, PlantVillage 98,9% tapi jatuh di PlantDoc — alphaxiv.org/abs/2609.20290
- GANet ringan on Raspberry Pi 4b/Jetson — alphaxiv.org/abs/2610.30225
- AgriDefend, Pi 5 multimodal crop stress (87% akurasi, 1,4 s TFLite INT8) — alphaxiv.org/abs/2610.34861
- PlantVLM-Edge, VLM terkuantisasi on-device — alphaxiv.org/abs/2611.03557

Peran hardware: ESP32-S3 Sense (kamera OV2640) = citra daun + CNN tiny; Pi 5 = verifier model besar / eskalasi jika confidence rendah.
Risiko: inferensi citra di S3 lebih lambat (hitungan detik/citra); perlu pilih model kecil (MobileNetV3-0.35 / TinyCNN).

## 3. Kesehatan publik: nyamuk (wingbeat acoustics)

Data: mosquiTUNER (330.369 rekaman, 53 spesies, Zenodo 2026), InsectSound1000, InsectSet459.
Paper referensi: WbNet (ResNet+attention, 6 spesies nyamuk, Sci Rep 2022) — nature.com/articles/s41598-022-14372-x
Peran hardware: ESP32-S3 mic = deteksi wingbeat; Pi 5 = klasifikasi spesies.
Risiko: domain riset masih tipis di MCU, data sebagian besar lab, noise lapangan.

## 4. Peternakan: vokalisasi unggas/babi

Data: chicken vocalization (Data in Brief 2023, ScienceDirect, 346 file: healthy/noise/unhealthy) — pmc.ncbi.nlm.nih.gov/articles/PMC10477058; pig calls (7.414 call, 411 babi).
Paper referensi: poultry TinyML PLOS ONE 2025 (Syntiant NDP; ada Expression of Concern) — journals.plos.org/plosone/article?id=10.1371/journal.pone.0316920; PVMC Scientific Reports 2025.
Risiko: data publik kecil; perlu rekam sendiri.

## 5. Kualitas air / akuakultur (cadangan)
Data: Sci Data surface water (2,82 juta pengukuran), Detroit drinking water node, tilapia aquaculture (Sensors 2025).
Risiko: butuh probe sensor (pH/DO/turbidity) — tidak tersedia di kit ESP32-S3 Sense; kurang cocok dengan hardware yang ada.
