# Dataset peternakan (fokus ayam petelur / kandang baterai)

## Visi — kandang / caged layers

- **BClayinghens** — 61.133 citra RGB + thermal infrared, 63.693 label kepala ayam;
  farm kandang baterai skala besar (10 kolom × 8 tier, 6–8 ayam/kandang 60×60 cm),
  Hebei, China. Tugas: deteksi kepala, counting, perilaku, suhu kepala, kesehatan.
  Paper: Sensors 2024 (MDPI), https://www.mdpi.com/1424-8220/24/19/6385
  Repo: https://github.com/maweihong/BClayinghens — data asli di Baidu Pan
  (https://pan.baidu.com/s/19Vsk4y_paTjPjc_LNyLO_w?pwd=MAWH), repo berisi kode/bobot
  YOLO/RTC-DETR + sebagian gambar. Catatan: akses Baidu bisa jadi hambatan; lisensi
  data perlu dicek.
- **Lukou caged-layer behavior** (paper 2026, PMC13168572) — 2.035 frame, 4 perilaku:
  eat, open-mouth breathing, self-peck, mutual peck; kandang 4 tier, 8 ayam/kandang,
  Hy-Line Brown. Ketersediaan data publik belum jelas.
- **UNICAMP laying hens top-view** (Zenodo 24541548, 2026) — video, mask, identity
  track, anotasi head–tail, 3 spektrum cahaya, Hisex Brown; CC BY 4.0; top-view kamar.
- **ChickenVerse** (Zenodo 20672799, 2026) — broiler (bukan layer), deteksi +
  segmentasi + perilaku, 5 fasilitas.

## Audio

- **Vocalization Patterns in Laying Hens – Stress-Induced Audio Responses**
  (Zenodo 10433023, 2023, Neethirajan) — ayam petelur; kontrol vs 2 stresor
  (buka payung, suara anjing); ±2,5 GB data terproses (kontrol 482 MB, treatment 2 GB),
  termasuk dataset fitur MFCC 40. Raw 9 GB on request.
  https://zenodo.org/records/10433023
- **Poultry Vocalization Signal Dataset for Early Disease Detection**
  (Data in Brief 2023, ScienceDirect; Mendeley zp4nf2dxbh.2; 869 MB) — 346 WAV:
  sehat 139, noise 86, sakit 121; 96 kHz/24-bit; 65 hari; kandang kelompok 15–25 ayam;
  Nigeria. Paper: https://pmc.ncbi.nlm.nih.gov/articles/PMC10477058/
  Catatan: split acak per klip bocor karena ayam/kelompok/waktu sama muncul di semua split
  (diakui paper lanjutan 2026, https://doi.org/10.1016/j.atech.2026.101816).
- **Chicken Language Dataset** (GitHub zebular13/ChickenLanguageDataset) — rekaman
  backyard: single vocalizations per konteks (egg song, predator warning, dll.) +
  longer coop segments. Kategori tidak tervalidasi ketat; eksploratif.
- **Longitudinal multimodal poultry infrastructure** (Frontiers Big Data 2026) —
  10,2 TB: RGB 1080p30 + audio 48 kHz + thermal + lingkungan, 150 Lohmann LSL Lite
  di 5 barn, 22 minggu; tanpa label perilaku.
- Review: open-access CV dataset survey (PMC11762189, 2025);
  acoustic review (World's Poultry Science Journal 2025,
  https://doi.org/10.1080/00439339.2025.2543042) — melaporkan performa turun di
  setting nyata.

## Peternakan lain (Scientific Data) — pembanding

- Simmental beef cattle behavior (Sci Data 2026) — 3.218 citra, 10 perilaku; kelas
  langka (running, mounting) mAP jauh lebih rendah; CC BY 4.0.
- Daylong acoustic grazing/rumination dairy cows (Sci Data 2023) — 708 jam, 5 sapi.
- Finishing pigs RFID–LoRaWAN movement (Sci Data 2026) — 1.048.573 baris CSV.
- SowPostureDS (Sci Data 2026) — 14.400 citra, 4 postur.
- Tjotta lambing accelerometer (Sci Data 2026), BECA beef cattle re-ID (Sci Data 2025),
  UAV LiDAR+RGB cattle growth (Sci Data 2025).

## Kaitkan ke gap

- Peternakan ayam petelur kandang baterai = field yang konkret; data publiknya kecil,
  tidak seimbang (stres/sakit/perilaku abnormal = kelas minoritas), dan rawan leakage
  kelompok/waktu.
- Kandidat problem: klasifikasi suara (stres/respirasi) ayam petelur di edge
  (ESP32-S3 Sense mic → Pi 5), split leakage-safe per hari/kelompok, INT8 PTQ dengan
  komposisi set kalibrasi class-aware untuk kelas minoritas.
- Aset: kandang baterai ayah = calon lokasi validasi lapangan nanti (bukan sekarang).
