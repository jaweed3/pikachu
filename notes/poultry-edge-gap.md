# Poultry audio: dataset check, reuse counts, edge-ML gap, problem statement

Date: 2026-12-25. Scope: public poultry/laying-hen audio datasets that can support an
applied edge-ML paper on ESP32-S3 Sense + Raspberry Pi 5.

## 1. Dataset check

### A. PVSDEDD — Poultry Vocalization Signal Dataset for Early Disease Detection

- Paper: Adebayo et al., *Data in Brief* 2023, DOI `10.1016/j.dib.2023.109528`
  (PMC10477058).
- Data: Mendeley `10.17632/zp4nf2dxbh.2`, 346 WAV: 139 healthy, 121 unhealthy,
  86 noise; 5–60 s; 96 kHz / 24-bit; ~1.09 GB.
- Collection: 100 day-old chicks, treated vs untreated groups, group cages
  (15–25 birds), 3 recordings/day for 65 days, Bowen University, Nigeria.
  Untreated group began sounding sick after ~30 days.
- Labels: healthy / unhealthy (cough, snore, rale) / noise.
- **Critical limitation:** public files are named `1.wav`, `10.wav`, … with **no
  bird, cage, date, or session metadata**. Only a file-level split or acoustic
  clustering is possible from the public release.
- Not battery-cage laying hens.

### B. Laying-hen stress vocalizations — Zenodo 10433023

- Dataset: Neethirajan, *Vocalization Patterns in Laying Hens – An Analysis of
  Stress-Induced Audio Responses*, Zenodo `10.5281/zenodo.10433023`, CC BY 4.0.
- Paper: bioRxiv `10.1101/2023.12.26.573338`.
- Archive: control zip 482 MB, treatment zip 2.0 GB, analysis zip 12.7 MB.
  Analysis zip has `Supplementary File S1 MFCC 40 Features.csv`: 1,213 rows,
  102 unique files (91 files × 12 windows, 11 × 11 windows).
- Metadata is in filenames: `Ctrl_W4_D1_PoS_1.wav` / `Trt1_…` / `Trt2_…`;
  treatment (Ctrl/Trt1/Trt2), week, day, pre/post stress (PrS/PoS), bird index.
  102 files: Ctrl 32, Trt1 21, Trt2 49. This supports week/day/cage/bird-held-out
  splits.
- Collection: 52 Super Nick chickens, 3–9 weeks old; 3 cages (Ctrl 12 birds in
  4×2×2 m; two treatment cages 20 birds in 4×4×2 m); 42 h audio; Tascam + Rode
  mic; stressors = umbrella opening + loud dog barking.
- **Limitations:** small (3 cages, 52 birds); pullets/young chickens, not
  battery-cage layers; original notebook uses random file-level
  `train_test_split` (`random_state=42`).

### C. SmartEars — poultry respiratory audio from real farms

- Data: Mendeley `10.17632/dy6gtvt4mk.2`, CC BY 4.0, ~2.65 GB.
- Paper: *SmartEars: A practical framework for poultry respiratory monitoring
  via spectrogram-based audio classification and AI-assisted labeling*,
  *Computers and Electronics in Agriculture* 2025, DOI
  `10.1016/j.compag.2025.111241`.
- Data: 6,000 five-second WAV clips, balanced 2,000 each: Healthy, Sick, None
  (no chicken sound). 85 acquisition nodes `rpiXXXX` (e.g.
  `rpi0001-20240101090100.wav`), timestamps in filenames, recordings from 3
  large poultry farms in Hebei, China; source study collected 11,686 slices,
  labelled by veterinary experts. Real farm noise (cages, ventilation, human
  activity, other birds).
- Public metadata supports **node × date** grouped evaluation; node is an
  acquisition-node proxy, not a biological bird ID (SmartEars-Lite notes this).
- Not specifically battery-cage layers; mixed/commercial poultry houses.

No public **battery-cage laying-hen respiratory audio** dataset was found. B
(BClayinghens etc.) are vision.

## 2. How many papers use each dataset?

Counts checked 2026-12-25 via OpenAlex (citing works + OpenAlex fulltext
mentions), Semantic Scholar, and verified full texts. "Fulltext mentions" are
lower bounds; not every use is indexed.

| Dataset | Citing works (OpenAlex) | Exact accession/DOI fulltext mentions | Verified direct users | Edge/TinyML users |
|---|---:|---:|---|---|
| A. PVSDEDD (Data in Brief 2023) | 46 (S2: 37) | 23 DOI; 8 accession | ≥9 | 2: ITEGAM-JETIA 2026 (ESP32-S3); IEEE Access 2026 (claims edge, no MCU) |
| B. Zenodo 10433023 | bioRxiv 19; dataset record 4 | 5 | ≥4 (bioRxiv, Sensors 2025, AI 2025, Dal thesis) | 0 verified; PLOS ONE 2025 mentions it but uses Syntiant NDP101 + own data and has an Expression of Concern |
| C. SmartEars (Mendeley dy6gtvt4mk) | 12 (SmartEars paper) | 3 exact accession in OpenAlex (+ SmartEars-Lite cites it) | ≥4: Bandelet-AST-BiGRU (PSJ 2026), SmartEars-Lite (ICISS 2026), Sattar BLFS 2026 (uses 4,000 Healthy/Sick clips), original SmartEars | 0 |

Verified direct Dataset A users: ITEGAM-JETIA 2026 (`10.5935/jetia.v12i60.3906`),
ETASR 2025 (`10.48084/etasr.11622`), Smart Agricultural Technology 2026
(`10.1016/j.atech.2026.101816`), Poultry Science 2026
(`10.1016/j.psj.2026.108199`), IEEE TASE 2025 (`10.1109/TASE.2025.3591801`),
Journal of Big Data 2024 (`10.1186/s40537-024-00985-8`), Sensors 2025
(`10.3390/s25092912`), IEEE Access 2026 (`10.1109/access.2026.3725312`), plus
bioRxiv 2024 (`10.1101/2024.12.18.629057`).

SmartEars direct users in detail:
- **SmartEars-Lite** (ICISS 2026, DOI `10.1109/iciss71466.2026.11715397`):
  5,507 retained clips, `rpi` node-disjoint split, matched RegNetY-400MF
  0.7558 macro-F1 (3 seeds 0.7470 ± 0.0081); five-model ensemble 0.7883
  macro-F1, 0.7893 accuracy, 0.9233 macro-AUC; file-level 0.8439 vs grouped
  0.7558 macro-F1, gap 0.0881 (node-cluster 95% CI [0.045, 0.200]); grouped
  estimate implies ~58% more missed sick clips and ~65% more false alerts at
  argmax; Sick-vs-rest AUC 0.925, 91.6% sensitivity at 78.5% specificity.
  GPU framework, pretrained CNN, **no MCU deployment**.
- **Bandelet transform + AST + BiGRU** (Poultry Science 2026, DOI
  `10.1016/j.psj.2026.108199`): 99.40% on PVSDEDD, 93.56% on SmartEars
  (81.26% under low-energy frame suppression); heavy transformer, not edge.
  Uses binary label mapping on SmartEars.
- **Sattar** (Biol. Life Sci. Forum 2026, DOI `10.3390/blsf2025054018`):
  4,000 five-second clips (Healthy/Sick, i.e. SmartEars subset), WST+LSTM,
  not edge.

Dataset B verified works: bioRxiv; Sensors 2025 (`10.3390/s25092912`,
mislabels/swaps Zenodo and Mendeley accessions); AI 2025 (`10.3390/ai6040065`,
Whisper); DalSpace 2025 thesis. No independent TinyML evaluation.

## 3. Edge-ML gap

### A. Closest edge papers and their contradictions

1. **ITEGAM-JETIA 2026** (`10.5935/jetia.v12i60.3906`) — ESP32-S3, Edge Impulse
   MFE + 1D-CNN/DNN, int8, 419 KB flash / 258 KB RAM, 92 ms inference,
   90.58% 3-class test accuracy, 0.98 unhealthy F1; 346 files → 8,130 segments
   (healthy 2,067 / unhealthy 3,482 / noisy 2,581), 60/20/20 random
   **segment-level** split after augmentation. Same recording contributes
   segments to train/val/test → optimistic leakage. No calibration, no per-hour
   alarm rate, no held-out recording/day/bird.
2. **IEEE Access 2026** (`10.1109/access.2026.3725312`) — multi-teacher KD
   (CNN + stacked LightGBM/XGBoost + MLP) to a ~17k-parameter / ~75 KB LSTM
   student; reports 96.67% under GroupKFold "isolated by bird and session
   identifiers from filenames". But it uses Dataset A (100 day-old chicks,
   Bowen University), whose public release has no bird/session identifiers
   (files are `1.wav`…), so the split cannot be reproduced; claimed split is
   6 birds train / 1 bird test. Latency 97.86 ms and **4,403 mJ per inference**
   on unspecified "standard hardware" (contradicts "edge"; no MCU/ESP32),
   compared with <2 ms and <80 mJ for classical models. It is a useful
   contrast/contradiction, not a deployment baseline.
3. **PLOS ONE 2025** (`10.1371/journal.pone.0316920`) — Syntiant NDP101
   (not ESP32-S3), own dataset, QAT/PTQ/pruning/TFLite-Micro, 47–91 ms,
   23 KB RAM; has an **Expression of Concern** (animal-research policy/date
   issues) → avoid as primary baseline.
4. **PLOS ONE / Light-TDNN / CSLTSM-Net** — Light-TDNN (*Comput Electron
   Agric* 2026, `10.1016/j.compag.2026.111826`) is lightweight TDNN for
   panic-stress recognition of caged laying hens (own data), not MCU; CSLTSM-Net
   (*Comput Electron Agric* 2026, ScienceDirect PII S0168169925012979) uses KD
   for lightweight chicken sound recognition (97% with 1.13% of TMCNN
   parameters), not MCU. Neither solves leakage-safe on-device evaluation.

### B. What is genuinely open

- **No TinyML / MCU paper on SmartEars** (real farm, 85 nodes, timestamps).
  SmartEars-Lite quantifies a leakage gap but only with GPU pretrained CNN.
- **No verifiable leakage-safe + real MCU QAT + KD pipeline on public poultry
  audio** with device/day-grouped splits. The only KD+group claim (IEEE Access
  2026) is on a dataset lacking the group metadata and is not on an MCU.
- **No per-hour alarm reliability / threshold calibration** reported on
  ESP32-S3 in this literature; accuracy/F1 only. False alerts per hour matters
  on a layer farm.
- **Dataset B has no edge/TinyML evaluation**; small, but has real
  treatment/week/day/bird metadata and is a useful cross-dataset stress test for
  layer-relevant vocalizations.
- **PTQ calibration-set composition under class imbalance is already occupied
  by own papers #2, #3, #10** — do not use as primary novelty (salami-slicing
  risk). QAT is acceptable as a deployment tool, not the headline.

## 4. Proposed problem statement

**Primary (recommended): leakage-safe TinyML respiratory audio on ESP32-S3.**

> Under device-and-day-disjoint evaluation on real farm audio (SmartEars, 85
> acquisition nodes, 3 farms), can a quantized student model trained with
> knowledge distillation from a Raspberry Pi 5/GPU teacher and quantization-aware
> training preserve sick-class recall and alarm calibration on an ESP32-S3
> Sense (target <100 KB flash, real measured latency/energy), and how much
> does grouped evaluation change the reported performance and per-hour false
> alarm rate compared with standard clip-level splits?

Research questions:
- **RQ1 (leakage audit):** On SmartEars, how large is the gap between random
  clip-level and node/day-grouped evaluation for a matched compact model, and
  how does it affect sick recall and false alarms? (Anchor: SmartEars-Lite
  0.8439 → 0.7558 macro-F1, +0.0881; ~58% more missed sick, ~65% more false
  alerts.)
- **RQ2 (distillation + quantization):** Does KD from a high-capacity
  log-mel teacher (Pi 5 or server) combined with QAT recover grouped macro-F1
  and Sick-vs-rest recall at sub-100 KB / <100 ms on ESP32-S3, versus
  scratch/PTQ-only and versus the GPU RegNetY/ensemble baselines?
- **RQ3 (alarm reliability):** With temperature/threshold calibration or
  selective prediction, can the device hit a target false-alarm rate per hour
  (e.g., ≤1/hour) while keeping sick-clip recall and coverage acceptable?
- **RQ4 (layer-farm transfer, optional later):** Does the model generalize to
  Dataset B (laying-hen stress, week/day/cage-held-out) without fine-tuning,
  and can a small pilot on the user's battery-cage layer farm validate the
  alarm rate? (Field collection deferred; public-data paper first.)

Contributions (applied, no new algorithm): (i) reproducible leakage-safe
protocol for SmartEars (node × date) and a critical audit showing why existing
"leakage-safe"/"TinyML" claims are not reproducible; (ii) KD + QAT recipe for a
sub-100 KB audio student on ESP32-S3; (iii) real measured ESP32-S3/Pi 5
latency, energy, flash/RAM; (iv) calibration and per-hour false-alarm curves.
Target budgets: ESP32-S3-Sense I2S mic, 16 kHz mono, int8 TFLite-Micro /
Edge Impulse comparison; Pi 5 as gateway / teacher. Not battery-cage-specific
at first; SmartEars is commercial farm respiratory data, Dataset B is layer
stress proxy, field pilot later.

**Fallback:** selective prediction / conformal risk-controlled alarm at clip
and hour level on Dataset B or SmartEars; keep as RQ3 extension, not separate
paper. Avoid PTQ-calibration-set novelty.

## 5. Caveats

- Dataset A public release cannot support true bird/session/day splits.
- Dataset B is small (102 analysis clips, 3 cages, 52 birds) and not
  battery-cage layers.
- SmartEars node ID is an acquisition-node proxy, not biological bird ID;
  labels are Healthy/Sick/None, not pathogen-specific.
- Counts from OpenAlex are lower bounds (IEEE/Elsevier fulltext indexing gaps);
  IEEE Access counts may lag.
- Verify SmartEars-Lite full text for exact split/seed and software details
  before citing numbers in the manuscript.
