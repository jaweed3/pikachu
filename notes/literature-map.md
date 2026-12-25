# Literature map — poultry audio + edge ML (verified 2026-12-25)

Legend: "Use" = dataset/literature use verified from paper or abstract; counts
from OpenAlex/Semantic Scholar/fulltext checks are lower bounds.

## 1. Datasets

| ID | Dataset / paper | Scale & metadata | Direct users | Edge/TinyML status |
|---|---|---|---|---|
| A | **PVSDEDD** — Data in Brief 2023, DOI `10.1016/j.dib.2023.109528`; Mendeley `zp4nf2dxbh.2` | 346 WAV, 139 healthy / 121 unhealthy / 86 noise; 100 day-old chicks, 65 days, 3×/day; 96 kHz/24-bit; **no bird/date/session metadata** (files `1.wav`…) | 46 OpenAlex citations; ~23 fulltext DOI mentions; ≥9 verified direct users | 2 claimed: ITEGAM 2026 (ESP32-S3, leaky split); IEEE Access 2026 (KD, no MCU) |
| B | **Laying-hen stress** — Zenodo `10433023`, bioRxiv `10.1101/2023.12.26.573338` | 102 analysis clips / 1,213 windows; 52 Super Nick 3–9 weeks; 3 cages; 42 h; filenames encode Ctrl/Trt, week, day, PrS/PoS, bird | bioRxiv 19 citations; ~4 direct users | No TinyML evaluation; original uses random file split |
| C | **SmartEars** — Comput Electron Agric 2025, DOI `10.1016/j.compag.2025.111241`; Mendeley `dy6gtvt4mk.2` | 6,000 five-second clips, 2,000 each Healthy/Sick/None; 85 `rpiXXXX` nodes; timestamps; 3 farms Hebei; 11,686 source slices; 2.65 GB | SmartEars paper 12 citations; ≥4 verified direct users | **No TinyML/MCU deployment** |

No public battery-cage layer respiratory audio dataset found (BClayinghens etc.
are vision).

## 2. Key papers & claims (what is established vs contradicted)

### Dataset C (SmartEars) users
- **SmartEars** (Comput Electron Agric 2025, DOI `10.1016/j.compag.2025.111241`):
  distributed acoustic monitoring, RegNet, 96.03% on independent test; 93%
  annotation agreement vs vets 85–93%; deployed 3 farms. Does not report
  node-disjoint protocol or MCU deployment.
- **SmartEars-Lite** (ICISS 2026, DOI `10.1109/iciss71466.2026.11715397`):
  5,507 retained clips, `rpi` node-disjoint split; matched RegNetY-400MF
  0.7558 macro-F1 (3 seeds 0.7470 ± 0.0081); five-model ensemble 0.7883
  macro-F1, 0.7893 accuracy, 0.9233 macro-AUC; file-level 0.8439 vs grouped
  0.7558, gap 0.0881 (node-cluster 95% CI [0.045, 0.200]); at argmax grouped
  estimate implies ~58% more missed sick clips, ~65% more false alerts;
  screening ensemble 0.925 Sick-vs-rest AUC, 91.6% sensitivity at 78.5%
  specificity. GPU/pretrained CNN; **not edge**.
- **Bandelet + AST + BiGRU** (Poultry Science 2026, DOI
  `10.1016/j.psj.2026.108199`): 99.40% PVSDEDD, 93.56% SmartEars (81.26% under
  low-energy frame suppression); heavy transformer, not edge; uses binary
  mapping.
- **Sattar** (Biol Life Sci Forum 2026, DOI `10.3390/blsf2025054018`):
  4,000 five-second clips Healthy/Sick (SmartEars subset), WST+LSTM; not edge.

### Dataset A users
- **ITEGAM-JETIA 2026** (DOI `10.5935/jetia.v12i60.3906`): ESP32-S3, Edge
  Impulse MFE + 1D-CNN/DNN, int8; 419 KB flash / 258 KB RAM; 92 ms inference;
  90.58% 3-class test accuracy; 0.98 unhealthy F1. 346 files → 8,130 segments
  (healthy 2,067 / unhealthy 3,482 / noisy 2,581), 60/20/20 **random
  segment-level** split after augmentation → leakage; no calibration or
  per-hour false alarms.
- **IEEE Access 2026** (DOI `10.1109/access.2026.3725312`): multi-teacher KD
  (CNN + stacked LightGBM/XGBoost + MLP) → ~17k-param / ~75 KB LSTM student;
  96.67% with GroupKFold "isolated by bird and session identifiers from
  filenames". Dataset A public release has no bird/session IDs, so split is
  not reproducible from public data; 97.86 ms and **4,403 mJ/inference** on
  unspecified "standard hardware" (not MCU). Useful contradiction, not a
  deployment baseline.
- Other verified Dataset A users (not edge): ETASR 2025
  (`10.48084/etasr.11622`), Smart Agric Technol 2026
  (`10.1016/j.atech.2026.101816`), IEEE TASE 2025
  (`10.1109/TASE.2025.3591801`), J Big Data 2024
  (`10.1186/s40537-024-00985-8`), Sensors 2025 (`10.3390/s25092912`),
  bioRxiv 2024 (`10.1101/2024.12.18.629057`).

### Edge/TinyML poultry audio outside A/B/C
- **PLOS ONE 2025** (DOI `10.1371/journal.pone.0316920`): Syntiant NDP101
  (not ESP32-S3), own dataset, QAT/PTQ/pruning + TFLite-Micro, 47–91 ms,
  23 KB RAM; **Expression of Concern** (animal-research policy/date issues) —
  do not rely on as primary baseline.
- **Light-TDNN** (Comput Electron Agric 2026, DOI
  `10.1016/j.compag.2026.111826`): lightweight acoustic model for panic stress
  in caged laying hens; own data; not MCU.
- **CSLTSM-Net** (Comput Electron Agric 2026, PII S0168169925012979):
  lightweight two-stream chicken sound recognition, KD, 97% accuracy with 1.13%
  of TMCNN parameters; not MCU.
- Reviews: Sensors 2025 `10.3390/s25134058` (dataset standardisation,
  protocol inconsistency, TinyML frameworks); Front Anim Sci 2026
  `10.3389/fanim.2026.1980049` (cross-farm generalisation, edge deployment);
  WJAS 2025 `10.1080/00439339.2025.2543042` (57 studies, mostly small
  controlled settings); On-Device Edge AI scoping review 2026
  `10.54536/ijsa.v4i1.7582` (41 studies; only 7/41 disclose hardware cost).

### Laying-hen/layer-adjacent work (not battery-cage audio)
- Poultry Science 2025 `10.1016/j.psj.2025.105697` (acoustic biomarkers in
  group housing); Poultry Science 2026 `10.1016/j.psj.2026.106990` (heat
  stress, 20 Jingfen 6 layers, own data); AI in Agriculture 2025
  `10.1016/j.aiia.2025.11.002` (ResNet18-TF cough/snore in commercial layer
  breeder house, 94.37% clip accuracy, not edge).

## 3. Gap statement (sharp)

1. **Leaky "TinyML" on A:** the only real ESP32-S3 deployment uses a random
   segment split; accuracy/F1 is not evidence of generalization.
2. **Non-reproducible "leakage-safe" KD on A:** claimed bird/session GroupKFold
   cannot be constructed from public filenames, and its latency/energy numbers
   are desktop-scale, not MCU.
3. **No edge version of C:** SmartEars-Lite quantifies a 0.0881 macro-F1
   leakage gap with node-disjoint split, but only with GPU/pretrained models.
   No TinyML/QAT/KD work on SmartEars exists in our searches.
4. **No per-hour alarm reliability:** literature reports accuracy/F1, not
   calibration or false alarms per hour, which is the operational metric on a
   layer farm.
5. **B is untested for TinyML:** small, but has real week/day/cage/treatment
   metadata and is the closest public layer-stress proxy; use as transfer test.

## 4. Baseline anchors to cite in the paper

- SmartEars-Lite: 0.8439 → 0.7558 macro-F1 (gap 0.0881), 58%/65% more
  missed/false alerts.
- ITEGAM 2026: ESP32-S3 419 KB flash / 258 KB RAM / 92 ms / 90.58% (leaky).
- IEEE Access 2026: 96.67% (unverifiable grouped split), 75 KB LSTM,
  97.86 ms / 4,403 mJ (standard hardware).
- SmartEars: 96.03% independent test, 3 farms; not grouped-edge.

## 5. Open literature checks before submission

- Re-run OpenAlex/S2 counts at manuscript time (counts above are 2026-12-25).
- Get full text of SmartEars-Lite (IEEE ICISS 2026) to confirm split details
  and whether a TinyML/edge follow-up exists.
- Check any 2026–2027 papers citing SmartEars for TinyML/ESP32-S3/QAT.
- Verify dataset licences and citation requirements for both SmartEars and
  Zenodo 10433023.
