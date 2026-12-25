# Scope & problem statement — locked draft (2026-12-25)

Working title: **Leakage-Safe TinyML Respiratory Audio on ESP32-S3: A Group-Disjoint
Evaluation and Knowledge-Distillation Study on Real Farm Audio**

## One-sentence problem

Under device-and-day-disjoint evaluation on real farm audio (SmartEars, 85
acquisition nodes, 3 farms), can a quantized student trained with knowledge
distillation from a Raspberry Pi 5/GPU teacher and quantization-aware training
preserve sick-class recall and alarm calibration on an ESP32-S3 Sense, and how
much does grouped evaluation change reported performance and per-hour false
alarms compared with standard clip-level splits?

## Scope

**In scope**
- Applied edge-ML system paper (not a new architecture/algorithm).
- Primary data: SmartEars (Mendeley `10.17632/dy6gtvt4mk.2`, 6,000 five-second
  clips, Healthy/Sick/None, 85 `rpiXXXX` nodes, timestamps, 3 Hebei farms,
  CC BY 4.0).
- Leakage-safe splits: **node-disjoint** (primary) and **date-disjoint /
  temporal** (secondary drift test); random clip-level split only as the leaky
  reference/audit.
- Compact log-mel CNN student; knowledge distillation from a larger teacher
  (Pi 5/GPU); QAT/PTQ comparison; int8 export.
- Real ESP32-S3 Sense deployment with measured flash/RAM, inference latency,
  and energy; Raspberry Pi 5 as gateway/teacher reference.
- Metrics beyond accuracy: macro-F1, per-class recall, Sick-vs-rest AUC,
  calibration (ECE / reliability), threshold operating points, **false alarms
  per hour**, selective coverage–risk.
- Secondary transfer test: Dataset B (Zenodo `10433023`, laying-hen stress;
  week/day/cage-held-out, no TinyML evaluation exists).
- Optional later field pilot on a battery-cage layer farm (deferred; not
  required for the public-data paper).

**Out of scope / explicitly avoided**
- No new neural architecture claim; no pure benchmark paper.
- **No PTQ calibration-set composition under class imbalance as primary
  novelty** — overlaps own papers #2, #3, #10 (salami-slicing risk). QAT is a
  deployment tool here, not the headline.
- No pathogen-specific diagnosis; labels are Healthy/Sick/None.
- No claim of battery-cage layer specificity from public data (no public
  battery-cage layer audio found).
- No field deployment claim without measured hardware numbers.

## Research questions & hypotheses

- **RQ1 (leakage audit):** How large is the gap between random clip-level and
  node-disjoint evaluation on SmartEars, and how does it change sick recall and
  false alarms?  
  H1: grouped evaluation lowers macro-F1 and sick recall; the gap is large
  enough to reverse deployment decisions. Anchor: SmartEars-Lite reports
  0.8439 (file-level) vs 0.7558 (node-disjoint) macro-F1, gap 0.0881, ~58%
  more missed sick clips and ~65% more false alerts.
- **RQ2 (KD + quantization):** Does KD from a high-capacity log-mel teacher
  plus QAT recover grouped macro-F1 and sick recall at <100 KB int8 and
  <100 ms/window on ESP32-S3, versus scratch/PTQ-only and versus GPU
  baselines?  
  H2: QAT+KD closes most of the gap to the teacher while staying within
  ESP32-S3 memory/latency budget.
- **RQ3 (alarm reliability):** Can threshold calibration / selective
  prediction hit a target false-alarm rate per hour (e.g. ≤1/hour) without
  collapsing sick-clip recall/coverage?  
  H3: raw argmax is miscalibrated under domain shift; calibration improves
  per-hour alarm reliability at acceptable coverage.
- **RQ4 (layer-farm transfer):** Does the student generalize zero-shot to
  Dataset B (week/day/cage-held-out)?  
  H4: transfer is imperfect but above chance; establishes boundary conditions.

## Data & splits (primary)

- SmartEars manifest in cache: filename encodes `rpiXXXX` node and
  `YYYYMMDDHHMMSS` timestamp; folder mapping verified from Mendeley UI:
  `5ce54fa3… = Healthy (0)`, `07693853… = Sick (1)`, `1ef1d9ac… = None (2)`.
- Primary split: 85 nodes assigned wholly to train/val/test (~70/15/15 clips,
  balanced classes); no node in two splits. Node ID is an acquisition-node
  proxy, not biological bird ID (stated as limitation).
- Secondary split: time/date block (train earlier, test later); quantifies
  drift over Jan–May 2024.
- Note: SmartEars-Lite retained 5,507/6,000 clips after quality filtering; our
  baseline writes the exact split/retention rule into the run output so
  numbers are comparable.

## Method sketch

1. **Data cache & features:** 44.1 kHz mono WAV → 16 kHz, 5 s = 80,000 samples;
   log-mel 64 mels × 313 frames (n_fft 1024, hop 256, 50–8000 Hz).
2. **Baseline student:** compact depthwise-separable CNN (~20k params, int8
   <100 KB), trained from scratch; same model under random vs node-disjoint
   split (paired comparison).
3. **Teacher & distillation:** stronger log-mel CNN / pretrained audio backbone
   (GPU/Pi 5); soft-label KD with temperature and weight sweep; student KD
   with/without QAT.
4. **Quantization:** PTQ int8 vs QAT int8; export via TFLite-Micro/ESP-DL
   pipeline; compare accuracy/size.
5. **Calibration:** temperature scaling on validation only; threshold chosen
   for target per-hour false alarms; report coverage/recall trade-off.
6. **Edge validation:** ESP32-S3 Sense I2S mic (INMP441 or onboard mic) —
   measure flash, RAM, per-window inference latency, energy per inference
   (INA219/USB power meter); Pi 5 gateway inference for comparison.
7. **Transfer:** evaluate frozen student on Dataset B held-out week/day/cage.

## Contributions (target)

1. Reproducible node/date-disjoint protocol + audit showing leaky and
   non-reproducible claims in the poultry audio TinyML literature.
2. KD+QAT recipe for a sub-100 KB student on ESP32-S3 under grouped splits
   (not a new algorithm; an applied systems study).
3. Real measured ESP32-S3/Pi 5 latency, energy, flash/RAM and calibration /
   per-hour false-alarm curves.
4. Cross-dataset evidence to laying-hen stress audio and explicit limitations.

## Success criteria

- Paired leakage gap reproduced on SmartEars with our model (direction and
  approximate size).
- Student within ≤2 pp macro-F1 of float teacher on grouped test OR clear
  trade-off curve, with int8 size <100 KB and measured ESP32-S3 latency
  <100 ms per 5 s window (target; final budget confirmed after profiling).
- Calibration curve + operating point at ≤1 false alarm/hour (or best
  achievable) with reported coverage/recall.
- No leakage: split manifest and all group IDs emitted with every run.

## Risks / threats to validity

- Node ID is an acquisition-node proxy; same farm/session variation may remain
  across nodes. Date-disjoint split partially addresses this.
- SmartEars labels are veterinary/AI-assisted, 3-class balanced; real
  prevalence is not 1/3, so per-hour false alarms must be prevalence-adjusted
  and stated.
- Dataset B is small (3 cages, 52 birds, 102 analysis clips), 3–9 week
  chickens, not battery-cage layers; transfer result is directional only.
- ESP32-S3-Sense onboard mic vs external I2S mic changes noise profile; report
  exact hardware and gain.
- Energy numbers depend on measurement point (USB input vs rail); report
  method and uncertainty.
- Literature counts are OpenAlex lower bounds; IEEE/Elsevier fulltext indexing
  lags.

## Compute / workspace plan

- **All training, feature extraction and experiments on `pc-putih`** (SSH via
  Tailscale `100.102.6.78`; WSL2 Ubuntu 24.x; NVIDIA RTX 4060 8 GB; 12 vCPU;
  15 GB RAM; ~814 GB free; `uv` on WSL). Local M4 is only for literature,
  writing, git and light checks; no heavy local runs.
- Data: either rsync completed local cache to WSL `~/pikachu-data/smartears`
  or rerun `scripts/download_smartears.py` on WSL; keep data outside the git
  tree.
- Repo: local git in worktree; mirror to `pc-putih` (`~/pikachu`) for runs.
  Fixed run command stays `uv run --locked python train.py`; children change
  committed code only.

## Candidate venues (not locked)

Applied AI/agri-engineering journals or conferences: *Computers and Electronics
in Agriculture*, *Smart Agricultural Technology*, *Poultry Science*, *IEEE
Access*, *Sensors*, *IEEE Sensors Journal*, *Internet of Things* (Elsevier).
Decide after first results.
