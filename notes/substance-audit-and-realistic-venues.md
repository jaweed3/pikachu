# Substance audit & realistic venues (2026-12-26)

Candid assessment following user critique: targeting COMPAG / Biosystems Engineering /
Smart Agricultural Technology was over-reaching. Compare actual papers published in
those venues against what this project measured.

## 1. Substance comparison against COMPAG / Q1 agri-tech papers

| Dimension | COMPAG / Q1 precedent | This paper | Gap |
|---|---|---|---|
| Data provenance | SmartEars (CompAg 2025): 11,686 slices, own collection, 3 commercial farms, 7 veterinary annotators, real outbreak confirmation (March 2024). Light-TDNN (CompAg 2026): own caged-layer panic-stress recordings. | 6,000 public SmartEars clips + 1,224 public Dataset B stress clips; zero new field data | **No new dataset, no veterinary/field validation** |
| Method novelty | CSLTSM-Net (CompAg 2025): new two-stream CNN+BiLSTM+KD, 97% with 1.13% of TMCNN params. Bandelet-AST-BiGRU (Poultry Sci 2026): new Bandelet augmentation + AST + BiGRU. | Standard depthwise-separable CNN; KD attempted and lost; SpecAugment lost | **No algorithmic novelty** |
| Evaluation breadth | Bandelet paper: two public datasets + cross-dataset + multiple binary mappings; SmartEars-Lite: grouped node split + bootstrap CIs + selective AUC. | Three split regimes on one dataset (3 seeds), calibration/selective curves, one linear-probe transfer on Dataset B | Good rigor, but narrower than Q1 norm |
| Deployment | SmartEars: distributed farm system running continuously, outbreak detection in production. ITEGAM (different venue): fabricated ESP32-S3 box with live mock-farm tests. | Real int8 TFLite on ESP32-S3-Sense and Pi 5, **but inference input is precomputed quantized log-mel from PC**, not live I2S mic -> frontend -> model end-to-end; no energy measurement | **Partial system validation** |
| Operational metric | Field outbreak alerts / vet agreement (85--93%). | False-alarm/hour proxy at artificial 1/3 class balance, 5-s non-overlapping clips | Proxy only, not field prevalence |

**Verdict:** this is a solid *reproducible evaluation + leakage audit + TinyML deployment
measurement* paper (with a genuinely useful negative result: calibration cannot rescue
ranking under temporal shift, and PSRAM dominates ESP32-S3 latency). It is **not** a
Q1 method or field-deployment paper. A COMPAG reviewer would likely say: leakage was
already shown by SmartEars-Lite (2026), no new method, no farm validation, and the
MCU benchmark uses offline features. The user's critique is correct.

**What would raise substance:** add end-to-end ESP32-S3 I2S microphone capture +
on-device 16-kHz log-mel frontend + int8 inference, measure real-time continuity and
current with a power meter, and document BOM/wiring/enclosure. That converts the
paper into a hardware/systems contribution with genuine original measurements.

## 2. Realistic international venues (cost-aware, tier-matched)

| Venue | Cost | Indexing / metrics | Why realistic | What to adjust |
|---|---|---|---|---|
| **HardwareX** (Elsevier, full OA) | **$780--980** (DOAJ $780; geographic pricing/waivers) | ESCI / Scopus Q3, IF 1.9, CiteScore ~5, ~125 d | Built for open-source scientific hardware metapapers; our ESP32-S3 + Pi 5 build, int8 TFLite, measured latency/RAM/flash and public repo fit exactly | Add BOM, wiring schematic, enclosure/CAD, build steps, and (ideally) on-device I2S frontend; reframe around the instrument |
| **IEEE Sensors Letters** (hybrid) | **$0** subscription (no voluntary page charges; OA optional $2,800) | ESCI / Scopus Q2, IF 2.4, CiteScore 4.2, fast short-format | Short sensor-system measurement letter; leakage-safe audio node + calibrated alarm failure + real MCU numbers are a crisp Letter | Compress to <=4 double-column pages; lead with sensor-node measurement & calibration result |
| **PeerJ Computer Science** (full OA) | **$1,395--2,370** (DOAJ/older $1,395; waivers) | SCIE / Scopus Q2, IF 2.9, CiteScore 6.1, 30--35 d first decision, 33% acceptance | Explicitly values reproducibility, open code/data and sound negative results; our 3-seed audit + failure of temperature scaling + open firmware fits | Position as reproducible evaluation/benchmark study, not a new architecture |
| **Microprocessors and Microsystems (MICPRO)** (Elsevier hybrid) | **$0** subscription (OA $2,290--2,840) | SCIE / Scopus Q2 (JCR Q2/Q3 varies), IF ~2.3--2.5 | Embedded hardware/SoC/measurement focus; ESP32-S3 PSRAM arena, ESP-NN kernels, 1.55 s latency are the core | Downplay poultry domain; emphasize MCU memory hierarchy and int8 kernel profiling |
| **Journal of Applied Poultry Research** (Elsevier gold OA, PSA) | $2,400 list; PSA member $1,500--2,000; developing-country tier $750--1,000 | SCIE / Scopus Q2, IF 2.0--2.3, ~128 d, community-reported "easy" | Applied poultry audience; sensor monitoring/healthmanagement in scope | Needs applied farm framing and clearer practical takeaway for producers |
| **Journal of Open Hardware** (diamond OA) | **$0** | DOAJ, ~40 weeks | Zero-fee open hardware metapaper | Same hardware documentation as HardwareX; weaker indexing |
| **PLOS ONE** (gold OA) | $2,477 | SCIE / Scopus Q2, IF 2.84, 26% acceptance, methods-first | Accepts sound replication/measurement without novelty | Not cheap; prior poultry edge paper in PLOS ONE carries an Expression of Concern (cite carefully) |

**Still out of reach (do not target now):** COMPAG (IF 10.3), Biosystems Engineering
(IF 7.8), Smart Agricultural Technology (IF 7.1), Poultry Science (IF 4.5),
IEEE Sensors Journal (IF 4.5 + $175/page after 8 pp), IEEE Access ($2,160, early-warning
flags), Sensors / Applied Sciences / Agriculture (MDPI CHF 2,200--2,600), IEEE IoT J.

## 3. Recommended realistic path
1. **Best value + best fit: HardwareX** ($780--980) after adding the open-hardware
   documentation and an on-device I2S -> log-mel -> int8 inference benchmark, so the
   ESP32-S3 result is genuinely end-to-end rather than offline-feature inference.
2. **Best zero-cost indexed route: IEEE Sensors Letters** ($0, Q2, short format) by
   compressing the current results into a measurement Letter (leakage gap + calibration
   failure + real ESP32-S3/Pi 5 latency/footprint).
3. **Best reproducibility-focused route: PeerJ Computer Science** ($1,395--2,370,
   Q2) if preferring to keep the current full ML evaluation paper largely as-is.

Indonesia is not Research4Life Group A/B, so no automatic waivers; verify Elsevier
Geographical Pricing for HardwareX at submission.
