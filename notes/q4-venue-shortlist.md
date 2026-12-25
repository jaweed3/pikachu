# Q4-only venue shortlist (international, low/no cost, 2026-12-26)

Constraint from user: **quartile Q4 only** (WoS JCR or Scopus CiteScore/SJR),
international, cheap. Indonesia is not Research4Life eligible, so no automatic
waivers. Q3/Q2 venues (HardwareX, IEEE Sensors Letters, PeerJ CS, MICPRO, JAPR)
are intentionally excluded here.

## Top picks

| # | Venue | Quartile & indexing | Cost | Scope / precedent | Fit |
|---|---|---|---|---|---|
| 1 | **Agricultural Engineering International: CIGR Journal** (CIGR, USA) | **Scopus Q4** (SJR 0.160, CiteScore 1.0; Q4 in Agronomy, Industrial & Manufacturing, Energy) | **$0** — official: no submission or page fees; CC BY OA | Agricultural & biosystems engineering, sensors/IoT/control, animal monitoring. Recent papers: *Sensor-based Framework for Soil Nutrients Prediction using Deep Learning* (2025), *Cattle Behavior Recognition System using ML and IoT* (2024), *Role of ICT in Poultry Broiler Production Process Control* (2020) | **Best**: Q4, $0, international, applied agri-engineering + sensing + ML |
| 2 | **ITEGAM-JETIA** (ITEGAM, Brazil) | **Scopus Q4** (SJR 0.148, CiteScore 0.8; Q4 in AI, Electrical/Electronic, Industrial Engineering) | **$120** after acceptance (official 2026 fee page; DOAJ/older FAQ state free — confirm at submission) | Multidisciplinary engineering; **published our closest edge baseline**: Nguyen-Ngoc et al. 2026, ESP32-S3 TinyML poultry vocalization (DOI 10.5935/jetia.v12i60.3906) | **Exact precedent**: same hardware, same task, Q4, near-free |
| 3 | **Facta Universitatis, Series: Electronics and Energetics** (Univ. Niš, Serbia) | **WoS JCR Q4** (IF 0.9, rank 332/369 Electrical & Electronic); Scopus Q3 (2025, was Q4 in 2024); ESCI/Scopus/DOAJ | **$0** diamond OA (no APC, no page fee) | Electronics, measurement/metrology, signal processing, computer engineering; ~20 weeks | Best **WoS JCR Q4 + $0**; frame around ESP32-S3 memory/measurement |
| 4 | **Journal of Electrical Engineering** (Slovak Univ. of Technology, Sciendo) | **WoS JCR Q4** (IF 1.2–1.7); Scopus Q3 | OA; Sciendo APC ~€300–500 (confirm on submission page) | Signal processing, measurement and metrology, computer engineering | Good WoS Q4 engineering fit; moderate fee |
| 5 | **Measurement Science Review** (Sciendo, Slovakia) | **WoS JCR Q4** (IF 1.3, Instruments & Instrumentation); Scopus Q2/Q3 | €300 base + €70/page up to 10 pp (~€1,000 for 10 pp; older DOAJ €50—confirm) | Measurement science, instrumentation, calibration, sensor systems | Strong fit for calibration/false-alarm/measurement framing, but more expensive |

**Near-Q4 zero-cost domain option (if JCI Q4 / previous-year Q4 acceptable):**
- **Poultry Science Journal** (Gorgan Univ., Iran): **WoS JCR Q3, JCI Q4**; Scopus Q3 in 2025 (Q4 in 2024); **$0 diamond OA**; ~12 weeks; poultry-only scope.

## Recommendation
1. **CIGR Journal** first: strictly Q4, $0, agricultural-engineering scope matches the
   applied farm problem, and published very similar sensor + deep-learning farm papers.
2. **ITEGAM-JETIA** second: strictly Q4, $120, and the exact ESP32-S3 poultry TinyML
   paper is a direct precedent — easiest reviewer fit for our leakage audit that
   explicitly corrects/extends that paper's random-segment split.
3. **Facta Universitatis (Elec. & Energetics)** third: strictly WoS JCR Q4 + $0, if
   the target metric is Web of Science rather than Scopus.

## Caveats
- Verify quartile at submission (Scopus CiteScore refreshes annually; CIGR was Q3 in
  an older list and Q4 in 2024–2025 SJR).
- ITEGAM-JETIA fee page and DOAJ record conflict (FREE vs $120); confirm with editor.
- None of these Q4 venues require a new field dataset; the current 3-seed + split
  audit + int8 TFLite/ESP32-S3/Pi 5 measurements are proportionate to this tier.
