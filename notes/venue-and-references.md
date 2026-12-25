# Venue research & reference/citation audit (2026-12-26)

Goal: international venue, low/no publishing cost, fitting an applied leakage-safe
TinyML poultry respiratory audio paper with real ESP32-S3-Sense + Raspberry Pi 5
measurements. Indonesia is **not** in Research4Life Group A/B (verified on
research4life.org/access/eligibility), so automatic Elsevier/Elsevier-family waivers
do not apply; "murah" means $0 subscription route or lowest legitimate full-OA APC.

## 1. Venue shortlist (checked Dec 2026)

| Venue | Model / cost to author | Indexing & metrics | Scope fit / precedent | Verdict |
|---|---|---|---|---|
| **Computers and Electronics in Agriculture** (Elsevier) | Hybrid: **$0 via subscription**; OA optional ~$3,500 (list price varies $3,500–3,870) | SCIE/Scopus **Q1**, IF 10.3, CiteScore 17.3 | Exact fit: computer hardware, software, electronic instrumentation & control in agriculture/veterinary. Precedents: SmartEars 2025, Light-TDNN 2026, CSLTSM-Net 2025 | **#1 for impact + $0 cost**; high bar (~19% acceptance, ~6 mo review), emphasizes multi-season/field validation |
| **Biosystems Engineering** (Elsevier) | Hybrid: **$0 via subscription**; OA optional $3,350 | SCIE/Scopus **Q1**, IF 7.8, CiteScore 11.7 | Agricultural systems engineering, sensors/instrumentation, animal housing; precedent "From hatch to hen" 2026 review | **#2 for $0 + strong Q1**; slightly more engineering/systems framing than ML |
| **Smart Agricultural Technology** (Elsevier) | Full OA: **$2,110** list (DOAJ $2,050; OpenAlex $1,770) | ESCI/Scopus **Q1**, IF 7.1, CiteScore 8.6 | Practical farm-scale smart systems; ~11 weeks submission-to-publication; precedent 2026 poultry vocal-pattern paper | **#3 for fastest Q1 full OA**; cheapest among Q1 agri-tech OA |
| **HardwareX** (Elsevier) | Full OA: **$980** list (DOAJ $780; geographic pricing/waivers available) | ESCI/Scopus Q3 (Instruments & Instrumentation), IF 1.9, CiteScore ~5 | Open-source scientific hardware; our ESP32-S3 + Pi 5 build, firmware repo, measured latency/RAM/flash fit well after reframing as hardware metapaper | **Cheapest reputable international OA**; needs BOM, wiring/schematic, enclosure/CAD, build instructions; lower IF |
| **Journal of Open Hardware** (UWO, diamond OA) | **$0** (diamond OA, no APC) | DOAJ (not currently Scopus/WoS) | Open hardware metapapers; ~40 weeks | Zero-fee OA backup; highest documentation burden, weakest indexing |
| **IEEE Sensors Journal** (hybrid) | **$0** subscription, but **mandatory $175/page beyond 8 pp** + voluntary $110/page; OA $2,800 | SCIE/Scopus Q2, IF 4.5 | Sensor devices & systems; ~8.8 weeks, ~25% acceptance | Good engineering fit; page charges can surprise (keep <=8 pp) |
| **IEEE Access** (gold OA) | **$2,160** (5% IEEE member, 20% Society member) | SCIE/Scopus Q1, IF 4.2, CiteScore 9.3 | Fast (~6 weeks); precedent KD poultry 2026 | Higher APC; LetPub flags early-warning/indexing scrutiny |
| **PeerJ Computer Science** (full OA) | **$2,370** publisher list ($1,395 older DOAJ/OpenAlex value; waivers available) | SCIE/Scopus Q2, IF 2.9, CiteScore 6.1; 30–35 d first decision | Rigorous applied CS/embedded ML; LaTeX workflow | Solid fallback if reviewer wants CS venue, but no agriculture scope |
| **Poultry Science** (gold OA, PSA) | **$2,800** non-member / $1,500 PSA member (Elsevier list $2,800; older Oxford $2,000; developing-country discount) | SCIE/Scopus Q1, IF 4.5, CiteScore 6.8 | Strongest domain fit (poultry); precedent Bandelet 2026, heat-stress 2026; ~77 d | Domain-perfect but relatively expensive |
| **Precision Agriculture** (Springer hybrid) | **$0** subscription; OA $4,490 | SCIE/Scopus Q1, IF ~7.2 | Precision farming; ~191 d | $0 route possible; less edge-hardware precedent |
| **IEEE IoT Journal / Sensors (MDPI) / Animals / Agriculture** | Hybrid $0 or OA $2,800 / CHF 2,600 / CHF 2,600 / CHF 2,200 | Q1 | Broad | Higher APC or weaker scope alignment |

Conference alternative (cheap, international): IEEE **ICISS** (where SmartEars-Lite
2026 appeared) or **ICOSaaS**; IEEE Xplore proceedings, lower registration than
journals, but less archival weight than a Q1 journal.

### Recommendation
1. **Submit to Computers and Electronics in Agriculture (subscription, $0)** first:
   exact scope, top precedent papers (SmartEars, Light-TDNN), no APC. To clear the
   field-validation bar, frame ESP32-S3 + Pi 5 measurements and cross-dataset
   transfer as deployment validation, and be explicit that battery-cage field pilot
   is future work.
2. If rejected or if $0 OA is mandatory: **HardwareX** (APC $780–980, adapt paper
   into an open-hardware metapaper using our committed firmware + BOM + measured
   ESP32-S3 benchmark) or **Journal of Open Hardware** (diamond, $0).
3. If a fast Q1 full-OA route is needed and funding allows: **Smart Agricultural
   Technology** ($1,770–2,110, ~11 weeks).

## 2. Citation & reference audit (OpenAlex, 2026-12-26)

| Reference (our key literature) | DOI | Year | Citations | Note |
|---|---|---:|---:|---|
| Data in Brief 2023 (PVSDEDD dataset paper) | 10.1016/j.dib.2023.109528 | 2023 | **46** | Core Dataset A paper |
| Sensors 2025 systematic review (poultry vocalization) | 10.3390/s25134058 | 2025 | **52** | Highest-cited recent review; flags TinyML/dataset gaps |
| Sensors 2025 (Decoding Poultry Welfare) | 10.3390/s25092912 | 2025 | **43** | Uses Dataset B; dataset-label confusion |
| PLOS ONE 2025 (Syntiant NDP101 edge poultry) | 10.1371/journal.pone.0316920 | 2025 | **37** | Closest prior edge TinyML; has Expression of Concern |
| Journal of Big Data 2024 (Burn Layer) | 10.1186/s40537-024-00985-8 | 2024 | **85** | Widely cited Dataset A user; not edge |
| bioRxiv 2023 (Zenodo 10433023 stress paper) | 10.1101/2023.12.26.573338 | 2023 | **19** | Core Dataset B paper |
| ICASI 2024 (YOLO + LSTM feces/vocalization) | 10.1109/ICASI60819.2024.10547723 | 2024 | **15** | Dataset-adjacent applied work |
| AI 2025 (Whisper on chicken vocalizations) | 10.3390/ai6040065 | 2025 | **15** | Dataset B user, transformer |
| SmartEars (CompAg 2025) | 10.1016/j.compag.2025.111241 | 2025 | **12** | Core Dataset C paper; our primary benchmark |
| IEEE TASE 2025 (WFF-CNN magnitude + phase) | 10.1109/TASE.2025.3591801 | 2025 | **4** | Dataset A user, not edge |
| CSLTSM-Net (CompAg **2025**, not 2026) | 10.1016/j.compag.2025.111191 | 2025 | **3** | KD lightweight, not MCU — **corrected in paper** |
| Smart Agric Technol 2026 (vocal pattern ML) | 10.1016/j.atech.2026.101816 | 2026 | **3** | 96.92% RF/SVM on PVSDEDD; acknowledges split leakage |
| Biol. Life Sci. Forum 2026 (Sattar WST+LSTM) | 10.3390/blsf2025054018 | 2026 | **2** | Uses 4,000 SmartEars clips |
| ITEGAM-JETIA 2026 (ESP32-S3 TinyML) | 10.5935/jetia.v12i60.3906 | 2026 | 0 | Closest edge baseline, leaky segment split |
| IEEE Access 2026 (multi-teacher KD) | 10.1109/ACCESS.2026.3725312 | 2026 | 0 | Claims unreproducible GroupKFold; desktop energy |
| SmartEars-Lite (ICISS 2026) | 10.1109/ICISS71466.2026.11715397 | 2026 | 0 | Node-disjoint GPU baseline (gap 0.0881) |
| Bandelet-AST-BiGRU (Poultry Sci 2026) | 10.1016/j.psj.2026.108199 | 2026 | 0 | 93.56% SmartEars; heavy transformer |
| Light-TDNN (CompAg 2026) | 10.1016/j.compag.2026.111826 | 2026 | 0 | Caged-layer panic stress, not MCU |
| Front. Anim. Sci. 2026 narrative review | 10.3389/fanim.2026.1980049 | 2026 | 0 | Edge AI / cross-farm gaps |

Citation counts are lower bounds from OpenAlex (publisher indexing of very recent
2026 papers lags; zero-citation 2026 papers are normal). Our paper's oldest direct
anchors already carry 46, 52, 43, 37 and 85 citations — healthy citation base.

## 3. Bibliography fixes applied to `paper.tex`
- **Corrected CSLTSM-Net**: 2025 (not 2026), DOI `10.1016/j.compag.2025.111191`.
- Added dataset DOIs: Mendeley `10.17632/zp4nf2dxbh.2` (PVSDEDD),
  `10.17632/dy6gtvt4mk.2` (SmartEars), Zenodo `10.5281/zenodo.10433023` (Dataset B).
- Added missing high-impact poultry-audio works to Related Work: Journal of Big
  Data 2024 (85 cites), Sensors 2025 `s25092912` (43 cites), IEEE TASE 2025,
  ICASI 2024, Smart Agricultural Technology 2026 (leakage acknowledgement),
  PSJ 2026 heat-stress multidomain fusion.
- Explicitly flagged PLOS ONE 2025 Expression of Concern in the text.
- Added deployment software citations: TensorFlow Lite Micro / ESP-NN (Espressif)
  and PlatformIO `ESP_TF` library version 2.1.2 for MCU reproducibility.
- Verified all DOIs resolve in OpenAlex; no preprint cited as a journal article.

## 4. Integrity / cost cautions
- Avoid MDPI/Frontiers if budget is tight (CHF 2,200–2,600 / EUR ~3,000).
- IEEE Access is on some institutions' early-warning lists; check target institution
  policy before submitting.
- PLOS ONE paper on poultry edge TinyML carries an Expression of Concern: cite as
  prior work with the caveat, never as a methodological gold standard.
- Confirm Elsevier Geographical Pricing for HardwareX at submission; Indonesia may
  qualify for a reduced APC below the $980 list price.
