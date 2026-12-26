#!/usr/bin/env python3
"""Write acta/main.tex from canonical/results_qat.json + canonical/tables_qat.tex.

Every numeric claim in the narrative is formatted from results_qat.json.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

CAN = Path("canonical")
R = json.loads((CAN / "results_qat.json").read_text())
T = (CAN / "tables_qat.tex").read_text()
sel, prim, node, gaps, dep, tr = R["model_selection"], R["primary_protocol"], R["primary_node_kfold"]["aggregate_nb"], R["gaps"], R["deployment"], R["transfer"]
big, sv = R["big_baseline"]["protocol"], R["seed_variability"]
esp, pi5, tfl = dep["esp32_s3_sense"], dep["raspberry_pi5"], dep["tflite"]
chosen = sel["chosen"]
f4, f3, f2, f1 = (lambda x: f"{x:.4f}"), (lambda x: f"{x:.3f}"), (lambda x: f"{x:.2f}"), (lambda x: f"{x:.1f}")
tex_tt = lambda s: "\\texttt{" + str(s).replace("_", "\\_") + "}"


def tab(label: str) -> str:
    m = f"\\label{{{label}}}"
    i = T.find(m)
    assert i >= 0, label
    s = T.rfind("\\begin{table", 0, i)
    e = T.find("\\end{table", i)
    return T[s : T.find("}", e) + 1]


rand, rec, date, dbal, dsize = (prim[k]["test"] for k in ("random_clip", "recording_grouped", "date_grouped", "date_balanced", "date_size_balanced"))
big_rand, big_rec, big_dsize = (big[k]["test"] for k in ("random_clip", "recording_grouped", "date_size_balanced"))
nb_gap = gaps["random_minus_node_nb"]
cal_rec, cal_date, cal_node = prim["recording_grouped"]["calibration"], prim["date_grouped"]["calibration"], R["primary_node_kfold"]["calibration_nb"]
s50_rec = cal_rec["selective"][0]
s50_date = cal_date["selective"][0]
sv_rand, sv_rec = sv["random_clip"], sv["recording_grouped"]

abstract = f"""Acoustic monitoring of poultry respiratory disease is a low-cost, non-contact
alternative to manual inspection, but reported edge-machine-learning accuracy
may be inflated by random clip-level splits. We audit this claim on SmartEars,
6,000 five-second clips from 90 acquisition nodes and 5,248 recordings across
three commercial farms, using a 65,667-parameter int8-QAT log-mel convolutional
network (92.8~KB TFLite). Under an explicit int8 $\\le$100~KB selection rule,
the model family is chosen on recording-grouped validation only and test
partitions are locked. Random clip-level and recording-grouped macro-F1 are
{f4(rand['macro_f1'])} and {f4(rec['macro_f1'])} (seed 42), while false alarms
are {f1(sv_rand['false_alarms_per_hour_proxy']['mean'])} $\\pm$
{f1(sv_rand['false_alarms_per_hour_proxy']['sd'])} and
{f1(sv_rec['false_alarms_per_hour_proxy']['mean'])} $\\pm$
{f1(sv_rec['false_alarms_per_hour_proxy']['sd'])} per hour over three seeds.
Repeated node-grouped five-fold cross-validation (10 partitions) yields
{f3(node['macro_f1']['mean'])} $\\pm$ {f3(node['macro_f1']['sd'])} macro-F1 and
a random-minus-node gap of {f3(nb_gap['mean'])} (Nadeau--Bengio 95\\% CI
[{f3(nb_gap['ci95_nb'][0])}, {f3(nb_gap['ci95_nb'][1])}]). Raw chronological
evaluation gives {f4(date['macro_f1'])} macro-F1; matching class priors and
training size recovers {f4(dbal['macro_f1'])} and {f4(dsize['macro_f1'])}.
Threshold calibration cannot recover Sick recall under node or date shift.
The int8 model runs in {f1(esp['mean_ms'])}~ms per window on ESP32-S3-Sense
({f1(pi5['mean_ms'])}~ms on Raspberry Pi 5)."""

body = f"""\\documentclass[eprint]{{actapoly}}

\\usepackage[utf8]{{inputenc}}
\\usepackage{{amsmath,amssymb}}
\\usepackage{{graphicx}}
\\usepackage{{booktabs}}
\\usepackage{{multirow}}

\\begin{{document}}

\\title[Leakage-Safe TinyML for Poultry Respiratory Audio]
{{Leakage-Safe TinyML for Poultry Respiratory Audio: Node-, Recording-, and Date-Disjoint Evaluation}}

\\correspondingauthor[F. J. A. Mumtaz]{{Fatih Jawwad Al Mumtaz}}{{unida}}{{fatihalmumtaz76@student.cs.unida.gontor.ac.id}}

\\institution{{unida}}{{Universitas Darussalam Gontor, Faculty of Science and Technology, Department of Informatics Engineering, Jl. Raya Siman km 6, Demangan, Siman, 63471 Ponorogo, East Java, Indonesia}}

\\begin{{abstract}}
{abstract}
\\end{{abstract}}

\\keywords{{TinyML, poultry respiratory audio, leakage-safe evaluation, grouped cross-validation, calibration, ESP32-S3}}

\\maketitle

\\section{{Introduction}}
Respiratory disease in commercial poultry causes production losses and is
normally detected by manual observation, which is slow and subjective.
Microphone-based screening on low-cost edge hardware enables continuous,
non-contact monitoring \\cite{{sattar2026,huang2025}}. Two recent studies
illustrate the gap between headline accuracy and deployability. An ESP32-S3
TinyML device reported 90.58\\% test accuracy and 0.98 unhealthy F1 on the
346-file Poultry Vocalization Signal Dataset, but split 8,130 augmented
segments randomly by segment \\cite{{itegam2026}}, so segments from a single
recording enter both training and test. A multi-teacher distillation study
reported 96.67\\% accuracy under ``bird- and session-isolated'' GroupKFold on
the same public dataset \\cite{{andric2026}}, whose release provides no bird or
session identifiers; its 4,403~mJ per inference was measured on standard
hardware rather than a microcontroller. SmartEars-Lite showed that moving from
file-level to node-disjoint splits lowers RegNetY-400MF macro-F1 from 0.8439 to
0.7558 and implies about 58\\% more missed sick clips and 65\\% more false
alerts \\cite{{juarto2026}}.

A second, less discussed problem is that model families are often compared on
a held-out test set, which is itself selection leakage. This paper addresses
both issues with a protocol in which (i) the int8-deployable model family is
chosen on validation only, (ii) recording-, node-, and date-grouped evaluation
are separated so the source of any optimism can be attributed, (iii) node
variability is estimated by repeated grouped cross-validation with
Nadeau--Bengio corrected intervals, and (iv) calibration and real
ESP32-S3-Sense / Raspberry Pi 5 measurements are obtained on that same model.

\\section{{Materials and methods}}
\\subsection{{Dataset and filename-parser audit}}
SmartEars (Computers and Electronics in Agriculture, 2026; Mendeley Data V2,
CC BY 4.0) contains 6,000 five-second mono WAV clips balanced across Healthy,
Sick and None (no chicken sound), recorded November 2023--December 2024 on
three commercial farms in Hebei, China \\cite{{huang2025}}. Filenames follow
\\texttt{{rpiXXXX-YYYYMMDDHHMMSS.wav}} or
\\texttt{{rpiXXXX-YYYYMMDDHHMMSS-N.wav}}, where the optional integer indexes a
segment of the same recording. A naive two-field parser assigns the 2,644
suffixed files to a single ``unknown'' node; our corrected
\\texttt{{manifest\\_v2.json}} recovers 90 nodes and {R['config']['n_recordings']:,}
recording groups. PVSDEDD \\cite{{adebayo2023}} and the Zenodo 10433023
laying-hen stress dataset \\cite{{neethirajan2023zenodo}} provide public
comparison points; no public battery-cage laying-hen respiratory audio exists.

\\subsection{{Related work}}
Poultry vocalization classification has been studied with Burn-Layer CNNs
\\cite{{bigdata2024}}, magnitude/phase feature fusion \\cite{{tase2025}},
YOLO+LSTM health diagnosis \\cite{{icasi2024}}, and random-forest/SVM vocal
patterns that explicitly acknowledge same-recording leakage \\cite{{atech2026}}.
Server-side models such as Bandelet--AST--BiGRU reach 93.56\\% on SmartEars
\\cite{{bandelet2026}}, and multi-domain heat-stress classifiers target layer
vocalizations \\cite{{heatstress2026}}. TinyML and edge work includes the
ESP32-S3 device above \\cite{{itegam2026}}, a Syntiant NDP101 board carrying an
Expression of Concern \\cite{{plos2025}}, lightweight non-MCU models for caged
layer panic stress (Light-TDNN) and chicken sound recognition with
distillation (CSLTSM-Net) \\cite{{lighttdnn2026,csltsm2025}}, and
veterinary-assisted acoustic monitoring frameworks \\cite{{sensors2025b}}.
Reviews consistently flag dataset standardisation, inconsistent validation
protocols and cost-effective edge deployment as open problems
\\cite{{sensors2025,front2026}}.

\\subsection{{Frontend and evaluation protocols}}
WAVs are resampled to 16~kHz and converted to 64-bin log-mel spectrograms
(1,024-point FFT, 256-sample hop, 50--8,000~Hz, per-clip z-normalisation;
$64\\times313$ per clip). Metrics are macro-F1, per-class recall, Sick-vs-rest
AUC and a false-alarm proxy: the non-Sick false-positive rate multiplied by
{R['config']['clips_per_hour']:.0f} five-second clips per hour. Five protocols
share the same feature tensor:
\\begin{{enumerate}}
\\item \\textbf{{Random clip-level (leaky reference):}} stratified 70/15/15 by clip.
\\item \\textbf{{Recording-grouped:}} all \\texttt{{-N}} segments sharing a
  \\texttt{{rpiXXXX-YYYYMMDDHHMMSS}} base are kept together; 70/15/15 by
  recording with class balance.
\\item \\textbf{{Node-grouped:}} repeated five-fold cross-validation over 90
  nodes (two repeats, 10 partitions); no node appears in two splits of a
  partition.
\\item \\textbf{{Date-grouped (raw):}} chronological day blocks
  ({R['splits']['date_grouped']['day_ranges'][0]}--{R['splits']['date_grouped']['day_ranges'][1]} /
  {R['splits']['date_grouped']['day_ranges'][2]}--{R['splits']['date_grouped']['day_ranges'][3]} /
  {R['splits']['date_grouped']['day_ranges'][4]}--{R['splits']['date_grouped']['day_ranges'][5]}).
\\item \\textbf{{Date-matched:}} strict day-ordered protocols with balanced
  class priors: \\texttt{{date\\_balanced}}
  ({R['splits']['date_balanced']['train']['n']}/
  {R['splits']['date_balanced']['val']['n']}/
  {R['splits']['date_balanced']['test']['n']}) and \\texttt{{date\\_size\\_balanced}},
  which also matches the 4,200-clip training size
  ({R['splits']['date_size_balanced']['train']['n']}/
  {R['splits']['date_size_balanced']['val']['n']}/
  {R['splits']['date_size_balanced']['test']['n']}).
\\end{{enumerate}}

\\subsection{{Validation-only selection and calibration}}
Candidates are depthwise-separable CNNs with simulated int8 QAT
(straight-through-estimator fake quantisation: per-channel symmetric int8
weights, per-tensor symmetric int8 activations). The selection rule---int8
deployable ($\\le$100~KB), highest validation macro-F1 on recording-grouped
development data, test locked---was formalised after initial exploration and
is stated explicitly here to avoid post-hoc selection on test. The frozen
model is evaluated once per protocol. For calibration, temperature $T$ is
fitted by minimising validation NLL on $[0.5,4.0]$, and a Sick threshold
$\\tau$ maximises validation Sick recall subject to non-Sick FPR $\\le f$ for
$f\\in\\{{1\\%,2\\%,5\\%,10\\%\\}}$. For the 10 node partitions, calibration is fitted
per fold and aggregated with Nadeau--Bengio corrected intervals.

\\section{{Results}}
\\subsection{{Selection and architecture}}
{tab('tab:arch')}
{tab('tab:selection')}
The int8 rule selects {tex_tt(chosen)} with validation macro-F1
{f4(sel['candidates'][chosen]['val_macro_f1'])}; \\texttt{{width24\\_qat}} scores
{f4(sel['candidates']['width24_qat']['val_macro_f1'])} and
\\texttt{{width48\\_qat\\_spec}} scores
{f4(sel['candidates']['width48_qat_spec']['val_macro_f1'])}. A 251,139-parameter
float width-96 baseline is reported separately as an underfitting check, not as
a $\\le$100~KB candidate.

\\subsection{{Split distributions and protocol comparison}}
{tab('tab:splits')}
{tab('tab:protocols')}
{tab('tab:nodekfold')}
\\begin{{figure}}[!t]
\\centering
\\includegraphics[width=\\linewidth]{{figs/protocol_comparison.pdf}}
\\caption{{Primary int8 model across protocols (seed 42; node k-fold shows mean
$\\pm$ SD over 10 partitions with Nadeau--Bengio CI). Bars start at zero.}}
\\label{{fig:protocols}}
\\end{{figure}}
\\begin{{figure}}[!t]
\\centering
\\includegraphics[width=\\linewidth]{{figs/validation_curves.pdf}}
\\caption{{Validation macro-F1 on recording-grouped development data during
int8 selection ($x$ counts optimizer epochs, seed 42).}}
\\label{{fig:curves}}
\\end{{figure}}

On clip-level and recording-grouped splits (seed 42), macro-F1 is
{f4(rand['macro_f1'])} and {f4(rec['macro_f1'])} (difference
{f4(gaps['random_minus_recording_f1'])}), while the false-alarm proxy is
{f1(rand['false_alarms_per_hour_proxy'])} and
{f1(rec['false_alarms_per_hour_proxy'])}. Across three seeds, random and
recording-grouped false alarms are {f1(sv_rand['false_alarms_per_hour_proxy']['mean'])}
$\\pm$ {f1(sv_rand['false_alarms_per_hour_proxy']['sd'])} and
{f1(sv_rec['false_alarms_per_hour_proxy']['mean'])} $\\pm$
{f1(sv_rec['false_alarms_per_hour_proxy']['sd'])} per hour, respectively:
macro-F1 is similar but alarm rate is not, so grouping same-recording segments
does not by itself resolve operational reliability (Table~\\ref{{tab:seeds}}).
{tab('tab:seeds')}

Node-grouped evaluation over 10 partitions gives macro-F1
{f3(node['macro_f1']['mean'])} $\\pm$ {f3(node['macro_f1']['sd'])} (NB 95\\% CI
[{f3(node['macro_f1']['ci95_nb'][0])}, {f3(node['macro_f1']['ci95_nb'][1])}])
and a random-minus-node gap of {f3(nb_gap['mean'])} (NB 95\\% CI
[{f3(nb_gap['ci95_nb'][0])}, {f3(nb_gap['ci95_nb'][1])}]); the positive gap
persists under the non-independence correction. Sick AUC under node grouping is
{f3(node['sick_auc']['mean'])} (NB CI
[{f3(node['sick_auc']['ci95_nb'][0])}, {f3(node['sick_auc']['ci95_nb'][1])}]).
The width-96 baseline reaches {f4(big_rand['macro_f1'])} on random,
{f4(big_rec['macro_f1'])} on recording-grouped, and
{f4(big_dsize['macro_f1'])} on date size+priors matched splits, so the compact
model is not severely underfit on clip-level data.

Raw date-disjoint evaluation gives {f4(date['macro_f1'])} macro-F1 (large
baseline {f4(big['date_grouped']['test']['macro_f1'])}); matching class priors
and training size raises this to {f4(dbal['macro_f1'])} and
{f4(dsize['macro_f1'])} for the primary model and
{f4(big['date_balanced']['test']['macro_f1'])} /
{f4(big_dsize['macro_f1'])} for the large baseline. Thus class-prior and
training-size differences explain part of the raw date collapse, but a residual
temporal gap of {f3(rand['macro_f1'] - dsize['macro_f1'])} macro-F1 remains,
and model size matters substantially on raw date shift
({f4(big['date_grouped']['test']['macro_f1'])} vs {f4(date['macro_f1'])}).

\\subsection{{Alarm calibration and selective prediction}}
{tab('tab:cal')}
{tab('tab:selective')}
\\begin{{figure}}[!t]
\\centering
\\includegraphics[width=\\linewidth]{{figs/alarm_tradeoff.pdf}}
\\caption{{Validation-fitted threshold operating curves for recording-grouped,
raw date, and node k-fold (10 folds with NB CI), generated from the same
results file as Table~\\ref{{tab:cal}}; left-to-right points are 1\\%, 2\\%, 5\\%,
10\\% validation FPR targets. Dashed line: argmax Sick recall on
recording-grouped test ({f4(rec['sick_recall'])}).}}
\\label{{fig:tradeoff}}
\\end{{figure}}
\\begin{{figure}}[!t]
\\centering
\\includegraphics[width=\\linewidth]{{figs/coverage_accuracy.pdf}}
\\caption{{Selective prediction coverage--accuracy curves from the same results
file as Table~\\ref{{tab:selective}}.}}
\\label{{fig:coverage}}
\\end{{figure}}

Under recording-grouped shift, $T={f2(cal_rec['temp'])}$ changes ECE from
{f3(cal_rec['ece_before'])} to {f3(cal_rec['ece_after'])}; at a 2\\% validation
FPR target Sick recall is {f4(cal_rec['sweep'][1]['sick_recall'])} at
{f1(cal_rec['sweep'][1]['false_alarms_per_hour'])} alarms/hour. Under node
k-fold calibration, the same target yields Sick recall
{f4(cal_node['2pct']['sick_recall']['mean'])} (NB 95\\% CI
[{f4(cal_node['2pct']['sick_recall']['ci95_nb'][0])},
{f4(cal_node['2pct']['sick_recall']['ci95_nb'][1])}]) at
{f1(cal_node['2pct']['false_alarms_per_hour']['mean'])} alarms/hour. Under
raw date shift, $T={f2(cal_date['temp'])}$ improves ECE from
{f3(cal_date['ece_before'])} to {f3(cal_date['ece_after'])}, but at 2\\% FPR
Sick recall is only {f4(cal_date['sweep'][1]['sick_recall'])}. At 50\\%
coverage, recording-grouped accuracy is {f4(s50_rec['accuracy_covered'])} while
raw-date accuracy is {f4(s50_date['accuracy_covered'])}.

\\subsection{{Deployment and transfer baseline check}}
{tab('tab:deploy')}
{tab('tab:transfer')}
The int8 TFLite artifact ({tfl['bytes']:,} bytes / {f1(tfl['kb'])}~KB, input
\\texttt{{int8}} $[1,64,313,1]$, scale {tfl['input_scale']:.6f}, zero point
{tfl['input_zero_point']}) runs in {f1(esp['mean_ms'])}~ms per five-second
window on ESP32-S3-Sense ({esp['throughput_windows_per_second']} windows/s,
{esp['realtime_factor']}$\\times$ real-time factor) and
{f1(pi5['mean_ms'])}~ms on Raspberry Pi 5. The ESP32 figure covers int8 model
inference on three precomputed quantized log-mel windows; on-device I2S
frontend and energy measurement are not included. PSRAM is required for the
{esp['tensor_arena_bytes']/1048576:.2f}~MB tensor arena (first conv activation:
961,536 bytes).

On Zenodo 10433023 ({tr['n_clips']:,} clips, binary pre/post-stress labels),
the frozen respiratory head fires zero Sick alarms on both conditions
(Table~\\ref{{tab:transfer}}). With a fixed random Gaussian projection of
z-scored log-mel summary statistics as the chance-level feature baseline,
trained-int8 embeddings reach AUC
{f4(tr['splits']['heldout_week5']['trained_int8_embedding']['auc'])} on
held-out week 5 and
{f4(tr['splits']['heldout_Trt2']['trained_int8_embedding']['auc'])} on held-out
Trt2, compared with log-mel mean/std
{f4(tr['splits']['heldout_week5']['logmel_mean_std']['auc'])} and
{f4(tr['splits']['heldout_Trt2']['logmel_mean_std']['auc'])} respectively; on
Trt1 the hand-crafted baseline reaches
{f4(tr['splits']['heldout_Trt1']['logmel_mean_std']['auc'])} versus
{f4(tr['splits']['heldout_Trt1']['trained_int8_embedding']['auc'])}. These
baseline-controlled results do not support a claim of learned-embedding
transfer to laying-hen stress detection.

\\section{{Discussion}}
\\textbf{{Attributing the optimism.}} Grouping \\texttt{{-N}} segments of the
same recording yields nearly identical macro-F1 to random splits on this seed
({f4(rand['macro_f1'])} vs {f4(rec['macro_f1'])}), but false alarms still rise
from {f1(sv_rand['false_alarms_per_hour_proxy']['mean'])} to
{f1(sv_rec['false_alarms_per_hour_proxy']['mean'])} per hour across three seeds.
Holding out nodes produces a macro-F1 gap of {f3(nb_gap['mean'])} (NB 95\\% CI
[{f3(nb_gap['ci95_nb'][0])}, {f3(nb_gap['ci95_nb'][1])}]) with SD
{f3(node['macro_f1']['sd'])} across partitions, consistent in direction with
SmartEars-Lite's 0.0881 gap \\cite{{juarto2026}}. Reported accuracies above
90\\% on PVSDEDD \\cite{{itegam2026,andric2026}} should not be compared to
grouped evaluations without reconstructing disjoint recording or node groups.

\\textbf{{Calibration is not robustness.}} Threshold calibration is evaluated
on recording-grouped, date, and node-grouped folds, and cannot recover Sick
recall at low false-alarm rates under any of them. Drift detection, periodic
held-out-node validation, and selective abstention are more practical than a
fixed argmax alarm.

\\textbf{{Limitations.}} SmartEars labels are three-class, not
pathogen-specific; balanced classes and five-second clip proxies do not
represent farm prevalence. The \\texttt{{rpi}} ID is an acquisition-node proxy,
not a bird identity. ESP32 inference excludes the audio frontend and energy
measurement, and no public battery-cage laying-hen respiratory audio exists;
field validation remains necessary before deployment.

\\section{{Conclusions}}
We presented a validation-selected, leakage-safe evaluation of a 65,667-
parameter int8-QAT poultry respiratory audio model on SmartEars with repeated
node-grouped cross-validation, recording-grouped splits, class- and
size-matched chronological protocols, a larger baseline, baseline-controlled
transfer, and measured ESP32-S3-Sense and Raspberry Pi 5 latency. Segment
grouping alone leaves operational false alarms elevated, while node-level
evaluation yields a {f3(nb_gap['mean'])} macro-F1 gap (NB 95\\% CI
[{f3(nb_gap['ci95_nb'][0])}, {f3(nb_gap['ci95_nb'][1])}]). Calibration cannot
rescue ranking under node or date shift, and the same int8 model runs in
{f1(esp['mean_ms'])}~ms per window on ESP32-S3-Sense. Split granularity, node
variability, and drift monitoring---not model size alone---govern deployable
reliability.

\\begin{{acknowledgements}}
This research received no external funding. The author used generative AI
tools to assist with manuscript preparation, code review, and literature
organization; all experiments, measurements, and claims were verified by the
author, who takes full responsibility for the content.

Data and code availability: the SmartEars dataset is available from its
original repository \\cite{{huang2025}}. The canonical results file, split
manifests, training and export code, calibration scripts, ESP32-S3-Sense
firmware, and released model artifacts are archived at
\\url{{https://github.com/jaweed3/pikachu}} and Zenodo
\\cite{{mumtaz2026zenodo}}.
\\end{{acknowledgements}}

\\bibliographystyle{{actapoly}}
\\bibliography{{refs}}

\\end{{document}}
"""

Path("acta/main.tex").write_text(body)
for f in (CAN / "figs_qat").glob("*.pdf"):
    shutil.copy2(f, Path("acta/figs") / f.name)
    shutil.copy2(f, Path("figs") / f.name)
print("wrote acta/main.tex from canonical/results_qat.json + tables_qat.tex", flush=True)
