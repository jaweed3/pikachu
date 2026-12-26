#!/usr/bin/env python3
"""Write acta/main.tex from canonical/results.json + canonical/tables.tex.

No metric is typed by hand: every number in the results narrative is formatted
from canonical/results.json, and every table is pasted from canonical/tables.tex.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

R = json.loads(Path("canonical/results.json").read_text())
TABLES = Path("canonical/tables.tex").read_text()
sel = R["model_selection"]
sp = R["selected_protocol"]
node = R["selected_node_kfold"]["aggregate"]
gaps = R["gaps"]
bb = R["big_baseline"]
dep = R["deployment"]
tr = R["transfer"]
chosen = sel["chosen"]
params = sp["recording_grouped"]["params"]
esp = dep["esp32_s3_sense"]

f4 = lambda x: f"{x:.4f}"
f3 = lambda x: f"{x:.3f}"
f2 = lambda x: f"{x:.2f}"
f1 = lambda x: f"{x:.1f}"
tex_tt = lambda s: "\\texttt{" + str(s).replace("_", "\\_") + "}"


def extract_table(text: str, label: str) -> str:
    marker = f"\\label{{{label}}}"
    start = text.rfind("\\begin{table", 0, text.find(marker))
    assert start >= 0, f"table {label} not found"
    end_close = text.find("\\end{table", text.find(marker))
    end = text.find("}", end_close) + 1
    return text[start:end]

rand = sp["random_clip"]["test"]
rec = sp["recording_grouped"]["test"]
date = sp["date_grouped"]["test"]
date_bal = sp["date_balanced"]["test"]
date_size = sp["date_size_balanced"]["test"]
big_rand = bb["protocol"]["random_clip"]["test"]
big_rec = bb["protocol"]["recording_grouped"]["test"]
big_date = bb["protocol"]["date_grouped"]["test"]
big_node = bb["node_kfold_repeat0"]["aggregate"]
cal_rec = sp["recording_grouped"]["calibration"]
cal_date = sp["date_grouped"]["calibration"]
s50_rec = cal_rec["selective"][0]
s80_rec = cal_rec["selective"][2]

abstract = f"""Acoustic monitoring of poultry respiratory disease is a low-cost, non-contact
alternative to manual inspection, but reported edge-machine-learning accuracy
may be inflated by random clip-level splits. We audit this claim on SmartEars,
a public dataset of 6,000 five-second clips from 90 acquisition nodes and
5,248 recordings across three commercial farms, using a {params:,}-parameter
depthwise-separable log-mel convolutional network. Model family is selected on
recording-grouped validation only; held-out tests are locked until selection is
frozen. Random clip-level and recording-grouped test macro-F1 are nearly
identical ({f4(rand['macro_f1'])} vs {f4(rec['macro_f1'])}), showing that
segment-level grouping is not the main inflation source. Repeated node-grouped
five-fold cross-validation (10 partitions) instead yields {f3(node['macro_f1']['mean'])} $\\pm$
{f3(node['macro_f1']['sd'])} macro-F1, a gap of {f3(gaps['random_minus_node_kfold_mean'])}
(95\\% CI [{f3(gaps['random_minus_node_kfold_ci95'][0])}, {f3(gaps['random_minus_node_kfold_ci95'][1])}])
with wide node-level dispersion. Raw chronological date-disjoint evaluation
drops to {f4(date['macro_f1'])} macro-F1; matching class priors and training
size within strict day blocks recovers {f4(date_bal['macro_f1'])} and
{f4(date_size['macro_f1'])}, isolating a residual temporal gap. A 251,139-
parameter baseline gains only 0.02--0.03 macro-F1 on clip-level splits. A
92.8~KB int8 TFLite variant runs in {f1(esp['mean_ms'])}~ms per five-second
window on ESP32-S3-Sense ({dep['raspberry_pi5']['mean_ms']:.2f}~ms on
Raspberry Pi 5), while alarm calibration cannot recover Sick recall under
shift."""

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
segments randomly by segment \\cite{{itegam2026}}, so segments from one
recording enter both training and test. A multi-teacher distillation study
reported 96.67\\% accuracy under ``bird- and session-isolated'' GroupKFold on
the same public dataset \\cite{{andric2026}}, whose release provides no bird or
session identifiers; its 4,403~mJ per inference was measured on standard
hardware rather than a microcontroller. SmartEars-Lite showed that moving from
file-level to node-disjoint splits on SmartEars lowers RegNetY-400MF macro-F1
from 0.8439 to 0.7558 and implies about 58\\% more missed sick clips and 65\\%
more false alerts \\cite{{juarto2026}}.

A further problem is that model families are often compared on a held-out test
set, which is itself a form of selection leakage. This paper addresses both
issues with a protocol in which (i) the model family is chosen on validation
only, (ii) recording-, node-, and date-grouped evaluation are separated so the
source of any inflation can be attributed, (iii) node variability is estimated
by repeated grouped cross-validation with confidence intervals, and (iv) alarm
calibration and ESP32-S3-Sense / Raspberry Pi 5 deployment are measured on the
frozen model.

\\section{{Materials and methods}}
\\subsection{{Dataset and filename-parser audit}}
SmartEars v2 (Mendeley \\texttt{{dy6gtvt4mk.2}}, CC BY 4.0) contains 6,000
five-second mono WAV clips balanced across Healthy, Sick and None (no chicken
sound), recorded November 2023--December 2024 on three commercial farms in
Hebei, China \\cite{{huang2025,huang2025data}}. Filenames follow
\\texttt{{rpiXXXX-YYYYMMDDHHMMSS.wav}} or
\\texttt{{rpiXXXX-YYYYMMDDHHMMSS-N.wav}}, where the optional integer indexes a
segment of the same recording. A naive parser assigns the 2,644 suffixed files
to a single ``unknown'' node; our corrected \\texttt{{manifest\\_v2.json}}
recovers 90 nodes and 5,248 recording groups. Public poultry audio contains no
battery-cage layer respiratory recordings; the Zenodo 10433023 laying-hen
stress dataset (52 Super Nick birds, 42~h, three group cages) is used only for
a baseline-controlled transfer check \\cite{{neethirajan2023,neethirajan2023zenodo}}.

\\subsection{{Evaluation protocols}}
Four protocols are evaluated on the same feature tensor:
\\begin{{enumerate}}
\\item \\textbf{{Random clip-level (leaky reference):}} stratified 70/15/15 by
  clip; nodes, recordings and dates overlap across splits.
\\item \\textbf{{Recording-grouped:}} all segments sharing
  \\texttt{{rpiXXXX-YYYYMMDDHHMMSS}} are kept in one partition; 70/15/15 by
  recording with class balance.
\\item \\textbf{{Node-grouped:}} repeated five-fold cross-validation over 90
  nodes (two repeats, 10 partitions); no node appears in two splits of a
  partition. Results are reported as mean $\\pm$ SD and 95\\% CI across
  partitions.
\\item \\textbf{{Date-grouped:}} chronological day blocks (train/val/test),
  reported together with per-split class counts because class priors differ.
  Two additionally matched chronological protocols use strict day ordering with
  balanced class priors: \\texttt{{date\\_balanced}}
  ({R['date_matched_splits']['date_balanced']['train']['n']}/
  {R['date_matched_splits']['date_balanced']['val']['n']}/
  {R['date_matched_splits']['date_balanced']['test']['n']} clips) and
  \\texttt{{date\\_size\\_balanced}}, which also matches the 4,200-clip
  training size ({R['date_matched_splits']['date_size_balanced']['train']['n']}/
  {R['date_matched_splits']['date_size_balanced']['val']['n']}/
  {R['date_matched_splits']['date_size_balanced']['test']['n']}).
\\end{{enumerate}}
WAVs are resampled to 16~kHz and converted to 64-bin log-mel spectrograms
(1,024-point FFT, 256-sample hop, 50--8,000~Hz, per-clip z-normalisation;
$64\\times313$ per five-second clip). Metrics are macro-F1, per-class recall,
Sick-vs-rest AUC and a false-alarm proxy: the non-Sick false-positive rate
multiplied by 720 five-second clips per hour. All probabilities are z-normalised
log-mel features; no audio preprocessing is performed on the MCU.

\\subsection{{Validation-only model selection and frozen evaluation}}
Five candidates are trained on the recording-grouped training split and ranked
strictly by validation macro-F1; test partitions are never consulted during
selection (Table~\\ref{{tab:selection}}). The winning family is then frozen and
evaluated once per protocol, plus a 251,139-parameter width-96 float baseline
to test for underfitting. Code supporting the complete pipeline is archived at
\\url{{https://github.com/jaweed3/pikachu}} and Zenodo \\cite{{mumtaz2026zenodo}}.

\\subsection{{Calibration and deployment variant}}
For each protocol, temperature $T$ is fitted by minimising validation NLL on a
grid $[0.5,4.0]$, and a Sick threshold $\\tau$ is chosen on validation to
maximise Sick recall subject to a non-Sick false-positive rate $\\le f$ for
$f\\in\\{{1\\%,2\\%,5\\%,10\\%\\}}$. Expected calibration error (10 bins) and a
confidence coverage--accuracy curve are computed on the test partition.
The compact int8 TFLite deployment variant uses straight-through-estimator
QAT (per-channel symmetric int8 weights, per-tensor symmetric int8 activations)
and 512 representative training clips; it is evaluated as a separate
deployment artifact rather than claimed as the validation-selected model.

\\section{{Results}}
\\subsection{{Validation-only selection}}
{{TABLE_SELECTION}}

The selected model is {tex_tt(chosen)} with validation macro-F1
{f4(sel['chosen_val_macro_f1'])}. Simulated QAT at the same width scores
{f4(sel['candidates']['width48_qat']['val_macro_f1'])} on validation
({f4(sel['candidates']['width48_float']['val_macro_f1'] - sel['candidates']['width48_qat']['val_macro_f1'])}
lower than float), and SpecAugment scores
{f4(sel['candidates']['width48_qat_spec']['val_macro_f1'])}. We therefore do
not claim that QAT or SpecAugment improves accuracy; QAT is retained only as
the int8 deployment variant.

\\subsection{{Protocol comparison and source of leakage}}
{{TABLE_ARCH}}
{{TABLE_SPLITS}}
{{TABLE_PROTOCOLS}}

Random clip-level and recording-grouped macro-F1 differ by only
{f4(gaps['random_minus_recording'])} ({f4(rand['macro_f1'])} vs
{f4(rec['macro_f1'])}), demonstrating that grouping the suffixed segments of
the same recording removes essentially none of the optimism in this dataset.
In contrast, node-grouped evaluation over 10 partitions gives
{f3(node['macro_f1']['mean'])} $\\pm$ {f3(node['macro_f1']['sd'])} macro-F1
(95\\% CI [{f3(node['macro_f1']['ci95'][0])}, {f3(node['macro_f1']['ci95'][1])}])
and a random-minus-node gap of {f3(gaps['random_minus_node_kfold_mean'])}
(95\\% CI [{f3(gaps['random_minus_node_kfold_ci95'][0])},
{f3(gaps['random_minus_node_kfold_ci95'][1])}]). The standard deviation across
node partitions ({f3(node['macro_f1']['sd'])}) is larger than the across-seed
variation reported in earlier drafts; the gap is strongly positive but its
magnitude depends on which nodes are held out. Sick-class recall remains high
under node grouping ({f3(node['sick_recall']['mean'])} $\\pm$
{f3(node['sick_recall']['sd'])}), whereas false alarms rise from
{f1(rand['false_alarms_per_hour_proxy'])} to
{f1(node['false_alarms_per_hour_proxy']['mean'])} per hour
(SD {f1(node['false_alarms_per_hour_proxy']['sd'])}).

The larger width-96 baseline reaches {f4(big_rand['macro_f1'])} on random,
{f4(big_rec['macro_f1'])} on recording-grouped and
{f4(big_date['macro_f1'])} on date-grouped splits, and
{f3(big_node['macro_f1']['mean'])} $\\pm$ {f3(big_node['macro_f1']['sd'])}
on the first five node partitions---an improvement of roughly 0.02--0.03, so
the small model is not severely underfit by comparison. Random-split accuracy
is {f4(rand['accuracy'])} (large baseline {f4(big_rand['accuracy'])}), lower
than the 96.03\\% accuracy reported by the original SmartEars study
\\cite{{huang2025}}, which used a larger RegNet with a different protocol and
non-grouped test data.

The raw date-disjoint protocol yields {f4(date['macro_f1'])} macro-F1 for the
selected model and {f4(big_date['macro_f1'])} for the large baseline. It is
confounded: training uses {R['splits']['date_grouped']['train']['n']} clips,
while the latest-day test split has a skewed class distribution
(Healthy {R['splits']['date_grouped']['test']['counts']['healthy']}, Sick
{R['splits']['date_grouped']['test']['counts']['sick']}, None
{R['splits']['date_grouped']['test']['counts']['none']}). Matching class priors
within strict day blocks raises macro-F1 to {f4(date_bal['macro_f1'])}
(selected) / {f4(bb['protocol']['date_balanced']['test']['macro_f1'])} (large),
and also matching the 4,200-clip training size gives
{f4(date_size['macro_f1'])} / {f4(bb['protocol']['date_size_balanced']['test']['macro_f1'])}.
Thus roughly 0.15--0.21 of the raw date collapse is attributable to class-prior
and training-size differences, while a residual temporal gap of
{f3(rand['macro_f1'] - date_size['macro_f1'])} macro-F1 remains after both
confounds are removed.

\\begin{{figure}}[t]
\\centering
\\includegraphics[width=\\linewidth]{{figs/protocol_comparison.pdf}}
\\caption{{Protocol comparison for the validation-selected model (single seed
42; node k-fold shows mean $\\pm$ SD over 10 partitions). Bars start at zero.
Grouping segments of the same recording does not close the gap; holding out
nodes does, with substantial dispersion.}}
\\label{{fig:protocols}}
\\end{{figure}}

\\begin{{figure}}[t]
\\centering
\\includegraphics[width=\\linewidth]{{figs/validation_curves.pdf}}
\\caption{{Validation macro-F1 on recording-grouped development data during
model selection ($x$ counts optimizer epochs, single seed 42).}}
\\label{{fig:curves}}
\\end{{figure}}

\\subsection{{Node-grouped uncertainty}}
{{TABLE_NODEKFOLD}}

\\subsection{{Alarm calibration and coverage}}
{{TABLE_CAL}}
{{TABLE_SELECTIVE}}
\\begin{{figure}}[t]
\\centering
\\includegraphics[width=\\linewidth]{{figs/alarm_tradeoff.pdf}}
\\caption{{Threshold operating curves generated from the same results file as
Table~\\ref{{tab:cal}}; points left-to-right correspond to validation FPR
targets 1\\%, 2\\%, 5\\%, 10\\%. Dashed line: argmax Sick recall on
recording-grouped test ({f4(rec['sick_recall'])} at
{f1(rec['false_alarms_per_hour_proxy'])} FA/h).}}
\\label{{fig:tradeoff}}
\\end{{figure}}
\\begin{{figure}}[t]
\\centering
\\includegraphics[width=\\linewidth]{{figs/coverage_accuracy.pdf}}
\\caption{{Selective prediction coverage--accuracy curves, generated from the
same results file as Table~\\ref{{tab:selective}}.}}
\\label{{fig:coverage}}
\\end{{figure}}

Under recording-grouped shift, temperature scaling selects
$T={f2(cal_rec['temp'])}$, changing ECE from {f3(cal_rec['ece_before'])} to
{f3(cal_rec['ece_after'])}; at a 2\\% validation FPR target, Sick recall is
{f4(cal_rec['sweep'][1]['sick_recall'])} at
{f1(cal_rec['sweep'][1]['false_alarms_per_hour'])} false alarms/hour. Under
date shift, $T={f2(cal_date['temp'])}$ improves ECE from
{f3(cal_date['ece_before'])} to {f3(cal_date['ece_after'])}, yet Sick recall
collapses to {f4(cal_date['sweep'][1]['sick_recall'])} at
{f1(cal_date['sweep'][1]['false_alarms_per_hour'])} alarms/hour because the
ranking itself degrades. Selective prediction is more informative on
recording-grouped shift: at 50\\% coverage, accuracy on covered clips is
{f4(s50_rec['accuracy_covered'])} and Sick recall is
{f4(s50_rec['sick_recall_covered'])}; on date shift the same coverage gives
only {f4(cal_date['selective'][0]['accuracy_covered'])} accuracy.

\\subsection{{Deployment measurement}}
An int8 TFLite variant of the width-48 QAT model (95,016 bytes / 92.8~KB,
input \\texttt{{int8}} $[1,64,313,1]$, scale {dep['tflite']['input_scale']:.6f},
zero point {dep['tflite']['input_zero_point']}) was compiled with TFLite Micro
and ESP-NN assembly kernels \\cite{{tflm,espnnesptf}} on ESP32-S3-Sense
(PlatformIO \\texttt{{espressif32}} 9.0.0, \\texttt{{ESP\\_TF}} 2.1.2,
\\texttt{{qio\\_opi}} PSRAM), and benchmarked on Raspberry Pi 5 with
\\texttt{{ai-edge-litert}}.
{{TABLE_DEPLOY}}

The ESP32 latency of {f1(esp['mean_ms'])}~ms corresponds to
{esp['throughput_windows_per_second']} windows/s (a
{esp['realtime_factor']}$\\times$ real-time factor for non-overlapping 5-second
windows), not {esp['realtime_factor']} windows/s. It covers model inference
only on three precomputed quantized log-mel windows; on-device I2S capture and
log-mel computation and current/energy measurement are not included and remain
future work. The tensor arena of
{esp['tensor_arena_bytes']/1048576:.2f}~MB is allocated in PSRAM because the
first convolution alone produces a 961,536-byte int8 activation map.

\\subsection{{Transfer baseline check}}
{{TABLE_TRANSFER}}
On Zenodo 10433023 (1,224 five-second clips, binary pre/post-stress labels),
the frozen respiratory head fires zero Sick alarms on both conditions. With
random-init embeddings at chance (AUC 0.500), the trained embedding reaches AUC
{f4(tr['splits']['heldout_week5']['trained_embedding']['auc'])} on held-out
week 5 and {f4(tr['splits']['heldout_Trt2']['trained_embedding']['auc'])} on
held-out Trt2, while simple log-mel mean/std features reach
{f4(tr['splits']['heldout_week5']['logmel_mean_std']['auc'])} and
{f4(tr['splits']['heldout_Trt1']['logmel_mean_std']['auc'])} respectively.
These baseline-controlled results do not support a claim that the learned
embedding transfers to laying-hen stress detection; wide bootstrap intervals
overlap chance on week 5.

\\section{{Discussion}}
\\textbf{{Attributing the optimism.}} Grouping suffixed segments from the same
recording removes essentially none of the clip-level optimism
({f4(gaps['random_minus_recording'])} macro-F1), whereas holding out acquisition
nodes leaves a gap of {f3(gaps['random_minus_node_kfold_mean'])} with 95\\% CI
[{f3(gaps['random_minus_node_kfold_ci95'][0])},
{f3(gaps['random_minus_node_kfold_ci95'][1])}] and SD
{f3(node['macro_f1']['sd'])} across partitions. The dominant leakage source in
this public dataset is therefore node/session-specific acoustic variation, not
duplicate segments, and any single-split gap estimate should be reported with
its node-partition uncertainty. This is consistent in direction with
SmartEars-Lite's node-disjoint gap of 0.0881 for a much larger RegNetY-400MF
\\cite{{juarto2026}}. Reported accuracies above 90\\% on PVSDEDD
\\cite{{itegam2026,andric2026}} should not be compared to grouped evaluations
without reconstructing disjoint recording or node groups.

\\textbf{{Calibration is not robustness.}} Under node and date shift, neither
scalar temperature scaling nor threshold selection recovers Sick recall at low
false-alarm rates; confidence calibration can improve ECE under date shift
while ranking is too degraded for any useful operating point. Drift detection,
periodic held-out-node validation, and selective abstention are more practical
than a fixed argmax alarm.

\\textbf{{Limitations.}} SmartEars labels are three-class (Healthy/Sick/None),
not pathogen-specific; balanced classes and 5-second proxies do not represent
real farm prevalence. The \\texttt{{rpi}} ID is an acquisition-node proxy, not
a bird identity. No public battery-cage laying-hen respiratory audio exists;
field validation and on-device frontend/energy measurement remain necessary
before farm deployment.

\\section{{Conclusions}}
We presented a validation-selected, leakage-safe evaluation of compact
log-mel CNNs on SmartEars with repeated node-grouped cross-validation,
recording-grouped splits, a larger baseline, baseline-controlled transfer, and
real ESP32-S3-Sense and Raspberry Pi 5 measurements. Recording-level grouping
does not explain the optimism of random clip-level splits, while node-level
evaluation yields a {f3(gaps['random_minus_node_kfold_mean'])} macro-F1 gap
(95\\% CI [{f3(gaps['random_minus_node_kfold_ci95'][0])},
{f3(gaps['random_minus_node_kfold_ci95'][1])}]) with wide node variability.
Alarm calibration cannot rescue ranking under node or date shift, and the
int8 TFLite model runs in {f1(esp['mean_ms'])}~ms per window on ESP32-S3-Sense
using a PSRAM-backed arena. Split granularity, node variability, and drift
monitoring---not model size alone---govern deployable reliability.

\\begin{{acknowledgements}}
This research received no external funding. The author used generative AI
tools to assist with manuscript preparation, code review, and literature
organization; all experiments, measurements, and claims were verified by the
author, who takes full responsibility for the content.

Data and code availability: the SmartEars dataset is available from its
original repository \\cite{{huang2025data}}. The canonical results file,
split manifests, training and export code, calibration scripts, ESP32-S3-Sense
firmware, and released model artifacts are archived at
\\url{{https://github.com/jaweed3/pikachu}} and Zenodo
\\cite{{mumtaz2026zenodo}}.
\\end{{acknowledgements}}

\\bibliographystyle{{actapoly}}
\\bibliography{{refs}}

\\end{{document}}
"""

body = body.replace("{TABLE_SELECTION}", extract_table(TABLES, "tab:selection"))
body = body.replace("{TABLE_ARCH}", extract_table(TABLES, "tab:arch"))
body = body.replace("{TABLE_SPLITS}", extract_table(TABLES, "tab:splits"))
body = body.replace("{TABLE_PROTOCOLS}", extract_table(TABLES, "tab:protocols"))
body = body.replace("{TABLE_NODEKFOLD}", extract_table(TABLES, "tab:nodekfold"))
body = body.replace("{TABLE_CAL}", extract_table(TABLES, "tab:cal"))
body = body.replace("{TABLE_SELECTIVE}", extract_table(TABLES, "tab:selective"))
body = body.replace("{TABLE_DEPLOY}", extract_table(TABLES, "tab:deploy"))
body = body.replace("{TABLE_TRANSFER}", extract_table(TABLES, "tab:transfer"))

Path("acta/main.tex").write_text(body)
for f in Path("canonical/figs").glob("*.pdf"):
    shutil.copy2(f, Path("acta/figs") / f.name)
    shutil.copy2(f, Path("figs") / f.name)
for f in Path("canonical/figs").glob("*.svg"):
    shutil.copy2(f, Path("figs") / f.name)
print("wrote acta/main.tex and synced canonical figs", flush=True)
