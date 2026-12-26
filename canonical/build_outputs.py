#!/usr/bin/env python3
"""Generate EVERY table and figure from canonical/results.json only.

Run after canonical_pipeline.py (and canonical/add_external.py). Consistency
assertions guarantee tables and figures cannot disagree.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from orx_figstyle import PALETTE, TEXT, WIDE, figure, save, use_style

OUT = Path("canonical")
FIG = OUT / "figs"
FIG.mkdir(parents=True, exist_ok=True)
R = json.loads((OUT / "results.json").read_text())


def f4(x): return f"{x:.4f}"
def f3(x): return f"{x:.3f}"
def f1(x): return f"{x:.1f}"


def build_tables() -> None:
    lines = []
    add = lines.append

    add("% === Table: architecture (auto-generated from canonical/results.json) ===")
    add("\\begin{table*}[t]\\centering\\caption{Compact student architecture (auto-generated; parameters include BatchNorm $\\gamma,\\beta$).}\\label{tab:arch}")
    add("\\begin{tabular}{lcc}\\toprule Stage & Output (F,T,C) & Parameters \\\\ \\midrule")
    shapes = ["$32\\times156\\times48$", "$16\\times78\\times96$", "$8\\times39\\times192$", "$8\\times39\\times192$", "$3$"]
    tot = 0
    for row, sh in zip(R["architecture"], shapes):
        tot += row["params"]
        add(f"{row['stage']} & {sh} & {row['params']:,} \\\\")
    assert tot == R["selected_protocol"]["recording_grouped"]["params"], (tot, R["selected_protocol"]["recording_grouped"]["params"])
    add(f"\\midrule Total & & {tot:,} \\\\ \\bottomrule\\end{{tabular}}\\end{{table*}}")
    add("")

    add("% === Table: validation-only selection ===")
    sel = R["model_selection"]
    add("\\begin{table*}[t]\\centering\\caption{Model family selection on recording-grouped validation only; test locked.}\\label{tab:selection}")
    add("\\begin{tabular}{lrrrr}\\toprule Candidate & Val macro-F1 & Val Sick recall & Params & Epoch \\\\ \\midrule")
    for name, v in sel["candidates"].items():
        label = "\\textbf{\\texttt{" + name.replace("_", "\\_") + "}}" if name == sel["chosen"] else "\\texttt{" + name.replace("_", "\\_") + "}"
        add(f"{label} & {f4(v['val_macro_f1'])} & {f4(v['val_sick_recall'])} & {v['params']:,} & {v['best_epoch']} \\\\")
    add("\\bottomrule\\end{tabular}\\end{table*}")
    add("")

    add("% === Table: split distributions ===")
    add("\\begin{table*}[t]\\centering\\caption{Clip counts and class balance per split (auto-generated).}\\label{tab:splits}")
    add("\\begin{tabular}{llrrr}\\toprule Split & Part & Healthy & Sick & None \\\\ \\midrule")
    for name, sp in list(R["splits"].items()) + list(R.get("date_matched_splits", {}).items()):
        for part in ("train", "val", "test"):
            c = sp[part]["counts"]
            add(f"{name.replace('_', '\\_')} & {part} & {c['healthy']} & {c['sick']} & {c['none']} \\\\")
        add("\\midrule")
    add("\\bottomrule\\end{tabular}\\end{table*}")
    add("")

    add("% === Table: frozen selected model across protocols + big baseline ===")
    add("\\begin{table*}[t]\\centering\\caption{Frozen selected model and large baseline across protocols (single seed 42; node k-fold = mean over 10 partitions).}\\label{tab:protocols}")
    add("\\begin{tabular}{llrrrr}\\toprule Model & Protocol & Macro-F1 & Sick recall & Sick AUC & FA/h \\\\ \\midrule")
    sp = R["selected_protocol"]
    node = R["selected_node_kfold"]["aggregate"]
    bb = R["big_baseline"]["protocol"]
    bbn = R["big_baseline"]["node_kfold_repeat0"]["aggregate"]
    rows = [
        ("\\texttt{" + sel["chosen"].replace("_", "\\_") + "}", "random clip", sp["random_clip"]["test"]),
        ("\\texttt{" + sel["chosen"].replace("_", "\\_") + "}", "recording-grouped", sp["recording_grouped"]["test"]),
        ("\\texttt{" + sel["chosen"].replace("_", "\\_") + "}", "node 10-partition mean", node["macro_f1"]["mean"], node["sick_recall"]["mean"], node["sick_auc"]["mean"], node["false_alarms_per_hour_proxy"]["mean"]),
        ("\\texttt{" + sel["chosen"].replace("_", "\\_") + "}", "date-grouped (raw)", sp["date_grouped"]["test"]),
        ("\\texttt{" + sel["chosen"].replace("_", "\\_") + "}", "date-balanced (priors)", sp["date_balanced"]["test"]),
        ("\\texttt{" + sel["chosen"].replace("_", "\\_") + "}", "date size+priors matched", sp["date_size_balanced"]["test"]),
        ("width96 float", "random clip", bb["random_clip"]["test"]),
        ("width96 float", "recording-grouped", bb["recording_grouped"]["test"]),
        ("width96 float", "date-grouped (raw)", bb["date_grouped"]["test"]),
        ("width96 float", "date-balanced (priors)", bb["date_balanced"]["test"]),
        ("width96 float", "date size+priors matched", bb["date_size_balanced"]["test"]),
    ]
    for item in rows:
        if len(item) == 3:
            label, prot, m = item
            vals = (m["macro_f1"], m["sick_recall"], m["sick_auc"], m["false_alarms_per_hour_proxy"])
        else:
            label, prot = item[:2]
            vals = item[2:]
        add(f"{label} & {prot} & {f4(vals[0])} & {f4(vals[1])} & {f4(vals[2])} & {f1(vals[3])} \\\\")
    add("\\bottomrule\\end{tabular}\\end{table*}")
    add("")

    add("% === Table: node k-fold aggregate + gaps ===")
    g = R["gaps"]
    add("\\begin{table*}[t]\\centering\\caption{Repeated node-grouped 5-fold $\\times$2 (10 partitions) and leakage gaps with 95\\% CI.}\\label{tab:nodekfold}")
    add("\\begin{tabular}{llrr}\\toprule Quantity & Mean / value & SD & 95\\% CI \\\\ \\midrule")
    for k, lab in (("macro_f1", "Node k-fold macro-F1"), ("sick_recall", "Node k-fold Sick recall"), ("false_alarms_per_hour_proxy", "Node k-fold FA/h")):
        a = node[k]
        add(f"{lab} & {f4(a['mean']) if 'hour' not in k else f1(a['mean'])} & {f4(a['sd']) if 'hour' not in k else f1(a['sd'])} & [{f4(a['ci95'][0]) if 'hour' not in k else f1(a['ci95'][0])}, {f4(a['ci95'][1]) if 'hour' not in k else f1(a['ci95'][1])}] \\\\")
    add(f"Random $-$ node k-fold macro-F1 & {f4(g['random_minus_node_kfold_mean'])} & -- & [{f4(g['random_minus_node_kfold_ci95'][0])}, {f4(g['random_minus_node_kfold_ci95'][1])}] \\\\")
    add(f"Random $-$ recording-grouped macro-F1 & {f4(g['random_minus_recording'])} & -- & -- \\\\")
    add("\\bottomrule\\end{tabular}\\end{table*}")
    add("")

    add("% === Table: calibration (same source as Figure alarm_tradeoff) ===")
    add("\\begin{table*}[t]\\centering\\caption{Calibration and threshold operating points fitted on validation of each protocol (same data as Figure~\\ref{fig:tradeoff}).}\\label{tab:cal}")
    add("\\begin{tabular}{llrrrr}\\toprule Protocol & Val FPR & $\\tau$ & Sick recall & FA/h & ECE before $\\to$ after \\\\ \\midrule")
    for prot in ("recording_grouped", "date_grouped"):
        cal = sp[prot]["calibration"]
        for i, row in enumerate(cal["sweep"]):
            ece_str = f"{f3(cal['ece_before'])} $\\to$ {f3(cal['ece_after'])}" if i == 0 else ""
            add(f"{prot.replace('_', '\\_')} & {int(row['target_fpr_val']*100)}\\% & {f3(row['tau'])} & {f4(row['sick_recall'])} & {f1(row['false_alarms_per_hour'])} & {ece_str} \\\\")
        add("\\midrule")
    add("\\bottomrule\\end{tabular}\\end{table*}")
    add("")

    add("% === Table: selective coverage (same source as Figure coverage) ===")
    add("\\begin{table*}[t]\\centering\\caption{Selective prediction coverage--accuracy (same data as Figure~\\ref{fig:coverage}).}\\label{tab:selective}")
    add("\\begin{tabular}{lrrr}\\toprule Protocol & Coverage & Accuracy (covered) & Sick recall (covered) \\\\ \\midrule")
    for prot in ("recording_grouped", "date_grouped"):
        for row in sp[prot]["calibration"]["selective"]:
            add(f"{prot.replace('_', '\\_')} & {f1(row['coverage']*100)}\\% & {f4(row['accuracy_covered'])} & {f4(row['sick_recall_covered'])} \\\\")
    add("\\bottomrule\\end{tabular}\\end{table*}")
    add("")

    if "transfer" in R:
        t = R["transfer"]
        add("% === Table: transfer baselines ===")
        add("\\begin{table*}[t]\\centering\\caption{Frozen-embedding transfer to Zenodo 10433023 with random and hand-crafted baselines; bootstrap 95\\% CI.}\\label{tab:transfer}")
        add("\\begin{tabular}{llrrrr}\\toprule Split & Embedding & AUC & Balanced acc. & AUC 95\\% CI \\\\ \\midrule")
        for split_name, variants in t["splits"].items():
            for vname, v in variants.items():
                add(f"{split_name.replace('_', '\\_')} & {vname.replace('_', '\\_')} & {f4(v['auc'])} & {f4(v['balanced_accuracy'])} & [{f4(v['auc_ci95'][0])}, {f4(v['auc_ci95'][1])}] \\\\")
        add("\\bottomrule\\end{tabular}\\end{table*}")
    if "deployment" in R:
        d = R["deployment"]
        add("% === Table: deployment (measured) ===")
        add("\\begin{table*}[t]\\centering\\caption{Measured deployment footprint and latency per 5-second window. ESP32 latency excludes the log-mel frontend and was tested on 3 windows.}\\label{tab:deploy}")
        add("\\begin{tabular}{lcc}\\toprule Platform & Footprint & Latency per window \\\\ \\midrule")
        add(f"TFLite int8 artifact & {d['tflite']['bytes']:,} B ({f1(d['tflite']['kb'])} KB) & -- \\\\")
        add(f"Desktop x86\\_64 & -- & {f1(d['tflite']['desktop_x86_mean_ms'])} / {f1(d['tflite']['desktop_x86_p95_ms'])} ms \\\\")
        add(f"Raspberry Pi 5 (ARM64) & peak RSS {d['raspberry_pi5']['peak_rss_kb']/1024:.1f} MB & {f1(d['raspberry_pi5']['mean_ms'])} / {f1(d['raspberry_pi5']['p95_ms'])} ms \\\\")
        e = d["esp32_s3_sense"]
        add(f"ESP32-S3-Sense & {e['firmware_flash_bytes']/1024:.0f} KB flash, {e['static_dram_bytes']/1024:.0f} KB DRAM, {e['tensor_arena_bytes']/1048576:.2f} MB PSRAM arena & {f1(e['mean_ms'])} / {f1(e['p95_ms'])} ms \\\\")
        add(f"ESP32 throughput & {e['realtime_factor']}$\\times$ real-time factor & {e['throughput_windows_per_second']} windows/s \\\\")
        add("\\bottomrule\\end{tabular}\\end{table*}")
    (OUT / "tables.tex").write_text("\n".join(lines))
    print("wrote canonical/tables.tex", flush=True)


def build_figures() -> None:
    use_style()
    sp = R["selected_protocol"]
    node = R["selected_node_kfold"]["aggregate"]
    bb = R["big_baseline"]["protocol"]

    # Fig 1: protocol comparison, zero-based, error bars from node k-fold SD
    fig, axes = plt.subplots(1, 3, figsize=(WIDE, 2.3))
    specs = [
        ("Macro-F1", ["macro_f1"], False),
        ("Sick-class recall", ["sick_recall"], False),
        ("False alarms / hour", ["false_alarms_per_hour_proxy"], True),
    ]
    sources = [
        sp["random_clip"]["test"], sp["recording_grouped"]["test"], node,
        sp["date_grouped"]["test"], sp["date_balanced"]["test"], sp["date_size_balanced"]["test"],
    ]
    labels = ["Random\nclip", "Recording\ngrouped", "Node\nk-fold", "Date\nraw", "Date\nbalanced", "Date\nsize+priors"]
    colors = [PALETTE["blue"], PALETTE["orange"], PALETTE["green"], PALETTE["red"], PALETTE["purple"], PALETTE["cyan"]]
    for ax, (ylabel, (key, _), _) in zip(axes, specs):
        vals = [s[key]["mean"] if isinstance(s[key], dict) else s[key] for s in sources]
        errs = [s[key]["sd"] if isinstance(s[key], dict) else 0.0 for s in sources]
        bars = ax.bar(np.arange(6), vals, yerr=errs, capsize=2.5, ecolor=PALETTE["black"], error_kw={"linewidth": 0.8}, color=colors, width=0.6)
        ax.set_xticks(np.arange(6))
        ax.set_xticklabels(labels, fontsize=6.0)
        ax.set_ylabel(ylabel, fontsize=8)
        ax.set_ylim(0, max(np.array(vals) + np.array(errs)) * 1.25)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="y", labelsize=7)
        fmt = (lambda v: f"{v:.1f}") if "hour" in ylabel else (lambda v: f"{v:.3f}")
        for i, (b, v) in enumerate(zip(bars, vals)):
            ax.text(b.get_x() + b.get_width() / 2, v + errs[i] * 1.3 + max(vals) * 0.02, fmt(v), ha="center", va="bottom", fontsize=6.3)
    for i, ax in enumerate(axes):
        ax.text(-0.18, 1.06, f"({'abc'[i]})", transform=ax.transAxes, fontsize=9, fontweight="bold")
    fig.tight_layout(w_pad=1.2)
    save(fig, str(FIG / "protocol_comparison"))

    # Fig 2: validation curves (selected model on recording_grouped dev)
    fig, ax = figure(width=TEXT)
    curve = R["selected_protocol"]["recording_grouped"]["val_curve"]
    xs = [c["epoch"] for c in curve]
    ax.plot(xs, [c["val_macro_f1"] for c in curve], marker="o", markersize=2.6, color=PALETTE["blue"], label="Recording-grouped val")
    ax.set_xlabel("Training epoch")
    ax.set_ylabel("Validation macro-F1")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, fontsize=7.5)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, str(FIG / "validation_curves"))

    # Fig 3: alarm trade-off -- EXACTLY the calibration sweep from results.json (same as Table cal)
    fig, ax = figure(width=TEXT)
    for prot, lab, col in (("recording_grouped", "Recording-grouped", PALETTE["blue"]), ("date_grouped", "Date-grouped", PALETTE["red"])):
        rows = sorted(sp[prot]["calibration"]["sweep"], key=lambda r: r["false_alarms_per_hour"])
        xs = [r["false_alarms_per_hour"] for r in rows]
        ys = [r["sick_recall"] for r in rows]
        ax.plot(xs, ys, marker="o", linewidth=1.3, color=col, label=lab)
        # Points left-to-right correspond to validation FPR targets 1%, 2%, 5%, 10% (Table~\\ref{tab:cal}).
    ax.axhline(sp["recording_grouped"]["test"]["sick_recall"], color=PALETTE["orange"], linestyle="--", linewidth=0.9, label="Argmax (recording-grouped)")
    ax.set_xlabel("False alarms per hour (5 s clip proxy)")
    ax.set_ylabel("Sick-class recall")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, fontsize=7.5, loc="upper right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, str(FIG / "alarm_tradeoff"))

    # Fig 4: coverage-accuracy (promised, now shown from same JSON)
    fig, ax = figure(width=TEXT)
    for prot, lab, col in (("recording_grouped", "Recording-grouped", PALETTE["blue"]), ("date_grouped", "Date-grouped", PALETTE["red"])):
        rows = sp[prot]["calibration"]["selective"]
        ax.plot([r["coverage"] for r in rows], [r["accuracy_covered"] for r in rows], marker="o", linewidth=1.3, color=col, label=lab)
    ax.set_xlabel("Coverage (fraction of clips accepted)")
    ax.set_ylabel("Accuracy on covered clips")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, fontsize=7.5, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, str(FIG / "coverage_accuracy"))
    print("wrote canonical/figs/*.pdf,*.svg", flush=True)


if __name__ == "__main__":
    build_tables()
    build_figures()
