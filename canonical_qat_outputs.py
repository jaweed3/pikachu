#!/usr/bin/env python3
"""Generate ALL tables and figures from canonical/results_qat.json only."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from orx_figstyle import PALETTE, TEXT, WIDE, figure, save, use_style

CAN = Path("canonical")
FIG = CAN / "figs_qat"
FIG.mkdir(parents=True, exist_ok=True)
R = json.loads((CAN / "results_qat.json").read_text())
sel = R["model_selection"]
prim = R["primary_protocol"]
node = R["primary_node_kfold"]["aggregate_nb"]
big = R["big_baseline"]["protocol"]
gaps = R["gaps"]
dep = R["deployment"]
tr = R["transfer"]
f4, f3, f2, f1 = (lambda x: f"{x:.4f}"), (lambda x: f"{x:.3f}"), (lambda x: f"{x:.2f}"), (lambda x: f"{x:.1f}")
esc = lambda s: str(s).replace("_", "\\_")


def nt(s): return esc(s).replace("-", "-")


def build_tables() -> None:
    L = []
    A = L.append
    A("% === Table 1: architecture (from canonical/results_qat.json) ===")
    A("\\begin{table*}[t]\\centering\\caption{Compact int8-QAT student architecture (parameters include BatchNorm $\\gamma,\\beta$).}\\label{tab:arch}")
    A("\\begin{tabular}{lcc}\\toprule Stage & Output (F,T,C) & Parameters \\\\ \\midrule")
    shapes = ["$32\\times156\\times48$", "$16\\times78\\times96$", "$8\\times39\\times192$", "$8\\times39\\times192$", "$3$"]
    total = 0
    for row, sh in zip(R["architecture"], shapes):
        total += row["params"]
        A(f"{row['stage']} & {sh} & {row['params']:,} \\\\")
    assert total == sel["candidates"][sel["chosen"]]["params"]
    A(f"\\midrule Total & & {total:,} \\\\ \\bottomrule\\end{{tabular}}\\end{{table*}}")

    A("% === Table 2: validation-only int8 selection ===")
    A(f"\\begin{{table*}}[t]\\centering\\caption{{Validation-only selection among int8-deployable ($\\le$100 KB) candidates; rule: {esc(R['config']['selection_rule'])}. Test locked.}}\\label{{tab:selection}}")
    A("\\begin{tabular}{lrrrr}\\toprule Candidate & Val macro-F1 & Val Sick recall & Params & Epoch \\\\ \\midrule")
    for name, v in sel["candidates"].items():
        lab = ("\\textbf{\\texttt{" + esc(name) + "}}" if name == sel["chosen"] else "\\texttt{" + esc(name) + "}")
        A(f"{lab} & {f4(v['val_macro_f1'])} & {f4(v['val_sick_recall'])} & {v['params']:,} & {v['best_epoch']} \\\\")
    A("\\bottomrule\\end{tabular}\\end{table*}")

    A("% === Table 3: split distributions ===")
    A("\\begin{table*}[t]\\centering\\caption{Clip counts and class balance per split (day ranges are inclusive YYYYMMDD).}\\label{tab:splits}")
    A("\\begin{tabular}{llrrrr}\\toprule Protocol & Part & Healthy & Sick & None & Date range \\\\ \\midrule")
    for name, sp in R["splits"].items():
        dr = sp.get("day_ranges")
        for j, part in enumerate(("train", "val", "test")):
            c = sp[part]["counts"]
            rng = f"{dr[2*j]}--{dr[2*j+1]}" if dr else "--"
            A(f"{esc(name)} & {part} & {c['healthy']} & {c['sick']} & {c['none']} & {rng} \\\\")
        A("\\midrule")
    A("\\bottomrule\\end{tabular}\\end{table*}")

    A("% === Table 4: primary int8 model + big baseline across protocols ===")
    A("\\begin{table*}[t]\\centering\\caption{Primary int8-QAT model and large float baseline across protocols (seed 42; node = mean of 10 partitions with Nadeau--Bengio CI).}\\label{tab:protocols}")
    A("\\begin{tabular}{llrrrr}\\toprule Model & Protocol & Macro-F1 & Sick recall & Sick AUC & FA/h \\\\ \\midrule")
    rows = []
    lab = "\\texttt{" + esc(sel["chosen"]) + "}"
    for prot in ("random_clip", "recording_grouped", "date_grouped", "date_balanced", "date_size_balanced"):
        rows.append((lab, prot, prim[prot]["test"]))
    rows.append((lab, "node k-fold (10)", {"macro_f1": node["macro_f1"]["mean"], "sick_recall": node["sick_recall"]["mean"], "sick_auc": node["sick_auc"]["mean"], "false_alarms_per_hour_proxy": node["false_alarms_per_hour_proxy"]["mean"]}))
    for prot in ("random_clip", "recording_grouped", "date_size_balanced"):
        rows.append(("width96 float", prot, big[prot]["test"]))
    rows.append(("width96 float", "node k-fold (5)", {"macro_f1": R["big_baseline"]["node_kfold_repeat0"]["aggregate_nb"]["macro_f1"]["mean"], "sick_recall": R["big_baseline"]["node_kfold_repeat0"]["aggregate_nb"]["sick_recall"]["mean"], "sick_auc": float("nan"), "false_alarms_per_hour_proxy": float("nan")}))
    for m, p, x in rows:
        auc = "--" if not np.isfinite(x["sick_auc"]) else f4(x["sick_auc"])
        fa = "--" if not np.isfinite(x["false_alarms_per_hour_proxy"]) else f1(x["false_alarms_per_hour_proxy"])
        A(f"{m} & {esc(p)} & {f4(x['macro_f1'])} & {f4(x['sick_recall'])} & {auc} & {fa} \\\\")
    A("\\bottomrule\\end{tabular}\\end{table*}")

    A("% === Table 5: NB-corrected node k-fold + gaps ===")
    A("\\begin{table*}[t]\\centering\\caption{Repeated node-grouped 5-fold $\\times$2 (10 partitions, non-independent): Nadeau--Bengio corrected mean, SD and 95\\% CI.}\\label{tab:nodekfold}")
    A("\\begin{tabular}{llrrr}\\toprule Quantity & Mean & SD & NB 95\\% CI & Factor \\\\ \\midrule")
    for k, name in (("macro_f1", "Node macro-F1"), ("sick_recall", "Node Sick recall"), ("false_alarms_per_hour_proxy", "Node FA/h")):
        a = node[k]
        fmt = (f4 if "hour" not in k else f1)
        A(f"{name} & {fmt(a['mean'])} & {fmt(a['sd'])} & [{fmt(a['ci95_nb'][0])}, {fmt(a['ci95_nb'][1])}] & {f2(a['correction_factor'])} \\\\")
    for key, name in (("random_minus_node_nb", "Random $-$ node gap"), ("recording_minus_node_nb", "Recording $-$ node gap")):
        a = gaps[key]
        A(f"{name} & {f4(a['mean'])} & {f4(a['sd'])} & [{f4(a['ci95_nb'][0])}, {f4(a['ci95_nb'][1])}] & {f2(a['correction_factor'])} \\\\")
    A(f"Random $-$ recording gap (single seed) & {f4(gaps['random_minus_recording_f1'])} & -- & -- & -- \\\\")
    A("\\bottomrule\\end{tabular}\\end{table*}")

    A("% === Table 6: calibration incl. node folds ===")
    A("\\begin{table*}[t]\\centering\\caption{Threshold operating points fitted on validation only (same data as Figure~\\ref{fig:tradeoff}); node row aggregates 10-fold calibration with NB CI.}\\label{tab:cal}")
    A("\\begin{tabular}{llrrrr}\\toprule Regime & Val FPR & $\\tau$ & Sick recall & FA/h & ECE before $\\to$ after \\\\ \\midrule")
    for prot in ("recording_grouped", "date_grouped", "date_size_balanced"):
        c = prim[prot]["calibration"]
        for i, row in enumerate(c["sweep"]):
            ece_s = f"{f3(c['ece_before'])} $\\to$ {f3(c['ece_after'])}" if i == 0 else ""
            A(f"{esc(prot)} & {int(row['target_fpr_val']*100)}\\% & {f3(row['tau'])} & {f4(row['sick_recall'])} & {f1(row['false_alarms_per_hour'])} & {ece_s} \\\\")
        A("\\midrule")
    for t in (0.01, 0.02, 0.05, 0.10):
        c = R["primary_node_kfold"]["calibration_nb"][f"{int(t*100)}pct"]
        a, fa = c["sick_recall"], c["false_alarms_per_hour"]
        A(f"node k-fold & {int(t*100)}\\% & -- & {f4(a['mean'])} [{f4(a['ci95_nb'][0])}, {f4(a['ci95_nb'][1])}] & {f1(fa['mean'])} [{f1(fa['ci95_nb'][0])}, {f1(fa['ci95_nb'][1])}] & -- \\\\")
    A("\\bottomrule\\end{tabular}\\end{table*}")

    A("% === Table 7: selective coverage ===")
    A("\\begin{table*}[t]\\centering\\caption{Selective prediction coverage--accuracy (same data as Figure~\\ref{fig:coverage}).}\\label{tab:selective}")
    A("\\begin{tabular}{llrrr}\\toprule Regime & Coverage & Accuracy (covered) & Sick recall (covered) \\\\ \\midrule")
    for prot in ("recording_grouped", "date_grouped"):
        for row in prim[prot]["calibration"]["selective"]:
            A(f"{esc(prot)} & {f1(row['coverage']*100)}\\% & {f4(row['accuracy_covered'])} & {f4(row['sick_recall_covered'])} \\\\")
    A("\\bottomrule\\end{tabular}\\end{table*}")

    A("% === Table 8: 3-seed variability ===")
    A("\\begin{table*}[t]\\centering\\caption{Three-seed variability (seeds 42, 142, 242) of the primary int8 model on random and recording-grouped splits.}\\label{tab:seeds}")
    A("\\begin{tabular}{lrrr}\\toprule Protocol & Macro-F1 (mean $\\pm$ SD) & FA/h (mean $\\pm$ SD) & FA/h values \\\\ \\midrule")
    for prot in ("random_clip", "recording_grouped"):
        s = R["seed_variability"][prot]
        a, fa = s["macro_f1"], s["false_alarms_per_hour_proxy"]
        A(f"{esc(prot)} & {f4(a['mean'])} $\\pm$ {f4(a['sd'])} & {f1(fa['mean'])} $\\pm$ {f1(fa['sd'])} & {', '.join(f1(v) for v in fa['values'])} \\\\")
    A("\\bottomrule\\end{tabular}\\end{table*}")

    A("% === Table 9: transfer with fixed random baseline ===")
    A("\\begin{table*}[t]\\centering\\caption{Frozen int8-model embedding transfer to Zenodo 10433023 with random-projection and hand-crafted baselines; bootstrap 95\\% CI.}\\label{tab:transfer}")
    A("\\begin{tabular}{llrrrr}\\toprule Split & Features & AUC & BAL & AUC 95\\% CI \\\\ \\midrule")
    for s, variants in tr["splits"].items():
        for k, v in variants.items():
            A(f"{esc(s)} & {esc(k)} & {f4(v['auc'])} & {f4(v['balanced_accuracy'])} & [{f4(v['auc_ci95'][0])}, {f4(v['auc_ci95'][1])}] \\\\")
    A("\\bottomrule\\end{tabular}\\end{table*}")

    A("% === Table 10: deployment ===")
    e = dep["esp32_s3_sense"]
    A("\\begin{table*}[t]\\centering\\caption{Measured deployment footprint and latency per 5-second window; ESP32 inference covers 3 precomputed quantized log-mel windows, no on-device frontend or energy.}\\label{tab:deploy}")
    A("\\begin{tabular}{lcc}\\toprule Platform & Footprint & Latency per window \\\\ \\midrule")
    A(f"int8 TFLite artifact & {dep['tflite']['bytes']:,} B ({f1(dep['tflite']['kb'])} KB) & -- \\\\")
    A(f"Desktop x86\\_64 & -- & {f1(dep['tflite']['desktop_x86_mean_ms'])} / {f1(dep['tflite']['desktop_x86_p95_ms'])} ms \\\\")
    A(f"Raspberry Pi 5 & peak RSS {dep['raspberry_pi5']['peak_rss_kb']/1024:.1f} MB & {f1(dep['raspberry_pi5']['mean_ms'])} / {f1(dep['raspberry_pi5']['p95_ms'])} ms \\\\")
    A(f"ESP32-S3-Sense & {e['firmware_flash_bytes']/1024:.0f} KB flash, {e['static_dram_bytes']/1024:.0f} KB DRAM, {e['tensor_arena_bytes']/1048576:.2f} MB arena & {f1(e['mean_ms'])} / {f1(e['p95_ms'])} ms \\\\")
    A(f"ESP32 throughput & {e['realtime_factor']}$\\times$ real-time factor & {e['throughput_windows_per_second']} windows/s \\\\")
    A("\\bottomrule\\end{tabular}\\end{table*}")
    (CAN / "tables_qat.tex").write_text("\n".join(L))
    print("wrote canonical/tables_qat.tex", flush=True)


def build_figures() -> None:
    use_style()
    # Fig 1: 6 protocol bars
    fig, axes = plt.subplots(1, 3, figsize=(WIDE, 2.3))
    sources = [prim["random_clip"]["test"], prim["recording_grouped"]["test"], node,
               prim["date_grouped"]["test"], prim["date_balanced"]["test"], prim["date_size_balanced"]["test"]]
    labels = ["Rand", "Rec", "Node", "Date", "D-bal", "D-size"]
    colors = [PALETTE["blue"], PALETTE["orange"], PALETTE["green"], PALETTE["red"], PALETTE["purple"], PALETTE["cyan"]]
    for ax, (ylabel, key) in zip(axes, [("Macro-F1", "macro_f1"), ("Sick-class recall", "sick_recall"), ("False alarms / hour", "false_alarms_per_hour_proxy")]):
        vals = [s[key]["mean"] if isinstance(s[key], dict) else s[key] for s in sources]
        errs = [s[key]["sd"] if isinstance(s[key], dict) else 0.0 for s in sources]
        bars = ax.bar(np.arange(6), vals, yerr=errs, capsize=2.5, ecolor=PALETTE["black"], error_kw={"linewidth": 0.8}, color=colors, width=0.6)
        ax.set_xticks(np.arange(6)); ax.set_xticklabels(labels, fontsize=6.0)
        ax.set_ylabel(ylabel, fontsize=8); ax.set_ylim(0, max(np.array(vals)+np.array(errs))*1.25)
        ax.spines[["top", "right"]].set_visible(False); ax.tick_params(axis="y", labelsize=7)
        fmt = (lambda v: f"{v:.1f}") if "hour" in ylabel else (lambda v: f"{v:.3f}")
        for i, (b, v) in enumerate(zip(bars, vals)):
            ax.text(b.get_x()+b.get_width()/2, v+errs[i]*1.3+max(vals)*0.02, fmt(v), ha="center", va="bottom", fontsize=6.2)
    for i, ax in enumerate(axes):
        ax.text(-0.18, 1.06, f"({'abc'[i]})", transform=ax.transAxes, fontsize=9, fontweight="bold")
    fig.tight_layout(w_pad=1.2)
    save(fig, str(FIG / "protocol_comparison"))

    # Fig 2: validation curve of primary int8 model
    fig, ax = figure(width=TEXT)
    curve = prim["recording_grouped"]["val_curve"]
    ax.plot([c["epoch"] for c in curve], [c["val_macro_f1"] for c in curve], marker="o", markersize=2.6, color=PALETTE["blue"])
    ax.set_xlabel("Training epoch"); ax.set_ylabel("Validation macro-F1"); ax.set_ylim(0, 1)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, str(FIG / "validation_curves"))

    # Fig 3: alarm trade-off (recording, date raw, node k-fold aggregate) -- exact Table 6 values
    fig, ax = figure(width=TEXT)
    for prot, lab, col in (("recording_grouped", "Recording-grouped", PALETTE["blue"]), ("date_grouped", "Date raw", PALETTE["red"])):
        rows = sorted(prim[prot]["calibration"]["sweep"], key=lambda r: r["false_alarms_per_hour"])
        ax.plot([r["false_alarms_per_hour"] for r in rows], [r["sick_recall"] for r in rows], marker="o", color=col, label=lab)
    node_rows = []
    for t in (0.01, 0.02, 0.05, 0.10):
        c = R["primary_node_kfold"]["calibration_nb"][f"{int(t*100)}pct"]
        node_rows.append((c["false_alarms_per_hour"]["mean"], c["sick_recall"]["mean"], c["sick_recall"]["ci95_nb"]))
    xs, ys = zip(*[(a, b) for a, b, _ in node_rows])
    erry = [[max(0, b - lo), hi - b] for _, b, (lo, hi) in node_rows]
    ax.errorbar(xs, ys, yerr=np.array(erry).T, marker="s", color=PALETTE["green"], label="Node k-fold (NB CI)")
    ax.axhline(prim["recording_grouped"]["test"]["sick_recall"], color=PALETTE["orange"], linestyle="--", linewidth=0.9, label="Argmax (recording)")
    ax.set_xlabel("False alarms per hour (5 s clip proxy)"); ax.set_ylabel("Sick-class recall"); ax.set_ylim(0, 1)
    ax.legend(frameon=False, fontsize=7.0, loc="upper right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, str(FIG / "alarm_tradeoff"))

    # Fig 4: coverage-accuracy
    fig, ax = figure(width=TEXT)
    for prot, lab, col in (("recording_grouped", "Recording-grouped", PALETTE["blue"]), ("date_grouped", "Date raw", PALETTE["red"])):
        rows = prim[prot]["calibration"]["selective"]
        ax.plot([r["coverage"] for r in rows], [r["accuracy_covered"] for r in rows], marker="o", color=col, label=lab)
    ax.set_xlabel("Coverage"); ax.set_ylabel("Accuracy on covered clips"); ax.set_ylim(0, 1)
    ax.legend(frameon=False, fontsize=7.5, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, str(FIG / "coverage_accuracy"))
    print("wrote canonical/figs_qat/*.pdf,*.svg", flush=True)


if __name__ == "__main__":
    build_tables()
    build_figures()
