#!/usr/bin/env python3
"""Generate paper figures from the three-protocol v2 run log (single seed 42)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from orx_figstyle import PALETTE, TEXT, WIDE, figure, save, use_style

LOG = Path("/Users/wedjaw/.local/share/openresearch/run-logs/11f9250f-c75c-434b-b0f7-15f435a5de6f.log")
MODES = ("random", "node_grouped", "date_grouped")
LABELS = ("Random clip", "Node-disjoint", "Date-disjoint")


def load_records():
    recs = []
    for line in LOG.read_text().splitlines():
        if line.startswith("::orx:: "):
            recs.append(json.loads(line[len("::orx:: ") :]))
    return recs


def main() -> None:
    use_style()
    recs = load_records()
    final = next(r["m"] for r in recs if "macro_f1_date" in r.get("m", {}))
    curves = {m: {} for m in MODES}
    for r in recs:
        m = r.get("m", {})
        step = r.get("step")
        if step is None:
            continue
        for mode in MODES:
            k = f"{mode}_val_macro_f1"
            if k in m:
                curves[mode][int(step)] = float(m[k])
    cal = [r["m"] for r in recs if r.get("row") == "calibration"]

    # Figure 1: protocol comparison (grouped bars, zero-based)
    fig, axes = plt.subplots(1, 3, figsize=(WIDE, 2.25))
    metrics = [
        ("macro_f1", "Macro-F1", [final["macro_f1_random"], final["macro_f1_grouped"], final["macro_f1_date"]]),
        ("sick_recall", "Sick-class recall", [final["sick_recall_random"], final["sick_recall_grouped"], final["sick_recall_date"]]),
        ("fa", "False alarms / hour", [final["false_alarms_per_hour_random"], final["false_alarms_per_hour_grouped"], final["false_alarms_per_hour_date"]]),
    ]
    colors = [PALETTE["blue"], PALETTE["orange"], PALETTE["red"]]
    for ax, (_, ylabel, vals) in zip(axes, metrics):
        bars = ax.bar(np.arange(3), vals, color=colors, width=0.58)
        ax.set_xticks(np.arange(3))
        ax.set_xticklabels(LABELS, fontsize=7)
        ax.set_ylabel(ylabel, fontsize=8)
        ax.set_ylim(0, max(vals) * 1.22)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="y", labelsize=7)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + max(vals) * 0.02, f"{v:.3f}" if ylabel != "False alarms / hour" else f"{v:.1f}", ha="center", va="bottom", fontsize=6.5)
    axes[0].text(-0.16, 1.06, "(a)", transform=axes[0].transAxes, fontsize=9, fontweight="bold")
    axes[1].text(-0.16, 1.06, "(b)", transform=axes[1].transAxes, fontsize=9, fontweight="bold")
    axes[2].text(-0.16, 1.06, "(c)", transform=axes[2].transAxes, fontsize=9, fontweight="bold")
    fig.tight_layout(w_pad=1.4)
    save(fig, "figs/protocol_comparison")

    # Figure 2: validation curves
    fig, ax = figure(width=TEXT)
    for mode, label, color in zip(MODES, LABELS, [PALETTE["blue"], PALETTE["orange"], PALETTE["red"]]):
        xs = sorted(curves[mode])
        ax.plot(xs, [curves[mode][x] for x in xs], marker="o", markersize=2.6, linewidth=1.3, color=color, label=label)
    ax.set_xlabel("Training epoch (optimizer epochs)")
    ax.set_ylabel("Validation macro-F1")
    ax.set_ylim(0, 1.0)
    ax.legend(frameon=False, fontsize=7.5, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, "figs/validation_curves")

    # Figure 3: alarm trade-off
    fig, ax = figure(width=TEXT)
    for split, label, color in (("node_grouped", "Node-disjoint", PALETTE["blue"]), ("date_grouped", "Date-disjoint", PALETTE["red"])):
        rows = sorted((r for r in cal if r["split"] == split), key=lambda r: r["false_alarms_per_hour"])
        xs = [r["false_alarms_per_hour"] for r in rows]
        ys = [r["sick_recall"] for r in rows]
        ax.plot(xs, ys, marker="o", linewidth=1.3, color=color, label=label)
        for r in rows:
            ax.annotate(f"{r['target_fpr']*100:.0f}%", (r["false_alarms_per_hour"], r["sick_recall"]), textcoords="offset points", xytext=(4, 4), fontsize=6.5)
    ax.axhline(final["sick_recall_grouped"], color=PALETTE["orange"], linestyle="--", linewidth=0.9, label="Argmax (node-disjoint)")
    ax.set_xlabel("False alarms per hour (5 s clip proxy)")
    ax.set_ylabel("Sick-class recall")
    ax.set_ylim(0, 1.0)
    ax.legend(frameon=False, fontsize=7.5, loc="upper right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, "figs/alarm_tradeoff")
    print("figures written")


if __name__ == "__main__":
    main()
