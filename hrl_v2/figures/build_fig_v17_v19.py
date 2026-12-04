"""Build publication-grade pure-vector double-column figure for v19 Fixed-Capacity Sweep (18/18)
and v17-P1 Custom Interspersed/Surrounded/Random Mirror Formations (432/432).
Exports PDF + 300 DPI PNG simultaneously to paper figs/ and SC2BA-Lab paper_v22/.
"""
import json
import statistics
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans"],
    "font.size": 8,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8,
    "xtick.labelsize": 7.2,
    "ytick.labelsize": 7.2,
    "legend.fontsize": 7.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.6,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "legend.frameon": True,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "savefig.bbox": "tight",
    "savefig.dpi": 300,
})

import matplotlib.pyplot as plt
import numpy as np

RUNS = Path(r"D:\Binich\project\SC2BA-Lab\hrl_v2\runs")
OUT_DIRS = [
    Path(r"E:\Binich\白春辉\个人\课题\培养环节\论文\第一篇\DyIM-CHRL_Paper_20261201\figs"),
    Path(r"D:\Binich\project\SC2BA-Lab\hrl_v2\figures\paper_v22"),
]
for d in OUT_DIRS:
    d.mkdir(parents=True, exist_ok=True)

MM_TO_IN = 1.0 / 25.4
FIG_W = 212.0 * MM_TO_IN
FIG_H = 74.0 * MM_TO_IN
DARK_TEXT = "#1E293B"
GRID_COL = "#E9EEF4"


def load_v19():
    d = json.loads((RUNS / "v19_fixed_capacity" / "v19_summary.json").read_text(encoding="utf-8"))
    by_pair = {(r["scenario"], r["method"]): (r["all9_mean_pct"], r["all9_sd_pct"]) for r in d["per_scenario"]}
    overall = d["two_map_overall"]
    return by_pair, overall


def load_v17_p1():
    v17 = RUNS / "v17_custom_formations"
    mf = json.loads((v17 / "v17_queue_manifest.json").read_text(encoding="utf-8"))
    cats = ["All 24", "Tight (8)", "Surr (8)", "Rand (8)", "3s5z (6)", "1c3s5z (6)"]
    algos = ["dyim-v3-egate", "onpolicy-mappo", "pymarl-qmix"]
    data = {c: {a: [] for a in algos} for c in cats}
    for g in mf["groups"]:
        if g["track"] != "v17-P1-Pool":
            continue
        sc, reg, sd = g["scenario"], g["regime"], g["seed"]
        bm, fm = sc.split("_", 1)
        fb = fm.rstrip("m")
        for m in g["methods"]:
            rp = json.loads((v17 / "arms" / sc / reg / m / f"seed_{sd}" / "report.json").read_text(encoding="utf-8"))
            wr = rp["final_eval"]["all9_win_rate"] * 100.0
            data["All 24"][m].append(wr)
            if fb == "tight":
                data["Tight (8)"][m].append(wr)
            elif fb == "surr":
                data["Surr (8)"][m].append(wr)
            elif fb == "rand":
                data["Rand (8)"][m].append(wr)
            if bm == "3s5z":
                data["3s5z (6)"][m].append(wr)
            elif bm == "1c3s5z":
                data["1c3s5z (6)"][m].append(wr)
    return cats, algos, data


def build():
    v19_pair, v19_all = load_v19()
    cats, algos, v17_data = load_v17_p1()

    fig, (ax1, ax2) = plt.subplots(
        1, 2,
        figsize=(FIG_W, FIG_H),
        gridspec_kw={"width_ratios": [1.0, 1.15], "wspace": 0.27},
    )

    # Panel (a): v19 Fixed-Capacity Sweep
    x_labels = ["K=8", "K=16", "K=32", "K=48", "Adaptive\n[4, 48]"]
    methods = ["ab-fixed-k", "ab-fixed-k16", "ab-fixed-k32", "ab-fixed-k48", "dyim-v3"]
    x = np.arange(len(methods))
    w = 0.26

    mmm_vals = [v19_pair[("MMM", m)][0] for m in methods]
    s5z_vals = [v19_pair[("1c3s5z", m)][0] for m in methods]
    mean_vals = [v19_all[m]["all9_mean_pct"] for m in methods]

    b1 = ax1.bar(x - w, mmm_vals, width=w, color="#0EA5E9", edgecolor="white", linewidth=0.5, label="MMM")
    b2 = ax1.bar(x, s5z_vals, width=w, color="#F59E0B", edgecolor="white", linewidth=0.5, label="1c3s5z")
    b3 = ax1.bar(x + w, mean_vals, width=w, color="#C81E32", edgecolor="white", linewidth=0.5, label="2-Map Mean")
    b3[-1].set_edgecolor("#111827")
    b3[-1].set_linewidth(0.9)

    for idx in range(len(methods)):
        ax1.text(b1[idx].get_x() + b1[idx].get_width() / 2.0, mmm_vals[idx] + 1.3, f"{mmm_vals[idx]:.1f}", ha="center", va="bottom", fontsize=6.1, color="#0369A1")
        if idx == 1:
            ax1.text(b2[idx].get_x() + b2[idx].get_width() / 2.0, s5z_vals[idx] - 7.5, f"{s5z_vals[idx]:.1f}", ha="center", va="top", fontsize=6.1, fontweight="bold", color="#1E293B")
            ax1.text(b3[idx].get_x() + b3[idx].get_width() / 2.0, mean_vals[idx] + 1.4, f"{mean_vals[idx]:.1f}", ha="center", va="bottom", fontsize=6.2, fontweight="bold", color="#991B1B")
        else:
            ax1.text(b2[idx].get_x() + b2[idx].get_width() / 2.0, s5z_vals[idx] + 1.6, f"{s5z_vals[idx]:.1f}", ha="center", va="bottom", fontsize=6.1, color="#B45309")
            ax1.text(b3[idx].get_x() + b3[idx].get_width() / 2.0, mean_vals[idx] + 1.3, f"{mean_vals[idx]:.1f}", ha="center", va="bottom", fontsize=6.2, fontweight="bold", color="#991B1B")

    ax1.axhline(mean_vals[-1], color="#C81E32", linestyle="--", linewidth=0.75, alpha=0.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels(x_labels, color=DARK_TEXT)
    ax1.set_ylim(0, 96)
    ax1.set_ylabel("Frozen All-9 Win Rate (%)", color=DARK_TEXT)
    ax1.set_title("(a) Static Capacity vs. Adaptive (18/18)", loc="left", fontweight="bold", color=DARK_TEXT, pad=8)
    ax1.grid(axis="y", color=GRID_COL, linewidth=0.6)
    ax1.set_axisbelow(True)
    leg1 = ax1.legend(loc="upper left", ncol=3, handlelength=1.1, columnspacing=0.85, facecolor="white", framealpha=0.92, edgecolor="none")
    leg1.get_frame().set_linewidth(0)

    # Panel (b): v17-P1 Custom Formations
    x2 = np.arange(len(cats))
    w2 = 0.25
    palette = {
        "dyim-v3-egate": ("#C81E32", "DyIM (Ours)"),
        "onpolicy-mappo": ("#2563EB", "R-MAPPO"),
        "pymarl-qmix": ("#64748B", "QMIX"),
    }
    for i_a, algo in enumerate(algos):
        col, lbl = palette[algo]
        vals = [statistics.mean(v17_data[c][algo]) for c in cats]
        bars = ax2.bar(x2 + (i_a - 1) * w2, vals, width=w2, color=col, edgecolor="white", linewidth=0.5, label=lbl)
        if algo == "dyim-v3-egate":
            for bar, v in zip(bars, vals):
                ax2.text(bar.get_x() + bar.get_width() / 2.0, v + 1.4, f"{v:.1f}", ha="center", va="bottom", fontsize=6.2, fontweight="bold", color="#991B1B")
        elif algo == "onpolicy-mappo":
            for bar, v in zip(bars, vals):
                ax2.text(bar.get_x() + bar.get_width() / 2.0, v - 6.0, f"{v:.1f}", ha="center", va="top", fontsize=6.0, color="white", fontweight="bold")

    for j_idx, c in enumerate(cats):
        dy = statistics.mean(v17_data[c]["dyim-v3-egate"])
        mp = statistics.mean(v17_data[c]["onpolicy-mappo"])
        if c in ("Surr (8)", "Rand (8)", "3s5z (6)", "1c3s5z (6)"):
            ax2.text(x2[j_idx], 95.8, f"+{dy - mp:.1f}pp", ha="center", va="bottom", fontsize=6.2, fontweight="bold", color="#991B1B")

    ax2.set_xticks(x2)
    ax2.set_xticklabels(cats, color=DARK_TEXT)
    ax2.set_ylim(0, 108)
    ax2.set_ylabel("Frozen All-9 Win Rate (%)", color=DARK_TEXT)
    ax2.set_title("(b) Custom Formations (24 Maps, algo_pool)", loc="left", fontweight="bold", color=DARK_TEXT, pad=8)
    ax2.grid(axis="y", color=GRID_COL, linewidth=0.6)
    ax2.set_axisbelow(True)
    leg2 = ax2.legend(loc="lower right", ncol=3, handlelength=1.1, columnspacing=0.85, facecolor="white", framealpha=0.92, edgecolor="none")
    leg2.get_frame().set_linewidth(0)

    for d in OUT_DIRS:
        fig.savefig(d / "fig_v17_v19_extensions.pdf", bbox_inches="tight", dpi=300)
        fig.savefig(d / "fig_v17_v19_extensions.png", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print("[OK] Exported clean fig_v17_v19_extensions.(pdf|png)")


if __name__ == "__main__":
    build()
