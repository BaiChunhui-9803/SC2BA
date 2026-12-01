"""
===============================================================================
ASSET CONFIRMATION TABLE (academic-figure-skill Step 4)
-------------------------------------------------------------------------------
Chart Family          | Inspected Reference Script                            | Design Adaptation
----------------------+-------------------------------------------------------+-----------------------------------------------------------
BarAblation           | assets/figures/BarAblation/plot_bars_ablation.py      | Horizontal structural ablation delta bars + bootstrap 95% CI & 15 seed dots
Heatmap               | assets/figures/heatmap/plot_comparison.py             | Diverging per-scenario ablation matrix (SC2BA core-5 + MM-6)
StackedBarScatter     | assets/figures/StackedBarScatter/plot_StackedBarScatter.py | IM kernel sensitivity bars with individual map/seed scatter dots
GroupedBarChart       | assets/figures/GroupedBarChart/plot_GroupedBarChartv1.py | v14->v15 tail-annealing generalization gap (R100 gain vs Frozen delta)
===============================================================================
Figure M4: Structural Ablations (396 Arms), IM Kernel Sensitivity (144 Arms) & Tail-Annealing Diagnostic.
Source data: D:/Binich/project/SC2BA-Lab/hrl_v2/figures/mechanistic_v14_v15/mechanistic_stats_summary.json
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

# ── Mandatory Typography Baseline (verbatim CNS / Nature spec) ───────────────
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7,
    "axes.titlesize": 8,
    "axes.labelsize": 7,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5,
    "legend.fontsize": 5.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.04,
})

# ── Mandatory Color Palette Baseline (Colorblind-Safe CNS) ───────────────────
CATEGORICAL = ["#2166AC", "#B2182B", "#1B7837", "#F1A340", "#762A83", "#666666"]
DIVERGING = ["#2166AC", "#67A9CF", "#D1E5F0", "#F7F7F7", "#FDDBC7", "#EF8A62", "#B2182B"]
NEUTRAL_GREY = "#999999"

# Diverging colormap: Crimson = negative delta (degradation), Blue = positive delta
CNS_DELTA_CMAP = LinearSegmentedColormap.from_list("cns_delta", list(reversed(DIVERGING)))

OUT_DIR = Path(r"D:\Binich\project\SC2BA-Lab\hrl_v2\figures\mechanistic_v14_v15")
SUMMARY_JSON = OUT_DIR / "mechanistic_stats_summary.json"


def save_cns_figure(fig: plt.Figure, stem: Path) -> None:
    """Export publication-grade vector PDF + 300 DPI PNG."""
    fig.savefig(stem.with_suffix(".pdf"), dpi=300, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def add_panel_label(ax: plt.Axes, letter: str, x: float = -0.16, y: float = 1.15) -> None:
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=9, fontweight="bold",
            va="top", ha="left", color="#111111")


def main() -> None:
    data = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))
    ab14 = data["batches"]["v14"]["ablation_and_sensitivity"]["ablations"]
    s14 = data["batches"]["v14"]["ablation_and_sensitivity"]["sensitivity"]
    sb14 = data["batches"]["v14"]["ablation_and_sensitivity"]["sensitivity_baseline_dyim_v3"]
    ann = data["v14_vs_v15_anneal"]

    mm_to_inch = 1.0 / 25.4
    fig = plt.figure(figsize=(183 * mm_to_inch, 148 * mm_to_inch))
    gs = gridspec.GridSpec(2, 2, figure=fig, width_ratios=[1.05, 1.0], height_ratios=[1.0, 1.05], wspace=0.38, hspace=0.40)

    ab_order = [
        ("ab-fixed-k",        "Fixed K=8\n(no split/merge)"),
        ("ab-no-guid",        "No guidance\n(no latent skill)"),
        ("ab-no-im",          "No ATIF IM\n(unit-obs only)"),
        ("ab-fixed-im1ch",    "Fixed 1-ch IM\n(no learnable 4ch)"),
        ("ab-no-engage",      "No engage E\n(no cross-attn bias)"),
        ("ab-no-unit-fusion", "No unit fusion\n(no local ATIF)"),
    ]

    # =========================================================================
    # Panel a: Structural Ablation Paired Deltas on SC2BA Core-5 (v14, n=15)
    # =========================================================================
    ax_a = fig.add_subplot(gs[0, 0])
    add_panel_label(ax_a, "a", x=-0.30, y=1.12)

    y_ab = np.arange(len(ab_order))
    means_ab = []
    ci_lo_ab, ci_hi_ab = [], []
    pvals_ab = []
    for mk, _ in ab_order:
        st = ab14[mk]["groups"]["sc2ba_core5_pool"]["win_rate"]
        means_ab.append(st["mean_diff"] * 100.0)
        ci_lo_ab.append((st["mean_diff"] - st["ci95_lo"]) * 100.0)
        ci_hi_ab.append((st["ci95_hi"] - st["mean_diff"]) * 100.0)
        pvals_ab.append(st["wilcoxon_p"])

    bar_cols = [CATEGORICAL[1] if m < -5.0 else (CATEGORICAL[3] if m < -1.0 else NEUTRAL_GREY) for m in means_ab]
    ax_a.barh(y_ab, means_ab, height=0.60, color=bar_cols, alpha=0.82, edgecolor="#111111", linewidth=0.4, zorder=3)
    ax_a.errorbar(means_ab, y_ab, xerr=[ci_lo_ab, ci_hi_ab], fmt="none", ecolor="#111111",
                  elinewidth=0.75, capsize=2.0, zorder=5)

    # Overlay ALL 15 paired seed deltas per ablation (AP-6 compliance)
    rng = np.random.default_rng(19)
    for yi, (mk, _) in enumerate(ab_order):
        diffs = [r["diff_wr"] * 100.0 for r in ab14[mk]["groups"]["sc2ba_core5_pool"]["seed_diffs_wr"]]
        jy = rng.uniform(-0.18, 0.18, size=len(diffs))
        ax_a.scatter(diffs, yi + jy, s=11, color="#222222", alpha=0.42, edgecolor="white", linewidth=0.25, zorder=4)
        mv = means_ab[yi]
        pv = pvals_ab[yi]
        star = "*" if (pv is not None and pv < 0.05) else ""
        ax_a.text(20.5, yi, f"{mv:+.1f} pp{star}", va="center", ha="left", fontsize=5.6,
                  fontweight="bold" if abs(mv) >= 5.0 else "normal",
                  color=CATEGORICAL[1] if mv < -5.0 else "#333333")

    ax_a.axvline(0.0, color="#111111", linewidth=0.75, linestyle="--", zorder=2)
    ax_a.set_yticks(y_ab)
    ax_a.set_yticklabels([lbl for _, lbl in ab_order], fontsize=5.7)
    ax_a.invert_yaxis()
    ax_a.set_xlim(-60, 38)
    ax_a.set_xlabel(r"Paired $\Delta$ win rate vs DyIM-v3 (pp; mean $\pm$ 95% CI, $n=15$)")
    ax_a.set_title("Structural ablations on SC2BA Core-5 (v14, 198 arms)", pad=6)
    ax_a.grid(axis="x", linestyle=":", linewidth=0.4, alpha=0.5)

    # =========================================================================
    # Panel b: Per-Scenario Ablation Impact Heatmap (SC2BA Core-5 + MM-6)
    # =========================================================================
    ax_b = fig.add_subplot(gs[0, 1])
    add_panel_label(ax_b, "b", x=-0.16, y=1.12)

    cols_b = ["3m", "2s3z", "MMM", "3s5z", "1c3s5z", "MM-6"]
    mat_ab = np.zeros((len(ab_order), len(cols_b)), dtype=float)
    for ri, (mk, _) in enumerate(ab_order):
        for ci, sc in enumerate(cols_b):
            if sc == "MM-6":
                mat_ab[ri, ci] = ab14[mk]["groups"]["legacy_mm6_bot"]["win_rate"]["mean_diff"] * 100.0
            else:
                mat_ab[ri, ci] = ab14[mk]["per_scenario"][f"{sc}__pool-all9"]["mean_diff"] * 100.0

    im_b = ax_b.imshow(mat_ab, cmap=CNS_DELTA_CMAP, vmin=-30.0, vmax=30.0, aspect="auto")
    for ri in range(mat_ab.shape[0]):
        for ci in range(mat_ab.shape[1]):
            v = mat_ab[ri, ci]
            ax_b.text(ci, ri, f"{v:+.1f}", ha="center", va="center", fontsize=5.5,
                      fontweight="bold" if abs(v) >= 10.0 else "normal",
                      color="white" if abs(v) >= 18.0 else "#111111")

    ax_b.axvline(4.5, color="#333333", linewidth=0.9, linestyle="--")
    ax_b.set_xticks(np.arange(len(cols_b)))
    ax_b.set_xticklabels(cols_b, fontsize=6.2)
    ax_b.set_yticks(np.arange(len(ab_order)))
    ax_b.set_yticklabels([mk.replace("ab-", "") for mk, _ in ab_order], fontsize=5.8)
    for sp in ax_b.spines.values():
        sp.set_visible(False)
    ax_b.tick_params(length=0)
    cbar_b = fig.colorbar(im_b, ax=ax_b, fraction=0.046, pad=0.03, aspect=18)
    cbar_b.set_label(r"$\Delta$WR (pp)", fontsize=6.0)
    cbar_b.ax.tick_params(labelsize=5.5)
    ax_b.set_title("Per-scenario ablation sensitivity (pp vs DyIM-v3)", pad=6)

    # =========================================================================
    # Panel c: IM Kernel & Weighting Sensitivity (v14, 4 Maps x 3 Seeds = 72 Arms)
    # =========================================================================
    ax_c = fig.add_subplot(gs[1, 0])
    add_panel_label(ax_c, "c", x=-0.30, y=1.14)

    sens_order = [
        ("dyim-v3",       "ATIF range-adapt\n(learnable, ours)"),
        ("im-ana-weight", "Range-adapt\n(analytical wt)"),
        ("im-equal-1ch",  "Range-adapt\n(equal 1-ch)"),
        ("im-ring",       "Ring kernel\n(legacy L1)"),
        ("im-gauss-s50",  r"Gaussian $\sigma=5.0$"),
        ("im-gauss-s15",  r"Gaussian $\sigma=1.5$"),
        ("im-gauss-s30",  r"Gaussian $\sigma=3.0$"),
    ]
    sens_maps = ["3m", "2s3z", "MMM", "3s5z"]
    map_colors = [CATEGORICAL[0], CATEGORICAL[2], CATEGORICAL[1], CATEGORICAL[4]]
    map_markers = ["o", "s", "D", "^"]

    y_s = np.arange(len(sens_order))
    overall_means = []
    map_means_all = []
    for mk, _ in sens_order:
        if mk == "dyim-v3":
            mm = [sb14[sc]["mean"] * 100.0 for sc in sens_maps]
            overall_means.append(float(np.mean(mm)))
        else:
            mm = [s14[mk]["per_scenario"][sc]["mean_a"] * 100.0 for sc in sens_maps]
            overall_means.append(s14[mk]["overall_win_rate"]["mean_a"] * 100.0)
        map_means_all.append(mm)

    cols_s = [CATEGORICAL[0] if i == 0 else "#A8BDD4" for i in range(len(sens_order))]
    ax_c.barh(y_s, overall_means, height=0.60, color=cols_s, alpha=0.84, edgecolor="#111111", linewidth=0.4, zorder=2)

    # Overlay per-map means (4 distinct shapes/colors) so reader sees MMM drop & 2s3z stability (AP-6)
    for si, mm in enumerate(map_means_all):
        for mi, val in enumerate(mm):
            jy = (mi - 1.5) * 0.11
            ax_c.scatter([val], [si + jy], s=18, marker=map_markers[mi], color=map_colors[mi],
                         edgecolor="white", linewidth=0.35, zorder=5,
                         label=sens_maps[mi] if si == 0 else None)
        ax_c.text(91.5, si, f"{overall_means[si]:.1f}%",
                  va="center", ha="left", fontsize=5.6, fontweight="bold" if si == 0 else "normal",
                  color=CATEGORICAL[0] if si == 0 else "#333333")

    ax_c.axvline(overall_means[0], color=CATEGORICAL[0], linestyle=":", linewidth=0.8, zorder=1)
    ax_c.set_yticks(y_s)
    ax_c.set_yticklabels([lbl for _, lbl in sens_order], fontsize=5.7)
    ax_c.invert_yaxis()
    ax_c.set_xlim(45, 102)
    ax_c.set_xlabel("Frozen test win rate (%, 4-map mean & map points)")
    ax_c.set_title("IM kernel & weighting sensitivity (v14, 72 arms)", pad=18)
    ax_c.legend(bbox_to_anchor=(0.5, 1.01), loc="lower center", ncol=4, columnspacing=0.6, handletextpad=0.25, fontsize=5.5)
    ax_c.grid(axis="x", linestyle=":", linewidth=0.4, alpha=0.5)

    # =========================================================================
    # Panel d: v14 -> v15 Tail-Annealing Generalization Diagnostic (4 Algos)
    # =========================================================================
    ax_d = fig.add_subplot(gs[1, 1])
    add_panel_label(ax_d, "d", x=-0.16, y=1.14)

    algos = [
        ("dyim-v3__sc2ba_core5_pool",        "DyIM-v3\n(pool)"),
        ("dyim-v3-curr__sc2ba_core5_pool",   "DyIM-curr\n(pool)"),
        ("onpolicy-mappo__sc2ba_core5_pool", "MAPPO\n(pool)"),
        ("pymarl-qmix__sc2ba_core5_pool",    "QMIX\n(pool)"),
        ("pymarl-qmix__legacy_mm6_bot",      "QMIX\n(MM-6)"),
    ]
    x_an = np.arange(len(algos))
    bw_an = 0.34
    d_r100 = [ann[k]["rolling100_wr"]["mean_diff"] * 100.0 for k, _ in algos]
    d_froz = [ann[k]["frozen_wr"]["mean_diff"] * 100.0 for k, _ in algos]
    sd_r100 = [ann[k]["rolling100_wr"]["sd_diff"] / np.sqrt(ann[k]["n"]) * 100.0 for k, _ in algos]
    sd_froz = [ann[k]["frozen_wr"]["sd_diff"] / np.sqrt(ann[k]["n"]) * 100.0 for k, _ in algos]

    ax_d.bar(x_an - bw_an / 2, d_r100, width=bw_an, color=CATEGORICAL[2], alpha=0.84, yerr=sd_r100, capsize=1.8,
             error_kw={"elinewidth": 0.6, "ecolor": "#111111"}, edgecolor="#111111", linewidth=0.35, label=r"$\Delta$Train Rolling-100")
    ax_d.bar(x_an + bw_an / 2, d_froz, width=bw_an, color=CATEGORICAL[1], alpha=0.82, yerr=sd_froz, capsize=1.8,
             error_kw={"elinewidth": 0.6, "ecolor": "#111111"}, edgecolor="#111111", linewidth=0.35, label=r"$\Delta$Frozen Unseen Eval")

    # Scatter markers at means for AP-6 + crisp numeric labels
    ax_d.scatter(x_an - bw_an / 2, d_r100, s=11, color="#0B4F24", zorder=5)
    ax_d.scatter(x_an + bw_an / 2, d_froz, s=11, color="#67001F", zorder=5)
    for xi, (vr, vf, sr, sf) in enumerate(zip(d_r100, d_froz, sd_r100, sd_froz)):
        ax_d.text(xi - bw_an / 2, vr + sr + 1.2, f"{vr:+.1f}", ha="center", va="bottom", fontsize=5.2, fontweight="bold", color=CATEGORICAL[2])
        y_f = vf - sf - 1.2 if vf < 0 else vf + sf + 1.2
        ax_d.text(xi + bw_an / 2, y_f, f"{vf:+.1f}", ha="center", va="top" if vf < 0 else "bottom",
                  fontsize=5.2, fontweight="bold", color=CATEGORICAL[1] if vf < -1 else "#222222")

    ax_d.axhline(0, color="#111111", linewidth=0.7)
    ax_d.axvline(3.5, color="#888888", linestyle="--", linewidth=0.6)
    ax_d.set_xticks(x_an)
    ax_d.set_xticklabels([l for _, l in algos], fontsize=5.8)
    ax_d.set_ylim(-22, 37)
    ax_d.set_ylabel(r"v15 $-$ v14 shift (pp, mean $\pm$ SEM)")
    ax_d.set_title(r"v14$\to$v15 tail annealing ($T\to 0.08$): train vs unseen eval", pad=18)
    ax_d.legend(bbox_to_anchor=(0.5, 1.01), loc="lower center", ncol=2, columnspacing=0.8, handlelength=1.0, fontsize=5.6)
    ax_d.grid(axis="y", linestyle=":", linewidth=0.4, alpha=0.5)

    out_stem = OUT_DIR / "fig_mech4_ablation_and_kernel_sens"
    save_cns_figure(fig, out_stem)
    print(f"Generated {out_stem}.pdf and .png")


if __name__ == "__main__":
    main()
