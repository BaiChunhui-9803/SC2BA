"""
===============================================================================
ASSET CONFIRMATION TABLE (academic-figure-skill Step 4)
-------------------------------------------------------------------------------
Chart Family          | Inspected Reference Script                            | Design Adaptation
----------------------+-------------------------------------------------------+-----------------------------------------------------------
LineTrend             | assets/figures/LineTrend/plot_trend.py                | Multi-curve progress trajectories with shaded SD bands & event-gate callouts
BarComposition        | assets/figures/BarAblation/plot_bars_ablation.py      | Horizontal multi-component event breakdown across all 19 scenarios
BarAblation / Paired  | assets/figures/StackedBarScatter/plot_StackedBarScatter.py | Paired bar + jittered individual seed scatter with exact Wilcoxon p-value
===============================================================================
Figure M2: Dynamic Codebook Capacity K_t & Split/Merge/Prune Turnover (v14 deduplicated full corpus, 405 runs).
Source data: D:/Binich/project/SC2BA-Lab/hrl_v2/figures/mechanistic_v14_v15/mechanistic_stats_summary.json
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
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
    "legend.fontsize": 6.0,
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

OUT_DIR = Path(r"D:\Binich\project\SC2BA-Lab\hrl_v2\figures\mechanistic_v14_v15")
SUMMARY_JSON = OUT_DIR / "mechanistic_stats_summary.json"


def save_cns_figure(fig: plt.Figure, stem: Path) -> None:
    """Export publication-grade vector PDF + 300 DPI PNG."""
    fig.savefig(stem.with_suffix(".pdf"), dpi=300, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def add_panel_label(ax: plt.Axes, letter: str, x: float = -0.14, y: float = 1.12) -> None:
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=9, fontweight="bold",
            va="top", ha="left", color="#111111")


def p_to_stars(p: float | None) -> str:
    if p is None:
        return "n/a"
    if p < 1e-4:
        return "***"
    if p < 1e-2:
        return "**"
    if p < 0.05:
        return "*"
    return "ns"


def main() -> None:
    data = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))
    cb14 = data["batches"]["v14"]["codebook"]
    ab14 = data["batches"]["v14"]["ablation_and_sensitivity"]["ablations"]

    mm_to_inch = 1.0 / 25.4
    fig = plt.figure(figsize=(183 * mm_to_inch, 154 * mm_to_inch))
    gs = gridspec.GridSpec(
        2, 2, figure=fig,
        width_ratios=[1.02, 1.05],
        height_ratios=[1.08, 1.0],
        wspace=0.38, hspace=0.40,
    )

    # =========================================================================
    # Panel a: Dynamic K_t Trajectories Across Complexity Spectrum (v14, n=3)
    # =========================================================================
    ax_a = fig.add_subplot(gs[0, 0])
    add_panel_label(ax_a, "a", x=-0.14, y=1.18)

    grid = np.array(cb14["progress_grid"]) * 100.0
    traj_specs = [
        ("3s5z_vs_3s6z__pool-all9", "3s5z_vs_3s6z", CATEGORICAL[1], "-",  1.35),
        ("1c3s5z__pool-all9",       "1c3s5z",       CATEGORICAL[4], "-",  1.25),
        ("MMM__pool-all9",          "MMM",          CATEGORICAL[0], "-",  1.25),
        ("2s3z__pool-all9",         "2s3z",         CATEGORICAL[2], "--", 1.20),
        ("MM8m__fixed-bot",         "MM8m (bot)",   CATEGORICAL[3], "-",  1.25),
        ("MM4dist__fixed-bot",      "MM4dist (bot)",CATEGORICAL[5], "-",  1.20),
    ]

    tot_post = sum(cb14["dyim_v3_post30_events"].values())
    tot_pre = sum(cb14["dyim_v3_pre30_events"].values())
    ax_a.axvspan(0, 30, color="#EEF2F6", alpha=0.90, zorder=0)
    ax_a.axvline(30, color="#555555", linestyle=":", linewidth=0.8, zorder=1)
    ax_a.text(15, 44.5, f"Warmup gate\n(0–30%)\n{tot_pre} / {tot_post:,} events",
              ha="center", va="top", fontsize=5.6, color="#444444", linespacing=1.22)
    ax_a.axhline(48, color="#888888", linestyle="--", linewidth=0.7, zorder=1)
    ax_a.text(32, 48.8, r"$K_{\max}=48$ ceiling", fontsize=5.6, color="#555555", va="bottom")

    for key, lbl, col, ls, lw in traj_specs:
        tr = cb14["trajectories"][key]
        mean = np.array(tr["k_mean"])
        sd = np.array(tr["k_sd"])
        ax_a.fill_between(grid, np.clip(mean - sd, 4, 48), np.clip(mean + sd, 4, 48),
                          color=col, alpha=0.13, linewidth=0, zorder=2)
        ax_a.plot(grid, mean, color=col, linestyle=ls, linewidth=lw, label=lbl, zorder=3)

    ax_a.set_xlim(0, 100)
    ax_a.set_ylim(4, 53.5)
    ax_a.set_xlabel("Normalized training progress (%)")
    ax_a.set_ylabel(r"Active prototypes $K_t$ (mean $\pm$ SD, $n=3$)")
    ax_a.set_title("Adaptive capacity growth & complexity stratification", pad=22)
    ax_a.legend(bbox_to_anchor=(0.5, 1.01), loc="lower center", ncol=3,
                columnspacing=0.8, handlelength=1.4, fontsize=5.6)
    ax_a.grid(axis="y", linestyle=":", linewidth=0.4, alpha=0.5)

    # =========================================================================
    # Panel b: All-19-Scenario Split / Merge / Prune Turnover & Usage Entropy
    # =========================================================================
    ax_b = fig.add_subplot(gs[0, 1])
    add_panel_label(ax_b, "b", x=-0.27, y=1.18)

    sc_sum = cb14["scenario_summary"]
    mm6_order = ["MM4dist", "MM4distm", "MM4", "MM4m", "MM8m", "MM8"]
    sc2_order = ["3m", "5z_vs_3s", "3z_vs_3s", "5m_vs_6m", "8m", "10m_vs_11m",
                 "2s3z", "MMM", "25m", "3s5z", "MMM2", "1c3s5z", "3s5z_vs_3s6z"]
    ordered_keys = [(s, "fixed-bot") for s in mm6_order] + [(s, "pool-all9") for s in sc2_order]

    y_pos = np.arange(len(ordered_keys))
    splits = np.array([sc_sum[f"{s}__{r}"]["total_splits"]["mean"] for s, r in ordered_keys])
    merges = np.array([sc_sum[f"{s}__{r}"]["total_merges"]["mean"] for s, r in ordered_keys])
    prunes = np.array([sc_sum[f"{s}__{r}"]["total_prunes"]["mean"] for s, r in ordered_keys])
    final_k = np.array([sc_sum[f"{s}__{r}"]["final_k"]["mean"] for s, r in ordered_keys])
    norm_h = np.array([sc_sum[f"{s}__{r}"]["final_norm_entropy"]["mean"] for s, r in ordered_keys])
    labels_b = [f"{s}" for s, _ in ordered_keys]

    h_bar = 0.68
    ax_b.barh(y_pos, splits, height=h_bar, color=CATEGORICAL[0], alpha=0.88, label="Split")
    ax_b.barh(y_pos, merges, left=splits, height=h_bar, color=CATEGORICAL[3], alpha=0.90, label="Merge")
    ax_b.barh(y_pos, prunes, left=splits + merges, height=h_bar, color=CATEGORICAL[1], alpha=0.85, label="Prune")

    ax_b.axhline(5.5, color="#777777", linestyle="--", linewidth=0.6)
    ax_b.text(262, 2.2, "MM-6 (fixed-bot)", fontsize=5.5, color="#666666", ha="right", va="center", style="italic")
    ax_b.text(262, 11.2, "SC2BA-13 (pool-all9)", fontsize=5.5, color="#333333", ha="right", va="center", style="italic")

    totals = splits + merges + prunes
    for yi, tot, fk, nh in zip(y_pos, totals, final_k, norm_h):
        ax_b.text(tot + 3.0, yi, f"K={fk:.0f} ({nh:.2f})", va="center", ha="left", fontsize=5.0, color="#333333")

    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels(labels_b, fontsize=5.7)
    ax_b.set_xlim(0, 270)
    ax_b.set_xlabel("Cumulative structural events per run (mean, $n=3$)")
    ax_b.set_title(r"All-19-scenario turnover & $H/\ln K$ utilization", pad=22)
    ax_b.legend(bbox_to_anchor=(0.5, 1.01), loc="lower center", ncol=3,
                columnspacing=1.0, handlelength=1.2, fontsize=5.8)
    ax_b.grid(axis="x", linestyle=":", linewidth=0.4, alpha=0.5)

    # =========================================================================
    # Panel c: Event-Triggered Local Deltas (W=±5 updates) + Post-30% Timing
    # =========================================================================
    sub_c = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[1, 0], height_ratios=[1.22, 0.88], hspace=0.46)
    ax_c1 = fig.add_subplot(sub_c[0])
    ax_c2 = fig.add_subplot(sub_c[1])
    add_panel_label(ax_c1, "c", x=-0.19, y=1.42)

    et = cb14["event_triggered_deltas_w5"]
    metrics = [
        ("d_td_std",  r"$\Delta$TD-std"),
        ("d_ret_std", r"$\Delta$Ret-std"),
        ("d_spread",  r"$\Delta$Spread"),
    ]
    ev_types = [
        ("split", f"Split (n={et['split']['n_events']:,})", CATEGORICAL[0]),
        ("merge", f"Merge (n={et['merge']['n_events']:,})", CATEGORICAL[3]),
        ("prune", f"Prune (n={et['prune']['n_events']:,})", CATEGORICAL[1]),
    ]
    x_m = np.arange(len(metrics))
    bw = 0.25
    for ei, (ek, elbl, ecol) in enumerate(ev_types):
        means = [et[ek][mk]["mean"] * 1000.0 for mk, _ in metrics]
        sems = [et[ek][mk]["sd"] / np.sqrt(max(et[ek]["n_events"], 1)) * 1.96 * 1000.0 for mk, _ in metrics]
        pvals = [et[ek][mk]["wilcoxon_p"] for mk, _ in metrics]
        offs = x_m + (ei - 1) * bw
        ax_c1.bar(offs, means, width=bw * 0.88, color=ecol, alpha=0.88, yerr=sems,
                  capsize=1.8, error_kw={"elinewidth": 0.6, "ecolor": "#222222"}, label=elbl)
        for bx, mv, sem, pv in zip(offs, means, sems, pvals):
            st = p_to_stars(pv)
            if mv < 0:
                ax_c1.text(bx, mv - sem - 0.5, st, ha="center", va="top", fontsize=5.5,
                           color="#111111", fontweight="bold" if st != "ns" else "normal")
            else:
                ax_c1.text(bx, mv + sem + 0.4, st, ha="center", va="bottom", fontsize=5.5,
                           color="#111111", fontweight="bold" if st != "ns" else "normal")

    ax_c1.axhline(0, color="#222222", linewidth=0.6)
    ax_c1.set_xticks(x_m)
    ax_c1.set_xticklabels([ml for _, ml in metrics], fontsize=6.4)
    ax_c1.set_ylim(-13.2, 5.5)
    ax_c1.set_ylabel(r"5-update $\Delta$ ($\times 10^{-3}$)")
    ax_c1.set_title("Event-triggered heterogeneity drop (Wilcoxon signed-rank)", pad=18)
    ax_c1.legend(bbox_to_anchor=(0.5, 1.01), loc="lower center", ncol=3,
                 columnspacing=0.6, handlelength=0.9, fontsize=5.3)
    ax_c1.grid(axis="y", linestyle=":", linewidth=0.4, alpha=0.5)

    # Subpanel c2: Timing density of Split / Merge / Prune across 0-100% progress
    th = cb14["dyim_v3_timing_hist"]
    bin_centers = (np.arange(20) + 0.5) * 5.0
    for ek, ecol, ls in [("split", CATEGORICAL[0], "-"), ("merge", CATEGORICAL[3], "-"), ("prune", CATEGORICAL[1], "--")]:
        cnt = np.array(th[ek]["counts_20bins"], dtype=float)
        frac = cnt / max(cnt.sum(), 1.0) * 100.0
        ax_c2.plot(bin_centers, frac, color=ecol, linestyle=ls, linewidth=1.1, marker="o", markersize=1.9)
        ax_c2.fill_between(bin_centers, 0, frac, color=ecol, alpha=0.10)
    ax_c2.axvline(30, color="#555555", linestyle=":", linewidth=0.7)
    ax_c2.text(50, 23.2, "Split wave (30–55%)\nMerge/Prune turnover (55–100%)",
               fontsize=5.4, color="#333333", va="top", ha="left")
    ax_c2.set_xlim(0, 100)
    ax_c2.set_ylim(0, 25.5)
    ax_c2.set_xlabel("Training progress (%)")
    ax_c2.set_ylabel("Event share (%)")
    ax_c2.grid(axis="y", linestyle=":", linewidth=0.4, alpha=0.5)

    # =========================================================================
    # Panel d: Paired DyIM-v3 (Dynamic K) vs ab-fixed-k (K=8) on SC2BA Core-5
    # =========================================================================
    ax_d = fig.add_subplot(gs[1, 1])
    add_panel_label(ax_d, "d", x=-0.16, y=1.18)

    fk_grp = ab14["ab-fixed-k"]["groups"]["sc2ba_core5_pool"]["win_rate"]
    seed_rows = ab14["ab-fixed-k"]["groups"]["sc2ba_core5_pool"]["seed_diffs_wr"]

    sc_list = ["3m", "2s3z", "MMM", "3s5z", "1c3s5z", "Core-5\nMean"]
    x_sc = np.arange(len(sc_list))
    w_d = 0.34

    dyim_means, fk_means, dyim_sds, fk_sds = [], [], [], []
    for sc in ["3m", "2s3z", "MMM", "3s5z", "1c3s5z"]:
        sub = [r for r in seed_rows if r["scenario"] == sc]
        b_vals = np.array([r["base_wr"] * 100.0 for r in sub])
        a_vals = np.array([r["ab_wr"] * 100.0 for r in sub])
        dyim_means.append(b_vals.mean())
        fk_means.append(a_vals.mean())
        dyim_sds.append(b_vals.std(ddof=1))
        fk_sds.append(a_vals.std(ddof=1))
    dyim_means.append(fk_grp["mean_b"] * 100.0)
    fk_means.append(fk_grp["mean_a"] * 100.0)
    dyim_sds.append(fk_grp["sd_b"] / np.sqrt(fk_grp["n"]) * 100.0)
    fk_sds.append(fk_grp["sd_a"] / np.sqrt(fk_grp["n"]) * 100.0)

    ax_d.bar(x_sc - w_d / 2, dyim_means, width=w_d, color=CATEGORICAL[0], alpha=0.82,
             edgecolor="#111111", linewidth=0.4, label=r"DyIM-v3 (Dynamic $K_t \leq 48$)")
    ax_d.bar(x_sc + w_d / 2, fk_means, width=w_d, color=NEUTRAL_GREY, alpha=0.75,
             edgecolor="#111111", linewidth=0.4, label=r"ab-fixed-k (Fixed $K=8$)")

    rng = np.random.default_rng(7)
    for si, sc in enumerate(["3m", "2s3z", "MMM", "3s5z", "1c3s5z"]):
        sub = [r for r in seed_rows if r["scenario"] == sc]
        for r in sub:
            jx = float(rng.uniform(-0.045, 0.045))
            x1 = si - w_d / 2 + jx
            x2 = si + w_d / 2 + jx
            y1 = r["base_wr"] * 100.0
            y2 = r["ab_wr"] * 100.0
            ax_d.plot([x1, x2], [y1, y2], color="#555555", linewidth=0.45, alpha=0.55, zorder=4)
            ax_d.scatter([x1], [y1], s=14, color="#0D3B66", edgecolor="white", linewidth=0.35, zorder=5)
            ax_d.scatter([x2], [y2], s=14, color="#444444", edgecolor="white", linewidth=0.35, zorder=5)

    ax_d.errorbar([5 - w_d / 2, 5 + w_d / 2], [dyim_means[-1], fk_means[-1]],
                  yerr=[dyim_sds[-1], fk_sds[-1]], fmt="none", ecolor="#111111", elinewidth=0.8, capsize=2.2, zorder=6)
    ax_d.axvline(4.5, color="#888888", linestyle="--", linewidth=0.6)

    y_br = 89.0
    ax_d.plot([5 - w_d / 2, 5 - w_d / 2, 5 + w_d / 2, 5 + w_d / 2], [y_br - 2.0, y_br, y_br, y_br - 2.0],
              color="#111111", linewidth=0.7)
    ax_d.text(5.0, y_br + 1.5, f"+12.7 pp*\n(p={fk_grp['wilcoxon_p']:.3f})",
              ha="center", va="bottom", fontsize=5.7, fontweight="bold", color=CATEGORICAL[0])

    ax_d.set_xticks(x_sc)
    ax_d.set_xticklabels(sc_list, fontsize=6.2)
    ax_d.set_ylim(0, 108)
    ax_d.set_ylabel("Frozen test win rate (%, pool-all9)")
    ax_d.set_title("Dynamic capacity gain vs fixed codebook ($n=15$ paired)", pad=18)
    ax_d.legend(bbox_to_anchor=(0.5, 1.01), loc="lower center", ncol=2,
                columnspacing=0.8, handlelength=1.0, fontsize=5.6)
    ax_d.grid(axis="y", linestyle=":", linewidth=0.4, alpha=0.5)

    out_stem = OUT_DIR / "fig_mech2_codebook_dynamics"
    save_cns_figure(fig, out_stem)
    print(f"Generated polished {out_stem}.pdf and .png")


if __name__ == "__main__":
    main()
