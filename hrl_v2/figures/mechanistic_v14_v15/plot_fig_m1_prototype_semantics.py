"""
===============================================================================
ASSET CONFIRMATION TABLE (academic-figure-skill Step 4)
-------------------------------------------------------------------------------
Chart Family          | Inspected Reference Script                            | Design Adaptation
----------------------+-------------------------------------------------------+-----------------------------------------------------------
Heatmap / Spatial Map | assets/figures/heatmap/plot_comparison.py             | Diverging ATIF balance field B(p) + E(p) contour & real unit scatter gallery
Manifold / Embedding  | assets/figures/Manifold/plot_manifold.py              | 2D PCA continuous latent manifold z_cont colored by discounted return-to-go
BarAblation / Paired  | assets/figures/StackedBarScatter/plot_StackedBarScatter.py | Grouped variance-explained eta^2 bars with per-model scatter dots & permutation null
Heatmap / Matrix      | assets/figures/ConfusionMatrix/plot_SectorConfusionMatrix.py | Cross-opponent reuse matrix & P(skill | prototype) conditional heatmap
===============================================================================
Figure M1: Discrete Prototype Tactical Semantics, Cross-Opponent Reuse & Reward-Alignment Consistency.
Source data: D:/Binich/project/SC2BA-Lab/hrl_v2/figures/mechanistic_v14_v15/probe_outputs/ & mechanistic_probe_summary.json
"""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
import numpy as np
from sklearn.decomposition import PCA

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

CNS_DIV_CMAP = LinearSegmentedColormap.from_list("cns_div", list(reversed(DIVERGING)))
CNS_SEQ_BLUE = LinearSegmentedColormap.from_list("cns_blue", ["#F7FAFC", "#C6DBEF", "#6BAED6", "#2171B5", "#08306B"])
CNS_SEQ_PURP = LinearSegmentedColormap.from_list("cns_purp", ["#FAF7FC", "#DADAEB", "#9E9AC8", "#762A83", "#3F007D"])

OUT_DIR = Path(r"D:\Binich\project\SC2BA-Lab\hrl_v2\figures\mechanistic_v14_v15")
PROBE_DIR = OUT_DIR / "probe_outputs"
SUMMARY_JSON = OUT_DIR / "mechanistic_probe_summary.json"


def save_cns_figure(fig: plt.Figure, stem: Path) -> None:
    """Export publication-grade vector PDF + 300 DPI PNG."""
    fig.savefig(stem.with_suffix(".pdf"), dpi=300, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def add_panel_label(ax: plt.Axes, letter: str, x: float = -0.14, y: float = 1.12) -> None:
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=9, fontweight="bold",
            va="top", ha="left", color="#111111")


def plot_battlefield_snap(ax: plt.Axes, snap: dict, im4: np.ndarray, title_line1: str, title_line2: str) -> None:
    """Render real 4-ch ATIF Balance B(p) + Engagement E(p) contours + real unit positions."""
    bal = im4[3]  # [-1, +1]: +1 ally dominance, -1 enemy dominance
    eng = im4[2]  # >= 0 engagement zone
    ax.imshow(bal, cmap=CNS_DIV_CMAP, vmin=-0.85, vmax=0.85, origin="upper",
              extent=[-1.0, 1.0, 1.0, -1.0], interpolation="bilinear")
    if float(np.max(eng)) > 0.03:
        xs = np.linspace(-1.0, 1.0, eng.shape[1])
        ys = np.linspace(-1.0, 1.0, eng.shape[0])
        lvls = np.linspace(float(np.max(eng)) * 0.35, float(np.max(eng)) * 0.85, 3)
        ax.contour(xs, ys, eng, levels=lvls, colors="#222222", linewidths=0.55, alpha=0.75)

    role_marker = {"light_ranged": "o", "heavy_ranged": "s", "medivac": "P", "melee": "D"}
    for u in snap["allies"]:
        mk = role_marker.get(u["role"], "o")
        sz = 26 if u["role"] == "medivac" else (22 if u["role"] == "heavy_ranged" else 16)
        ax.scatter(u["gx"], u["gy"], s=sz, marker=mk,
                   color=CATEGORICAL[0], edgecolor="white", linewidth=0.5, zorder=5)
    for u in snap["enemies"]:
        mk = role_marker.get(u["role"], "^")
        sz = 24 if u["role"] == "medivac" else (20 if u["role"] == "heavy_ranged" else 15)
        ax.scatter(u["gx"], u["gy"], s=sz, marker=mk,
                   color=CATEGORICAL[1], edgecolor="white", linewidth=0.5, zorder=5)

    ax.set_xlim(-0.56, 0.56)
    ax.set_ylim(0.56, -0.56)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.5)
        sp.set_color("#888888")
    ax.set_title(f"{title_line1}\n{title_line2}", fontsize=6.0, pad=3, linespacing=1.15)


def main() -> None:
    ps = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))
    mmm_res = json.loads((PROBE_DIR / "MMM_s303_dyim" / "probe_result.json").read_text(encoding="utf-8"))
    mmm_z = np.load(PROBE_DIR / "MMM_s303_dyim" / "z_cont.npz")["z_cont"]
    mmm_grids = np.load(PROBE_DIR / "MMM_s303_dyim" / "exemplar_grids.npz")

    mm_to_inch = 1.0 / 25.4
    fig = plt.figure(figsize=(183 * mm_to_inch, 162 * mm_to_inch))
    outer = gridspec.GridSpec(3, 1, figure=fig, height_ratios=[0.98, 1.05, 1.02], hspace=0.40)

    # =========================================================================
    # Panel a (Row 0): 4-Phase Tactical Prototype Gallery on Real MMM Snapshots
    # =========================================================================
    gs_a = gridspec.GridSpecFromSubplotSpec(1, 4, subplot_spec=outer[0], wspace=0.14)
    gallery_specs = [
        ("12", "P12: Opening Push",       0, "V=+11.5, M=3, s0"),
        ("32", "P32: Peak Contact Brawl", 1, "V=+6.7, d=2.7, s0"),
        ("15", "P15: Mid-Battle Switch",  2, "V=+4.0, s0/s5"),
        ("4",  "P4: Endgame Retreat",     0, "V=+0.5, M=1.8, s5/s4"),
    ]
    used_opps = set()
    for idx, (pid_str, lbl, pref_idx, sub_stat) in enumerate(gallery_specs):
        ax_g = fig.add_subplot(gs_a[idx])
        if idx == 0:
            add_panel_label(ax_g, "a", x=-0.16, y=1.24)
        cands = mmm_res["proto_exemplars"].get(pid_str, [])
        # Pick distinct opponent across the 4 gallery panels when possible
        chosen = None
        for c in cands:
            if c["opponent"] not in used_opps:
                chosen = c
                break
        if chosen is None:
            chosen = cands[min(pref_idx, len(cands) - 1)]
        used_opps.add(chosen["opponent"])
        im4 = mmm_grids[f"{chosen['key']}_im4"]
        plot_battlefield_snap(
            ax_g, chosen, im4,
            lbl,
            f"vs {chosen['opponent']} | {sub_stat}",
        )
        # Bottom mini badge with ally vs enemy count
        ax_g.text(0.03, 0.04, f"{len(chosen['allies'])}v{len(chosen['enemies'])}",
                  transform=ax_g.transAxes, fontsize=5.5, fontweight="bold",
                  color="#111111", bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.78))

    # Shared compact legend above Panel a
    legend_elems = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=CATEGORICAL[0], markersize=4.5, label="Ally Marine"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor=CATEGORICAL[0], markersize=4.5, label="Ally Marauder"),
        Line2D([0], [0], marker="P", color="w", markerfacecolor=CATEGORICAL[0], markersize=5.0, label="Ally Medivac"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=CATEGORICAL[1], markersize=4.5, label="Enemy unit"),
        Line2D([0], [0], color="#222222", lw=0.8, label=r"$E(p)$ engage contour"),
    ]
    fig.legend(handles=legend_elems, bbox_to_anchor=(0.50, 0.955), loc="lower center",
               ncol=5, frameon=False, fontsize=5.8, columnspacing=1.0, handletextpad=0.4)

    # =========================================================================
    # Row 1: Panel b (2D PCA Latent Manifold) + Panel c (Variance Explained eta^2)
    # =========================================================================
    gs_mid = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1], width_ratios=[1.05, 1.15], wspace=0.32)

    # Panel b: 2D PCA of z_cont colored by actual discounted return-to-go R_ep_rem
    ax_b = fig.add_subplot(gs_mid[0])
    add_panel_label(ax_b, "b", x=-0.16, y=1.14)

    recs = mmm_res["macro_records"]
    pids = np.array([r["proto_id"] for r in recs], dtype=int)
    r_rem = np.array([r["R_ep_rem"] for r in recs], dtype=float)

    pca = PCA(n_components=2, random_state=42)
    xy = pca.fit_transform(mmm_z)
    ev = pca.explained_variance_ratio_ * 100.0

    vmax = float(np.percentile(np.abs(r_rem), 97))
    sc = ax_b.scatter(xy[:, 0], xy[:, 1], c=r_rem, cmap=CNS_DIV_CMAP,
                      vmin=-vmax * 0.4, vmax=vmax, s=9, alpha=0.72, edgecolors="none", rasterized=True)
    cbar = fig.colorbar(sc, ax=ax_b, fraction=0.045, pad=0.03, aspect=18)
    cbar.set_label(r"Actual return $R_{\mathrm{rem}}$", fontsize=6.0)
    cbar.ax.tick_params(labelsize=5.6)

    # Annotate key prototype centroids on the manifold (direct label)
    ann_protos = [
        (12, "P12 (Push)",     (-0.58, 0.36)),
        (32, "P32 (Brawl)",    (0.20, -0.32)),
        (15, "P15 (Switch)",   (0.18, 0.32)),
        (14, "P14 (Skirmish)", (-0.25, -0.44)),
        (4,  "P4 (Retreat)",   (0.24, 0.08)),
    ]
    for pid_i, plbl, (dx, dy) in ann_protos:
        m = (pids == pid_i)
        if not np.any(m):
            continue
        cx, cy = float(xy[m, 0].mean()), float(xy[m, 1].mean())
        ax_b.scatter([cx], [cy], s=36, facecolor="none", edgecolor="#111111", linewidth=1.0, zorder=6)
        ax_b.annotate(
            plbl, xy=(cx, cy), xytext=(cx + dx, cy + dy),
            fontsize=5.6, fontweight="bold", color="#111111",
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="#666666", lw=0.45, alpha=0.88),
            arrowprops=dict(arrowstyle="-", color="#333333", lw=0.6),
            zorder=7,
        )

    ax_b.set_xlabel(f"Latent PC1 ({ev[0]:.1f}% var.)")
    ax_b.set_ylabel(f"Latent PC2 ({ev[1]:.1f}% var.)")
    ax_b.set_title(r"Prototype manifold ($z_{\mathrm{cont}}$, MMM $n=1,036$)", pad=6)
    ax_b.grid(linestyle=":", linewidth=0.35, alpha=0.45)

    # Panel c: Within-Prototype Variance Explained (eta^2) DyIM-v3 vs ab-no-im vs Permutation Null
    ax_c = fig.add_subplot(gs_mid[1])
    add_panel_label(ax_c, "c", x=-0.16, y=1.14)

    dyim_arms = ["MMM_s303_dyim", "1c3s5z_s303_dyim", "2s3z_s202_dyim"]
    noim_arms = ["MMM_s303_no_im", "1c3s5z_s303_no_im", "2s3z_s202_no_im"]
    feat_specs = [
        ("V_upper",       r"$V_t$"),
        ("R_ep_rem",      r"$R_{\mathrm{rem}}$"),
        ("ep_progress",   "Progress"),
        ("d_min",         r"$d_{\min}$"),
        ("engage_mean",   r"Engage $E$"),
        ("hp_ratio_diff", r"$\Delta$HP"),
    ]
    x_f = np.arange(len(feat_specs))
    bw = 0.27

    dyim_m, noim_m, perm_m = [], [], []
    dyim_pts, noim_pts = [], []
    for fk, _ in feat_specs:
        dv = [ps[a]["consistency"][fk]["eta2"] for a in dyim_arms]
        nv = [ps[a]["consistency"][fk]["eta2"] for a in noim_arms]
        pv = [ps[a]["consistency"][fk]["perm_eta2"] for a in dyim_arms]
        dyim_m.append(float(np.mean(dv)))
        noim_m.append(float(np.mean(nv)))
        perm_m.append(float(np.mean(pv)))
        dyim_pts.append(dv)
        noim_pts.append(nv)

    ax_c.bar(x_f - bw, dyim_m, width=bw * 0.92, color=CATEGORICAL[0], alpha=0.86,
             edgecolor="#111111", linewidth=0.35, label="DyIM-v3 (ATIF, 3 maps)")
    ax_c.bar(x_f, noim_m, width=bw * 0.92, color=CATEGORICAL[3], alpha=0.82,
             edgecolor="#111111", linewidth=0.35, label="ab-no-im (No IM, 3 maps)")
    ax_c.bar(x_f + bw, perm_m, width=bw * 0.92, color=NEUTRAL_GREY, alpha=0.72,
             edgecolor="#111111", linewidth=0.35, label="Random permutation null")

    # Individual map scatter points overlaid (AP-6 compliance)
    markers_m = ["o", "s", "^"]
    for fi in range(len(feat_specs)):
        for mi in range(3):
            ox = (mi - 1) * 0.055
            ax_c.scatter([fi - bw + ox], [dyim_pts[fi][mi]], s=13, marker=markers_m[mi],
                         color="#08306B", edgecolor="white", linewidth=0.3, zorder=5)
            ax_c.scatter([fi + ox], [noim_pts[fi][mi]], s=13, marker=markers_m[mi],
                         color="#8C510A", edgecolor="white", linewidth=0.3, zorder=5)

    # Highlight +0.066 return alignment and E consistency clearly above all scatter dots
    ax_c.text(1 - bw / 2, 0.94, "+0.066", ha="center", va="bottom",
              fontsize=5.5, fontweight="bold", color=CATEGORICAL[0])
    ax_c.text(4 - bw, 0.93, "0.78", ha="center", va="bottom",
              fontsize=5.5, fontweight="bold", color=CATEGORICAL[0])

    ax_c.set_xticks(x_f)
    ax_c.set_xticklabels([fl for _, fl in feat_specs], fontsize=6.3)
    ax_c.set_ylim(0, 1.15)
    ax_c.set_ylabel(r"Variance explained $\eta^2$ (ANOVA $R^2$)")
    ax_c.set_title(r"Within-prototype tactical & value consistency ($p<10^{-150}$)", pad=18)
    ax_c.legend(bbox_to_anchor=(0.5, 1.01), loc="lower center", ncol=3,
                columnspacing=0.6, handlelength=0.95, fontsize=5.3)
    ax_c.grid(axis="y", linestyle=":", linewidth=0.4, alpha=0.5)

    # =========================================================================
    # Row 2: Panel d — Cross-Opponent Reuse Matrix (d1) + k* -> Skill Coupling (d2)
    # =========================================================================
    gs_bot = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[2], width_ratios=[1.25, 0.95], wspace=0.28)
    ax_d1 = fig.add_subplot(gs_bot[0])
    ax_d2 = fig.add_subplot(gs_bot[1])
    add_panel_label(ax_d1, "d", x=-0.16, y=1.16)

    # Top 8 prototypes of MMM_s303_dyim ordered chronologically by mean ep_progress
    top8 = sorted(ps["MMM_s303_dyim"]["top_proto_profiles"][:8], key=lambda x: x["ep_progress_mean"])
    opp_order = ["bot", "qmix", "vdn", "dop", "fop", "qplex", "coma", "iql", "qtran"]
    reused_lookup = {x["proto_id"]: x for x in ps["MMM_s303_dyim"]["cross_opponent_reuse"]["top_protos"]}

    mat_opp = np.zeros((len(top8), len(opp_order)), dtype=float)
    row_lbls = []
    for ri, prof in enumerate(top8):
        pid_i = prof["proto_id"]
        row_lbls.append(f"P{pid_i} (t={prof['ep_progress_mean']:.2f})")
        od = reused_lookup.get(pid_i, {}).get("opp_dist", {})
        tot = max(sum(od.values()), 1)
        for ci, opp in enumerate(opp_order):
            mat_opp[ri, ci] = od.get(opp, 0) / tot * 100.0

    im1 = ax_d1.imshow(mat_opp, cmap=CNS_SEQ_BLUE, vmin=0, vmax=35, aspect="auto")
    for ri in range(mat_opp.shape[0]):
        for ci in range(mat_opp.shape[1]):
            v = mat_opp[ri, ci]
            if v >= 1.0:
                ax_d1.text(ci, ri, f"{v:.0f}", ha="center", va="center", fontsize=5.1,
                           color="white" if v > 19 else "#111111")
    ax_d1.set_xticks(np.arange(len(opp_order)))
    ax_d1.set_xticklabels([o.upper() for o in opp_order], fontsize=5.6, rotation=28, ha="right")
    ax_d1.set_yticks(np.arange(len(top8)))
    ax_d1.set_yticklabels(row_lbls, fontsize=5.8)
    for sp in ax_d1.spines.values():
        sp.set_visible(False)
    ax_d1.tick_params(length=0)
    co = ps["MMM_s303_dyim"]["cross_opponent_reuse"]
    ax_d1.set_title(f"Cross-opponent reuse (% visits; {co['mean_distinct_opps']:.1f}/9 opps, norm H={co['mean_norm_opp_entropy']:.2f})",
                    fontsize=6.8, pad=6)

    # Subpanel d2: P(skill_id | prototype k*) across the exact same 8 chronologically ordered prototypes
    sk_cols = [0, 4, 5, 1]
    sk_names = ["s0\nPush/Fire", "s4\nMed/Hold", "s5\nKite/Def", "s1\nAux"]
    mat_sk = np.zeros((len(top8), len(sk_cols)), dtype=float)
    for ri, prof in enumerate(top8):
        sd = prof["skill_dist"]
        tot = max(sum(sd.values()), 1)
        for ci, sk_i in enumerate(sk_cols):
            mat_sk[ri, ci] = sd.get(str(sk_i), 0) / tot * 100.0

    ax_d2.imshow(mat_sk, cmap=CNS_SEQ_PURP, vmin=0, vmax=100, aspect="auto")
    for ri in range(mat_sk.shape[0]):
        for ci in range(mat_sk.shape[1]):
            v = mat_sk[ri, ci]
            if v >= 1.0:
                ax_d2.text(ci, ri, f"{v:.0f}%", ha="center", va="center", fontsize=5.3,
                           color="white" if v > 52 else "#111111", fontweight="bold" if v >= 50 else "normal")
    ax_d2.set_xticks(np.arange(len(sk_cols)))
    ax_d2.set_xticklabels(sk_names, fontsize=5.8)
    ax_d2.set_yticks(np.arange(len(top8)))
    ax_d2.set_yticklabels([f"M={p['M_mean']:.1f}" for p in top8], fontsize=5.7)
    for sp in ax_d2.spines.values():
        sp.set_visible(False)
    ax_d2.tick_params(length=0)
    hc_d = ps["MMM_s303_dyim"]["hierarchy_coupling"]["nmi_proto_skill"]
    hc_n = ps["MMM_s303_no_im"]["hierarchy_coupling"]["nmi_proto_skill"]
    ax_d2.set_title(f"Hierarchical coupling $P(z_{{\\mathrm{{skill}}}} \\mid k^*)$ (NMI={hc_d:.2f} vs {hc_n:.2f} no-IM)",
                    fontsize=6.8, pad=6)

    out_stem = OUT_DIR / "fig_mech1_prototype_semantics"
    save_cns_figure(fig, out_stem)
    print(f"Generated {out_stem}.pdf and .png")


if __name__ == "__main__":
    main()
