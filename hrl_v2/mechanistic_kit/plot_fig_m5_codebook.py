# Academic Figure Skill Asset Confirmation (verified against assets/figures/)
# M5a: paired win-rate differences → BarAblation/plot_bar_ablation.py → param inherit (reference line).
# M5b–d: per-arm observations → PairedBoxScatter/plot_PairedBoxScatter1.R → param inherit (all points).
# M6a–b: capacity sweeps → LineTrend/plot_sweep.py → param inherit (ordered lines, separate outcomes).
# These assets contain unrelated preaggregated or two-condition series. Plot actual matched map/seed rows as vectors.
import argparse
import csv
from pathlib import Path
from statistics import mean, stdev

from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import matplotlib.pyplot as plt
import numpy as np

# Academic Figure Skill Typography Baseline — COPY VERBATIM, place at TOP of script
import matplotlib as mpl
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans"],
    "font.size": 8,
    "axes.titlesize": 8,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 8,
    "figure.titlesize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.6,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "legend.frameon": False,
})

# Academic Figure Skill Nature/Cell/Science Color Palette -- COPY VERBATIM
CATEGORICAL = ["#2166AC", "#B2182B", "#1B7837", "#F1A340", "#762A83", "#666666"]
CATEGORICAL_EXTENDED = [
    "#2166AC", "#B2182B", "#1B7837", "#F1A340", "#762A83", "#666666",
    "#4393C3", "#D6604D", "#5AAE61", "#B35806", "#9970AB", "#999999",
]
DIVERGING = ["#2166AC", "#F7F7F7", "#B2182B"]
SEQUENTIAL  = ["#F7FBFF", "#6BAED6", "#08306B"]
ACCENT_RED  = "#B2182B"
GREY        = "#999999"
BLACK       = "#222222"

# Academic Figure Skill Export Baseline — COPY VERBATIM
mpl.rcParams.update({
    "pdf.fonttype": 42,         # TrueType font embedding
    "svg.fonttype": "none",     # editable text in SVG
    "savefig.bbox": "tight",    # trim whitespace
    "savefig.dpi": 300,
})

def save_cns_figure(fig, filename):
    """Standard Academic Figure Skill export: vector PDF + 300dpi PNG preview."""
    fig.savefig(f"{filename}.pdf", bbox_inches="tight", dpi=300)
    fig.savefig(f"{filename}.png", bbox_inches="tight", dpi=300)

SCENARIOS = ("MMM", "1c3s5z", "3s5z_vs_3s6z")
fig_width_mm = 183
COLORS = (CATEGORICAL[0], CATEGORICAL[1], CATEGORICAL[4])
SHAPES = ("o", "s", "^")
SEEDS = (101, 202, 303)
METHODS = ("dyim-v3", "ab-no-split", "ab-no-merge", "ab-no-prune", "ab-fixed-k")
LABELS = ("Full", "No split", "No merge", "No prune", "Fixed 8")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def observations(ax, rows, methods, value, maps=SCENARIOS, conditional=False):
    """Small deterministic offsets preserve every replicate, including identical outcomes."""
    for i, method in enumerate(methods):
        for j, scenario in enumerate(maps):
            points = [r for r in rows if r["method"] == method and r["scenario"] == scenario]
            if len(points) != 3:
                raise ValueError(f"Expected all three seeds for {method}/{scenario}")
            for r in points:
                if conditional and not r[value]:
                    continue
                offset = .20*(j-(len(maps)-1)/2)+.045*(SEEDS.index(int(r["seed"]))-1)
                hollow = (r.get("primary_pair")=="False" if "primary_pair" in r else r.get("host_os")=="Windows")
                ax.scatter(i+offset, float(r[value]), s=16, marker=SHAPES[j],
                           facecolors="none" if hollow else COLORS[j], edgecolors=COLORS[j] if hollow else "white",
                           linewidth=.8 if hollow else .3, zorder=4)
            measured = [float(r[value]) for r in points if r[value] != ""]
            if measured:
                c = i+.20*(j-(len(maps)-1)/2)
                ax.plot([c-.08,c+.08], [mean(measured)]*2, color=COLORS[j], lw=1.1)
    ax.set_xlim(-.56,len(methods)-.44)


def label(ax, letter, title):
    ax.set_title(title, loc="left", fontweight="bold", pad=7)
    ax.text(-.16,1.07,letter,transform=ax.transAxes,fontsize=10,fontweight="bold",va="bottom")
    ax.tick_params(length=3)


def legend(fig, maps):
    handles = [Line2D([],[],linestyle="none",marker=SHAPES[i],markerfacecolor=COLORS[i],
                      markeredgecolor="none",markersize=5,label=s) for i,s in enumerate(maps)]
    fig.legend(bbox_to_anchor=(.5,.997),handles=handles,loc="upper center",ncol=len(maps),
               frameon=False,columnspacing=1.6,handletextpad=.35)


def export(fig, stem):
    # Lock the production page width to 183 mm even when the tight exporter trims whitespace.
    fig.add_artist(Rectangle((0,0),1,1,transform=fig.transFigure,
                             facecolor="none",edgecolor="none",clip_on=False))
    with mpl.rc_context({"savefig.pad_inches":0}):
        save_cns_figure(fig, stem)
    plt.close(fig)


def make_operations(data, out):
    rows = read_csv(data/"arms.csv")
    pairs = read_csv(data/"paired_effects.csv")
    tests = read_csv(data/"wilcoxon_holm.csv")
    if len(rows)!=45 or len(pairs)!=36 or len(tests)!=3:
        raise ValueError("Full 3-map, 3-seed, 5-method results are required for Figure M5")
    fig, axes = plt.subplots(2,2,figsize=(fig_width_mm/25.4,133/25.4))
    fig.subplots_adjust(left=.103,right=.975,bottom=.096,top=.855,wspace=.37,hspace=.56)
    legend(fig,SCENARIOS)
    a,b,c,d = axes.flat
    label(a,"a","Contribution to frozen performance")
    a.axhline(0,color=GREY,ls="--",lw=.7,zorder=0)
    observations(a,pairs,METHODS[1:4],"delta_all9_pp")
    a.set_xticks(range(3),["Split","Merge","Prune"])
    a.set_ylabel("Full − ablated win rate (pp)")
    label(b,"b","Final codebook size")
    observations(b,rows,METHODS,"k_final")
    b.axhline(48,color=GREY,ls="--",lw=.7,zorder=0)
    b.set(ylim=(0,51),yticks=[0,8,16,32,48],ylabel="Active prototypes")
    label(c,"c","Final codebook utilization")
    observations(c,rows,METHODS,"entropy_util")
    c.set(ylim=(-.02,1.03),ylabel="Normalized usage entropy")
    label(d,"d","Splits after reaching capacity")
    observations(d,rows,METHODS,"splits_per_100_postcap_updates",conditional=True)
    d.set_ylabel("Splits per 100 later updates")
    d.set_ylim(bottom=0)
    for i,m in enumerate(METHODS):
        eligible = sum(r["method"]==m and r["splits_per_100_postcap_updates"]!="" for r in rows)
        d.text(i, .98, f"{eligible}/9", transform=d.get_xaxis_transform(),
               ha="center",va="top",fontsize=6,color=BLACK)
    d.margins(y=.24)
    for x in (b,c,d):
        x.set_xticks(range(5),LABELS,rotation=23,ha="right",rotation_mode="anchor")
    fig.text(.50,.008,"Open symbols: unmatched platform/device (a); Windows B97425 (b–d). Linux reference: B69232.",
             ha="center",va="bottom",fontsize=6)
    out.mkdir(parents=True,exist_ok=True)
    export(fig,out/"fig_mech5_independent_codebook_operations")
    lines = ["# Figure M5 · Statistics & Reproducibility Report","",
             "主要终点为九对手池冻结胜率，每个 checkpoint 108 局。3 张地图、每图 3 个训练种子、5 个方法共 45 个最终模型。30 臂来自 v18，另 15 臂复用 v14。每项操作有 9 个同图、同种子、同预算的候选配对，主检验按实测引擎、操作系统和设备筛选。",
             "", "a 显示完整模型减去各单操作消融的胜率差，以百分点计。空心点代表引擎、系统或设备未完全匹配的描述性差值，实心点进入主检验。b–d 的空心点为 Windows B97425，实心点为 Linux B69232。b、c 分别为终局有效容量与归一化使用熵。短线为该地图可用种子的均值。",
             "", "d 中的触顶指一次更新结束时确实观测到 K=48。只对触顶后仍有更新的运行计算再分裂率，分子取累计分裂计数的差，分母取后续更新数。每个方法上方给出定义域内的模型数 / 9。深灰虚线分别标出零差与码本上限。",
             "", "| 操作 | 同平台 n / 总配对 | 非零配对 | 平均差 ± 样本 SD（pp） | 中位差（pp） | W | 双侧精确 p | Holm p |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for t in tests:
        def fmt(key):
            return f"{float(t[key]):.2f}" if t[key] else "—"
        lines.append(f"| {t['operation']} | {t['n_pairs']}/{t['n_all']} | {t['n_nonzero']} | "
                     f"{fmt('mean_full_minus_ablated_pp')} ± {fmt('sd_pp')} | {fmt('median_pp')} | "
                     f"{t['W']} | {t['p_exact'] or '—'} | {t['p_holm'] or '—'} |")
    lines += ["", "双侧 Wilcoxon 符号秩检验对非零胜场差枚举所有符号，绝对值并列取中秩。三项预定操作检验使用 Holm 校正。地图和种子的配对单位固定，单个冻结对局和宏步不作为独立训练样本。结论限于这些地图、对手池和训练预算。",
              "", "arms.csv 含所有原始结果目录、硬件后端、实跑预算与触顶分母。paired_effects.csv 记录配对，wilcoxon_holm.csv 记录原始及校正 p 值。各训练臂均为从头训练。"]
    (out/"M5_统计与复现.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


def make_capacity(data,out):
    rows=read_csv(data/"capacity_arms.csv")
    if len(rows)!=30: raise ValueError("Complete capacity scan required")
    methods=("ab-fixed-k","ab-fixed-k16","ab-fixed-k32","ab-fixed-k48","dyim-v3")
    labels=["8 (L)","16 (W)","32 (W)","48 (W)","Dyn (L)"]
    anchor_file=data/"windows_full_anchors.csv"
    if anchor_file.exists() and len(read_csv(anchor_file))==6:
        rows+=read_csv(anchor_file);methods+=("dyim-v3-win-anchor",);labels+=["Dyn (W)"]
    maps=SCENARIOS[:2]
    fig,axes=plt.subplots(1,2,figsize=(fig_width_mm/25.4,77/25.4))
    fig.subplots_adjust(left=.1,right=.975,bottom=.19,top=.77,wspace=.30)
    legend(fig,maps)
    for ax,v,title,unit,letter in zip(axes,("all9_pct","entropy_util"),
            ("Frozen performance","Codebook utilization"),("All-9 win rate (%)","Normalized usage entropy"),"ab"):
        label(ax,letter,title)
        observations(ax,rows,methods,v,maps)
        for j,sc in enumerate(maps):
            ys=[mean(float(r[v]) for r in rows if r["method"]==m and r["scenario"]==sc) for m in methods[1:4]]
            ax.plot(np.arange(1,4)+.20*(j-.5),ys,lw=1,color=COLORS[j],zorder=1)
        ax.axvline(3.51,color=GREY,ls=":",lw=.7)
        ax.set_xticks(range(len(methods)),labels)
        ax.set_xlabel("Fixed prototype capacity");ax.set_ylabel(unit)
        ax.set_ylim((-.02,1.03) if v=="entropy_util" else (-2,102))
    out.mkdir(parents=True,exist_ok=True)
    export(fig,out/"fig_mech6_fixed_capacity")
    report = ["# Figure M6 · Statistics & Reproducibility Report","",
              "MMM 与 1c3s5z 各 3 个种子，每个模型终局冻结 108 局。L 为 Linux B69232，W 为 Windows B97425；连线只连接 Windows 上 K=16、32、48 的同图均值。历史 Linux K=8 和动态码本是跨引擎描述性参照。六个可选 Windows 动态锚点齐备后另列 Dyn (W)，用于同图、同种子、同设备的同引擎比较。使用熵按终局有效容量归一化。",
              "", "| 地图 | 设置 | n | All-9 均值 ± 样本 SD（%） | 归一化熵均值 ± 样本 SD |",
              "|---|---|---:|---:|---:|"]
    for sc in maps:
        for m in methods:
            group=[r for r in rows if r["method"]==m and r["scenario"]==sc]
            win=[float(r["all9_pct"]) for r in group];ent=[float(r["entropy_util"]) for r in group]
            report.append(f"| {sc} | {m} | {len(group)} | {mean(win):.2f} ± {stdev(win):.2f} | {mean(ent):.3f} ± {stdev(ent):.3f} |")
    report += ["","该扫描用于描述容量响应趋势。每图 n=3，未对多档容量作探索性显著性排序。逐臂预算、路径和终局计数见 capacity_arms.csv。"]
    (out/"M6_统计与复现.md").write_text("\n".join(report)+"\n",encoding="utf-8")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("study",choices=("operations","capacity"))
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    (make_operations if a.study=="operations" else make_capacity)(a.data,a.out)
