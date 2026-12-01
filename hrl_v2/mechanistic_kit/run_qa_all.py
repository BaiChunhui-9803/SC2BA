"""Run all 15 automated Pass 0 & Pass 1 checks from academic-figure-skill/scripts/qa_validator.py."""
import importlib.util
import argparse
from pathlib import Path
import sys

qa_path = Path(r"C:\Users\Binich\.gemini\config\skills\academic-figure-skill\scripts\qa_validator.py")
spec = importlib.util.spec_from_file_location("qa_validator", qa_path)
qa = importlib.util.module_from_spec(spec)
sys.modules["qa_validator"] = qa
spec.loader.exec_module(qa)

CHECK_FUNCS = [
    qa.check_ap0_style_baseline,
    qa.check_ap1_default_palette,
    qa.check_ap2_jet_rainbow,
    qa.check_ap3_four_sided_borders,
    qa.check_ap4_legend_occlusion,
    qa.check_ap5_low_res_export,
    qa.check_ap6_missing_points,
    qa.check_ap7_default_font,
    qa.check_cl1_fontsize,
    qa.check_cl2_dimensions,
    qa.check_cl3_dpi,
    qa.check_cl4_font_embedding,
    qa.check_cl5_spine_linewidth,
    qa.check_cl6_tick_direction,
    qa.check_cl7_export_completeness,
]

fig_dir = Path(r"D:\Binich\project\SC2BA-Lab\hrl_v2\figures\mechanistic_v14_v15")
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--script", type=Path, action="append", help="Validate a new figure script outside the original figure directory.")
args = parser.parse_args()
scripts = args.script or sorted(fig_dir.glob("plot_fig_m*.py"))
any_fail = False
for sc in scripts:
    src = sc.read_text(encoding="utf-8")
    findings = []
    for fn in CHECK_FUNCS:
        res = fn(src)
        if isinstance(res, list):
            findings.extend(res)
        else:
            findings.append(res)
    n_pass = sum(1 for f in findings if f.category == "PASS")
    n_warn = sum(1 for f in findings if f.category == "WARN")
    n_fail = sum(1 for f in findings if f.category == "FAIL")
    print(f"=== {sc.name}: {n_pass} PASS / {n_warn} WARN / {n_fail} FAIL ===")
    for f in findings:
        if f.category != "PASS":
            print(f"  [{f.category}] {f.check_id}: {f.message}")
            if f.category == "FAIL":
                any_fail = True
if any_fail:
    sys.exit(1)
