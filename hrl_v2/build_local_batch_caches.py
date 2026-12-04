"""Build and refresh local summary caches across hrl_v2 batches (v14-v21)."""
import collections
import datetime
import json
import pathlib
import statistics

RUNS = pathlib.Path(r"D:\Binich\project\SC2BA-Lab\hrl_v2\runs")


def mean_sd_pct(vals: list[float]) -> tuple[float | None, float | None, int]:
    if not vals:
        return (None, None, 0)
    m = statistics.mean(vals) * 100.0
    sd = (statistics.stdev(vals) * 100.0) if len(vals) > 1 else 0.0
    return (round(m, 2), round(sd, 2), len(vals))


def load_arm_report(ad: pathlib.Path) -> dict:
    rp = ad / "report.json"
    if not rp.exists():
        return {}
    try:
        return json.loads(rp.read_text(encoding="utf-8"))
    except Exception:
        return {}


def build_v19_summary() -> dict:
    v19 = RUNS / "v19_fixed_capacity"
    v14 = RUNS / "v14_dyim_v3"
    rows = []
    agg = collections.defaultdict(list)
    for sc in ["MMM", "1c3s5z"]:
        # Reference v14 dyim-v3 & ab-fixed-k (K=8) + v19 K=16/32/48
        specs = [
            ("v14_dyim_v3", "dyim-v3", "Adaptive [4,48]"),
            ("v14_dyim_v3", "ab-fixed-k", "Fixed K=8"),
            ("v19_fixed_capacity", "ab-fixed-k16", "Fixed K=16"),
            ("v19_fixed_capacity", "ab-fixed-k32", "Fixed K=32"),
            ("v19_fixed_capacity", "ab-fixed-k48", "Fixed K=48"),
        ]
        for batch, algo, label in specs:
            all9s, rl8s, bots, r100s, hps = [], [], [], [], []
            for sd in [101, 202, 303]:
                d = load_arm_report(RUNS / batch / "arms" / sc / "pool-all9" / algo / f"seed_{sd}")
                fe = d.get("final_eval") or {}
                if fe.get("all9_win_rate") is not None:
                    all9s.append(fe["all9_win_rate"])
                    agg[(algo, "all9")].append(fe["all9_win_rate"])
                if fe.get("algos8_win_rate") is not None:
                    rl8s.append(fe["algos8_win_rate"])
                    agg[(algo, "rl8")].append(fe["algos8_win_rate"])
                if fe.get("bot_win_rate") is not None:
                    bots.append(fe["bot_win_rate"])
                if d.get("rolling100_win_rate") is not None:
                    r100s.append(d["rolling100_win_rate"])
                    agg[(algo, "r100")].append(d["rolling100_win_rate"])
                if fe.get("mean_hp_margin") is not None:
                    hps.append(fe["mean_hp_margin"])
            rows.append({
                "scenario": sc,
                "batch": batch,
                "method": algo,
                "label": label,
                "seeds": len(all9s),
                "all9_mean_pct": mean_sd_pct(all9s)[0],
                "all9_sd_pct": mean_sd_pct(all9s)[1],
                "rl8_mean_pct": mean_sd_pct(rl8s)[0],
                "bot_mean_pct": mean_sd_pct(bots)[0],
                "r100_mean_pct": mean_sd_pct(r100s)[0],
                "hp_mean": round(statistics.mean(hps), 2) if hps else None,
            })

    overall = {}
    for algo in ["dyim-v3", "ab-fixed-k", "ab-fixed-k16", "ab-fixed-k32", "ab-fixed-k48"]:
        m_all9, sd_all9, n = mean_sd_pct(agg[(algo, "all9")])
        m_rl8 = mean_sd_pct(agg[(algo, "rl8")])[0]
        m_r100 = mean_sd_pct(agg[(algo, "r100")])[0]
        overall[algo] = {
            "n_arms": n,
            "all9_mean_pct": m_all9,
            "all9_sd_pct": sd_all9,
            "rl8_mean_pct": m_rl8,
            "r100_mean_pct": m_r100,
        }

    done_cnt = len(list((v19 / "arms").rglob("done.json")))
    summary = {
        "batch_id": "v19_fixed_capacity",
        "updated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "planned_arms": 18,
        "completed_arms": done_cnt,
        "status": "complete" if done_cnt >= 18 else "running",
        "per_scenario": rows,
        "two_map_overall": overall,
    }
    (v19 / "v19_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def build_v18_summary() -> dict:
    v18 = RUNS / "v18_codebook_ops_ablation"
    done_files = sorted((v18 / "arms").rglob("done.json"))
    by_op = collections.defaultdict(list)
    for dp in done_files:
        sc, reg, op, sdir = dp.parts[-5:-1]
        rep = load_arm_report(dp.parent)
        fe = rep.get("final_eval") or {}
        d_b = load_arm_report(RUNS / "v14_dyim_v3" / "arms" / sc / reg / "dyim-v3" / sdir)
        fe_b = d_b.get("final_eval") or {}
        by_op[op].append({
            "scenario": sc,
            "seed": sdir,
            "all9": round((fe.get("all9_win_rate") or 0) * 100, 2),
            "base_all9": round((fe_b.get("all9_win_rate") or 0) * 100, 2),
            "hp": round(fe.get("mean_hp_margin") or 0, 2),
            "base_hp": round(fe_b.get("mean_hp_margin") or 0, 2),
        })
    ops_agg = {}
    for op, items in sorted(by_op.items()):
        w_m = round(statistics.mean([x["all9"] for x in items]), 2)
        b_m = round(statistics.mean([x["base_all9"] for x in items]), 2)
        ops_agg[op] = {
            "n": len(items),
            "all9_mean_pct": w_m,
            "base_all9_mean_pct": b_m,
            "delta_pp": round(w_m - b_m, 2),
            "hp_delta": round(statistics.mean([x["hp"] - x["base_hp"] for x in items]), 2),
        }
    summary = {
        "batch_id": "v18_codebook_ops_ablation",
        "updated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "planned_arms": 30,
        "completed_arms": len(done_files),
        "status": "complete" if len(done_files) >= 30 else "running",
        "by_operator": ops_agg,
    }
    (v18 / "v18_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def build_v20_summary() -> dict:
    v20 = RUNS / "v20_gentle_anneal"
    done_files = sorted((v20 / "arms").rglob("done.json"))
    per_sc = collections.defaultdict(list)
    for dp in done_files:
        sc, reg, meth, sdir = dp.parts[-5:-1]
        rep = load_arm_report(dp.parent)
        fe = rep.get("final_eval") or {}
        per_sc[sc].append({
            "seed": sdir,
            "all9": round((fe.get("all9_win_rate") or 0) * 100, 2),
            "r100": round((rep.get("rolling100_win_rate") or 0) * 100, 2),
        })
    summary = {
        "batch_id": "v20_gentle_anneal",
        "updated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "planned_arms": 15,
        "completed_arms": len(done_files),
        "status": "complete" if len(done_files) >= 15 else "running",
        "overall_all9_pct": round(statistics.mean([x["all9"] for v in per_sc.values() for x in v]), 2),
        "overall_r100_pct": round(statistics.mean([x["r100"] for v in per_sc.values() for x in v]), 2),
        "by_scenario": {
            sc: {
                "n": len(v),
                "all9_pct": round(statistics.mean([x["all9"] for x in v]), 2),
                "r100_pct": round(statistics.mean([x["r100"] for x in v]), 2),
            }
            for sc, v in sorted(per_sc.items())
        },
    }
    (v20 / "v20_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def refresh_v17_summary() -> dict:
    v17 = RUNS / "v17_custom_formations"
    mf = json.loads((v17 / "v17_queue_manifest.json").read_text(encoding="utf-8"))
    track_counts = collections.defaultdict(lambda: {"planned": 0, "done": 0, "running": 0, "queued": 0})
    p1_stats = {"v17-P1-Bot": collections.defaultdict(list), "v17-P1-Pool": collections.defaultdict(list)}
    p1_by_form = {"v17-P1-Bot": collections.defaultdict(lambda: collections.defaultdict(list)),
                  "v17-P1-Pool": collections.defaultdict(lambda: collections.defaultdict(list))}
    p1_by_map = {"v17-P1-Bot": collections.defaultdict(lambda: collections.defaultdict(list)),
                 "v17-P1-Pool": collections.defaultdict(lambda: collections.defaultdict(list))}
    p0_egate = collections.defaultdict(list)

    total_done = total_run = total_q = 0
    for g in mf["groups"]:
        tr, sc, reg, sd = g["track"], g["scenario"], g["regime"], g["seed"]
        for m in g["methods"]:
            track_counts[tr]["planned"] += 1
            ad = v17 / "arms" / sc / reg / m / f"seed_{sd}"
            if (ad / "done.json").exists():
                track_counts[tr]["done"] += 1
                total_done += 1
                rep = load_arm_report(ad)
                fe = rep.get("final_eval") or {}
                if tr == "v17-P0-EgateSMAC" and fe.get("all9_win_rate") is not None:
                    p0_egate[sc].append(fe["all9_win_rate"])
                if tr in ("v17-P1-Bot", "v17-P1-Pool"):
                    prim = fe.get("bot_win_rate") if reg == "fixed-bot" else fe.get("all9_win_rate")
                    all9 = fe.get("all9_win_rate")
                    bmap, form = sc.split("_", 1)
                    form_base = form.rstrip("m")
                    if prim is not None:
                        p1_stats[tr][m].append((prim, all9))
                        p1_by_form[tr][form_base][m].append(prim)
                        p1_by_map[tr][bmap][m].append(prim)
            elif (ad / "status.json").exists():
                try:
                    st = json.loads((ad / "status.json").read_text(encoding="utf-8")).get("state", "queued")
                except Exception:
                    st = "queued"
                if st == "running":
                    track_counts[tr]["running"] += 1
                    total_run += 1
                else:
                    track_counts[tr]["queued"] += 1
                    total_q += 1
            else:
                track_counts[tr]["queued"] += 1
                total_q += 1

    p1_total = sum(track_counts[t]["planned"] for t in ["v17-P0-ZeroAnneal", "v17-P0-EgateSMAC", "v17-P0-UnderBudget", "v17-P1-Bot", "v17-P1-Pool"])
    p1_done = sum(track_counts[t]["done"] for t in ["v17-P0-ZeroAnneal", "v17-P0-EgateSMAC", "v17-P0-UnderBudget", "v17-P1-Bot", "v17-P1-Pool"])
    now = datetime.datetime.now(datetime.timezone.utc).isoformat()

    p1_summary = {}
    for tr in ["v17-P1-Bot", "v17-P1-Pool"]:
        p1_summary[tr] = {
            "methods": {
                m: {
                    "n": len(vals),
                    "primary_mean_pct": round(statistics.mean([v[0] for v in vals]) * 100, 2),
                    "all9_mean_pct": round(statistics.mean([v[1] for v in vals if v[1] is not None]) * 100, 2),
                }
                for m, vals in sorted(p1_stats[tr].items())
            },
            "by_formation_primary_pct": {
                fb: {m: round(statistics.mean(vs) * 100, 2) for m, vs in md.items()}
                for fb, md in p1_by_form[tr].items()
            },
            "by_base_map_primary_pct": {
                bm: {m: round(statistics.mean(vs) * 100, 2) for m, vs in md.items()}
                for bm, md in p1_by_map[tr].items()
            },
        }

    old = json.loads((v17 / "v17_run_summary.json").read_text(encoding="utf-8")) if (v17 / "v17_run_summary.json").exists() else {}
    summary = {
        **old,
        "batch_id": "v17_custom_formations",
        "host_id": "local-merged-patrol",
        "updated_at": now,
        "priority1_gate": {
            "p1_total": p1_total,
            "p1_completed": p1_done,
            "p1_remaining": p1_total - p1_done,
            "p1_remaining_frac": round((p1_total - p1_done) / p1_total, 4),
            "p1_remaining_pct": round((p1_total - p1_done) * 100.0 / p1_total, 2),
            "unlock_remaining_frac": 0.05,
            "unlock_threshold_remaining": 24,
            "p2_unlocked": True,
        },
        "completed_or_skipped": total_done,
        "running": total_run,
        "queued": total_q,
        "blocked": 0,
        "remaining": total_run + total_q,
        "total_processed": total_done,
        "tracks": dict(track_counts),
        "p0_egate_smac": {sc: {"n": len(vs), "all9_pct": round(statistics.mean(vs) * 100, 2)} for sc, vs in sorted(p0_egate.items())},
        "p1_custom_formations_summary": p1_summary,
    }
    (v17 / "v17_run_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (v17 / "v17_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # Also update .live_progress.json cleanly
    lp = {
        "batch_id": "v17_custom_formations",
        "updated_at": now,
        "planned": mf["total_arms"],
        "completed": total_done,
        "running": total_run,
        "queued": total_q,
        "blocked": 0,
        "tracks": dict(track_counts),
    }
    (v17 / ".live_progress.json").write_text(json.dumps(lp, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main():
    s19 = build_v19_summary()
    s18 = build_v18_summary()
    s20 = build_v20_summary()
    s17 = refresh_v17_summary()
    v21 = json.loads((RUNS / "v21_locked_pk" / "v21_summary.json").read_text(encoding="utf-8"))

    master = {
        "snapshot_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "batches": {
            "v14_dyim_v3": {"planned": 618, "completed": len(list((RUNS / "v14_dyim_v3" / "arms").rglob("done.json")))},
            "v15_anneal_eval": {"planned": 597, "completed": len(list((RUNS / "v15_anneal_eval" / "arms").rglob("done.json")))},
            "v16_pymarl_baselines": {"planned": 384, "completed": len(list((RUNS / "v16_pymarl_baselines" / "arms").rglob("done.json")))},
            "v17_custom_formations": s17,
            "v18_codebook_ops_ablation": s18,
            "v19_fixed_capacity": s19,
            "v20_gentle_anneal": s20,
            "v21_locked_pk": {
                "planned": 60,
                "completed": len(list((RUNS / "v21_locked_pk" / "arms").rglob("done.json"))),
                "total_matches": v21.get("total_matches"),
                "tracks": list((v21.get("tracks") or {}).keys()),
            },
        },
    }
    out = RUNS / "local_batch_cache_20261204.json"
    out.write_text(json.dumps(master, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[OK] Refreshed local caches:")
    print("  v19:", s19["two_map_overall"])
    print("  v18:", s18["completed_arms"], "/ 30")
    print("  v20:", s20["completed_arms"], "/ 15")
    print("  v17:", s17["completed_or_skipped"], "/ 1059 (P0+P1:", s17["priority1_gate"]["p1_completed"], "/", s17["priority1_gate"]["p1_total"], ")")
    print("  master cache ->", out)


if __name__ == "__main__":
    main()
