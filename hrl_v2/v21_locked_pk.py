"""Distributed Locked Dual-Pipeline Head-to-Head PK Runner (Batch v21_locked_pk).

Evaluates the exact Table V & Table VI paper checkpoints head-to-head inside
SC2BA's native symmetric dual-Agent arena (Camp.RED vs Camp.BLUE, reciprocal
sides across 4 tactical layouts: standard, offset, diagonal, near):

  - Locked Pipeline 1 (Table V, fixed-bot + v14 base budget, `*_b`):
      * dyim_b  : v14_dyim_v3/arms/<sc>/fixed-bot/dyim-v3/seed_<sd>/checkpoint_final.pt
      * mappo_b : v14_dyim_v3/arms/<sc>/fixed-bot/onpolicy-mappo/seed_<sd>/checkpoint_final.pt
      * qmix_b  : v14_dyim_v3/arms/<sc>/fixed-bot/pymarl-qmix/seed_<sd>/checkpoint_final.pt
      * vdn_b   : v16_pymarl_baselines/arms/<sc>/fixed-bot/pymarl-vdn/seed_<sd>/checkpoint_v14_base.pt
      * qtran_b : v16_pymarl_baselines/arms/<sc>/fixed-bot/pymarl-qtran/seed_<sd>/checkpoint_v14_base.pt
      * coma_b  : v16_pymarl_baselines/arms/<sc>/fixed-bot/pymarl-coma/seed_<sd>/checkpoint_v14_base.pt
      * iql_b   : v16_pymarl_baselines/arms/<sc>/fixed-bot/pymarl-iql/seed_<sd>/checkpoint_v14_base.pt

  - Locked Pipeline 2 (Table VI, pool-all9 + v15 annealed final, `*_p`):
      * dyim_p  : v15_anneal_eval/arms/<sc>/pool-all9/dyim-v3/seed_<sd>/checkpoint_final.pt
      * mappo_p : v15_anneal_eval/arms/<sc>/pool-all9/onpolicy-mappo/seed_<sd>/checkpoint_final.pt
      * qmix_p  : v15_anneal_eval/arms/<sc>/pool-all9/pymarl-qmix/seed_<sd>/checkpoint_final.pt
      * vdn_p   : v16_pymarl_baselines/arms/<sc>/pool-all9/pymarl-vdn/seed_<sd>/checkpoint_final.pt
      * qtran_p : v16_pymarl_baselines/arms/<sc>/pool-all9/pymarl-qtran/seed_<sd>/checkpoint_final.pt
      * coma_p  : v16_pymarl_baselines/arms/<sc>/pool-all9/pymarl-coma/seed_<sd>/checkpoint_final.pt
      * iql_p   : v16_pymarl_baselines/arms/<sc>/pool-all9/pymarl-iql/seed_<sd>/checkpoint_final.pt

Three priority tracks (60 arenas total — SMAC Sym-7 and MM-6 strictly separated for independent stats & figures):
  - Priority 0 (`v21-P0-Core5`, 21 arenas, suite=`smac_sym7`):
      5x5 direct replacement for paper Fig. 15 (`dyim_p, dyim_b, mappo_p, mappo_b, qmix_p`),
      7 symmetric SMAC maps x 3 seeds, 4 layouts x 4 repeats/side = 320 matches/arena (6,720 matches).
  - Priority 1 (`v21-P1-Full14`, 21 arenas, suite=`smac_sym7`):
      Full 14x14 reciprocal round-robin covering ALL 7 Table V/VI algorithms x BOTH pipelines
      (7 `*_p` + 7 `*_b`), 7 symmetric SMAC maps x 3 seeds, 4 layouts x 2 repeats/side = 1,456 matches/arena (30,576 matches).
  - Priority 2 (`v21-P2-MM6-Full7`, 18 arenas, suite=`mm6`):
      Separate 7x7 reciprocal round-robin across all 6 symmetric tight-contact Marine micro maps
      (`MM4, MM4m, MM4dist, MM4distm, MM8, MM8m`) x 3 seeds using all 7 canonical MM-6 baselines
      (`dyim_b, vdn_b, mappo_b, qmix_b, qtran_b, coma_b, iql_b` at fixed-bot + v14 base budget),
      10 repeats/side = 420 matches/arena (7,560 matches).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
from threading import Condition, Thread
from time import perf_counter, sleep
from typing import Dict, List, Optional, Sequence, Set, Tuple
import zipfile

from bch.records import write_json

from .v14_distributed import (
    STALEMATE_WINDOW,
    V14_STAGE1_SEEDS,
    _detect_sc2_path,
    iso_now,
    post_wnc_report,
)

BATCH_ID = "v21_locked_pk"
REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RUNS_PARENT = Path(__file__).resolve().parent / "runs"
DEFAULT_V21_ROOT = DEFAULT_RUNS_PARENT / BATCH_ID
MANIFEST_FILENAME = "v21_queue_manifest.json"
SUMMARY_FILENAME = "v21_summary.json"

V21_SYM7_SCENARIOS: Tuple[str, ...] = ("3m", "8m", "25m", "2s3z", "3s5z", "1c3s5z", "MMM")
V21_MM6_SCENARIOS: Tuple[str, ...] = ("MM4", "MM4m", "MM4dist", "MM4distm", "MM8", "MM8m")
V21_ALL_SCENARIOS: Tuple[str, ...] = V21_SYM7_SCENARIOS + V21_MM6_SCENARIOS
V21_SEEDS: Tuple[int, ...] = tuple(V14_STAGE1_SEEDS)  # (101, 202, 303)
V21_LAYOUTS: Tuple[str, ...] = ("standard", "offset", "diagonal", "near")


@dataclass(frozen=True)
class ContenderDef:
    label: str
    display_name: str
    pipeline: str        # "pool-all9+v15" | "fixed-bot+v14"
    paper_table: str     # "Table VI" | "Table V"
    kind: str            # arena_pk adapter kind: dyim|mappo|qmix|vdn|qtran|coma|iql
    source_batch: str    # v14_dyim_v3 | v15_anneal_eval | v16_pymarl_baselines
    source_regime: str   # fixed-bot | pool-all9
    source_method: str   # dyim-v3 | onpolicy-mappo | pymarl-qmix | pymarl-vdn | ...
    ckpt_filename: str   # checkpoint_final.pt | checkpoint_v14_base.pt

    def resolve_ckpt(self, runs_parent: Path, scenario: str, seed: int) -> Path:
        return (
            runs_parent
            / self.source_batch
            / "arms"
            / scenario
            / self.source_regime
            / self.source_method
            / f"seed_{int(seed)}"
            / self.ckpt_filename
        )

    def to_meta(self) -> dict:
        return {
            "label": self.label,
            "display_name": self.display_name,
            "pipeline": self.pipeline,
            "paper_table": self.paper_table,
            "kind": self.kind,
            "source_batch": self.source_batch,
            "source_regime": self.source_regime,
            "source_method": self.source_method,
            "ckpt_filename": self.ckpt_filename,
        }


# Canonical 14 contenders matching Tables V & VI (7 pool-all9+v15, then 7 fixed-bot+v14)
V21_FULL14_CONTENDERS: Tuple[ContenderDef, ...] = (
    # Locked Pipeline 2: pool-all9 + v15 annealed final (Table VI)
    ContenderDef("dyim_p",  "DyIM-p (v15)",   "pool-all9+v15", "Table VI", "dyim",  "v15_anneal_eval",      "pool-all9", "dyim-v3",        "checkpoint_final.pt"),
    ContenderDef("vdn_p",   "VDN-p (v16)",    "pool-all9+v15", "Table VI", "vdn",   "v16_pymarl_baselines", "pool-all9", "pymarl-vdn",     "checkpoint_final.pt"),
    ContenderDef("mappo_p", "MAPPO-p (v15)",  "pool-all9+v15", "Table VI", "mappo", "v15_anneal_eval",      "pool-all9", "onpolicy-mappo", "checkpoint_final.pt"),
    ContenderDef("qmix_p",  "QMIX-p (v15)",   "pool-all9+v15", "Table VI", "qmix",  "v15_anneal_eval",      "pool-all9", "pymarl-qmix",    "checkpoint_final.pt"),
    ContenderDef("qtran_p", "QTRAN-p (v16)",  "pool-all9+v15", "Table VI", "qtran", "v16_pymarl_baselines", "pool-all9", "pymarl-qtran",   "checkpoint_final.pt"),
    ContenderDef("coma_p",  "COMA-p (v16)",   "pool-all9+v15", "Table VI", "coma",  "v16_pymarl_baselines", "pool-all9", "pymarl-coma",    "checkpoint_final.pt"),
    ContenderDef("iql_p",   "IQL-p (v16)",    "pool-all9+v15", "Table VI", "iql",   "v16_pymarl_baselines", "pool-all9", "pymarl-iql",     "checkpoint_final.pt"),
    # Locked Pipeline 1: fixed-bot + v14 base budget (Table V)
    ContenderDef("dyim_b",  "DyIM-b (v14)",   "fixed-bot+v14", "Table V",  "dyim",  "v14_dyim_v3",          "fixed-bot", "dyim-v3",        "checkpoint_final.pt"),
    ContenderDef("vdn_b",   "VDN-b (v14)",    "fixed-bot+v14", "Table V",  "vdn",   "v16_pymarl_baselines", "fixed-bot", "pymarl-vdn",     "checkpoint_v14_base.pt"),
    ContenderDef("mappo_b", "MAPPO-b (v14)",  "fixed-bot+v14", "Table V",  "mappo", "v14_dyim_v3",          "fixed-bot", "onpolicy-mappo", "checkpoint_final.pt"),
    ContenderDef("qmix_b",  "QMIX-b (v14)",   "fixed-bot+v14", "Table V",  "qmix",  "v14_dyim_v3",          "fixed-bot", "pymarl-qmix",    "checkpoint_final.pt"),
    ContenderDef("qtran_b", "QTRAN-b (v14)",  "fixed-bot+v14", "Table V",  "qtran", "v16_pymarl_baselines", "fixed-bot", "pymarl-qtran",   "checkpoint_v14_base.pt"),
    ContenderDef("coma_b",  "COMA-b (v14)",   "fixed-bot+v14", "Table V",  "coma",  "v16_pymarl_baselines", "fixed-bot", "pymarl-coma",    "checkpoint_v14_base.pt"),
    ContenderDef("iql_b",   "IQL-b (v14)",    "fixed-bot+v14", "Table V",  "iql",   "v16_pymarl_baselines", "fixed-bot", "pymarl-iql",     "checkpoint_v14_base.pt"),
)

CONTENDER_BY_LABEL: Dict[str, ContenderDef] = {c.label: c for c in V21_FULL14_CONTENDERS}

V21_CORE5_LABELS: Tuple[str, ...] = ("dyim_p", "dyim_b", "mappo_p", "mappo_b", "qmix_p")
V21_FULL14_LABELS: Tuple[str, ...] = tuple(c.label for c in V21_FULL14_CONTENDERS)
V21_MM6_FULL7_LABELS: Tuple[str, ...] = ("dyim_b", "vdn_b", "mappo_b", "qmix_b", "qtran_b", "coma_b", "iql_b")

V21_TRACK_DEFS: Tuple[dict, ...] = (
    {
        "priority": 0,
        "track": "v21-P0-Core5",
        "suite": "smac_sym7",
        "scenarios": list(V21_SYM7_SCENARIOS),
        "regime": "pk-core5",
        "method": "arena-pk-core5",
        "contenders": list(V21_CORE5_LABELS),
        "layouts": list(V21_LAYOUTS),
        "repeats_per_side": 4,  # 5*4 = 20 ordered pairs x 4 layouts x 4 reps = 320 matches/arena
    },
    {
        "priority": 1,
        "track": "v21-P1-Full14",
        "suite": "smac_sym7",
        "scenarios": list(V21_SYM7_SCENARIOS),
        "regime": "pk-full14",
        "method": "arena-pk-full14",
        "contenders": list(V21_FULL14_LABELS),
        "layouts": list(V21_LAYOUTS),
        "repeats_per_side": 2,  # 14*13 = 182 ordered pairs x 4 layouts x 2 reps = 1,456 matches/arena
    },
    {
        "priority": 2,
        "track": "v21-P2-MM6-Full7",
        "suite": "mm6",
        "scenarios": list(V21_MM6_SCENARIOS),
        "regime": "pk-mm6-full7",
        "method": "arena-pk-mm6-full7",
        "contenders": list(V21_MM6_FULL7_LABELS),
        "layouts": ["standard"],
        "repeats_per_side": 10,  # 7*6 = 42 ordered pairs x 1 layout x 10 reps = 420 matches/arena
    },
)


def _matches_per_arena(n_contenders: int, n_layouts: int, repeats_per_side: int) -> int:
    return int(n_contenders) * max(0, int(n_contenders) - 1) * int(n_layouts) * int(repeats_per_side)


def build_v21_manifest(seeds: Sequence[int] = V21_SEEDS) -> dict:
    """Build deterministic 60-arena manifest (21 SMAC Core5 + 21 SMAC Full14 + 18 MM-6 Full7)."""
    groups: List[dict] = []
    idx = 0
    for td in V21_TRACK_DEFS:
        n_c = len(td["contenders"])
        n_l = len(td["layouts"])
        reps = int(td["repeats_per_side"])
        total_matches = _matches_per_arena(n_c, n_l, reps)
        for seed in seeds:
            for sc in td["scenarios"]:
                arm_key = f"{sc}/{td['regime']}/{td['method']}/seed_{int(seed)}"
                spec = {
                    "index": idx,
                    "arm_key": arm_key,
                    "priority": int(td["priority"]),
                    "track": td["track"],
                    "suite": td["suite"],
                    "scenario": sc,
                    "regime": td["regime"],
                    "method": td["method"],
                    "seed": int(seed),
                    "contenders": list(td["contenders"]),
                    "layouts": list(td["layouts"]),
                    "repeats_per_side": reps,
                    "total_matches": total_matches,
                    "train_steps": total_matches,
                    "extended_horizon": True,
                    "stalemate_window": STALEMATE_WINDOW,
                }
                groups.append({
                    "index": idx,
                    "priority": int(td["priority"]),
                    "group_id": f"{td['track']}/{arm_key}",
                    "track": td["track"],
                    "suite": td["suite"],
                    "scenario": sc,
                    "regime": td["regime"],
                    "seed": int(seed),
                    "methods": [td["method"]],
                    "train_steps": total_matches,
                    "contenders": list(td["contenders"]),
                    "layouts": list(td["layouts"]),
                    "repeats_per_side": reps,
                    "spec": spec,
                })
                idx += 1

    total_p0 = sum(1 for g in groups if g["priority"] == 0)
    total_p1 = sum(1 for g in groups if g["priority"] == 1)
    total_p2 = sum(1 for g in groups if g["priority"] == 2)
    total_matches_all = sum(int(g["train_steps"]) for g in groups)

    return {
        "format": "hrl-v2-v21-locked-pk-manifest-v2",
        "batch_id": BATCH_ID,
        "created_at": iso_now(),
        "budget_unit": "matches",
        "seeds": [int(s) for s in seeds],
        "scenarios": list(V21_ALL_SCENARIOS),
        "smac_scenarios": list(V21_SYM7_SCENARIOS),
        "mm6_scenarios": list(V21_MM6_SCENARIOS),
        "regimes": ["pk-core5", "pk-full14", "pk-mm6-full7"],
        "methods": ["arena-pk-core5", "arena-pk-full14", "arena-pk-mm6-full7"],
        "layouts": list(V21_LAYOUTS),
        "extended_horizon": True,
        "stalemate_window": STALEMATE_WINDOW,
        "contender_catalog": [c.to_meta() for c in V21_FULL14_CONTENDERS],
        "priority0_arms": total_p0,
        "priority1_arms": total_p1,
        "priority2_arms": total_p2,
        "total_groups": len(groups),
        "total_arms": len(groups),
        "total_matches_all": total_matches_all,
        "train_steps": 1456,
        "groups": groups,
    }


def _arm_dir(out_root: Path, spec: dict) -> Path:
    return out_root / "arms" / spec["scenario"] / spec["regime"] / spec["method"] / f"seed_{int(spec['seed'])}"


def _is_valid_ckpt(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 10240 and zipfile.is_zipfile(path)


V21_MM6_MIRROR_PAIR: Dict[str, str] = {
    "MM4": "MM4m",
    "MM4m": "MM4",
    "MM4dist": "MM4distm",
    "MM4distm": "MM4dist",
    "MM8": "MM8m",
    "MM8m": "MM8",
}


def _resolve_arm_contenders(runs_parent: Path, spec: dict) -> Tuple[List[Tuple[str, str, str]], List[str]]:
    resolved: List[Tuple[str, str, str]] = []
    missing: List[str] = []
    sc = str(spec["scenario"])
    sd = int(spec["seed"])
    mirror_sc = V21_MM6_MIRROR_PAIR.get(sc)
    for lbl in spec["contenders"]:
        cdef = CONTENDER_BY_LABEL[lbl]
        ckpt = cdef.resolve_ckpt(runs_parent, sc, sd)
        if mirror_sc is not None:
            blue_ckpt = cdef.resolve_ckpt(runs_parent, mirror_sc, sd)
            if _is_valid_ckpt(ckpt) and _is_valid_ckpt(blue_ckpt):
                resolved.append((lbl, cdef.kind, f"{ckpt}||{blue_ckpt}"))
            else:
                if not _is_valid_ckpt(ckpt):
                    missing.append(f"{lbl}:{ckpt}")
                if not _is_valid_ckpt(blue_ckpt):
                    missing.append(f"{lbl}(mirror):{blue_ckpt}")
        else:
            if _is_valid_ckpt(ckpt):
                resolved.append((lbl, cdef.kind, str(ckpt)))
            else:
                missing.append(f"{lbl}:{ckpt}")
    return resolved, missing


def _has_fresh_running_status(arm_dir: Path, max_age_sec: float = 900.0) -> bool:
    st_p = arm_dir / "status.json"
    if not st_p.is_file():
        return False
    try:
        st_obj = json.loads(st_p.read_text(encoding="utf-8"))
        if st_obj.get("state") != "running":
            return False
        upd_raw = st_obj.get("updated_at")
        if upd_raw:
            upd_dt = datetime.fromisoformat(str(upd_raw).replace("Z", "+00:00"))
            if (datetime.now(timezone.utc) - upd_dt).total_seconds() < max_age_sec:
                return True
        if (datetime.now(timezone.utc).timestamp() - st_p.stat().st_mtime) < max_age_sec:
            return True
    except Exception:
        pass
    return False


def _is_arm_idle_unclaimed(out_root: Path, spec: dict, host_id: str) -> bool:
    arm_dir = _arm_dir(out_root, spec)
    if (arm_dir / "done.json").is_file():
        return False
    if _has_fresh_running_status(arm_dir, max_age_sec=900.0):
        return False
    claim_p = arm_dir / ".claim.lock"
    if claim_p.is_file():
        try:
            age = datetime.now(timezone.utc).timestamp() - claim_p.stat().st_mtime
            if age < 900.0:
                raw = json.loads(claim_p.read_text(encoding="utf-8"))
                if raw.get("host_id") != host_id:
                    return False
        except Exception:
            pass
    return True


def _try_claim_arm(arm_dir: Path, host_id: str) -> bool:
    arm_dir.mkdir(parents=True, exist_ok=True)
    claim_p = arm_dir / ".claim.lock"
    if claim_p.is_file():
        try:
            age = datetime.now(timezone.utc).timestamp() - claim_p.stat().st_mtime
            if age > 900.0:
                claim_p.unlink(missing_ok=True)
        except Exception:
            pass
    try:
        fd = os.open(str(claim_p), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        try:
            os.write(fd, json.dumps({"host_id": host_id, "pid": os.getpid(), "ts": iso_now()}).encode("utf-8"))
        finally:
            os.close(fd)
        return True
    except FileExistsError:
        return False


def _release_claim_arm(arm_dir: Path) -> None:
    try:
        (arm_dir / ".claim.lock").unlink(missing_ok=True)
    except Exception:
        pass


def audit_checkpoints(runs_parent: Path, manifest: dict) -> dict:
    """Verify availability of all Table V/VI checkpoints on the current host."""
    track_stats: Dict[str, dict] = {}
    missing_by_batch: Dict[str, int] = {}
    for g in manifest["groups"]:
        sp = g["spec"]
        tk = sp["track"]
        st = track_stats.setdefault(tk, {"total_arenas": 0, "ready_arenas": 0, "missing_arenas": 0, "sample_missing": []})
        st["total_arenas"] += 1
        _, missing = _resolve_arm_contenders(runs_parent, sp)
        if not missing:
            st["ready_arenas"] += 1
        else:
            st["missing_arenas"] += 1
            if len(st["sample_missing"]) < 6:
                st["sample_missing"].append({"arm_key": sp["arm_key"], "missing_count": len(missing), "first": missing[0]})
            for item in missing:
                lbl = item.split(":", 1)[0]
                sb = CONTENDER_BY_LABEL[lbl].source_batch
                missing_by_batch[sb] = missing_by_batch.get(sb, 0) + 1

    per_contender: List[dict] = []
    for c in V21_FULL14_CONTENDERS:
        found_smac = sum(
            1 for sc in V21_SYM7_SCENARIOS for sd in manifest["seeds"]
            if _is_valid_ckpt(c.resolve_ckpt(runs_parent, sc, int(sd)))
        )
        total_smac = len(V21_SYM7_SCENARIOS) * len(manifest["seeds"])
        in_mm6 = c.label in V21_MM6_FULL7_LABELS
        found_mm6 = (
            sum(
                1 for sc in V21_MM6_SCENARIOS for sd in manifest["seeds"]
                if _is_valid_ckpt(c.resolve_ckpt(runs_parent, sc, int(sd)))
            )
            if in_mm6 else 0
        )
        total_mm6 = len(V21_MM6_SCENARIOS) * len(manifest["seeds"]) if in_mm6 else 0
        per_contender.append({
            "label": c.label,
            "pipeline": c.pipeline,
            "paper_table": c.paper_table,
            "source_batch": c.source_batch,
            "ckpt_filename": c.ckpt_filename,
            "found": found_smac,
            "total": total_smac,
            "found_mm6": found_mm6,
            "total_mm6": total_mm6,
        })

    return {
        "audited_at": iso_now(),
        "runs_parent": str(runs_parent),
        "tracks": track_stats,
        "missing_by_batch": missing_by_batch,
        "per_contender": per_contender,
    }


def aggregate_v21_results(out_root: Path, manifest: dict) -> dict:
    """Aggregate all completed v21_locked_pk arenas into a unified summary JSON."""
    tracks_out: Dict[str, dict] = {}
    for td in V21_TRACK_DEFS:
        tk = td["track"]
        labels = list(td["contenders"])
        wins: Dict[str, Dict[str, float]] = {a: {b: 0.0 for b in labels} for a in labels}
        games: Dict[str, Dict[str, float]] = {a: {b: 0.0 for b in labels} for a in labels}
        by_scenario: Dict[str, dict] = {}
        completed_arenas = 0
        total_arenas = 0
        total_matches = 0

        for g in manifest["groups"]:
            sp = g["spec"]
            if sp["track"] != tk:
                continue
            total_arenas += 1
            ad = _arm_dir(out_root, sp)
            pm_path = ad / "pk_matrix.json"
            if not pm_path.is_file():
                continue
            try:
                pm = json.loads(pm_path.read_text(encoding="utf-8"))
            except Exception:
                continue
            completed_arenas += 1
            total_matches += int(pm.get("total_matches", 0))
            sc = sp["scenario"]
            sc_rec = by_scenario.setdefault(sc, {"completed_seeds": [], "wins": {a: 0.0 for a in labels}, "games": {a: 0.0 for a in labels}})
            sc_rec["completed_seeds"].append(int(sp["seed"]))
            for row in pm.get("pairwise", []):
                a = row["policy"]
                b = row["opponent"]
                if a not in wins or b not in wins[a]:
                    continue
                g_cnt = float(row.get("games", 0))
                w_cnt = float(row.get("wins", 0)) + 0.5 * float(row.get("draws", 0))
                wins[a][b] += w_cnt
                games[a][b] += g_cnt
                sc_rec["wins"][a] += w_cnt
                sc_rec["games"][a] += g_cnt

        matrix: Dict[str, Dict[str, Optional[float]]] = {a: {} for a in labels}
        ranking: List[dict] = []
        for a in labels:
            opp_wrs: List[float] = []
            for b in labels:
                if a == b:
                    matrix[a][b] = None
                elif games[a][b] > 0:
                    wr = wins[a][b] / games[a][b]
                    matrix[a][b] = round(wr, 4)
                    opp_wrs.append(wr)
                else:
                    matrix[a][b] = None
            mean_wr = (sum(opp_wrs) / len(opp_wrs)) if opp_wrs else None
            cmeta = CONTENDER_BY_LABEL[a]
            ranking.append({
                "policy": a,
                "display_name": cmeta.display_name,
                "pipeline": cmeta.pipeline,
                "paper_table": cmeta.paper_table,
                "mean_win_rate": round(mean_wr, 4) if mean_wr is not None else None,
            })
        ranking.sort(key=lambda r: (-(r["mean_win_rate"] if r["mean_win_rate"] is not None else -1.0), r["policy"]))

        scenario_summary: Dict[str, dict] = {}
        for sc in td["scenarios"]:
            if sc not in by_scenario:
                continue
            sr = by_scenario[sc]
            scenario_summary[sc] = {
                "completed_seeds": sorted(sr["completed_seeds"]),
                "mean_win_rate": {
                    a: round(sr["wins"][a] / sr["games"][a], 4) if sr["games"][a] > 0 else None
                    for a in labels
                },
            }

        tracks_out[tk] = {
            "track": tk,
            "suite": td["suite"],
            "regime": td["regime"],
            "method": td["method"],
            "contenders": labels,
            "completed_arenas": completed_arenas,
            "total_arenas": total_arenas,
            "total_matches": total_matches,
            "matrix": matrix,
            "ranking": ranking,
            "by_scenario": scenario_summary,
        }

    summary = {
        "format": "hrl-v2-v21-summary-v1",
        "batch_id": BATCH_ID,
        "updated_at": iso_now(),
        "tracks": tracks_out,
    }
    write_json(out_root / SUMMARY_FILENAME, summary)
    return summary


def run_single_arena(
    *,
    out_root: Path,
    runs_parent: Path,
    spec: dict,
    device: str,
    gpu_index: Optional[int],
    host_id: str,
    direction: str,
    wnc_url: str,
) -> dict:
    arm_dir = _arm_dir(out_root, spec)
    arm_dir.mkdir(parents=True, exist_ok=True)
    arm_key = spec["arm_key"]
    target_matches = int(spec["total_matches"])

    if (arm_dir / "done.json").is_file():
        return {"arm_key": arm_key, "status": "skipped"}

    resolved, missing = _resolve_arm_contenders(runs_parent, spec)
    if missing:
        err = f"Missing {len(missing)}/{len(spec['contenders'])} locked checkpoints: {missing[0]}"
        st = {
            "batch_id": BATCH_ID,
            "arm_key": arm_key,
            "state": "blocked",
            "host_id": host_id,
            "direction": direction,
            "gpu": gpu_index,
            "steps": 0,
            "target_steps": target_matches,
            "error": err,
            "updated_at": iso_now(),
        }
        write_json(arm_dir / "status.json", st)
        if wnc_url:
            post_wnc_report(wnc_url, st)
        print(f"[BLOCKED {arm_key}] {err}", flush=True)
        return {"arm_key": arm_key, "status": "blocked", "error": err}

    status_meta = {
        "batch_id": BATCH_ID,
        "arm_key": arm_key,
        "host_id": host_id,
        "direction": direction,
        "gpu": gpu_index,
        "track": spec["track"],
        "scenario": spec["scenario"],
        "regime": spec["regime"],
        "method": spec["method"],
        "seed": int(spec["seed"]),
    }
    init_status = {
        **status_meta,
        "state": "running",
        "steps": 0,
        "target_steps": target_matches,
        "updated_at": iso_now(),
    }
    write_json(arm_dir / "status.json", init_status)
    if wnc_url:
        post_wnc_report(wnc_url, init_status)

    cmd = [
        sys.executable,
        "-m",
        "hrl_v2.arena_pk",
        "--scenario",
        str(spec["scenario"]),
        "--layouts",
        ",".join(spec["layouts"]),
        "--repeats",
        str(int(spec["repeats_per_side"])),
        "--seed",
        str(int(spec["seed"])),
        "--device",
        "cuda" if (device == "cuda" and gpu_index is not None) else ("cpu" if device == "cpu" else device),
        "--stalemate-window",
        str(int(spec.get("stalemate_window", STALEMATE_WINDOW))),
        "--out-dir",
        str(arm_dir),
    ]
    if spec.get("extended_horizon", True):
        cmd.append("--extended-horizon")
    for lbl, kind, ckpt in resolved:
        cmd.extend(["--agent", f"{lbl}={kind}:{ckpt}"])

    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["HRL_V2_STATUS_META"] = json.dumps(status_meta, ensure_ascii=False)
    sc2_path = _detect_sc2_path(REPO_ROOT)
    if sc2_path and Path(sc2_path).is_dir():
        env["SC2PATH"] = sc2_path
    if device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
    elif gpu_index is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(int(gpu_index))

    t0 = perf_counter()
    log_path = arm_dir / "pk_stdout.log"
    with log_path.open("w", encoding="utf-8") as lf:
        proc = subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
    wall_s = round(perf_counter() - t0, 2)

    if proc.returncode == 0 and (arm_dir / "done.json").is_file():
        done_path = arm_dir / "done.json"
        try:
            done_obj = json.loads(done_path.read_text(encoding="utf-8"))
        except Exception:
            done_obj = {}
        done_obj.update({
            "batch_id": BATCH_ID,
            "arm_key": arm_key,
            "track": spec["track"],
            "regime": spec["regime"],
            "method": spec["method"],
            "seed": int(spec["seed"]),
            "host_id": host_id,
            "direction": direction,
            "gpu_index": gpu_index,
            "train_steps": int(done_obj.get("total_matches", target_matches)),
            "completed_at": iso_now(),
        })
        write_json(done_path, done_obj)
        top_wr = None
        if isinstance(done_obj.get("ranking"), list) and done_obj["ranking"]:
            top_wr = round(float(done_obj["ranking"][0]["mean_win_rate"]) * 100.0, 2)
        fin_st = {
            **status_meta,
            "state": "completed",
            "steps": target_matches,
            "target_steps": target_matches,
            "all9_win_rate": top_wr,
            "wall_seconds": wall_s,
            "updated_at": iso_now(),
        }
        write_json(arm_dir / "status.json", fin_st)
        if wnc_url:
            post_wnc_report(wnc_url, fin_st)
        print(f"[DONE {arm_key}] {target_matches} matches in {wall_s}s (top={top_wr}%)", flush=True)
        return {"arm_key": arm_key, "status": "completed", "wall_seconds": wall_s}

    tail = ""
    try:
        lines = log_path.read_text(encoding="utf-8", errors="ignore").splitlines()
        tail = " | ".join(lines[-4:])[:360]
    except Exception:
        pass
    err = f"arena_pk exited rc={proc.returncode}: {tail}"
    fail_st = {
        **status_meta,
        "state": "blocked",
        "steps": 0,
        "target_steps": target_matches,
        "wall_seconds": wall_s,
        "error": err,
        "updated_at": iso_now(),
    }
    write_json(arm_dir / "status.json", fail_st)
    if wnc_url:
        post_wnc_report(wnc_url, fail_st)
    print(f"[FAIL {arm_key}] {err}", flush=True)
    return {"arm_key": arm_key, "status": "blocked", "error": err}


def cmd_init(args: argparse.Namespace) -> None:
    out_root = Path(args.out_root).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    manifest = build_v21_manifest(seeds=V21_SEEDS)
    mpath = out_root / MANIFEST_FILENAME
    write_json(mpath, manifest)
    print(
        f"[INIT {BATCH_ID}] {manifest['total_arms']} arenas "
        f"(P0-Core5={manifest['priority0_arms']}, P1-Full14={manifest['priority1_arms']}, "
        f"P2-MM6-Full7={manifest['priority2_arms']}, "
        f"total_matches={manifest['total_matches_all']:,}) -> {mpath}",
        flush=True,
    )


def cmd_audit(args: argparse.Namespace) -> None:
    out_root = Path(args.out_root).resolve()
    runs_parent = Path(args.runs_parent).resolve() if args.runs_parent else out_root.parent
    mpath = out_root / MANIFEST_FILENAME
    manifest = json.loads(mpath.read_text(encoding="utf-8")) if mpath.is_file() else build_v21_manifest()
    report = audit_checkpoints(runs_parent, manifest)
    write_json(out_root / "v21_checkpoint_audit.json", report)
    print(f"[AUDIT {BATCH_ID}] runs_parent={runs_parent}", flush=True)
    for tk, st in report["tracks"].items():
        print(f"  {tk:16s}: ready={st['ready_arenas']}/{st['total_arenas']} missing={st['missing_arenas']}", flush=True)
    for pc in report["per_contender"]:
        mm_tag = f" | MM6={pc['found_mm6']:2d}/{pc['total_mm6']:2d}" if pc.get("total_mm6") else ""
        print(
            f"  {pc['label']:8s} ({pc['paper_table']:8s} · {pc['source_batch']:20s} · {pc['ckpt_filename']:23s}): "
            f"SMAC={pc['found']:2d}/{pc['total']:2d}{mm_tag}",
            flush=True,
        )


def cmd_aggregate(args: argparse.Namespace) -> None:
    out_root = Path(args.out_root).resolve()
    mpath = out_root / MANIFEST_FILENAME
    manifest = json.loads(mpath.read_text(encoding="utf-8")) if mpath.is_file() else build_v21_manifest()
    summary = aggregate_v21_results(out_root, manifest)
    for tk, info in summary["tracks"].items():
        print(
            f"[AGG {tk}] arenas={info['completed_arenas']}/{info['total_arenas']} "
            f"matches={info['total_matches']:,}",
            flush=True,
        )
        for row in info["ranking"][:5]:
            wr = f"{row['mean_win_rate'] * 100:.2f}%" if row["mean_win_rate"] is not None else "n/a"
            print(f"  {row['policy']:10s} ({row['pipeline']:14s}) = {wr}", flush=True)


def cmd_run(args: argparse.Namespace) -> None:
    out_root = Path(args.out_root).resolve()
    runs_parent = Path(args.runs_parent).resolve() if args.runs_parent else out_root.parent
    out_root.mkdir(parents=True, exist_ok=True)
    mpath = out_root / MANIFEST_FILENAME
    if not mpath.is_file():
        write_json(mpath, build_v21_manifest(seeds=V21_SEEDS))
    manifest = json.loads(mpath.read_text(encoding="utf-8"))

    track_filter: Optional[Set[str]] = None
    if args.tracks:
        track_filter = {t.strip() for t in str(args.tracks).split(",") if t.strip()}

    all_specs = [g["spec"] for g in manifest["groups"]]
    if track_filter:
        all_specs = [sp for sp in all_specs if sp["track"] in track_filter]
    if args.direction == "backward":
        all_specs = list(reversed(all_specs))

    gpu_list: List[Optional[int]] = (
        [int(g.strip()) for g in args.gpus.split(",") if g.strip()]
        if (args.gpus and args.device != "cpu")
        else ([0] if args.device == "cuda" else [None])
    )
    n_workers = max(1, int(args.workers))
    max_arms = max(0, int(args.max_arms))

    pending = [sp for sp in all_specs if not (_arm_dir(out_root, sp) / "done.json").is_file()]
    print(
        f"[START {BATCH_ID}] host={args.host_id} dir={args.direction} device={args.device} "
        f"gpus={gpu_list} workers={n_workers} tracks={sorted(track_filter) if track_filter else 'ALL'} "
        f"pending={len(pending)}/{len(all_specs)} out={out_root}",
        flush=True,
    )

    cond = Condition()
    dispatched = [0]

    def _pop_next() -> Optional[dict]:
        with cond:
            while pending:
                if max_arms > 0 and dispatched[0] >= max_arms:
                    return None
                sp = pending.pop(0)
                if not _is_arm_idle_unclaimed(out_root, sp, args.host_id):
                    continue
                ad = _arm_dir(out_root, sp)
                if not _try_claim_arm(ad, args.host_id):
                    continue
                dispatched[0] += 1
                return sp
            return None

    def _worker(widx: int) -> None:
        gpu_idx = gpu_list[widx % len(gpu_list)] if gpu_list else None
        while True:
            sp = _pop_next()
            if sp is None:
                return
            ad = _arm_dir(out_root, sp)
            try:
                run_single_arena(
                    out_root=out_root,
                    runs_parent=runs_parent,
                    spec=sp,
                    device=args.device,
                    gpu_index=gpu_idx,
                    host_id=args.host_id,
                    direction=args.direction,
                    wnc_url=args.wnc_url,
                )
            finally:
                _release_claim_arm(ad)
            sleep(0.5)

    threads = [Thread(target=_worker, args=(i,), daemon=True) for i in range(n_workers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    aggregate_v21_results(out_root, manifest)
    print(f"[FINISH {BATCH_ID}] host={args.host_id} dispatched={dispatched[0]}", flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Distributed locked dual-pipeline head-to-head PK runner (v21_locked_pk).")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init", help="Generate deterministic 42-arena v21_queue_manifest.json")
    p_init.add_argument("--out-root", type=Path, default=DEFAULT_V21_ROOT)

    p_audit = sub.add_parser("audit", help="Verify availability of all Table V/VI checkpoints on this host")
    p_audit.add_argument("--out-root", type=Path, default=DEFAULT_V21_ROOT)
    p_audit.add_argument("--runs-parent", type=Path, default=None)

    p_agg = sub.add_parser("aggregate", help="Aggregate completed pk_matrix.json files into v21_summary.json")
    p_agg.add_argument("--out-root", type=Path, default=DEFAULT_V21_ROOT)

    p_run = sub.add_parser("run", help="Execute queued v21_locked_pk arenas with multi-worker claim locking")
    p_run.add_argument("--out-root", type=Path, default=DEFAULT_V21_ROOT)
    p_run.add_argument("--runs-parent", type=Path, default=None)
    p_run.add_argument("--direction", choices=("forward", "backward"), default="forward")
    p_run.add_argument("--tracks", default="", help="Comma-separated tracks filter, e.g. v21-P0-Core5 or v21-P1-Full14")
    p_run.add_argument("--workers", type=int, default=2)
    p_run.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    p_run.add_argument("--gpus", default="", help="Comma-separated GPU indices (e.g. 0 or 4,5)")
    p_run.add_argument("--host-id", default="local-win")
    p_run.add_argument("--max-arms", type=int, default=0)
    p_run.add_argument("--wnc-url", default="")

    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.cmd == "init":
        cmd_init(args)
    elif args.cmd == "audit":
        cmd_audit(args)
    elif args.cmd == "aggregate":
        cmd_aggregate(args)
    elif args.cmd == "run":
        cmd_run(args)


if __name__ == "__main__":
    main()
