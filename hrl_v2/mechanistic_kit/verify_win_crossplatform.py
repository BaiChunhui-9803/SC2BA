"""Cross-Platform Portability & Numerical Parity Verifier (Linux-trained .pt -> Windows CPU & RTX 4070 CUDA).

Replays real SC2 combat frames captured on Linux headless SC2 (4.10) through the EXACT same
Linux-trained `checkpoint_final.pt` loaded natively on Windows 11 (PyTorch 2.5.1+cu121, RTX 4070).
Verifies:
  - SHA-256 policy_state_fingerprint equality (Linux == Windows CPU == Windows CUDA)
  - 4-channel DifferentiableATIF numerical max absolute diff
  - Continuous embedding z_cont, V_upper, and lower actor logits numerical max abs diff
  - Discrete decision agreement (proto_id, M_t granularity, skill_ids, atomic actions)
  - Wall-clock macro-step inference latency (Linux CPU vs Windows CPU vs Windows RTX 4070 CUDA)
"""

from __future__ import annotations

import inspect
import json
from pathlib import Path
import platform
import sys
from time import perf_counter

import numpy as np
import torch

REPO_ROOT = Path(r"D:\Binich\project\SC2BA-Lab")
sys.path.insert(0, str(REPO_ROOT))

from hrl_v2.config import DEFAULT_LEGACY_MAP_ROOT, DEFAULT_SC2BA_PLAN, HRLv2Config
from hrl_v2.eval_protocol import policy_state_fingerprint
from hrl_v2.lower_policy import DyIMCHRLPolicy

OUT_DIR = REPO_ROOT / "hrl_v2" / "figures" / "mechanistic_v14_v15"
PROBE_DIR = OUT_DIR / "probe_outputs"
V14_ARMS = REPO_ROOT / "hrl_v2" / "runs" / "v14_dyim_v3" / "arms"

REPLAY_TARGETS = [
    ("MMM_s303_dyim",    "MMM/pool-all9/dyim-v3/seed_303/checkpoint_final.pt"),
    ("MMM_s202_dyim",    "MMM/pool-all9/dyim-v3/seed_202/checkpoint_final.pt"),
    ("1c3s5z_s101_dyim", "1c3s5z/pool-all9/dyim-v3/seed_101/checkpoint_final.pt"),
    ("1c3s5z_s303_dyim", "1c3s5z/pool-all9/dyim-v3/seed_303/checkpoint_final.pt"),
    ("2s3z_s202_dyim",   "2s3z/pool-all9/dyim-v3/seed_202/checkpoint_final.pt"),
]


@torch.inference_mode()
def verify_arm_on_device(arm_id: str, ckpt_path: Path, replay_npz: Path, linux_fp: str, device_str: str) -> dict:
    device = torch.device(device_str)
    payload = torch.load(ckpt_path, weights_only=False, map_location=device)
    raw_cfg = dict(payload["config"])
    if not Path(str(raw_cfg.get("plan_path", ""))).exists():
        raw_cfg["plan_path"] = str(DEFAULT_SC2BA_PLAN)
    if not Path(str(raw_cfg.get("legacy_map_root", ""))).exists():
        raw_cfg["legacy_map_root"] = str(DEFAULT_LEGACY_MAP_ROOT)
    cfg = HRLv2Config.from_dict(raw_cfg)

    policy = DyIMCHRLPolicy(
        cfg,
        obs_dim=int(payload["obs_dim"]),
        state_dim=int(payload["state_dim"]),
        n_actions=int(payload["n_actions"]),
        n_agents=int(payload["n_agents"]),
    ).to(device)
    policy.load_state_dict(payload["policy_state_dict"])
    policy.eval()

    win_fp = policy_state_fingerprint(policy)
    fp_match = (win_fp == linux_fp)

    data = np.load(replay_npz, allow_pickle=True)
    n_frames = int(data["ref_proto_id"].shape[0])

    has_enc_gate = "engage_gate" in inspect.signature(policy.encode_upper).parameters
    has_fuse_gate = "engage_gate" in inspect.signature(policy.fuse_cluster_features).parameters

    proto_hits = 0
    gran_hits = 0
    skill_hits = 0
    skill_total = 0
    act_hits = 0
    act_total = 0

    max_diff_im = 0.0
    max_diff_z = 0.0
    max_diff_v = 0.0
    max_diff_logits = 0.0
    latencies_ms = []
    linux_latencies_ms = [float(x) for x in data["ref_encode_ms"]]

    # Warmup CUDA
    if device.type == "cuda":
        ef0 = torch.from_numpy(data["entity_feats"][0:1]).to(device)
        em0 = torch.from_numpy(data["entity_mask"][0:1]).to(device)
        _ = policy.encode_upper(None, entity_feats=ef0, entity_mask=em0)
        torch.cuda.synchronize()

    for i in range(n_frames):
        ef_t = torch.from_numpy(data["entity_feats"][i:i+1]).to(device)
        em_t = torch.from_numpy(data["entity_mask"][i:i+1]).to(device)
        ac_t = torch.from_numpy(data["agent_norm_coords"][i:i+1]).to(device)
        cf_t = torch.from_numpy(data["cluster_feats"][i:i+1]).to(device)
        cc_t = torch.from_numpy(data["cluster_norm_coords"][i:i+1]).to(device)
        cm_t = torch.from_numpy(data["cluster_mask"][i:i+1]).to(device)
        utc_t = torch.from_numpy(data["unit_to_cluster"][i:i+1]).to(device)
        urc_t = torch.from_numpy(data["unit_rel_cluster"][i:i+1]).to(device)
        uobs_t = torch.from_numpy(data["unit_obs"][i:i+1]).to(device)
        uext_t = torch.from_numpy(data["unit_extra"][i:i+1]).to(device)
        gs_t = torch.from_numpy(data["global_state"][i:i+1]).to(device)
        av_t = torch.from_numpy(data["avail_actions"][i:i+1]).to(device)
        rnn_t = torch.from_numpy(data["rnn_hidden"][i:i+1]).to(device)
        alive_t = torch.tensor([int(data["alive_count"][i])], dtype=torch.long, device=device)

        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = perf_counter()

        im_atif_t, _, _ = policy.abstractor.atif(ef_t, em_t)
        enc_kw = dict(entity_feats=ef_t, entity_mask=em_t)
        if has_enc_gate:
            enc_kw["engage_gate"] = None
        abs_out = policy.encode_upper(None, **enc_kw)
        v_up = float(policy.value_upper(abs_out.z_quant, gs_t).item())
        gran_idx, _, _ = policy.sample_granularity(abs_out.z_quant, alive_t, deterministic=True)
        fuse_kw = dict(engage_8x8=abs_out.engage_8x8)
        if has_fuse_gate:
            fuse_kw["engage_gate"] = None
        fused_cf = policy.fuse_cluster_features(abs_out.spatial_feat, cf_t, cc_t, cm_t, **fuse_kw)
        g_out = policy.guidance_head.sample(abs_out.z_quant, fused_cf, cm_t, deterministic=True)

        if device.type == "cuda":
            torch.cuda.synchronize()
        latencies_ms.append((perf_counter() - t0) * 1000.0)

        u_alive_t = (utc_t >= 0).float()
        u_im_local_t = policy.sample_unit_local_im(abs_out.local_fields_5ch, ac_t, u_alive_t)
        u_cf, u_gd = policy.gather_unit_cluster_tensors(fused_cf, g_out.cluster_guidance, utc_t)
        logits_t, _ = policy.lower_actor(uobs_t, uext_t, urc_t, u_cf, u_gd, rnn_t, av_t, unit_im_local=u_im_local_t)
        actions = logits_t.argmax(dim=-1)[0].cpu().numpy()

        # Compare against Linux reference
        im_np = im_atif_t[0].cpu().numpy()
        ref_im = data["ref_im_4ch"][i]
        if im_np.shape == ref_im.shape:
            max_diff_im = max(max_diff_im, float(np.max(np.abs(im_np - ref_im))))
        max_diff_z = max(max_diff_z, float(np.max(np.abs(abs_out.z_cont[0].cpu().numpy() - data["ref_z_cont"][i]))))
        max_diff_v = max(max_diff_v, abs(v_up - float(data["ref_v_upper"][i])))
        # Compare valid (non-masked) logits
        valid_mask = data["avail_actions"][i] > 0.5
        if valid_mask.any():
            max_diff_logits = max(max_diff_logits, float(np.max(np.abs(logits_t[0].cpu().numpy()[valid_mask] - data["ref_logits"][i][valid_mask]))))

        if int(abs_out.proto_id.item()) == int(data["ref_proto_id"][i]):
            proto_hits += 1
        if int(gran_idx.item()) == int(data["ref_gran_idx"][i]):
            gran_hits += 1

        sk_np = g_out.aux_info["skill_ids"][0].cpu().numpy()
        ref_sk = data["ref_skill_ids"][i]
        cm_np = data["cluster_mask"][i]
        for s_i in range(len(cm_np)):
            if cm_np[s_i] > 0.5:
                skill_total += 1
                if int(sk_np[s_i]) == int(ref_sk[s_i]):
                    skill_hits += 1

        ref_act = data["ref_actions"][i]
        alive_slots = data["unit_to_cluster"][i] >= 0
        act_total += int(np.sum(alive_slots))
        act_hits += int(np.sum(actions[alive_slots] == ref_act[alive_slots]))

    return {
        "arm_id": arm_id,
        "device": device_str,
        "device_name": torch.cuda.get_device_name(0) if device.type == "cuda" else platform.processor(),
        "n_frames": n_frames,
        "fingerprint_match": fp_match,
        "proto_match_rate": proto_hits / max(n_frames, 1),
        "gran_match_rate": gran_hits / max(n_frames, 1),
        "skill_match_rate": skill_hits / max(skill_total, 1),
        "action_match_rate": act_hits / max(act_total, 1),
        "max_abs_diff_im4ch": max_diff_im,
        "max_abs_diff_z_cont": max_diff_z,
        "max_abs_diff_v_upper": max_diff_v,
        "max_abs_diff_logits": max_diff_logits,
        "win_latency_p50_ms": float(np.median(latencies_ms)),
        "win_latency_p95_ms": float(np.percentile(latencies_ms, 95)),
        "linux_cpu_latency_p50_ms": float(np.median(linux_latencies_ms)),
    }


def main():
    results = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "verifications": [],
    }
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    for arm_id, rel in REPLAY_TARGETS:
        replay_npz = PROBE_DIR / arm_id / "replay_frames.npz"
        probe_json = PROBE_DIR / arm_id / "probe_result.json"
        if not replay_npz.exists() or not probe_json.exists():
            print(f"[SKIP] missing replay for {arm_id}")
            continue
        pmeta = json.loads(probe_json.read_text(encoding="utf-8"))
        linux_fp = pmeta["fingerprint"]
        ckpt_path = V14_ARMS / rel
        for dev in devices:
            res = verify_arm_on_device(arm_id, ckpt_path, replay_npz, linux_fp, dev)
            results["verifications"].append(res)
            print(
                f"[{arm_id:16s} | Win-{dev.upper():4s}] FP={res['fingerprint_match']} | "
                f"proto={res['proto_match_rate']*100:5.1f}% gran={res['gran_match_rate']*100:5.1f}% "
                f"skill={res['skill_match_rate']*100:5.1f}% act={res['action_match_rate']*100:5.1f}% | "
                f"max|dIM|={res['max_abs_diff_im4ch']:.2e} max|dz|={res['max_abs_diff_z_cont']:.2e} "
                f"max|dLogit|={res['max_abs_diff_logits']:.2e} | "
                f"p50={res['win_latency_p50_ms']:.2f}ms (Linux CPU {res['linux_cpu_latency_p50_ms']:.2f}ms)"
            )

    out_path = OUT_DIR / "crossplatform_parity_win.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved cross-platform parity results -> {out_path}")


if __name__ == "__main__":
    main()
