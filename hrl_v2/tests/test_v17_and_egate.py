"""Unit tests for v17 custom mirrored/random formations, P0/P1/P2 5% gate, unit-adaptive gate, and adaptive annealing."""

from pathlib import Path
import json
import torch

from bch.observation import Observation, Unit
from hrl_v2.anneal import AdaptiveAnnealController
from hrl_v2.calibrate_formations import compute_geometric_metrics, summarize_mirrored_pairs
from hrl_v2.config import HRLv2Config, resolve_extended_limit
from hrl_v2.custom_formations import (
    CUSTOM_FORMATIONS,
    V17_ALL_CUSTOM_SCENARIOS,
    V17_CUSTOM_RAND_SCENARIOS,
    V17_CUSTOM_SCENARIOS,
    generate_random_mirrored_formation,
    validate_all_custom_formations,
)
from hrl_v2.influence_map import (
    compute_engagement_gate,
    compute_unit_engagement_gates,
    extract_entity_pack,
)
from hrl_v2.lower_policy import DyIMCHRLPolicy
from hrl_v2.tactical_cluster import CLUSTER_STAT_DIM
from hrl_v2.v17_distributed import (
    V17_P1_METHODS,
    V17_P2_METHODS,
    _arm_dir,
    _build_v17_command,
    build_v17_manifest,
    compute_priority1_gate,
)


def _mock_unit(tag: int, x: float, y: float, *, attack_range: float = 5.0, is_medivac: bool = False) -> Unit:
    return Unit(
        tag=tag, x=x, y=y, health=45.0, health_max=45.0, radius=0.375,
        cooldown=0.0, shield=0.0, shield_max=0.0, unit_type=1,
        attack_range=attack_range, is_medivac=is_medivac,
    )


def test_custom_formations_validation_and_mirror_symmetry():
    assert len(V17_CUSTOM_SCENARIOS) == 16
    assert len(V17_CUSTOM_RAND_SCENARIOS) == 8
    assert len(V17_ALL_CUSTOM_SCENARIOS) == 24
    report = validate_all_custom_formations()
    assert len(report) == 24
    for sc in V17_ALL_CUSTOM_SCENARIOS:
        assert sc in report
        assert report[sc]["min_pair_d"] >= 1.25
        base = CUSTOM_FORMATIONS[sc].base_scenario
        assert resolve_extended_limit(sc, 120, True) == resolve_extended_limit(base, 120, True)
        gm = compute_geometric_metrics(CUSTOM_FORMATIONS[sc])
        assert gm["mirror_exact"] is True
        assert gm["t0_exposure_asymmetry"] == 0.0

    # Parametric seeded random generator produces distinct deterministic layouts per seed
    r1, b1 = generate_random_mirrored_formation("MMM", 9001)
    r2, b2 = generate_random_mirrored_formation("MMM", 9002)
    assert len(r1) == 10 and len(b1) == 10
    assert r1 != r2

    # Pair summarizer computes difficulty grade & mirror asymmetry cleanly
    pairs = summarize_mirrored_pairs([
        {"scenario": "8m_tight", "win_rate": 0.42},
        {"scenario": "8m_tightm", "win_rate": 0.46},
    ])
    assert len(pairs) == 1
    assert pairs[0]["difficulty_grade"] == "IDEAL_SWEET_SPOT"
    assert abs(pairs[0]["mirror_asymmetry"] - 0.04) < 1e-6


def test_v17_manifest_and_5pct_priority_gate(tmp_path: Path):
    m = build_v17_manifest()
    assert m["batch_id"] == "v17_custom_formations"
    assert m["priority0_arms"] == 51
    assert m["priority1_arms"] == 432
    assert m["priority2_arms"] == 576
    assert m["total_arms"] == 1059
    assert m["p2_unlock_remaining_frac"] == 0.05
    # 5% of (51 + 432 = 483) = floor(24.15) = 24 remaining -> unlock once >= 459 completed
    assert m["p2_unlock_remaining_arms"] == 24

    p0_specs = [g["spec"] for g in m["groups"] if g["priority"] == 0]
    p1_specs = [g["spec"] for g in m["groups"] if g["priority"] == 1]
    p2_specs = [g["spec"] for g in m["groups"] if g["priority"] == 2]
    p01_specs = p0_specs + p1_specs
    assert len(p0_specs) == 51 and len(p1_specs) == 432 and len(p2_specs) == 576
    assert {s["method"] for s in p1_specs} == {x[2] for x in V17_P1_METHODS}
    assert {s["method"] for s in p2_specs} == {x[2] for x in V17_P2_METHODS}

    # Initially locked (0/483 done -> 100% remaining)
    g0 = compute_priority1_gate(tmp_path, p01_specs, unlock_remaining_frac=0.05)
    assert g0["p2_unlocked"] is False
    assert g0["p1_remaining"] == 483

    # Complete 458/483 -> 25 remaining (5.18% > 5.0%) -> STILL LOCKED
    for sp in p01_specs[:458]:
        ad = _arm_dir(tmp_path, sp)
        ad.mkdir(parents=True, exist_ok=True)
        (ad / "done.json").write_text(json.dumps({"ok": True}), encoding="utf-8")
    g458 = compute_priority1_gate(tmp_path, p01_specs, unlock_remaining_frac=0.05)
    assert g458["p1_remaining"] == 25
    assert g458["p2_unlocked"] is False

    # Complete 459th arm -> 24 remaining (4.97% <= 5.0%) -> UNLOCKED!
    ad459 = _arm_dir(tmp_path, p01_specs[458])
    ad459.mkdir(parents=True, exist_ok=True)
    (ad459 / "done.json").write_text(json.dumps({"ok": True}), encoding="utf-8")
    g459 = compute_priority1_gate(tmp_path, p01_specs, unlock_remaining_frac=0.05)
    assert g459["p1_remaining"] == 24
    assert g459["p2_unlocked"] is True

    # Verify P0 ZeroAnneal, P1 DyIM-egate, and P2 VDN CLI command construction
    cmd_p0_zero = _build_v17_command(p0_specs[0], tmp_path / "p0z", tmp_path / "v15.pt", "cuda")
    assert "hrl_v2.run_experiment" in cmd_p0_zero
    assert "--adaptive-anneal" in cmd_p0_zero
    assert "--anneal-temp-start" in cmd_p0_zero and "0.08" in cmd_p0_zero
    assert "--anneal-temp-end" in cmd_p0_zero and "0.01" in cmd_p0_zero
    assert "--anneal-entropy-end-frac" in cmd_p0_zero and "0.0" in cmd_p0_zero

    cmd_dyim = _build_v17_command(p1_specs[0], tmp_path / "d0", None, "cuda")
    assert "--im-engage-gate" in cmd_dyim
    assert "--im-gate-mode" in cmd_dyim and "unit_adaptive" in cmd_dyim
    assert "--adaptive-anneal" in cmd_dyim

    cmd_vdn = _build_v17_command(p2_specs[0], tmp_path / "b0", None, "cpu")
    assert "hrl_v2.run_baseline" in cmd_vdn
    assert "--algo" in cmd_vdn and "vdn" in cmd_vdn
    assert "--adaptive-anneal" in cmd_vdn


def test_engagement_gated_im_global_and_unit_adaptive():
    # 1. Global mode thresholds (6.5 / 10.0)
    obs_far = Observation(
        friendly=(_mock_unit(1, 9.0, 16.0), _mock_unit(2, 9.5, 16.5)),
        enemy=(_mock_unit(10, 23.0, 16.0), _mock_unit(11, 23.5, 16.5)),
        step=0, game_loop=0, map_height=32, influence_scale=32.0,
    )
    assert compute_engagement_gate(obs_far, r_on=6.5, r_off=10.0, mode="global") == 0.0

    obs_mid = Observation(
        friendly=(_mock_unit(1, 11.875, 16.0),),
        enemy=(_mock_unit(10, 20.125, 16.0),),
        step=5, game_loop=40, map_height=32, influence_scale=32.0,
    )
    g_mid = compute_engagement_gate(obs_mid, r_on=6.5, r_off=10.0, mode="global")
    assert abs(g_mid - 0.5) < 1e-5

    # 2. Unit-adaptive mode: Melee Zealot (0.5) vs Melee Zealot (0.5) at dist=7.0 -> R_eff=2.5, r_off=6.5 -> g=0.0!
    obs_melee = Observation(
        friendly=(_mock_unit(1, 10.0, 16.0, attack_range=0.5),),
        enemy=(_mock_unit(10, 17.0, 16.0, attack_range=0.5),),
        step=0, game_loop=0, map_height=32, influence_scale=32.0,
    )
    g_m, gu_m = compute_unit_engagement_gates(obs_melee, (1,), mode="unit_adaptive")
    assert g_m == 0.0 and gu_m[0] == 0.0

    # Same distance 7.0, but enemy is Stalker (range=6.0) -> R_eff=6.0, r_on=7.0 -> g=1.0!
    # Meanwhile a second friendly Zealot sitting far back at x=2.0 (dist=15.0) stays g_1=0.0!
    obs_hetero = Observation(
        friendly=(
            _mock_unit(1, 10.0, 16.0, attack_range=0.5),  # dist=7.0 to Stalker -> engaged!
            _mock_unit(2, 2.0, 16.0, attack_range=0.5),   # dist=15.0 to Stalker -> backline noise-free!
        ),
        enemy=(_mock_unit(10, 17.0, 16.0, attack_range=6.0),),
        step=0, game_loop=0, map_height=32, influence_scale=32.0,
    )
    g_h, gu_h = compute_unit_engagement_gates(obs_hetero, (1, 2), mode="unit_adaptive")
    assert g_h == 1.0
    assert gu_h[0] == 1.0 and gu_h[1] == 0.0

    # 3. Verify DyIMCHRLPolicy fast-path & gradient flow under unit_adaptive gate
    cfg = HRLv2Config(
        im_mode="learnable",
        use_unit_fusion=True,
        use_im_cross_attn=True,
        im_engage_gate=True,
        im_gate_mode="unit_adaptive",
    )
    policy = DyIMCHRLPolicy(cfg, obs_dim=24, state_dim=32, n_actions=8, n_agents=2)
    policy.eval()

    ep_far = extract_entity_pack(obs_far, (1, 2), max_entities=4, grid_size=64)
    ef = torch.from_numpy(ep_far.entity_feats).unsqueeze(0)
    em = torch.from_numpy(ep_far.entity_mask).unsqueeze(0)

    with torch.no_grad():
        out_off = policy.encode_upper(None, entity_feats=ef, entity_mask=em, engage_gate=torch.tensor([0.0]))
        assert torch.allclose(out_off.spatial_feat, torch.zeros_like(out_off.spatial_feat))
        assert torch.allclose(out_off.local_fields_5ch, torch.zeros_like(out_off.local_fields_5ch))
        ent_only = torch.nn.functional.normalize(out_off.entity_summary, p=2, dim=-1, eps=1e-6)
        assert torch.allclose(out_off.z_cont, ent_only, atol=1e-5)

        cf = torch.randn(1, 3, CLUSTER_STAT_DIM)
        cc = torch.zeros(1, 3, 2)
        cm = torch.tensor([[1.0, 0.0, 0.0]])
        fused_off = policy.fuse_cluster_features(
            out_off.spatial_feat, cf, cc, cm, engage_8x8=out_off.engage_8x8, engage_gate=torch.tensor([0.0])
        )
        assert torch.allclose(fused_off[:, :, CLUSTER_STAT_DIM:], torch.zeros_like(fused_off[:, :, CLUSTER_STAT_DIM:]))

    policy.train()
    ef2 = ef.repeat(2, 1, 1)
    em2 = em.repeat(2, 1)
    out_mix = policy.encode_upper(None, entity_feats=ef2, entity_mask=em2, engage_gate=torch.tensor([0.0, 1.0]))
    loss = out_mix.z_cont.pow(2).sum() + out_mix.spatial_feat.pow(2).sum()
    loss.backward()
    has_atif_grad = any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in policy.abstractor.atif.parameters())
    assert has_atif_grad


def test_adaptive_zero_exploration_annealing_and_guard():
    ctrl = AdaptiveAnnealController(
        enabled=True,
        temp_start=1.0,
        temp_end=0.01,
        ent_start_frac=1.0,
        ent_end_frac=0.0,
        min_progress=0.25,
        force_start_progress=0.75,
        target_wr=0.62,
        collapse_drop=0.12,
        cool_rate=0.10,
        relax_step=0.08,
        min_episodes_between_ticks=10,
    )
    # Warmup: stays at full exploration when progress < 0.25 and WR is moderate
    s1 = ctrl.observe(progress=0.10, episodes=100, rolling_wr=0.35, rolling_stale=0.0)
    assert s1.phase == "warmup" and s1.cool == 0.0 and abs(s1.temperature - 1.0) < 1e-6

    # Performance-driven cooling kicks in once past warmup and WR stabilizes above target_wr=0.62
    for step_i in range(16):
        s_cool = ctrl.observe(progress=0.32 + step_i * 0.015, episodes=300 + step_i * 20, rolling_wr=0.72, rolling_stale=0.0)
    assert s_cool.cool > 0.35 and s_cool.temperature < 0.75 and s_cool.phase == "cooling"
    cool_before_drop = s_cool.cool

    # Sudden >12pp win-rate drop triggers anti-collapse relaxation!
    for step_i in range(4):
        s_guard = ctrl.observe(progress=0.60 + step_i * 0.01, episodes=700 + step_i * 20, rolling_wr=0.30, rolling_stale=0.0)
    assert ctrl.guard_events >= 1
    assert s_guard.cool < cool_before_drop
    assert s_guard.phase == "guard_relax"

    # State dict round-trip preserves exact state
    sd = ctrl.state_dict()
    ctrl2 = AdaptiveAnnealController(enabled=True, temp_start=1.0, temp_end=0.01, ent_start_frac=1.0, ent_end_frac=0.0)
    ctrl2.load_state_dict(sd)
    assert ctrl2.cool == ctrl.cool and ctrl2.guard_events == ctrl.guard_events

    # Final convergence reaches exact 0 exploration (T=0.01, ent=0.0, eps_scale=0.0, det_prob=1.0)
    for step_i in range(15):
        s_end = ctrl2.observe(progress=0.80 + step_i * 0.015, episodes=800 + step_i * 20, rolling_wr=0.78, rolling_stale=0.0)
    assert s_end.phase == "converged_zero"
    assert abs(s_end.temperature - 0.01) < 1e-6
    assert s_end.ent_scale == 0.0
    assert s_end.eps_scale == 0.0
    assert s_end.det_prob == 1.0
