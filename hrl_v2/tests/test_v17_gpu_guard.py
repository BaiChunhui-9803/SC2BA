from types import SimpleNamespace

from hrl_v2.v17_gpu_guard import allocation_error, eligible, retry_policy, run_guarded
from hrl_v2.v15_distributed import DEFAULT_V15_POLICY, _select_auto_target


def card(free=22000, util=0, other=0, own=0):
    return dict(free_mib=free, used_mib=24564-free, util_pct=util,
                self_procs=own, other_procs=other, other_users=[])


def test_manual_admission_reserves_vram_and_recovers_after_cooldown():
    policy = dict(DEFAULT_V15_POLICY, mode="auto", allowed_gpus=[4], blocked_gpus=[],
                  min_gpu_free_mib=5000, vram_per_worker_mib=900)
    for free in (23, 5000, 5899):
        assert not eligible(4, policy, {"gpus": {4:card(free)}}, 100, {})
    probe = {"gpus": {4: card()}}
    assert not eligible(4, policy, probe, 100, {"retry_at": 110})
    assert eligible(4, policy, probe, 110, {"retry_at": 110})
    assert not eligible(4, policy, {}, 111, {})
    assert not eligible(4, dict(policy, blocked_gpus=[4]), probe, 111, {})


def test_recovery_uses_only_idle_or_own_cards_and_preserves_policy():
    policy = dict(DEFAULT_V15_POLICY, mode="auto", allowed_gpus=[3,4,7], blocked_gpus=[],
                  cpu_fallback_enabled=True, allow_shared_other_user_gpus=True)
    probe = {"gpus": {3:card(24100), 4:card(22000, other=1), 7:card(22100, own=1)}}
    recovery = retry_policy(policy, probe, {}, [3,4,7])
    assert recovery["allowed_gpus"] == [3]
    assert policy["allowed_gpus"] == [3,4,7] and policy["cpu_fallback_enabled"]
    assert retry_policy(policy, probe, {7:1}, [7])["allowed_gpus"] == [7]
    for mode in ("auto", "paused", "cpu_only"):
        p = retry_policy(dict(policy,mode=mode), probe, {}, [4])
        assert _select_auto_target({"method":"pymarl-vdn"},p,probe,{},0)[0] is None


def test_only_v17_cuda_allocation_failures_are_guarded(monkeypatch, tmp_path):
    assert allocation_error("torch.OutOfMemoryError: CUDA out of memory.")
    assert allocation_error("CUDA error: out of memory")
    assert allocation_error("CUBLAS_STATUS_ALLOC_FAILED")
    assert allocation_error("CUDA-capable device(s) is/are busy or unavailable")
    assert not allocation_error("SC2 closed the websocket")
    monkeypatch.setenv("HRL_V2_STATUS_META", '{"batch_id":"v16_pymarl_baselines","gpu":4}')
    assert run_guarded(lambda c,p: c.device, SimpleNamespace(device="cuda"), tmp_path) == "cuda"
