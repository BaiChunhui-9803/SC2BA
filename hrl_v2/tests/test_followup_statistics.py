"""Protect the endpoint and exact paired inference used for the mechanism figures."""
import json

from hrl_v2.mechanistic_kit.analyze_codebook_followups import (
    exact_signed_rank, first_observed_cap, holm,
)


def test_rank_ties_and_zero_pairs():
    assert exact_signed_rank([0, 0, 0]) == (0.0, 1.0, 0)
    assert exact_signed_rank([1, 1, 1, 0]) == (0.0, 0.25, 3)
    assert exact_signed_rank([-1, 1, -1, 1]) == (5.0, 1.0, 4)
    assert holm([0.04, 0.001, 0.03]) == [0.06, 0.003, 0.06]


def test_interleaved_attempt_is_tied_to_verified_endpoint(tmp_path):
    def row(update, episodes, finished, k, splits, events, entropy):
        return {"update":update,"steps":update*10,"episodes":episodes,"lower_samples":10,
                "episodes_finished":finished,"active_prototypes":k,"total_splits":splits,
                "total_merges":0,"total_prunes":0,"split_merge_events":[{"event":e} for e in events],
                "usage_entropy":entropy}
    # Both attempts start at update 1; unfinished B writes again after final A.
    a1=row(1,3,3,2,0,[],0.5)
    b1=row(1,2,2,2,0,[],0.4)
    a2=row(2,7,4,3,1,["split"],0.7)
    b2=row(2,5,3,2,0,[],0.5)
    a3=row(3,10,3,3,1,[],0.8)
    b3=row(3,8,3,2,0,[],0.6)
    src=tmp_path/"evolution.jsonl"
    src.write_text("\n".join(json.dumps(r) for r in (a1,b1,a2,b2,a3,b3)),encoding="utf-8")
    report={"updates":3,"train_steps":30,"train_episodes":10,"config":{"max_prototypes":3},
            "final_eval":{"codebook_diagnostics":a3}}
    assert first_observed_cap(src,report) == (2,7,1)
