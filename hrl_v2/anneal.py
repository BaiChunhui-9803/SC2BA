"""Adaptive performance-driven zero-exploration annealing controller for DyIM-CHRL & baselines.

Replaces hardcoded episode-N tail schedules with a closed-loop controller driven by:
  1. EMA-smoothed rolling win rate (readiness & plateau detection),
  2. Anti-collapse / stalemate guard (pauses & slightly relaxes cooling on sudden >12pp drops),
  3. Gentle late-budget convergence floor so exploration smoothly cools all the way to 0
     (T -> 0.01, entropy_scale -> 0.0, epsilon -> 0.0, det_rollout_prob -> 1.0) and stabilizes.

Also supports legacy fixed-tail cosine annealing (v15/v16) transparently when adaptive_anneal=False.
"""

from collections import deque
from dataclasses import dataclass
import math
from typing import Dict, Optional, Tuple


@dataclass
class AnnealSnapshot:
    cool: float           # [0, 1] normalized cooling progress (0=full explore, 1=zero explore)
    temperature: float    # sampling temperature (approaches temp_end, e.g. 0.01)
    ent_scale: float      # entropy bonus multiplier (approaches ent_end_frac, e.g. 0.0)
    eps_scale: float      # [0, 1] residual epsilon multiplier for value-based baselines (1 -> 0)
    det_prob: float       # [0, 1] deterministic rollout probability for R-MAPPO (0 -> 1)
    phase: str            # off | fixed_tail | warmup | exploring | cooling | guard_relax | converged_zero
    ema_wr: Optional[float] = None
    peak_wr: Optional[float] = None


class AdaptiveAnnealController:
    """Closed-loop performance-driven exploration annealing controller."""

    def __init__(
        self,
        *,
        enabled: bool = False,
        temp_start: float = 1.0,
        temp_end: float = 0.01,
        ent_start_frac: float = 1.0,
        ent_end_frac: float = 0.0,
        min_progress: float = 0.25,
        force_start_progress: float = 0.72,
        target_wr: float = 0.62,
        plateau_delta: float = 0.025,
        plateau_patience: int = 3,
        collapse_drop: float = 0.12,
        stale_guard: float = 0.18,
        cool_rate: float = 0.06,
        relax_step: float = 0.08,
        ema_alpha: float = 0.20,
        min_episodes_between_ticks: int = 25,
    ):
        self.enabled = bool(enabled)
        self.temp_start = max(float(temp_start), 1e-3)
        self.temp_end = max(float(temp_end), 1e-3)
        self.ent_start_frac = max(0.0, min(1.0, float(ent_start_frac)))
        self.ent_end_frac = max(0.0, min(1.0, float(ent_end_frac)))
        self.min_progress = max(0.0, min(0.95, float(min_progress)))
        self.force_start_progress = max(self.min_progress, min(0.98, float(force_start_progress)))
        self.target_wr = float(target_wr)
        self.plateau_delta = float(plateau_delta)
        self.plateau_patience = max(1, int(plateau_patience))
        self.collapse_drop = float(collapse_drop)
        self.stale_guard = float(stale_guard)
        self.cool_rate = max(0.005, float(cool_rate))
        self.relax_step = max(0.0, float(relax_step))
        self.ema_alpha = max(0.01, min(1.0, float(ema_alpha)))
        self.min_episodes_between_ticks = max(1, int(min_episodes_between_ticks))

        self.cool: float = 0.0
        self.phase: str = "warmup" if self.enabled else "off"
        self.ema_wr: Optional[float] = None
        self.peak_wr: float = 0.0
        self.wr_history: deque = deque(maxlen=max(4, self.plateau_patience + 2))
        self.plateau_streak: int = 0
        self.hold_ticks: int = 0
        self.last_tick_episode: int = -10**9
        self.guard_events: int = 0

    def _snapshot(self) -> AnnealSnapshot:
        if not self.enabled:
            return AnnealSnapshot(
                cool=0.0,
                temperature=1.0,
                ent_scale=1.0,
                eps_scale=1.0,
                det_prob=0.0,
                phase="off",
                ema_wr=self.ema_wr,
                peak_wr=self.peak_wr if self.ema_wr is not None else None,
            )
        c = max(0.0, min(1.0, float(self.cool)))
        # Smooth cosine easing on top of continuous cool in [0, 1]
        s = 0.5 * (1.0 - math.cos(math.pi * c))
        temp = self.temp_start + s * (self.temp_end - self.temp_start)
        ent = self.ent_start_frac + s * (self.ent_end_frac - self.ent_start_frac)
        if c >= 0.995:
            temp = self.temp_end
            ent = self.ent_end_frac
            s = 1.0
        eps_scale = max(0.0, 1.0 - s)
        det_prob = max(0.0, min(1.0, s))
        return AnnealSnapshot(
            cool=round(c, 4),
            temperature=float(temp),
            ent_scale=float(ent),
            eps_scale=float(eps_scale),
            det_prob=float(det_prob),
            phase=self.phase,
            ema_wr=round(float(self.ema_wr), 4) if self.ema_wr is not None else None,
            peak_wr=round(float(self.peak_wr), 4) if self.ema_wr is not None else None,
        )

    def current(self) -> AnnealSnapshot:
        return self._snapshot()

    def observe(
        self,
        *,
        progress: float,
        episodes: int,
        rolling_wr: Optional[float],
        rolling_stale: Optional[float] = None,
        force_tick: bool = False,
    ) -> AnnealSnapshot:
        """Update internal adaptive state from latest progress & rolling win/stalemate rates."""
        if not self.enabled:
            return self._snapshot()

        prog = max(0.0, min(1.0, float(progress)))
        ep = int(episodes)
        if not force_tick and (ep - self.last_tick_episode) < self.min_episodes_between_ticks and prog < 0.98:
            return self._snapshot()
        self.last_tick_episode = ep

        stale = float(rolling_stale) if rolling_stale is not None else 0.0
        if rolling_wr is not None:
            wr = max(0.0, min(1.0, float(rolling_wr)))
            if self.ema_wr is None:
                self.ema_wr = wr
            else:
                self.ema_wr = (1.0 - self.ema_alpha) * self.ema_wr + self.ema_alpha * wr
            self.wr_history.append(self.ema_wr)
            if self.ema_wr > self.peak_wr:
                self.peak_wr = self.ema_wr

        # Compute recent improvement slope over window
        slope = 0.0
        if len(self.wr_history) >= 3:
            slope = float(self.wr_history[-1] - self.wr_history[0])
            if abs(slope) <= self.plateau_delta:
                self.plateau_streak += 1
            else:
                self.plateau_streak = 0

        # Anti-collapse & stalemate guard (active while cooling before final 8% settle lock-in)
        collapse_detected = (
            self.cool > 0.05
            and prog < 0.92
            and self.ema_wr is not None
            and ((self.peak_wr - self.ema_wr) >= self.collapse_drop or stale >= self.stale_guard)
        )
        if collapse_detected:
            self.cool = max(0.0, self.cool - self.relax_step)
            self.hold_ticks = 2
            self.guard_events += 1
            self.phase = "guard_relax"
            return self._snapshot()

        if self.hold_ticks > 0 and prog < 0.90:
            self.hold_ticks -= 1
            self.phase = "guard_relax"
            return self._snapshot()

        # Gentle late-budget convergence floor: guarantees smooth landing at cool=1.0 (0 exploration)
        if prog >= self.force_start_progress:
            span = max(1e-4, 1.0 - self.force_start_progress)
            tail_p = min(1.0, max(0.0, (prog - self.force_start_progress) / span))
            late_floor = tail_p ** 1.35
        else:
            late_floor = 0.0

        # Early warmup protection unless policy already mastered the task (>= 0.85 WR)
        early_mastered = self.ema_wr is not None and self.ema_wr >= 0.85 and len(self.wr_history) >= 2
        if prog < self.min_progress and not early_mastered:
            self.phase = "warmup"
            return self._snapshot()

        # Decide cooling speed from performance & plateau state
        high_perf = self.ema_wr is not None and self.ema_wr >= self.target_wr
        plateaued = self.plateau_streak >= self.plateau_patience
        fast_climb = len(self.wr_history) >= 3 and slope > self.plateau_delta * 1.5

        delta = 0.0
        if late_floor > self.cool:
            # Smoothly track or lead the late-stage convergence floor to 0 exploration
            delta = max(self.cool_rate, (late_floor - self.cool) * 0.6 + 0.02)
        elif high_perf and not fast_climb:
            # Policy is strong and stabilizing -> cool smoothly toward deterministic exploitation
            bonus = 1.4 if (self.ema_wr or 0.0) >= 0.80 else 1.0
            delta = self.cool_rate * bonus
        elif plateaued and not fast_climb:
            # Exploration noise is limiting further gains -> begin gradual cooling
            delta = self.cool_rate * 0.75
        elif early_mastered:
            delta = self.cool_rate * 1.25

        if delta > 0.0:
            self.cool = min(1.0, max(self.cool + delta, late_floor))
            self.phase = "converged_zero" if self.cool >= 0.995 else "cooling"
        else:
            self.phase = "converged_zero" if self.cool >= 0.995 else "exploring"

        if prog >= 0.985:
            self.cool = 1.0
            self.phase = "converged_zero"

        return self._snapshot()

    def state_dict(self) -> Dict[str, object]:
        return {
            "enabled": self.enabled,
            "cool": self.cool,
            "phase": self.phase,
            "ema_wr": self.ema_wr,
            "peak_wr": self.peak_wr,
            "wr_history": list(self.wr_history),
            "plateau_streak": self.plateau_streak,
            "hold_ticks": self.hold_ticks,
            "last_tick_episode": self.last_tick_episode,
            "guard_events": self.guard_events,
        }

    def load_state_dict(self, state: Optional[Dict[str, object]]) -> None:
        if not isinstance(state, dict):
            return
        self.cool = max(0.0, min(1.0, float(state.get("cool", self.cool))))
        self.phase = str(state.get("phase", self.phase))
        self.ema_wr = float(state["ema_wr"]) if state.get("ema_wr") is not None else None
        self.peak_wr = float(state.get("peak_wr", self.peak_wr))
        self.wr_history.clear()
        for val in state.get("wr_history", []):
            self.wr_history.append(float(val))
        self.plateau_streak = int(state.get("plateau_streak", 0))
        self.hold_ticks = int(state.get("hold_ticks", 0))
        self.last_tick_episode = int(state.get("last_tick_episode", -10**9))
        self.guard_events = int(state.get("guard_events", 0))


def fixed_cosine_anneal(
    *,
    total_episodes: int,
    train_episodes: int,
    anneal_tail_episodes: int,
    temp_start: float = 1.0,
    temp_end: float = 0.08,
    ent_start_frac: float = 1.0,
    ent_end_frac: float = 0.05,
) -> AnnealSnapshot:
    """Stateless legacy fixed-tail cosine schedule (v15/v16 backward-compatible)."""
    tail = int(anneal_tail_episodes)
    if tail <= 0 or int(train_episodes) <= 0:
        return AnnealSnapshot(0.0, 1.0, 1.0, 1.0, 0.0, "off")
    target_ep = max(1, int(train_episodes))
    start_ep = max(0, target_ep - tail)
    span = max(1, target_ep - start_ep)
    t_start = max(float(temp_start), 1e-3)
    t_end = max(float(temp_end), 1e-3)
    e_start = max(0.0, min(1.0, float(ent_start_frac)))
    e_end = max(0.0, min(1.0, float(ent_end_frac)))
    if total_episodes <= start_ep:
        return AnnealSnapshot(0.0, t_start, e_start, 1.0, 0.0, "fixed_tail")
    raw_p = min(1.0, max(0.0, float(total_episodes - start_ep) / float(span)))
    cos_p = 0.5 * (1.0 - math.cos(math.pi * raw_p))
    temp = t_start + cos_p * (t_end - t_start)
    ent = e_start + cos_p * (e_end - e_start)
    return AnnealSnapshot(
        cool=round(float(raw_p), 4),
        temperature=float(temp),
        ent_scale=float(ent),
        eps_scale=max(0.0, 1.0 - float(cos_p)),
        det_prob=min(0.95 if t_end > 0.02 else 1.0, float(cos_p)),
        phase="converged_zero" if (raw_p >= 0.995 and e_end <= 1e-6) else "fixed_tail",
    )
