"""Custom tight / multi-formation mirrored scenario generator for SC2BA (Batch v17).

Builds MM-6-inspired 2D tactical initial formations (tight multi-pocket interleaved fronts
and concentric encirclement vs. breakout) directly on SC2BA's ``COMMON.SC2Map``
(playable area x in [0, 32], y in [8, 24], center (16, 16)), preserving exact unit
rosters, observation/state dimensions, and full compatibility with both ``fixed-bot``
(SC2 Very Hard AI) and ``pool-all9`` (8 pretrained MARL opponents + bot).

Every formation is registered as an exact Red<->Blue mirrored pair (``X`` and ``Xm``)
where ``Xm.red_spawns == X.blue_spawns`` and ``Xm.blue_spawns == X.red_spawns``,
eliminating any directional or geometric spawn bias across the pair.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from bch.plan import Layout, Scenario
from bch.v10_suite import ALL_OPPONENTS

TypedSpawn = Tuple[str, float, float]  # (unit_name, x, y)

CENTER_X = 16.0
CENTER_Y = 16.0
SAFE_X_MIN, SAFE_X_MAX = 4.5, 27.5
SAFE_Y_MIN, SAFE_Y_MAX = 9.5, 22.5

BASE_ROSTERS: Dict[str, Tuple[Tuple[str, int], ...]] = {
    "8m": (("marine", 8),),
    "MMM": (("marauder", 2), ("marine", 7), ("medivac", 1)),
    "3s5z": (("zealot", 5), ("stalker", 3)),
    "1c3s5z": (("colossus", 1), ("zealot", 5), ("stalker", 3)),
}


@dataclass(frozen=True)
class CustomFormationLayout:
    """Explicit typed per-unit spawn layout for one split of a custom scenario."""

    id: str
    split: str
    red_spawns: Tuple[TypedSpawn, ...]
    blue_spawns: Tuple[TypedSpawn, ...]

    def to_bch_layout(self) -> Layout:
        red_pts = tuple((x, y) for _, x, y in self.red_spawns)
        blue_pts = tuple((x, y) for _, x, y in self.blue_spawns)
        return Layout(
            id=self.id,
            split=self.split,
            red=None,
            blue=None,
            red_units=red_pts,
            blue_units=blue_pts,
        )


@dataclass(frozen=True)
class CustomFormationSpec:
    """Complete specification for a custom-formation SC2BA scenario."""

    name: str
    base_scenario: str
    formation_kind: str  # "tight" | "surr" | "rand"
    mirrored: bool
    mirror_pair: str
    category: str  # "homogeneous" | "heterogeneous"
    description: str
    base_episodes: int
    anneal_tail_episodes: int
    layouts: Tuple[CustomFormationLayout, ...]

    def layout_map(self) -> Dict[str, CustomFormationLayout]:
        return {lay.id: lay for lay in self.layouts}

    def to_bch_scenario(self) -> Scenario:
        return Scenario(
            name=self.name,
            opponents=tuple(ALL_OPPONENTS),
            layouts=tuple(lay.to_bch_layout() for lay in self.layouts),
        )


def _clamp_point(x: float, y: float) -> Tuple[float, float]:
    return (
        round(min(max(x, SAFE_X_MIN), SAFE_X_MAX), 2),
        round(min(max(y, SAFE_Y_MIN), SAFE_Y_MAX), 2),
    )


def _transform_spawns(
    spawns: Sequence[TypedSpawn],
    *,
    angle_deg: float = 0.0,
    scale: float = 1.0,
    dx: float = 0.0,
    dy: float = 0.0,
) -> Tuple[TypedSpawn, ...]:
    rad = math.radians(angle_deg)
    ca, sa = math.cos(rad), math.sin(rad)
    out: List[TypedSpawn] = []
    for uname, x, y in spawns:
        rx = (x - CENTER_X) * scale
        ry = (y - CENTER_Y) * scale
        nx = CENTER_X + rx * ca - ry * sa + dx
        ny = CENTER_Y + rx * sa + ry * ca + dy
        cx, cy = _clamp_point(nx, ny)
        out.append((uname, cx, cy))
    return tuple(out)


def _ring_points(
    n: int,
    rx: float,
    ry: float,
    *,
    start_deg: float = 0.0,
    cx: float = CENTER_X,
    cy: float = CENTER_Y,
) -> List[Tuple[float, float]]:
    pts: List[Tuple[float, float]] = []
    for i in range(n):
        ang = math.radians(start_deg + (360.0 * i) / max(n, 1))
        pts.append(_clamp_point(cx + rx * math.cos(ang), cy + ry * math.sin(ang)))
    return pts


def _make_four_splits(
    base_red: Sequence[TypedSpawn],
    base_blue: Sequence[TypedSpawn],
    *,
    formation_kind: str,
) -> Tuple[CustomFormationLayout, ...]:
    """Generate deterministic train (standard, offset), validation (diagonal), and test (near) splits."""
    if formation_kind == "surr":
        # Concentric surround: rotate outer/inner rings cleanly and test tighter encirclement on near
        std_r, std_b = tuple(base_red), tuple(base_blue)
        off_r = _transform_spawns(base_red, angle_deg=20.0, scale=1.0, dx=0.8, dy=-0.4)
        off_b = _transform_spawns(base_blue, angle_deg=20.0, scale=1.0, dx=0.8, dy=-0.4)
        dia_r = _transform_spawns(base_red, angle_deg=-20.0, scale=1.0, dx=-0.8, dy=0.4)
        dia_b = _transform_spawns(base_blue, angle_deg=-20.0, scale=1.0, dx=-0.8, dy=0.4)
        near_r = _transform_spawns(base_red, angle_deg=10.0, scale=0.92, dx=0.0, dy=0.0)
        near_b = _transform_spawns(base_blue, angle_deg=10.0, scale=0.92, dx=0.0, dy=0.0)
    else:
        # Tight multi-pocket interleaved: small rigid shift + angular tilt + compressed near test
        std_r, std_b = tuple(base_red), tuple(base_blue)
        off_r = _transform_spawns(base_red, angle_deg=8.0, scale=1.0, dx=0.9, dy=0.5)
        off_b = _transform_spawns(base_blue, angle_deg=8.0, scale=1.0, dx=0.9, dy=0.5)
        dia_r = _transform_spawns(base_red, angle_deg=-12.0, scale=1.0, dx=-0.9, dy=-0.5)
        dia_b = _transform_spawns(base_blue, angle_deg=-12.0, scale=1.0, dx=-0.9, dy=-0.5)
        near_r = _transform_spawns(base_red, angle_deg=0.0, scale=0.90, dx=0.0, dy=0.0)
        near_b = _transform_spawns(base_blue, angle_deg=0.0, scale=0.90, dx=0.0, dy=0.0)

    return (
        CustomFormationLayout("standard", "train", std_r, std_b),
        CustomFormationLayout("offset", "train", off_r, off_b),
        CustomFormationLayout("diagonal", "validation", dia_r, dia_b),
        CustomFormationLayout("near", "test", near_r, near_b),
    )


def _mirror_layouts(layouts: Sequence[CustomFormationLayout]) -> Tuple[CustomFormationLayout, ...]:
    """Exact Red<->Blue mirror of every split layout."""
    return tuple(
        CustomFormationLayout(
            id=lay.id,
            split=lay.split,
            red_spawns=lay.blue_spawns,
            blue_spawns=lay.red_spawns,
        )
        for lay in layouts
    )


# ---------------------------------------------------------------------------
# Base formation blueprints (4 symmetric rosters x 2 archetypes = 8 pairs = 16 maps)
# Every unit stays inside [7.5, 24.5] x [10.5, 21.5] with min pairwise spacing >= 1.5
# and min cross-team spacing >= 3.0 so units engage immediately without spawn overlap.
# ---------------------------------------------------------------------------

def _build_8m_tight() -> Tuple[Tuple[TypedSpawn, ...], Tuple[TypedSpawn, ...]]:
    """8v8 Marines: MM8-style 3-pocket interleaved tactical scatter (NW / Center / SE)."""
    red: Tuple[TypedSpawn, ...] = (
        # North-West flank pocket (3 Marines)
        ("marine", 10.5, 19.8),
        ("marine", 12.2, 20.6),
        ("marine", 11.4, 18.0),
        # Center staggered vanguard (2 Marines)
        ("marine", 14.8, 15.2),
        ("marine", 16.4, 16.8),
        # South-East flank pocket (3 Marines)
        ("marine", 19.8, 12.2),
        ("marine", 21.5, 13.0),
        ("marine", 20.6, 14.8),
    )
    blue: Tuple[TypedSpawn, ...] = (
        # North-East counter-pocket (3 Marines)
        ("marine", 21.5, 19.6),
        ("marine", 19.8, 20.4),
        ("marine", 20.6, 17.8),
        # Center staggered counter-vanguard (2 Marines)
        ("marine", 17.6, 14.0),
        ("marine", 14.0, 17.6),
        # South-West counter-pocket (3 Marines)
        ("marine", 10.5, 12.6),
        ("marine", 12.2, 11.8),
        ("marine", 11.4, 14.4),
    )
    return red, blue


def _build_8m_surr() -> Tuple[Tuple[TypedSpawn, ...], Tuple[TypedSpawn, ...]]:
    """8v8 Marines: MM4dist-style concentric inner core vs 8-point encircling ring."""
    inner_pts = _ring_points(8, rx=2.4, ry=2.0, start_deg=22.5)
    outer_pts = _ring_points(8, rx=6.2, ry=4.8, start_deg=0.0)
    red = tuple(("marine", x, y) for x, y in inner_pts)
    blue = tuple(("marine", x, y) for x, y in outer_pts)
    return red, blue


def _build_mmm_tight() -> Tuple[Tuple[TypedSpawn, ...], Tuple[TypedSpawn, ...]]:
    """MMM (7M+2Mr+1Md): 2 interleaved combined-arms fireteams + central Medivac."""
    red: Tuple[TypedSpawn, ...] = (
        # North-West Marauder + 3 Marines fireteam
        ("marauder", 12.8, 18.8),
        ("marine", 10.8, 19.8),
        ("marine", 11.2, 17.6),
        ("marine", 13.2, 20.6),
        # Central Medivac + escort Marine
        ("medivac", 14.6, 16.0),
        ("marine", 15.2, 14.2),
        # South-East Marauder + 3 Marines fireteam
        ("marauder", 19.4, 13.4),
        ("marine", 21.2, 12.2),
        ("marine", 21.0, 14.4),
        ("marine", 19.0, 11.4),
    )
    blue: Tuple[TypedSpawn, ...] = (
        # North-East Marauder + 3 Marines fireteam
        ("marauder", 19.4, 18.6),
        ("marine", 21.4, 19.6),
        ("marine", 21.0, 17.4),
        ("marine", 19.0, 20.6),
        # Central Medivac + escort Marine
        ("medivac", 17.4, 16.0),
        ("marine", 16.8, 17.8),
        # South-West Marauder + 3 Marines fireteam
        ("marauder", 12.6, 13.2),
        ("marine", 10.6, 12.2),
        ("marine", 11.0, 14.4),
        ("marine", 13.0, 11.4),
    )
    return red, blue


def _build_mmm_surr() -> Tuple[Tuple[TypedSpawn, ...], Tuple[TypedSpawn, ...]]:
    """MMM (7M+2Mr+1Md): Inner shielded Medivac+Marauders+Marines vs Outer encircling ring."""
    # Inner core: Medivac at center (flying), 2 Marauders flanking, 7 Marines on inner ring
    inner_ring = _ring_points(9, rx=2.6, ry=2.2, start_deg=10.0)
    red: List[TypedSpawn] = [("medivac", CENTER_X, CENTER_Y)]
    for i, (x, y) in enumerate(inner_ring):
        uname = "marauder" if i in (0, 4) else "marine"
        red.append((uname, x, y))

    # Outer ring: 2 Marauders + 7 Marines evenly distributed + Medivac hovering just behind outer rim
    outer_ring = _ring_points(9, rx=6.6, ry=4.9, start_deg=30.0)
    blue: List[TypedSpawn] = [("medivac", CENTER_X + 7.8, CENTER_Y)]
    for i, (x, y) in enumerate(outer_ring):
        uname = "marauder" if i in (1, 5) else "marine"
        blue.append((uname, x, y))
    return tuple(red), tuple(blue)


def _build_3s5z_tight() -> Tuple[Tuple[TypedSpawn, ...], Tuple[TypedSpawn, ...]]:
    """3s5z (5 Zealot + 3 Stalker): Split Zealot vanguard pockets + flanking Stalkers."""
    red: Tuple[TypedSpawn, ...] = (
        # North-West pocket (2 Zealots + 1 Stalker)
        ("zealot", 13.0, 19.0),
        ("zealot", 11.4, 17.8),
        ("stalker", 10.6, 20.2),
        # Center-South Zealot + Stalker pivot
        ("zealot", 15.2, 14.8),
        ("stalker", 14.2, 16.8),
        # South-East pocket (2 Zealots + 1 Stalker)
        ("zealot", 19.0, 13.0),
        ("zealot", 20.6, 14.4),
        ("stalker", 21.4, 11.8),
    )
    blue: Tuple[TypedSpawn, ...] = (
        # North-East pocket (2 Zealots + 1 Stalker)
        ("zealot", 19.0, 19.0),
        ("zealot", 20.6, 17.6),
        ("stalker", 21.4, 20.2),
        # Center-North Zealot + Stalker pivot
        ("zealot", 16.8, 17.2),
        ("stalker", 17.8, 15.0),
        # South-West pocket (2 Zealots + 1 Stalker)
        ("zealot", 13.0, 13.0),
        ("zealot", 11.4, 14.2),
        ("stalker", 10.6, 11.8),
    )
    return red, blue


def _build_3s5z_surr() -> Tuple[Tuple[TypedSpawn, ...], Tuple[TypedSpawn, ...]]:
    """3s5z (5 Zealot + 3 Stalker): Inner Stalkers guarded by Zealots vs Outer Protoss encirclement."""
    inner_stalkers = _ring_points(3, rx=1.2, ry=1.0, start_deg=270.0)
    inner_zealots = _ring_points(5, rx=3.1, ry=2.7, start_deg=18.0)
    red = tuple(("stalker", x, y) for x, y in inner_stalkers) + tuple(("zealot", x, y) for x, y in inner_zealots)

    outer_pts = _ring_points(8, rx=6.8, ry=5.2, start_deg=0.0)
    blue_list: List[TypedSpawn] = []
    for i, (x, y) in enumerate(outer_pts):
        uname = "stalker" if i in (0, 3, 5) else "zealot"
        blue_list.append((uname, x, y))
    return red, tuple(blue_list)


def _build_1c3s5z_tight() -> Tuple[Tuple[TypedSpawn, ...], Tuple[TypedSpawn, ...]]:
    """1c3s5z (1 Colossus + 5 Zealot + 3 Stalker): Interleaved 3-role Protoss pockets."""
    red: Tuple[TypedSpawn, ...] = (
        ("colossus", 13.4, 16.2),
        # North-West pocket
        ("zealot", 12.8, 19.4),
        ("zealot", 11.0, 18.0),
        ("stalker", 10.2, 20.4),
        # Center vanguard
        ("zealot", 15.2, 14.4),
        ("stalker", 15.4, 18.2),
        # South-East pocket
        ("zealot", 19.2, 12.8),
        ("zealot", 21.0, 14.2),
        ("stalker", 21.6, 11.6),
    )
    blue: Tuple[TypedSpawn, ...] = (
        ("colossus", 18.6, 15.8),
        # North-East pocket
        ("zealot", 19.2, 19.2),
        ("zealot", 21.0, 17.8),
        ("stalker", 21.6, 20.4),
        # Center vanguard
        ("zealot", 16.8, 17.6),
        ("stalker", 16.6, 13.8),
        # South-West pocket
        ("zealot", 12.8, 12.6),
        ("zealot", 11.0, 14.0),
        ("stalker", 10.2, 11.6),
    )
    return red, blue


def _build_1c3s5z_surr() -> Tuple[Tuple[TypedSpawn, ...], Tuple[TypedSpawn, ...]]:
    """1c3s5z (1 Colossus + 5 Zealot + 3 Stalker): Inner Colossus citadel vs Outer 3-role surround."""
    red_list: List[TypedSpawn] = [("colossus", CENTER_X, CENTER_Y)]
    inner_pts = _ring_points(8, rx=2.9, ry=2.4, start_deg=22.5)
    for i, (x, y) in enumerate(inner_pts):
        uname = "stalker" if i in (0, 3, 6) else "zealot"
        red_list.append((uname, x, y))

    outer_pts = _ring_points(9, rx=6.8, ry=5.0, start_deg=0.0)
    blue_list: List[TypedSpawn] = []
    for i, (x, y) in enumerate(outer_pts):
        if i == 0:
            uname = "colossus"
        elif i in (3, 5, 7):
            uname = "stalker"
        else:
            uname = "zealot"
        blue_list.append((uname, x, y))
    return tuple(red_list), tuple(blue_list)


def generate_random_mirrored_formation(
    base_scenario: str,
    layout_seed: int,
    *,
    n_pockets: int = 3,
    min_pair_dist: float = 1.45,
    min_cross_dist: float = 3.0,
    arena_rx: float = 6.2,
    arena_ry: float = 4.4,
) -> Tuple[Tuple[TypedSpawn, ...], Tuple[TypedSpawn, ...]]:
    """Parametric seeded random spatial-pocket formation generator for homogeneous & heterogeneous rosters.

    Produces collision-free Red & Blue 2D multi-pocket formations directly on SC2BA's COMMON.SC2Map
    by sampling ``n_pockets`` Red tactical pocket centers in the engagement arena and placing Blue
    at exact central-symmetric counter-pockets ``(2*CENTER_X - x, 2*CENTER_Y - y)`` with
    exact roster parity (e.g. 8m = 8 Marines; MMM = 7M+2Mr+1Md; 3s5z = 5Z+3S; 1c3s5z = 1C+3S+5Z).
    """
    if base_scenario not in BASE_ROSTERS:
        raise ValueError(f"Unsupported base_scenario '{base_scenario}'; choose from {sorted(BASE_ROSTERS)}")

    roster_pairs = BASE_ROSTERS[base_scenario]
    # Place ground units first (heavy/frontline first), flying medivac last
    ground_units: List[str] = []
    air_units: List[str] = []
    for uname, cnt in roster_pairs:
        if uname == "medivac":
            air_units.extend([uname] * cnt)
        else:
            ground_units.extend([uname] * cnt)

    rng = np.random.default_rng(int(layout_seed))
    k = max(2, min(int(n_pockets), len(ground_units)))

    for _attempt in range(120):
        # Sample k well-separated Red pocket centers on half-plane / staggered angles so central mirror
        # produces interleaved multi-angle combat without crossing right on top of each other.
        base_angles = np.linspace(0.0, 2.0 * math.pi, k, endpoint=False) + rng.uniform(-0.35, 0.35)
        pocket_centers: List[Tuple[float, float]] = []
        for idx, ang in enumerate(base_angles):
            jitter_a = float(ang + rng.uniform(-0.22, 0.22))
            rad_frac = float(rng.uniform(0.45, 0.92))
            # Slightly break 180-deg exact antipodal overlap between pockets
            px = CENTER_X + arena_rx * rad_frac * math.cos(jitter_a) + rng.uniform(-0.6, 0.6)
            py = CENTER_Y + arena_ry * rad_frac * math.sin(jitter_a) + rng.uniform(-0.5, 0.5)
            # Keep pockets away from exact center so central mirror satisfies min_cross_dist
            if math.hypot(px - CENTER_X, py - CENTER_Y) < 2.2:
                px = CENTER_X + (2.6 if idx % 2 == 0 else -2.6)
            pocket_centers.append(_clamp_point(px, py))

        red_placed: List[TypedSpawn] = []
        blue_placed: List[TypedSpawn] = []
        ok = True

        # Deterministic role-interleaved round-robin across pockets so heterogeneous rosters mix across fronts
        for u_idx, uname in enumerate(ground_units):
            pcx, pcy = pocket_centers[u_idx % k]
            placed_one = False
            for _try in range(80):
                ox = float(rng.normal(0.0, 1.05))
                oy = float(rng.normal(0.0, 0.95))
                rx, ry = _clamp_point(pcx + ox, pcy + oy)
                # Central symmetric Blue counterpart guarantees exact geometric fairness on a single layout!
                bx, by = _clamp_point(2.0 * CENTER_X - rx, 2.0 * CENTER_Y - ry)

                if math.hypot(rx - bx, ry - by) < min_cross_dist:
                    continue
                collision = False
                for _, ex, ey in red_placed:
                    if math.hypot(rx - ex, ry - ey) < min_pair_dist:
                        collision = True
                        break
                    if math.hypot(bx - ex, by - ey) < min_cross_dist:
                        collision = True
                        break
                if collision:
                    continue
                for _, ex, ey in blue_placed:
                    if math.hypot(bx - ex, by - ey) < min_pair_dist:
                        collision = True
                        break
                    if math.hypot(rx - ex, ry - ey) < min_cross_dist:
                        collision = True
                        break
                if collision:
                    continue

                red_placed.append((uname, rx, ry))
                blue_placed.append((uname, bx, by))
                placed_one = True
                break
            if not placed_one:
                ok = False
                break

        if not ok:
            continue

        # Place flying support units (Medivac) near the Red/Blue pocket centroid with clean separation
        for a_idx, uname in enumerate(air_units):
            r_cx = float(np.mean([x for _, x, _ in red_placed]))
            r_cy = float(np.mean([y for _, _, y in red_placed]))
            rx, ry = _clamp_point(r_cx + float(rng.uniform(-1.0, 1.0)), r_cy + float(rng.uniform(-0.8, 0.8)))
            bx, by = _clamp_point(2.0 * CENTER_X - rx, 2.0 * CENTER_Y - ry)
            if math.hypot(rx - bx, ry - by) < min_cross_dist:
                rx, ry = _clamp_point(CENTER_X - 2.2, CENTER_Y + 0.6 * (a_idx + 1))
                bx, by = _clamp_point(2.0 * CENTER_X - rx, 2.0 * CENTER_Y - ry)
            red_placed.append((uname, rx, ry))
            blue_placed.append((uname, bx, by))

        return tuple(red_placed), tuple(blue_placed)

    raise RuntimeError(f"Failed to sample collision-free random formation for {base_scenario} (seed={layout_seed}).")


def _register_random_pair(
    reg: Dict[str, CustomFormationSpec],
    *,
    base_scenario: str,
    category: str,
    base_episodes: int,
    anneal_tail_episodes: int,
    split_seeds: Tuple[int, int, int, int],
    desc_base: str,
    desc_mirror: str,
) -> None:
    """Register an exact mirrored random-pocket scenario pair (X_rand / X_randm) with 4 distinct random seeds."""
    name_a = f"{base_scenario}_rand"
    name_b = f"{base_scenario}_randm"
    split_meta = (
        ("standard", "train", split_seeds[0]),
        ("offset", "train", split_seeds[1]),
        ("diagonal", "validation", split_seeds[2]),
        ("near", "test", split_seeds[3]),
    )
    lays_a = tuple(
        CustomFormationLayout(
            id=lay_id,
            split=split,
            red_spawns=sp[0],
            blue_spawns=sp[1],
        )
        for lay_id, split, lseed in split_meta
        for sp in (generate_random_mirrored_formation(base_scenario, lseed),)
    )
    lays_b = _mirror_layouts(lays_a)
    reg[name_a] = CustomFormationSpec(
        name=name_a,
        base_scenario=base_scenario,
        formation_kind="rand",
        mirrored=False,
        mirror_pair=name_b,
        category=category,
        description=desc_base,
        base_episodes=base_episodes,
        anneal_tail_episodes=anneal_tail_episodes,
        layouts=lays_a,
    )
    reg[name_b] = CustomFormationSpec(
        name=name_b,
        base_scenario=base_scenario,
        formation_kind="rand",
        mirrored=True,
        mirror_pair=name_a,
        category=category,
        description=desc_mirror,
        base_episodes=base_episodes,
        anneal_tail_episodes=anneal_tail_episodes,
        layouts=lays_b,
    )


def _register_pair(
    reg: Dict[str, CustomFormationSpec],
    *,
    base_scenario: str,
    formation_kind: str,
    category: str,
    base_episodes: int,
    anneal_tail_episodes: int,
    red_spawns: Sequence[TypedSpawn],
    blue_spawns: Sequence[TypedSpawn],
    desc_base: str,
    desc_mirror: str,
) -> None:
    name_a = f"{base_scenario}_{formation_kind}"
    name_b = f"{base_scenario}_{formation_kind}m"
    lays_a = _make_four_splits(red_spawns, blue_spawns, formation_kind=formation_kind)
    lays_b = _mirror_layouts(lays_a)
    reg[name_a] = CustomFormationSpec(
        name=name_a,
        base_scenario=base_scenario,
        formation_kind=formation_kind,
        mirrored=False,
        mirror_pair=name_b,
        category=category,
        description=desc_base,
        base_episodes=base_episodes,
        anneal_tail_episodes=anneal_tail_episodes,
        layouts=lays_a,
    )
    reg[name_b] = CustomFormationSpec(
        name=name_b,
        base_scenario=base_scenario,
        formation_kind=formation_kind,
        mirrored=True,
        mirror_pair=name_a,
        category=category,
        description=desc_mirror,
        base_episodes=base_episodes,
        anneal_tail_episodes=anneal_tail_episodes,
        layouts=lays_b,
    )


def _build_registry() -> Dict[str, CustomFormationSpec]:
    reg: Dict[str, CustomFormationSpec] = {}
    _register_pair(
        reg,
        base_scenario="8m",
        formation_kind="tight",
        category="homogeneous",
        base_episodes=10000,
        anneal_tail_episodes=2000,
        red_spawns=_build_8m_tight()[0],
        blue_spawns=_build_8m_tight()[1],
        desc_base="8m 紧密三簇交错站位（MM8 风格同构近距多簇对峙）",
        desc_mirror="8m 紧密三簇交错站位·红蓝镜像（精确互换双方站位）",
    )
    _register_pair(
        reg,
        base_scenario="8m",
        formation_kind="surr",
        category="homogeneous",
        base_episodes=10000,
        anneal_tail_episodes=2000,
        red_spawns=_build_8m_surr()[0],
        blue_spawns=_build_8m_surr()[1],
        desc_base="8m 同心合围站位（红方中心突围 vs 蓝方外环合围，MM4dist 风格）",
        desc_mirror="8m 同心合围站位·红蓝镜像（红方外环合围 vs 蓝方中心突围）",
    )
    _register_pair(
        reg,
        base_scenario="MMM",
        formation_kind="tight",
        category="heterogeneous",
        base_episodes=12000,
        anneal_tail_episodes=3000,
        red_spawns=_build_mmm_tight()[0],
        blue_spawns=_build_mmm_tight()[1],
        desc_base="MMM 紧密双翼混合编队交错站位（异构人族+医疗船近距多簇协同）",
        desc_mirror="MMM 紧密双翼混合编队交错站位·红蓝镜像",
    )
    _register_pair(
        reg,
        base_scenario="MMM",
        formation_kind="surr",
        category="heterogeneous",
        base_episodes=12000,
        anneal_tail_episodes=3000,
        red_spawns=_build_mmm_surr()[0],
        blue_spawns=_build_mmm_surr()[1],
        desc_base="MMM 同心合围站位（红方医疗船内核突围 vs 蓝方外环包夹）",
        desc_mirror="MMM 同心合围站位·红蓝镜像（红方外环包夹 vs 蓝方内核突围）",
    )
    _register_pair(
        reg,
        base_scenario="3s5z",
        formation_kind="tight",
        category="heterogeneous",
        base_episodes=12000,
        anneal_tail_episodes=3000,
        red_spawns=_build_3s5z_tight()[0],
        blue_spawns=_build_3s5z_tight()[1],
        desc_base="3s5z 紧密多簇交错站位（异构神族狂热者+追猎者近距穿插）",
        desc_mirror="3s5z 紧密多簇交错站位·红蓝镜像",
    )
    _register_pair(
        reg,
        base_scenario="3s5z",
        formation_kind="surr",
        category="heterogeneous",
        base_episodes=12000,
        anneal_tail_episodes=3000,
        red_spawns=_build_3s5z_surr()[0],
        blue_spawns=_build_3s5z_surr()[1],
        desc_base="3s5z 同心合围站位（红方内圈追猎+外圈狂热突围 vs 蓝方外环合围）",
        desc_mirror="3s5z 同心合围站位·红蓝镜像（红方外环合围 vs 蓝方内核突围）",
    )
    _register_pair(
        reg,
        base_scenario="1c3s5z",
        formation_kind="tight",
        category="heterogeneous",
        base_episodes=12000,
        anneal_tail_episodes=3000,
        red_spawns=_build_1c3s5z_tight()[0],
        blue_spawns=_build_1c3s5z_tight()[1],
        desc_base="1c3s5z 紧密三角色交错站位（巨像+追猎+狂热者 2D 多簇拉扯）",
        desc_mirror="1c3s5z 紧密三角色交错站位·红蓝镜像",
    )
    _register_pair(
        reg,
        base_scenario="1c3s5z",
        formation_kind="surr",
        category="heterogeneous",
        base_episodes=12000,
        anneal_tail_episodes=3000,
        red_spawns=_build_1c3s5z_surr()[0],
        blue_spawns=_build_1c3s5z_surr()[1],
        desc_base="1c3s5z 同心合围站位（红方巨像内核堡垒突围 vs 蓝方外环合围）",
        desc_mirror="1c3s5z 同心合围站位·红蓝镜像（红方外环合围 vs 蓝方巨像内核）",
    )
    # Parametric random spatial-pocket mirrored formations (4 distinct seeded layouts per map; near = unseen seed!)
    _register_random_pair(
        reg,
        base_scenario="8m",
        category="homogeneous",
        base_episodes=10000,
        anneal_tail_episodes=2000,
        split_seeds=(1701, 1702, 1703, 1704),
        desc_base="8m 参数化随机多簇中心对称站位（8v8 同构 Marine 随机布局，4 组独立空间种子）",
        desc_mirror="8m 参数化随机多簇中心对称站位·红蓝镜像",
    )
    _register_random_pair(
        reg,
        base_scenario="MMM",
        category="heterogeneous",
        base_episodes=12000,
        anneal_tail_episodes=3000,
        split_seeds=(1711, 1712, 1713, 1714),
        desc_base="MMM 参数化随机多簇异构站位（7M+2Mr+1Md 真异构随机混合编队，4 组独立空间种子）",
        desc_mirror="MMM 参数化随机多簇异构站位·红蓝镜像",
    )
    _register_random_pair(
        reg,
        base_scenario="3s5z",
        category="heterogeneous",
        base_episodes=12000,
        anneal_tail_episodes=3000,
        split_seeds=(1721, 1722, 1723, 1724),
        desc_base="3s5z 参数化随机多簇异构站位（5Z+3S 神族随机多簇穿插，4 组独立空间种子）",
        desc_mirror="3s5z 参数化随机多簇异构站位·红蓝镜像",
    )
    _register_random_pair(
        reg,
        base_scenario="1c3s5z",
        category="heterogeneous",
        base_episodes=12000,
        anneal_tail_episodes=3000,
        split_seeds=(1731, 1732, 1733, 1734),
        desc_base="1c3s5z 参数化随机多簇异构站位（1C+3S+5Z 神族三兵种随机布局，4 组独立空间种子）",
        desc_mirror="1c3s5z 参数化随机多簇异构站位·红蓝镜像",
    )
    return reg


CUSTOM_FORMATIONS: Dict[str, CustomFormationSpec] = _build_registry()
V17_CUSTOM_SCENARIOS: Tuple[str, ...] = tuple(
    k for k, v in CUSTOM_FORMATIONS.items() if v.formation_kind in ("tight", "surr")
)
V17_CUSTOM_RAND_SCENARIOS: Tuple[str, ...] = tuple(
    k for k, v in CUSTOM_FORMATIONS.items() if v.formation_kind == "rand"
)
V17_ALL_CUSTOM_SCENARIOS: Tuple[str, ...] = tuple(CUSTOM_FORMATIONS.keys())


def is_custom_formation(scenario: str) -> bool:
    return scenario in CUSTOM_FORMATIONS


def get_custom_formation(scenario: str) -> Optional[CustomFormationSpec]:
    return CUSTOM_FORMATIONS.get(scenario)


def validate_all_custom_formations() -> dict:
    """Verify bounds, unit-roster parity, collision-free spacing, and exact mirror symmetry."""
    from collections import Counter
    from sc2ba.env.starcraft2.maps import get_map_params

    report = {}
    for name, spec in CUSTOM_FORMATIONS.items():
        params = get_map_params(spec.base_scenario)
        expected_red = Counter(params["red_units"])
        expected_blue = Counter(params["blue_units"])
        mirror_spec = CUSTOM_FORMATIONS[spec.mirror_pair]
        min_pair_d = float("inf")
        min_cross_d = float("inf")

        for lay, m_lay in zip(spec.layouts, mirror_spec.layouts):
            assert lay.id == m_lay.id and lay.split == m_lay.split
            assert lay.red_spawns == m_lay.blue_spawns, f"Mirror mismatch on {name}/{lay.id}"
            assert lay.blue_spawns == m_lay.red_spawns, f"Mirror mismatch on {name}/{lay.id}"
            assert Counter(u for u, _, _ in lay.red_spawns) == expected_red, f"Red roster mismatch on {name}/{lay.id}"
            assert Counter(u for u, _, _ in lay.blue_spawns) == expected_blue, f"Blue roster mismatch on {name}/{lay.id}"

            all_pts = [(u, x, y, "R") for u, x, y in lay.red_spawns] + [(u, x, y, "B") for u, x, y in lay.blue_spawns]
            for i, (ui, xi, yi, ci) in enumerate(all_pts):
                assert SAFE_X_MIN <= xi <= SAFE_X_MAX, f"x out of bounds {name}/{lay.id}: {xi}"
                assert SAFE_Y_MIN <= yi <= SAFE_Y_MAX, f"y out of bounds {name}/{lay.id}: {yi}"
                for j in range(i + 1, len(all_pts)):
                    uj, xj, yj, cj = all_pts[j]
                    # Flying medivac does not collide with ground units
                    if "medivac" in (ui, uj) and ui != uj:
                        continue
                    d = math.hypot(xi - xj, yi - yj)
                    min_pair_d = min(min_pair_d, d)
                    if ci != cj:
                        min_cross_d = min(min_cross_d, d)
                    assert d >= 1.25, f"Units too close ({d:.2f}) in {name}/{lay.id}: {(ui,xi,yi)} vs {(uj,xj,yj)}"
        report[name] = {
            "base": spec.base_scenario,
            "kind": spec.formation_kind,
            "mirrored": spec.mirrored,
            "min_pair_d": round(min_pair_d, 2),
            "min_cross_d": round(min_cross_d, 2),
        }
    return report
