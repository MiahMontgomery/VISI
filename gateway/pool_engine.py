"""Deterministic 2D 8-Ball Pool physics engine and ghost-ball / bank shot solver.

Separates geometric shot calculation from LLM decision-making: this module
simulates collisions, cushions, friction, and pockets, then produces ranked
candidate shots so an agent persona only needs to pick strategy and banter.
"""

from __future__ import annotations

import math
from typing import Literal, Sequence

from pydantic import BaseModel, Field

TABLE_WIDTH = 2.0
TABLE_HEIGHT = 1.0
BALL_RADIUS = 0.0285
POCKET_RADIUS = 0.065
STANDARD_CUE_POS: tuple[float, float] = (0.5, 0.5)

POCKETS: dict[str, tuple[float, float]] = {
    "top_left": (0.0, 0.0),
    "top_middle": (TABLE_WIDTH / 2.0, 0.0),
    "top_right": (TABLE_WIDTH, 0.0),
    "bottom_left": (0.0, TABLE_HEIGHT),
    "bottom_middle": (TABLE_WIDTH / 2.0, TABLE_HEIGHT),
    "bottom_right": (TABLE_WIDTH, TABLE_HEIGHT),
}

BallGroup = Literal["open", "solids", "stripes"]


class BallState(BaseModel):
    """State of a single pool ball on the normalized 2:1 table."""

    id: int = Field(ge=0, le=15)
    x: float
    y: float
    pocketed: bool = False


class PoolShot(BaseModel):
    """Executable shot vector produced by the 2D solver."""

    shot_id: str
    target_ball: int | None = None
    pocket: str | None = None
    shot_type: Literal["direct", "bank", "break", "safety"]
    angle_rad: float
    angle_deg: float
    power: float = Field(ge=0.1, le=1.0)
    spin_x: float = 0.0
    spin_y: float = 0.0
    cue_x: float | None = None
    cue_y: float | None = None
    confidence: float = Field(ge=0.0, le=1.0)
    description: str


class ShotSimulationResult(BaseModel):
    """Outcome of simulating a single cue strike until balls come to rest."""

    balls: list[BallState]
    pocketed_balls: list[int] = Field(default_factory=list)
    first_contact_ball: int | None = None
    scratched: bool = False
    steps_simulated: int = 0


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _in_bounds(x: float, y: float, margin: float = BALL_RADIUS) -> bool:
    return (margin <= x <= TABLE_WIDTH - margin) and (margin <= y <= TABLE_HEIGHT - margin)


def default_rack() -> list[BallState]:
    """Return a standard 16-ball 8-Ball opening rack."""
    balls: list[BallState] = [
        BallState(id=0, x=STANDARD_CUE_POS[0], y=STANDARD_CUE_POS[1], pocketed=False)
    ]
    spacing = 2.0 * BALL_RADIUS + 0.001
    row_dx = spacing * math.sqrt(3.0) / 2.0
    apex_x = 1.5
    apex_y = 0.5

    # Standard rack ordering: 8-ball in center of row 3; solid (1) & stripe (15) on back corners.
    rack_ids = [
        [1],
        [9, 2],
        [3, 8, 10],
        [11, 4, 12, 5],
        [6, 13, 7, 14, 15],
    ]
    for row_idx, ids in enumerate(rack_ids):
        x = apex_x + row_idx * row_dx
        start_y = apex_y - (row_idx * spacing) / 2.0
        for col_idx, ball_id in enumerate(ids):
            y = start_y + col_idx * spacing
            balls.append(BallState(id=ball_id, x=round(x, 6), y=round(y, 6), pocketed=False))

    return balls


def legal_target_ids(balls: Sequence[BallState], group: BallGroup) -> list[int]:
    """Return legal object ball IDs for the given player group."""
    active_ids = {b.id for b in balls if not b.pocketed and b.id != 0}
    solids = sorted(i for i in active_ids if 1 <= i <= 7)
    stripes = sorted(i for i in active_ids if 9 <= i <= 15)
    has_eight = 8 in active_ids

    if group == "solids":
        return solids if solids else ([8] if has_eight else [])
    if group == "stripes":
        return stripes if stripes else ([8] if has_eight else [])
    # Open table: any solid or stripe; only 8 if nothing else remains.
    combined = sorted(solids + stripes)
    return combined if combined else ([8] if has_eight else [])


def _point_to_segment_distance(
    px: float, py: float, ax: float, ay: float, bx: float, by: float
) -> float:
    dx = bx - ax
    dy = by - ay
    len_sq = dx * dx + dy * dy
    if len_sq <= 1e-12:
        return math.hypot(px - ax, py - ay)
    t = _clamp(((px - ax) * dx + (py - ay) * dy) / len_sq, 0.0, 1.0)
    proj_x = ax + t * dx
    proj_y = ay + t * dy
    return math.hypot(px - proj_x, py - proj_y)


def _segment_is_clear(
    ax: float,
    ay: float,
    bx: float,
    by: float,
    obstacles: Sequence[BallState],
    ignore_ids: set[int],
    clearance: float = 1.95 * BALL_RADIUS,
) -> bool:
    for ball in obstacles:
        if ball.pocketed or ball.id in ignore_ids:
            continue
        if _point_to_segment_distance(ball.x, ball.y, ax, ay, bx, by) < clearance:
            return False
    return True


def _is_overlapping(
    x: float, y: float, balls: Sequence[BallState], ignore_ids: set[int], min_dist: float = 2.02 * BALL_RADIUS
) -> bool:
    for ball in balls:
        if ball.pocketed or ball.id in ignore_ids:
            continue
        if math.hypot(x - ball.x, y - ball.y) < min_dist:
            return True
    return False


def simulate_shot(
    balls: Sequence[BallState],
    shot: PoolShot,
    *,
    dt: float = 0.004,
    max_steps: int = 1200,
) -> ShotSimulationResult:
    """Simulate a 2D pool shot with elastic collisions, cushions, pockets, and friction."""
    sim_balls = [b.model_copy(deep=True) for b in balls]
    n = len(sim_balls)
    xs = [b.x for b in sim_balls]
    ys = [b.y for b in sim_balls]
    vxs = [0.0] * n
    vys = [0.0] * n
    pocketed = [b.pocketed for b in sim_balls]
    ids = [b.id for b in sim_balls]

    cue_idx = next((i for i, bid in enumerate(ids) if bid == 0), None)
    if cue_idx is not None:
        if shot.cue_x is not None and shot.cue_y is not None:
            xs[cue_idx] = _clamp(shot.cue_x, BALL_RADIUS, TABLE_WIDTH - BALL_RADIUS)
            ys[cue_idx] = _clamp(shot.cue_y, BALL_RADIUS, TABLE_HEIGHT - BALL_RADIUS)
            pocketed[cue_idx] = False
        if not pocketed[cue_idx]:
            speed = 3.2 * _clamp(shot.power, 0.1, 1.0)
            vxs[cue_idx] = speed * math.cos(shot.angle_rad)
            vys[cue_idx] = speed * math.sin(shot.angle_rad)

    pocket_coords = list(POCKETS.values())
    pocketed_order: list[int] = []
    first_contact: int | None = None
    scratched = False

    min_x = BALL_RADIUS
    max_x = TABLE_WIDTH - BALL_RADIUS
    min_y = BALL_RADIUS
    max_y = TABLE_HEIGHT - BALL_RADIUS
    diameter = 2.0 * BALL_RADIUS
    ball_restitution = 0.94
    wall_restitution = 0.86
    friction_decel = 0.90

    steps = 0
    for step in range(1, max_steps + 1):
        steps = step
        # 1. Advance active balls
        for i in range(n):
            if pocketed[i]:
                continue
            xs[i] += vxs[i] * dt
            ys[i] += vys[i] * dt

        # 2. Check pocket captures
        for i in range(n):
            if pocketed[i]:
                continue
            for px, py in pocket_coords:
                if math.hypot(xs[i] - px, ys[i] - py) <= POCKET_RADIUS:
                    pocketed[i] = True
                    vxs[i] = 0.0
                    vys[i] = 0.0
                    pocketed_order.append(ids[i])
                    if ids[i] == 0:
                        scratched = True
                    break

        # 3. Cushion reflections
        for i in range(n):
            if pocketed[i]:
                continue
            if xs[i] < min_x:
                xs[i] = min_x
                vxs[i] = abs(vxs[i]) * wall_restitution
            elif xs[i] > max_x:
                xs[i] = max_x
                vxs[i] = -abs(vxs[i]) * wall_restitution
            if ys[i] < min_y:
                ys[i] = min_y
                vys[i] = abs(vys[i]) * wall_restitution
            elif ys[i] > max_y:
                ys[i] = max_y
                vys[i] = -abs(vys[i]) * wall_restitution

        # 4. Pairwise elastic ball-ball collisions
        for i in range(n):
            if pocketed[i]:
                continue
            for j in range(i + 1, n):
                if pocketed[j]:
                    continue
                dx = xs[j] - xs[i]
                dy = ys[j] - ys[i]
                dist_sq = dx * dx + dy * dy
                if dist_sq >= diameter * diameter:
                    continue
                dist = math.sqrt(dist_sq)
                if dist < 1e-9:
                    nx, ny = 1.0, 0.0
                    overlap = diameter
                else:
                    nx = dx / dist
                    ny = dy / dist
                    overlap = diameter - dist

                # Symmetrically separate overlap to prevent rack jitter/blowups
                half_sep = min(overlap * 0.5, BALL_RADIUS)
                xs[i] -= nx * half_sep
                ys[i] -= ny * half_sep
                xs[j] += nx * half_sep
                ys[j] += ny * half_sep

                if first_contact is None:
                    if ids[i] == 0:
                        first_contact = ids[j]
                    elif ids[j] == 0:
                        first_contact = ids[i]

                rvx = vxs[j] - vxs[i]
                rvy = vys[j] - vys[i]
                vel_along_normal = rvx * nx + rvy * ny
                if vel_along_normal < 0.0:
                    impulse = -(1.0 + ball_restitution) * vel_along_normal * 0.5
                    vxs[i] -= impulse * nx
                    vys[i] -= impulse * ny
                    vxs[j] += impulse * nx
                    vys[j] += impulse * ny

        # 5. Rolling friction & rest detection
        max_speed = 0.0
        drop = friction_decel * dt
        for i in range(n):
            if pocketed[i]:
                continue
            speed = math.hypot(vxs[i], vys[i])
            if speed <= drop:
                vxs[i] = 0.0
                vys[i] = 0.0
            else:
                scale = (speed - drop) / speed
                vxs[i] *= scale
                vys[i] *= scale
                new_speed = speed - drop
                if new_speed > max_speed:
                    max_speed = new_speed

        if max_speed < 0.008:
            break

    final_balls = [
        BallState(
            id=ids[i],
            x=round(xs[i], 6),
            y=round(ys[i], 6),
            pocketed=pocketed[i],
        )
        for i in range(n)
    ]
    return ShotSimulationResult(
        balls=final_balls,
        pocketed_balls=pocketed_order,
        first_contact_ball=first_contact,
        scratched=scratched,
        steps_simulated=steps,
    )


def _cue_placements(
    balls: Sequence[BallState],
    targets: Sequence[int],
    ball_in_hand: bool,
) -> list[tuple[float, float, bool]]:
    """Return candidate `(cue_x, cue_y, is_relocated)` starting positions."""
    cue = next((b for b in balls if b.id == 0), None)
    if cue is not None and not cue.pocketed and not ball_in_hand:
        return [(cue.x, cue.y, False)]

    placements: list[tuple[float, float, bool]] = []
    if _in_bounds(STANDARD_CUE_POS[0], STANDARD_CUE_POS[1]) and not _is_overlapping(
        STANDARD_CUE_POS[0], STANDARD_CUE_POS[1], balls, {0}
    ):
        placements.append((STANDARD_CUE_POS[0], STANDARD_CUE_POS[1], True))

    by_id = {b.id: b for b in balls if not b.pocketed}
    for tid in targets[:4]:
        tb = by_id.get(tid)
        if tb is None:
            continue
        for _, (px, py) in POCKETS.items():
            dx = px - tb.x
            dy = py - tb.y
            d = math.hypot(dx, dy)
            if d < 1e-6:
                continue
            ux, uy = dx / d, dy / d
            cx = tb.x - ux * 0.35
            cy = tb.y - uy * 0.35
            if _in_bounds(cx, cy, BALL_RADIUS + 0.01) and not _is_overlapping(cx, cy, balls, {0}):
                placements.append((cx, cy, True))
                if len(placements) >= 6:
                    return placements

    if not placements:
        placements.append((STANDARD_CUE_POS[0], STANDARD_CUE_POS[1], True))
    return placements


def solve_candidate_shots(
    balls: Sequence[BallState],
    player_group: BallGroup = "open",
    *,
    ball_in_hand: bool = False,
    max_candidates: int = 5,
) -> list[PoolShot]:
    """Compute ranked, physics-verified 8-Ball candidate shots."""
    targets = legal_target_ids(balls, player_group)
    if not targets:
        return []

    by_id = {b.id: b for b in balls if not b.pocketed}
    target_set = set(targets)
    cue_options = _cue_placements(balls, targets, ball_in_hand)
    candidates: list[PoolShot] = []

    def _evaluate_shot(
        *,
        cue_x: float,
        cue_y: float,
        relocated: bool,
        target: BallState,
        pocket_name: str,
        aim_x: float,
        aim_y: float,
        shot_type: Literal["direct", "bank"],
    ) -> PoolShot | None:
        # Ghost ball position for target -> aim_point
        tx = aim_x - target.x
        ty = aim_y - target.y
        obj_dist = math.hypot(tx, ty)
        if obj_dist < 1e-6:
            return None
        ux, uy = tx / obj_dist, ty / obj_dist

        gx = target.x - ux * (2.0 * BALL_RADIUS)
        gy = target.y - uy * (2.0 * BALL_RADIUS)
        if not _in_bounds(gx, gy, BALL_RADIUS):
            return None

        cdx = gx - cue_x
        cdy = gy - cue_y
        cue_dist = math.hypot(cdx, cdy)
        if cue_dist < 1e-6:
            return None
        cux, cuy = cdx / cue_dist, cdy / cue_dist

        cos_cut = cux * ux + cuy * uy
        if cos_cut < 0.25:
            return None

        # Occlusion checks (cue->ghost always; object->pocket for direct shots)
        if not _segment_is_clear(cue_x, cue_y, gx, gy, balls, ignore_ids={0, target.id}):
            return None
        if shot_type == "direct" and not _segment_is_clear(
            target.x, target.y, aim_x, aim_y, balls, ignore_ids={0, target.id}
        ):
            return None

        angle_rad = math.atan2(cdy, cdx)
        total_dist = cue_dist + obj_dist
        base_power = _clamp(0.32 + 0.26 * total_dist, 0.35, 0.90)
        if shot_type == "bank":
            base_power = _clamp(base_power + 0.14, 0.45, 0.95)

        probe = PoolShot(
            shot_id="probe",
            target_ball=target.id,
            pocket=pocket_name,
            shot_type=shot_type,
            angle_rad=angle_rad,
            angle_deg=math.degrees(angle_rad),
            power=base_power,
            cue_x=round(cue_x, 5) if relocated else None,
            cue_y=round(cue_y, 5) if relocated else None,
            confidence=0.5,
            description="probe",
        )
        sim = simulate_shot(balls, probe)
        if sim.scratched:
            return None
        if 8 in sim.pocketed_balls and 8 not in target_set:
            return None
        if target.id not in sim.pocketed_balls and not (set(sim.pocketed_balls) & target_set):
            return None

        if shot_type == "direct":
            conf = _clamp(0.55 + 0.35 * cos_cut - 0.12 * min(total_dist, 2.5), 0.25, 0.98)
            desc = (
                f"Direct shot: ball #{target.id} into {pocket_name.replace('_', ' ')} "
                f"({math.degrees(angle_rad):.1f} deg, power {base_power:.2f})"
            )
        else:
            conf = _clamp(0.42 + 0.28 * cos_cut - 0.12 * min(total_dist, 2.8), 0.20, 0.85)
            desc = (
                f"Bank shot: ball #{target.id} off rail into {pocket_name.replace('_', ' ')} "
                f"({math.degrees(angle_rad):.1f} deg, power {base_power:.2f})"
            )

        return probe.model_copy(
            update={
                "angle_rad": round(angle_rad, 6),
                "angle_deg": round(math.degrees(angle_rad), 2),
                "power": round(base_power, 3),
                "confidence": round(conf, 3),
                "description": desc,
            }
        )

    # 1. Direct ghost-ball shots
    for cue_x, cue_y, relocated in cue_options:
        for tid in targets:
            target = by_id.get(tid)
            if target is None:
                continue
            for pocket_name, (px, py) in POCKETS.items():
                shot = _evaluate_shot(
                    cue_x=cue_x,
                    cue_y=cue_y,
                    relocated=relocated,
                    target=target,
                    pocket_name=pocket_name,
                    aim_x=px,
                    aim_y=py,
                    shot_type="direct",
                )
                if shot is not None:
                    candidates.append(shot)

    # 2. 1-rail bank shots (top & bottom rail reflections) when fewer than 3 direct shots exist
    if len(candidates) < 3:
        for cue_x, cue_y, relocated in cue_options[:2]:
            for tid in targets:
                target = by_id.get(tid)
                if target is None:
                    continue
                for pocket_name, (px, py) in POCKETS.items():
                    mirrors = [
                        (px, -py + 2.0 * BALL_RADIUS),
                        (px, 2.0 * TABLE_HEIGHT - py - 2.0 * BALL_RADIUS),
                    ]
                    for mx, my in mirrors:
                        shot = _evaluate_shot(
                            cue_x=cue_x,
                            cue_y=cue_y,
                            relocated=relocated,
                            target=target,
                            pocket_name=pocket_name,
                            aim_x=mx,
                            aim_y=my,
                            shot_type="bank",
                        )
                        if shot is not None:
                            candidates.append(shot)

    # Deduplicate by (shot_type, target_ball, pocket), keeping highest confidence
    best_by_key: dict[tuple[str, int | None, str | None], PoolShot] = {}
    for shot in candidates:
        key = (shot.shot_type, shot.target_ball, shot.pocket)
        existing = best_by_key.get(key)
        if existing is None or shot.confidence > existing.confidence:
            best_by_key[key] = shot

    ranked = sorted(best_by_key.values(), key=lambda s: s.confidence, reverse=True)

    # 3. Always provide a break/safety fallback when no pocket shot exists (or on full rack)
    active_object_count = sum(1 for b in balls if not b.pocketed and b.id != 0)
    if not ranked or active_object_count == 15:
        cue_x, cue_y, relocated = cue_options[0]
        nearest = min(
            (by_id[tid] for tid in targets if tid in by_id),
            key=lambda b: math.hypot(b.x - cue_x, b.y - cue_y),
        )
        angle_rad = math.atan2(nearest.y - cue_y, nearest.x - cue_x)
        is_break = active_object_count == 15
        shot_type: Literal["break", "safety"] = "break" if is_break else "safety"
        power = 0.95 if is_break else 0.45
        fallback = PoolShot(
            shot_id="fallback",
            target_ball=nearest.id,
            pocket=None,
            shot_type=shot_type,
            angle_rad=round(angle_rad, 6),
            angle_deg=round(math.degrees(angle_rad), 2),
            power=power,
            cue_x=round(cue_x, 5) if relocated else None,
            cue_y=round(cue_y, 5) if relocated else None,
            confidence=0.65 if is_break else 0.30,
            description=(
                f"Break shot straight into rack apex ball #{nearest.id} (power {power:.2f})"
                if is_break
                else f"Safety shot contacting legal ball #{nearest.id} softly (power {power:.2f})"
            ),
        )
        sim = simulate_shot(balls, fallback)
        if not sim.scratched and not (8 in sim.pocketed_balls and 8 not in target_set):
            ranked.append(fallback)
        elif not ranked:
            # Last resort gentle tap toward nearest legal ball
            ranked.append(fallback.model_copy(update={"power": 0.25, "confidence": 0.20}))

    final = ranked[:max_candidates]
    return [
        shot.model_copy(update={"shot_id": f"shot_{idx}"})
        for idx, shot in enumerate(final, start=1)
    ]
