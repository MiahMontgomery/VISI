"""2D 8-Ball Pool shot solver with spin vectors and human-like skill variance.

Wraps the deterministic physics primitives in `gateway/pool_engine.py` so the
LLM focuses on strategy, risk appetite, and banter while this solver produces
precise cue angles, power, and english/follow spin vectors.
"""

from __future__ import annotations

import math
import random
from typing import Any, Literal, Sequence

from gateway.pool_engine import (
    BALL_RADIUS,
    POCKET_RADIUS,
    POCKETS,
    STANDARD_CUE_POS,
    TABLE_HEIGHT,
    TABLE_WIDTH,
    BallGroup,
    BallState,
    PoolShot,
    ShotSimulationResult,
    default_rack,
    legal_target_ids,
    simulate_shot,
    solve_candidate_shots,
)

__all__ = [
    "BALL_RADIUS",
    "POCKET_RADIUS",
    "POCKETS",
    "STANDARD_CUE_POS",
    "TABLE_HEIGHT",
    "TABLE_WIDTH",
    "BallGroup",
    "BallState",
    "PoolShot",
    "ShotSimulationResult",
    "compute_best_shot",
    "default_rack",
    "legal_target_ids",
    "simulate_shot",
    "solve_candidate_shots",
]


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _coerce_balls(table_state: dict[str, Any] | Sequence[BallState]) -> list[BallState]:
    if isinstance(table_state, dict):
        raw_balls = table_state.get("balls")
        if raw_balls is None or raw_balls == "standard":
            return default_rack()
        return [
            b if isinstance(b, BallState) else BallState.model_validate(b)
            for b in raw_balls
        ]
    return [
        b if isinstance(b, BallState) else BallState.model_validate(b)
        for b in table_state
    ]


def _extract_group_and_hand(
    table_state: dict[str, Any] | Sequence[BallState],
) -> tuple[BallGroup, bool]:
    if not isinstance(table_state, dict):
        return "open", False

    ball_in_hand = bool(table_state.get("ball_in_hand", False))
    explicit = table_state.get("player_group")
    if explicit in {"open", "solids", "stripes"}:
        return explicit, ball_in_hand

    active = str(table_state.get("active_player") or "")
    groups = table_state.get("groups") or {}
    group = groups.get(active, "open")
    if group not in {"open", "solids", "stripes"}:
        group = "open"
    return group, ball_in_hand


def _compute_spin(shot: PoolShot) -> tuple[float, float]:
    """Compute subtle english (`spin_x`) and follow/draw (`spin_y`) for a shot."""
    if shot.shot_type == "break":
        return 0.0, 0.35
    if shot.shot_type == "safety":
        return 0.0, -0.25
    # Slight follow on longer direct shots, subtle side spin on banks
    spin_x = 0.15 if shot.shot_type == "bank" else 0.0
    spin_y = _clamp((shot.power - 0.5) * 0.6, -0.35, 0.45)
    return round(spin_x, 3), round(spin_y, 3)


def compute_best_shot(
    table_state: dict[str, Any] | Sequence[BallState],
    skill_level: float = 0.75,
    *,
    max_candidates: int = 5,
    rng: random.Random | None = None,
) -> dict[str, Any]:
    """Compute the optimal cue vector with spin and skill-scaled human variance.

    Args:
        table_state: Dict containing ``balls``, optional ``active_player``,
            ``groups``, ``player_group``, and ``ball_in_hand`` — or a sequence
            of ``BallState`` objects.
        skill_level: ``0.0`` (novice, high variance) to ``1.0`` (exact, zero
            variance). Defaults to ``0.75``.
        max_candidates: Maximum number of ranked candidate shots to compute.
        rng: Optional seeded ``random.Random`` for deterministic testing.

    Returns:
        Dict with ``ideal_shot``, ``executed_shot``, ``angle_rad``, ``angle_deg``,
        ``power``, ``spin_x``, ``spin_y``, ``skill_level``, ``angle_jitter_deg``,
        ``power_jitter``, ``candidates``, and ``simulated_outcome``.
    """
    skill = _clamp(float(skill_level), 0.0, 1.0)
    rand = rng or random.Random()
    balls = _coerce_balls(table_state)
    group, ball_in_hand = _extract_group_and_hand(table_state)

    candidates = solve_candidate_shots(
        balls,
        player_group=group,
        ball_in_hand=ball_in_hand,
        max_candidates=max_candidates,
    )
    if not candidates:
        raise ValueError("No legal targets remain on the table.")

    # Lower skill occasionally picks a suboptimal (2nd/3rd) candidate
    if len(candidates) >= 2 and skill < 0.7 and rand.random() > (0.4 + 0.6 * skill):
        pick_idx = min(len(candidates) - 1, rand.choice([1, min(2, len(candidates) - 1)]))
        ideal = candidates[pick_idx]
    else:
        ideal = candidates[0]

    base_spin_x, base_spin_y = _compute_spin(ideal)
    ideal_with_spin = ideal.model_copy(
        update={"spin_x": base_spin_x, "spin_y": base_spin_y}
    )

    # Human-like Gaussian execution variance (0.0 at skill_level=1.0)
    sigma_angle_deg = (1.0 - skill) * 6.0
    sigma_power = (1.0 - skill) * 0.16
    sigma_spin = (1.0 - skill) * 0.12

    angle_jitter_deg = rand.gauss(0.0, sigma_angle_deg) if sigma_angle_deg > 0 else 0.0
    power_jitter = rand.gauss(0.0, sigma_power) if sigma_power > 0 else 0.0
    spin_x_jitter = rand.gauss(0.0, sigma_spin) if sigma_spin > 0 else 0.0
    spin_y_jitter = rand.gauss(0.0, sigma_spin) if sigma_spin > 0 else 0.0

    exec_angle_deg = ideal.angle_deg + angle_jitter_deg
    exec_angle_rad = math.radians(exec_angle_deg)
    exec_power = _clamp(ideal.power + power_jitter, 0.1, 1.0)
    exec_spin_x = _clamp(base_spin_x + spin_x_jitter, -1.0, 1.0)
    exec_spin_y = _clamp(base_spin_y + spin_y_jitter, -1.0, 1.0)

    executed = ideal_with_spin.model_copy(
        update={
            "angle_rad": round(exec_angle_rad, 6),
            "angle_deg": round(exec_angle_deg, 3),
            "power": round(exec_power, 3),
            "spin_x": round(exec_spin_x, 3),
            "spin_y": round(exec_spin_y, 3),
        }
    )
    sim = simulate_shot(balls, executed)

    return {
        "ideal_shot": ideal_with_spin.model_dump(),
        "executed_shot": executed.model_dump(),
        "angle_rad": executed.angle_rad,
        "angle_deg": executed.angle_deg,
        "power": executed.power,
        "spin_x": executed.spin_x,
        "spin_y": executed.spin_y,
        "skill_level": round(skill, 3),
        "angle_jitter_deg": round(angle_jitter_deg, 3),
        "power_jitter": round(power_jitter, 4),
        "candidates": [c.model_dump() for c in candidates],
        "simulated_outcome": sim.model_dump(),
    }
