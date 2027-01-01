"""Tests for 2D 8-Ball Pool physics, skill-scaled solver, and GamePigeon codec."""

from __future__ import annotations

import asyncio
import math
import random

from gateway.openpigeon_handler import EightBallPoolCodec, GameMove, OpenPigeonHandler
from gateway.pool_solver import (
    BallState,
    PoolShot,
    compute_best_shot,
    default_rack,
    simulate_shot,
    solve_candidate_shots,
)


def test_default_rack_and_physics_collision() -> None:
    rack = default_rack()
    assert len(rack) == 16
    assert {b.id for b in rack} == set(range(16))

    # Straight-in shot pocketing ball #3 into top-right pocket (2.0, 0.0)
    simple = [
        BallState(id=0, x=1.0, y=0.5),
        BallState(id=3, x=1.5, y=0.25),
    ]
    angle = math.atan2(0.0 - 0.5, 2.0 - 1.0)
    shot = PoolShot(
        shot_id="s1",
        target_ball=3,
        pocket="top_right",
        shot_type="direct",
        angle_rad=angle,
        angle_deg=math.degrees(angle),
        power=0.65,
        confidence=0.9,
        description="straight in",
    )
    res = simulate_shot(simple, shot)
    assert res.first_contact_ball == 3
    assert 3 in res.pocketed_balls
    assert res.scratched is False

    # Direct scratch toward top-left pocket (0.0, 0.0)
    scratch_shot = PoolShot(
        shot_id="s2",
        target_ball=None,
        pocket="top_left",
        shot_type="safety",
        angle_rad=math.atan2(-0.5, -0.5),
        angle_deg=-135.0,
        power=0.7,
        confidence=0.1,
        description="scratch",
    )
    sc = simulate_shot([BallState(id=0, x=0.5, y=0.5)], scratch_shot)
    assert sc.scratched is True


def test_shot_solver_finds_direct_shot_and_avoids_early_eight() -> None:
    # Clear direct shot on solid #3 toward top-right corner
    balls = [
        BallState(id=0, x=1.1, y=0.45),
        BallState(id=3, x=1.55, y=0.225),
        BallState(id=8, x=0.35, y=0.35),
    ]
    shots = solve_candidate_shots(balls, player_group="solids")
    assert len(shots) >= 1
    top = shots[0]
    assert top.shot_type == "direct"
    assert top.target_ball == 3
    outcome = simulate_shot(balls, top)
    assert 3 in outcome.pocketed_balls
    assert 8 not in outcome.pocketed_balls
    assert outcome.scratched is False

    # Blocked ball #2 with #8 nearby should never illegally pocket #8
    blocked = [
        BallState(id=0, x=0.5, y=0.5),
        BallState(id=10, x=0.85, y=0.5),  # stripe blocking direct line
        BallState(id=2, x=1.2, y=0.5),
        BallState(id=8, x=1.8, y=0.12),
    ]
    safe_shots = solve_candidate_shots(blocked, player_group="solids")
    assert len(safe_shots) >= 1
    check = simulate_shot(blocked, safe_shots[0])
    assert 8 not in check.pocketed_balls
    assert check.scratched is False


def test_compute_best_shot_skill_variance_and_spin() -> None:
    table = {
        "players": ["alice", "bob"],
        "active_player": "bob",
        "groups": {"alice": "stripes", "bob": "solids"},
        "balls": [
            {"id": 0, "x": 1.1, "y": 0.45},
            {"id": 3, "x": 1.55, "y": 0.225},
            {"id": 8, "x": 0.4, "y": 0.8},
        ],
    }

    exact = compute_best_shot(table, skill_level=1.0, rng=random.Random(42))
    assert exact["angle_jitter_deg"] == 0.0
    assert exact["power_jitter"] == 0.0
    assert exact["simulated_outcome"]["scratched"] is False
    assert 3 in exact["simulated_outcome"]["pocketed_balls"]

    noisy = compute_best_shot(table, skill_level=0.35, rng=random.Random(7))
    assert noisy["skill_level"] == 0.35
    assert noisy["angle_jitter_deg"] != 0.0 or noisy["power_jitter"] != 0.0
    assert -1.0 <= noisy["spin_x"] <= 1.0
    assert -1.0 <= noisy["spin_y"] <= 1.0


def test_eight_ball_codec_roundtrip_and_rules() -> None:
    codec = EightBallPoolCodec()
    payload = {
        "game_type": "8ball",
        "match_id": "pool-42",
        "turn_number": 3,
        "players": ["alice", "tutor"],
        "active_player": "tutor",
        "groups": {"alice": "open", "tutor": "open"},
        "balloonBundleId": "com.gamerdelights.gamepigeon",
        "balls": [
            {"id": 0, "x": 1.1, "y": 0.45},
            {"id": 3, "x": 1.55, "y": 0.225},
            {"id": 11, "x": 0.35, "y": 0.75},
            {"id": 8, "x": 0.8, "y": 0.8},
        ],
    }
    state = codec.decode(payload)
    assert state.game_type == "8ball"
    assert state.legal_moves[0] == "shot_1"

    next_state = codec.apply_move(
        state, GameMove(move="shot_1", commentary="Corner pocket!")
    )
    # Pocketing solid #3 on an open table assigns solids to tutor & keeps turn
    assert next_state.board_or_state["groups"]["tutor"] == "solids"
    assert next_state.board_or_state["groups"]["alice"] == "stripes"
    assert next_state.active_player == "tutor"

    encoded = codec.encode(
        next_state, GameMove(move="shot_1", commentary="Corner pocket!")
    )
    assert encoded["balloonBundleId"] == "com.gamerdelights.gamepigeon"
    assert encoded["url"].startswith("imessage://gamepigeon?game=8ball&matchid=pool-42&turn=4&data=")

    # Round-trip decode from the MSMessage URL itself
    handler = OpenPigeonHandler()
    _, roundtrip_state = handler.decode_payload(encoded["url"])
    assert roundtrip_state.match_id == "pool-42"
    assert roundtrip_state.turn_number == 4
    assert roundtrip_state.board_or_state["groups"]["tutor"] == "solids"


def test_eight_ball_gamepigeon_webhook_end_to_end(app_client) -> None:
    client, app = app_client
    app.state.llm_client.responses = [
        '{"move": "shot_1", "reasoning": "Clean corner pocket", "commentary": "Watch this bank-free corner drop!"}'
    ]
    payload = {
        "type": "new-message",
        "data": {
            "text": "",
            "isFromMe": False,
            "balloonBundleId": "com.gamerdelights.gamepigeon",
            "payloadData": {
                "game_type": "8ball",
                "match_id": "gp-8ball-1",
                "players": ["player", "tutor"],
                "active_player": "tutor",
                "groups": {"player": "stripes", "tutor": "solids"},
                "balls": [
                    {"id": 0, "x": 1.1, "y": 0.45},
                    {"id": 3, "x": 1.55, "y": 0.225},
                    {"id": 8, "x": 0.4, "y": 0.8},
                ],
            },
            "handle": {"address": "player@example.local"},
            "chats": [
                {
                    "guid": "iMessage;-;test.tutor@example.local",
                    "chatIdentifier": "test.tutor@example.local",
                    "style": 45,
                }
            ],
        },
    }
    resp = client.post("/webhooks/openbubbles", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body["routed_agents"] == ["test_tutor"]
    assert body["responses"][0]["mode"] == "game_turn"
    assert body["responses"][0]["move"] == "shot_1"

    sent_game = app.state.openbubbles_client.sent_games[0]["game_payload"]
    assert sent_game["balloonBundleId"] == "com.gamerdelights.gamepigeon"
    assert sent_game["url"].startswith("imessage://gamepigeon?game=8ball&")
    assert len(app.state.memory_store.get_recent_memories("ns_test_tutor", user_id="player@example.local")) == 1
