"""Tests for OpenBubbles routing, multi-bubble chunking, and OpenPigeon games."""

from __future__ import annotations

import asyncio
from pathlib import Path

import yaml

from brain.llm_client import chunk_into_bubbles
from core.persona_loader import PersonaRegistry
from gateway.openbubbles_bridge import MessageRouter
from gateway.openpigeon_handler import CardGameCodec, OpenPigeonHandler, TicTacToeCodec


def test_chunk_into_bubbles() -> None:
    text = (
        "First thought || Second thought.\n\n"
        "Third sentence is short. Fourth sentence is also quite short."
    )
    bubbles = chunk_into_bubbles(text, max_chars=45)
    assert len(bubbles) >= 3
    assert bubbles[0] == "First thought"
    assert bubbles[1] == "Second thought."
    assert all(len(b) <= 45 for b in bubbles)


def test_dm_webhook_routes_to_test_tutor(app_client) -> None:
    client, app = app_client
    payload = {
        "type": "new-message",
        "data": {
            "guid": "msg-dm-1",
            "text": "Explain Ohm's law simply.",
            "isFromMe": False,
            "handle": {"address": "student@example.local"},
            "chats": [
                {
                    "guid": "iMessage;-;test.tutor@example.local",
                    "chatIdentifier": "test.tutor@example.local",
                    "style": 45,
                    "participants": [{"address": "test.tutor@example.local"}],
                }
            ],
        },
    }
    resp = client.post("/webhooks/openbubbles", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "processed"
    assert body["routed_agents"] == ["test_tutor"]

    # Outbound bubbles were dispatched with SFX tags stripped for plain-text chat
    sent = app.state.openbubbles_client.sent_bubbles
    assert len(sent) == 1
    assert len(sent[0]["bubbles"]) == 2
    assert all("[SFX:" not in b for b in sent[0]["bubbles"])

    # Conversation persisted inside isolated namespace
    memories = app.state.memory_store.get_recent_memories("ns_test_tutor", user_id="student@example.local")
    assert len(memories) == 1
    assert "Ohm's law" in memories[0].text


def test_group_chat_routes_across_multiple_agents(tmp_path: Path, fake_llm, fake_bubbles, memory_store) -> None:
    tutor_path = Path(__file__).resolve().parent.parent / "personas" / "test_tutor.yaml"
    (tmp_path / "test_tutor.yaml").write_text(tutor_path.read_text(encoding="utf-8"), encoding="utf-8")
    (tmp_path / "chess_buddy.yaml").write_text(
        yaml.safe_dump(
            {
                "agent_id": "chess_buddy",
                "display_name": "Chess Buddy",
                "system_prompt": "Playful chess friend.",
                "apple_id_handle": "chess@example.local",
                "memory_namespace": "ns_chess",
                "voice_model_id": "kokoro_am_adam",
                "available_sfx_tags": ["chime"],
            }
        ),
        encoding="utf-8",
    )

    reg = PersonaRegistry(tmp_path)
    reg.load_all()
    router = MessageRouter(
        persona_registry=reg,
        llm_client=fake_llm,
        memory_store=memory_store,
        openbubbles_client=fake_bubbles,
        openpigeon_handler=OpenPigeonHandler(),
        default_delay_ms=0,
    )

    from gateway.openbubbles_bridge import OpenBubblesWebhookEvent

    event = OpenBubblesWebhookEvent.model_validate(
        {
            "type": "new-message",
            "data": {
                "text": "@tutor and @chess_buddy ready for trivia?",
                "isFromMe": False,
                "handle": {"address": "user@example.local"},
                "chats": [
                    {
                        "guid": "iMessage;+;chat999",
                        "style": 43,
                        "participants": [
                            {"address": "test.tutor@example.local"},
                            {"address": "chess@example.local"},
                        ],
                    }
                ],
            },
        }
    )
    result = asyncio.run(router.process_webhook(event))
    assert sorted(result["routed_agents"]) == ["chess_buddy", "test_tutor"]
    assert len(fake_bubbles.sent_bubbles) == 2


def test_openpigeon_tictactoe_and_card_codecs(registry: PersonaRegistry, fake_llm) -> None:
    tutor = registry.require("test_tutor")
    handler = OpenPigeonHandler()

    # TicTacToe turn
    ttt_input = {
        "game_type": "tictactoe",
        "match_id": "ttt-1",
        "turn_number": 2,
        "players": ["X", "O"],
        "active_player": "O",
        "board": ["X", "", "", "", "", "", "", "", ""],
    }
    fake_llm.responses = ['{"move": "4", "reasoning": "Claim center", "commentary": "Center is mine!"}']
    encoded, next_state, move = asyncio.run(handler.handle_turn(ttt_input, tutor, fake_llm))
    assert move.move == "4"
    assert next_state.board_or_state["board"][4] == "O"
    assert next_state.active_player == "X"
    assert encoded["protocol"] == "openpigeon/v1"
    assert encoded["balloonBundleId"] == "com.openpigeon.tictactoe"
    # Round-trip decode of encoded payload
    _, roundtrip = handler.decode_payload(encoded)
    assert roundtrip.board_or_state["board"][4] == "O"

    # CardGame turn
    card_input = {
        "game_type": "cards",
        "match_id": "cards-1",
        "players": ["alice", "tutor"],
        "active_player": "tutor",
        "hands": {"alice": ["5H"], "tutor": ["7H", "2S"]},
        "discard_top": "9H",
        "deck_count": 10,
    }
    fake_llm.responses = ['{"move": "7H", "reasoning": "Matches hearts", "commentary": "Seven of hearts!"}']
    c_encoded, c_next, c_move = asyncio.run(handler.handle_turn(card_input, tutor, fake_llm))
    assert c_move.move == "7H"
    assert c_next.board_or_state["discard_top"] == "7H"
    assert c_next.board_or_state["hands"]["tutor"] == ["2S"]
    assert c_encoded["balloonBundleId"] == "com.openpigeon.cards"


def test_openpigeon_webhook_end_to_end(app_client) -> None:
    client, app = app_client
    app.state.llm_client.responses = ['{"move": "4", "reasoning": "best", "commentary": "Nice move!"}']
    payload = {
        "type": "new-message",
        "data": {
            "text": "",
            "isFromMe": False,
            "balloonBundleId": "com.openpigeon.tictactoe",
            "payloadData": {
                "game_type": "tictactoe",
                "players": ["X", "O"],
                "active_player": "O",
                "board": ["X", "", "", "", "", "", "", "", ""],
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
    assert body["responses"][0]["mode"] == "game_turn"
    assert body["responses"][0]["move"] == "4"
    assert len(app.state.openbubbles_client.sent_games) == 1
