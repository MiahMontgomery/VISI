"""Tests for VRChat / Resonite OSC packet formatting, emotion/viseme mapping, and API."""

from __future__ import annotations

import asyncio
import base64

from vr.osc_bridge import (
    GazeVector,
    MovementVector,
    SpatialPosition,
    VRActionRequest,
    VRAvatarBridge,
    decode_osc_packet,
    encode_osc_packet,
    extract_viseme_frames,
)
from .conftest import make_sine_wav_bytes


def test_osc_packet_encode_decode_roundtrip() -> None:
    pkt = encode_osc_packet(
        "/avatar/parameters/AudioPosition",
        [1, 0.5, True, False, "happy"],
    )
    assert len(pkt) % 4 == 0
    addr, args = decode_osc_packet(pkt)
    assert addr == "/avatar/parameters/AudioPosition"
    assert args[0] == 1
    assert abs(args[1] - 0.5) < 1e-6
    assert args[2] is True
    assert args[3] is False
    assert args[4] == "happy"


def test_vr_bridge_maps_emotions_sfx_and_visemes(registry) -> None:
    tutor = registry.require("test_tutor")
    sent_udp: list[tuple[str, int, bytes]] = []

    def capture(host: str, port: int, packet: bytes) -> None:
        sent_udp.append((host, port, packet))

    bridge = VRAvatarBridge(transport=capture)
    wav = make_sine_wav_bytes(duration_s=0.3, freq_hz=440.0)
    visemes = extract_viseme_frames(wav, sample_rate=24000, fps=20)
    assert len(visemes) >= 5
    assert any(f["voice"] > 0.2 for f in visemes)

    req = VRActionRequest(
        agent_id="test_tutor",
        platform="vrchat",
        text="[EMO: excited] [SFX: applause] Great proof!",
        movement=MovementVector(forward=0.6, strafe=-0.2, turn=0.1, jump=True),
        gaze=GazeVector(x=0.25, y=-0.1),
        blink=False,
        spatial_position=SpatialPosition(x=1.5, y=1.2, z=-0.8),
        audio_wav_base64=base64.b64encode(wav).decode("ascii"),
    )
    result = asyncio.run(bridge.dispatch_action(req, persona=tutor))
    assert result["target"] == "127.0.0.1:9000"
    assert result["recv_port"] == 9001
    assert result["avatar_state"]["emotion"] == "excited"
    assert result["avatar_state"]["emote"] == "clap"
    assert result["viseme_frame_count"] == len(visemes)
    assert result["udp_sent"] == len(sent_udp) > 10

    decoded_addresses = [decode_osc_packet(pkt)[0] for _, _, pkt in sent_udp]
    assert "/avatar/parameters/ExpressionID" in decoded_addresses
    assert "/avatar/parameters/VRCEmote" in decoded_addresses
    assert "/input/Vertical" in decoded_addresses
    assert "/input/Jump" in decoded_addresses
    assert "/avatar/parameters/Viseme" in decoded_addresses
    assert "/avatar/parameters/AudioPosition" in decoded_addresses


def test_resonite_payloads_and_vr_action_endpoint(app_client) -> None:
    client, _app = app_client

    resp = client.post(
        "/api/v1/vr/action",
        json={
            "agent_id": "test_tutor",
            "platform": "resonite",
            "text": "[SFX: thinking] Let me check that angle.",
            "spatial_position": {"x": 0.5, "y": 1.4, "z": -1.2},
            "send_udp": False,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["platform"] == "resonite"
    assert body["avatar_state"]["emotion"] == "thinking"
    assert len(body["resonite_link_commands"]) == 2
    assert any(
        m["address"].startswith("/resonite/avatar/test_tutor/parameters/")
        for m in body["osc_messages"]
    )

    tools = client.get("/api/v1/vr/mcp/tools")
    assert tools.status_code == 200
    names = [t["name"] for t in tools.json()["tools"]]
    assert "vr_avatar_action" in names
    assert "set_lighting_mood" in names

    missing = client.post("/api/v1/vr/action", json={"agent_id": "unknown"})
    assert missing.status_code == 404
