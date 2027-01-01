"""Tests for ambient room activity, FaceTime video calls, UE5 photorealism, and /hub UI."""

from __future__ import annotations

import base64
import io

from PIL import Image

from core.activity_engine import ActivityEngine
from .conftest import make_sine_wav_bytes


def test_activity_engine_defaults_and_override(registry) -> None:
    tutor = registry.require("test_tutor")
    engine = ActivityEngine()

    morning = engine.get_activity(tutor, hour_override=7)
    assert morning.activity_id == "getting_ready"

    evening = engine.get_activity(tutor, hour_override=18)
    assert evening.activity_id == "cooking_meal"

    night = engine.get_activity(tutor, hour_override=23)
    assert night.activity_id == "relaxing_vinyl"

    overridden = engine.set_activity("test_tutor", "cooking_meal", custom_note="making pasta")
    assert overridden.custom_note == "making pasta"
    assert engine.get_activity(tutor, hour_override=7).activity_id == "cooking_meal"

    ctx = engine.render_prompt_context(overridden)
    assert "cooking in the kitchen" in ctx
    assert "making pasta" in ctx


def test_facetime_video_call_lifecycle_and_memory(app_client) -> None:
    client, app = app_client

    # Ambient presence endpoints
    acts = client.get("/api/v1/presence/activities")
    assert acts.status_code == 200
    assert any(a["activity_id"] == "cooking_meal" for a in acts.json()["activities"])

    pres = client.post(
        "/api/v1/presence/test_tutor",
        json={"activity_id": "cooking_meal", "custom_note": "stirring soup"},
    )
    assert pres.status_code == 200
    assert pres.json()["activity_id"] == "cooking_meal"

    got = client.get("/api/v1/presence/test_tutor")
    assert got.status_code == 200
    assert got.json()["custom_note"] == "stirring soup"

    # Start video call -> returns valid WAV audio + valid PNG frame + visemes
    app.state.llm_client.responses = [
        "[EMO: happy] [SFX: chime] Hey! Just stirring some soup — how is your day going?"
    ]
    start = client.post(
        "/api/v1/call/start",
        json={"agent_id": "test_tutor", "user_id": "alice"},
    )
    assert start.status_code == 200
    sdata = start.json()
    session_id = sdata["session_id"]
    assert sdata["emotion"] == "happy"
    assert "[EMO:" not in sdata["transcript"]
    assert "[SFX:" not in sdata["transcript"]

    wav_bytes = base64.b64decode(sdata["audio_wav_base64"])
    assert wav_bytes[:4] == b"RIFF"
    assert len(sdata["viseme_frames"]) >= 5

    png_bytes = base64.b64decode(sdata["frame_base64"])
    with Image.open(io.BytesIO(png_bytes)) as img:
        assert img.format == "PNG"
        assert img.size == (480, 360)

    # Conversation turn
    app.state.llm_client.responses = [
        "[EMO: excited] Sounds awesome! Want to jump into the chemistry lab after?"
    ]
    turn = client.post(
        f"/api/v1/call/{session_id}/turn",
        json={"message": "Almost done with homework!"},
    )
    assert turn.status_code == 200
    tdata = turn.json()
    assert tdata["turn_count"] == 2
    assert tdata["emotion"] == "excited"

    # End call
    ended = client.post(f"/api/v1/call/{session_id}/end")
    assert ended.status_code == 200
    assert ended.json()["active"] is False

    # Call lifecycle logged inside isolated namespace
    memories = app.state.memory_store.get_recent_memories("ns_test_tutor", user_id="alice")
    assert any("[video call started]" in m.text for m in memories)
    assert any("[video call]" in m.text for m in memories)
    assert any("[video call ended]" in m.text for m in memories)

    # Post-end turn rejected cleanly
    assert client.post(f"/api/v1/call/{session_id}/turn", json={"message": "hi"}).status_code == 404


def test_unreal_photorealism_hike_chemlab_splat_and_audio2face(app_client) -> None:
    client, _app = app_client

    hike = client.post(
        "/api/v1/vr/scene/arrange_room_preset",
        json={"preset_name": "mountain_hike_trail"},
    )
    assert hike.status_code == 200
    assert hike.json()["preset_name"] == "mountain_hike_trail"
    assert hike.json()["spawned_count"] == 4

    lab = client.post(
        "/api/v1/vr/scene/arrange_room_preset",
        json={"preset_name": "chemistry_lab_realistic"},
    )
    assert lab.status_code == 200
    assert lab.json()["spawned_count"] == 5

    rx = client.post(
        "/api/v1/vr/scene/trigger_chemistry_reaction",
        json={"reaction_name": "luminol_chemiluminescence", "intensity": 1.2},
    )
    assert rx.status_code == 200
    assert rx.json()["reaction_name"] == "luminol_chemiluminescence"
    assert "425nm" in rx.json()["equation"]

    splat = client.post(
        "/api/v1/vr/scene/load_gaussian_splat",
        json={"splat_path": "/Game/Scans/MyRoom.ply", "label": "my_room"},
    )
    assert splat.status_code == 200
    assert splat.json()["splat"]["label"] == "my_room"

    wav_b64 = base64.b64encode(make_sine_wav_bytes(duration_s=0.25)).decode("ascii")
    a2f = client.post(
        "/api/v1/vr/scene/drive_metahuman_audio2face",
        json={
            "agent_id": "test_tutor",
            "wav_base64": wav_b64,
            "emotion": "happy",
            "activity": "chemistry_lab",
        },
    )
    assert a2f.status_code == 200
    a2f_body = a2f.json()
    assert a2f_body["livelink_subject"] == "MetaHuman_test_tutor"
    assert a2f_body["frame_count"] >= 4
    assert a2f_body["arkit_blendshapes"]["mouthSmileLeft"] > 0.5

    shot = client.post(
        "/api/v1/vr/scene/capture_viewport_screenshot",
        json={"width": 320, "height": 240},
    )
    assert shot.status_code == 200
    sbody = shot.json()
    assert sbody["active_splats"] == 1
    assert sbody["active_reaction"] == "luminol_chemiluminescence"
    img_bytes = base64.b64decode(sbody["image_base64"])
    with Image.open(io.BytesIO(img_bytes)) as img:
        assert img.format == "PNG"
        assert img.size == (320, 240)


def test_companion_hub_page_serves_unified_ui(app_client) -> None:
    client, _app = app_client
    resp = client.get("/hub")
    assert resp.status_code == 200
    html = resp.text
    assert "FaceTime Video Call" in html
    assert "Mountain Hike Trail" in html
    assert "Realistic Chemistry Lab" in html
    assert "3D Gaussian Splat" in html
    assert "Mindcraft" in html
    assert "/lab" in html
