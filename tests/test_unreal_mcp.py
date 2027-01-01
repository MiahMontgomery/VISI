"""Tests for Unreal Engine 5.8/5.9 MCP client and offline mock server."""

from __future__ import annotations

import asyncio
import base64
import io

from PIL import Image

from vr.unreal_mcp_client import UnrealMCPClient


def test_unreal_mcp_mock_scene_director_workflow() -> None:
    client = UnrealMCPClient(mock_mode=True)

    tools = asyncio.run(client.list_tools())
    tool_names = [t["name"] for t in tools]
    assert set(tool_names) >= {
        "set_lighting_mood",
        "spawn_asset",
        "arrange_room_preset",
        "capture_viewport_screenshot",
    }

    preset_res = asyncio.run(client.arrange_room_preset("cozy_date_lounge"))
    assert preset_res["status"] == "ok"
    assert preset_res["spawned_count"] == 4
    assert preset_res["lighting"]["mood"] == "cozy_evening"

    mood_res = asyncio.run(
        client.set_lighting_mood("warm_sunset", color_temp_k=3200, intensity=0.8)
    )
    assert mood_res["lighting"]["color_temp_k"] == 3200
    assert mood_res["lighting"]["intensity"] == 0.8

    spawn_res = asyncio.run(
        client.spawn_asset(
            "/Game/Games/PoolTable_8Ball",
            location=[100.0, 200.0, 0.0],
            label="main_pool_table",
        )
    )
    assert spawn_res["actor"]["label"] == "main_pool_table"

    shot = asyncio.run(client.capture_viewport_screenshot(width=320, height=180))
    assert shot["mime_type"] == "image/png"
    assert shot["scene_actors_count"] == 5
    img_bytes = base64.b64decode(shot["image_base64"])
    with Image.open(io.BytesIO(img_bytes)) as img:
        assert img.size == (320, 180)
        assert img.format == "PNG"


def test_unreal_scene_api_endpoint(app_client) -> None:
    client, _app = app_client
    resp = client.post(
        "/api/v1/vr/scene/arrange_room_preset",
        json={"preset_name": "pool_hall_arcade"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["preset_name"] == "pool_hall_arcade"
    assert body["spawned_count"] >= 1
