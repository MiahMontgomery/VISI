"""Tests for universal photo vision, Health Hub (iOS Health + meal calories), and Morning News Show."""

from __future__ import annotations

import asyncio
import io
import json
from pathlib import Path

import pyotp
from fastapi.testclient import TestClient
from PIL import Image

from config import Settings
from core.persona_loader import PersonaRegistry
from gateway.photon_bridge import PhotonMessageRouter
from main import create_app
from memory.mem0_client import AgentMemoryStore


def _make_png_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), color=(220, 120, 80)).save(buf, format="PNG")
    return buf.getvalue()


class _FakeVisionLLM:
    def __init__(self) -> None:
        self.saw_image = False
        self.last_prompt = ""
        self.last_memory_context: list[str] = []

    async def vision_completion(self, *, image_bytes, prompt, mime_type="image/png", max_tokens=500):
        assert len(image_bytes) > 0
        return json.dumps(
            {
                "is_food": True,
                "description": "Avocado toast with two poached eggs",
                "calories": 460,
                "protein_g": 20,
                "carbs_g": 34,
                "fat_g": 26,
                "confidence": "high",
                "encouraging_note": "Great protein and healthy fats to start your day!",
            }
        )

    async def generate_reply(
        self,
        *,
        persona,
        user_message,
        memory_context=None,
        history=None,
        multi_bubble=True,
        image_bytes=None,
        image_mime_type="image/jpeg",
    ):
        self.saw_image = image_bytes is not None and len(image_bytes) > 0
        self.last_prompt = user_message
        self.last_memory_context = list(memory_context or [])
        return {"raw_text": "Looks awesome!", "bubbles": ["Looks awesome!"]}

    async def chat_completion(self, *, messages, temperature=0.8, max_tokens=3200):
        return json.dumps(
            {
                "title": "Morning Desk Test Episode",
                "tagline": "Moustaches on sticks ready.",
                "ticker": ["Hope core rising", "Quantum leap today", "Florida iguana unbothered"],
                "segments": [
                    {
                        "title": f"Segment {i + 1}",
                        "anchor_role": "Lead Anchor",
                        "prop": "moustache_stick" if i != 6 else "snorkel_moustache",
                        "office_beat": "[Deadpan glance at Camera 2]",
                        "chyron": f"Desk {i + 1}",
                        "spoken_script": f"Good morning from segment {i + 1}! " * 12,
                        "sources": ["The Atlantic"],
                    }
                    for i in range(8)
                ],
            }
        )


class _FakePhotonClient:
    def __init__(self, image_bytes: bytes) -> None:
        self.project_id = "pho_prj_test"
        self.image_bytes = image_bytes
        self.sent: list[tuple[str, list[str]]] = []

    async def download_attachment(self, attachment_id="", direct_url=""):
        return self.image_bytes, "image/png"

    async def send_multi_bubble(self, *, space_id, bubbles, sender_id=None, delay_ms=0):
        self.sent.append((space_id, list(bubbles)))
        return [{"status": "dispatched"}]


def _build_app(tmp_path: Path):
    pdir = tmp_path / "personas"
    pdir.mkdir(parents=True, exist_ok=True)
    cfg = Settings(
        PERSONAS_DIR=pdir,
        OBSIDIAN_VAULT_PATH=tmp_path / "vault",
        FINANCE_DATA_DIR=tmp_path / "finance",
        HEALTH_DATA_DIR=tmp_path / "health",
        NEWS_SHOW_DATA_DIR=tmp_path / "show",
        MEM0_BACKEND="obsidian_vault",
        SCHEDULER_ENABLED=False,
    )
    app = create_app(settings=cfg)
    app.state.health_service.llm_client = _FakeVisionLLM()
    app.state.news_show_producer.llm_client = _FakeVisionLLM()
    return app


def test_health_hub_auth_ios_ingest_and_meal_photo(tmp_path: Path) -> None:
    app = _build_app(tmp_path)
    client = TestClient(app)

    # Pages render, APIs strictly locked
    assert client.get("/health-hub").status_code == 200
    assert client.get("/api/v1/health/dashboard").status_code == 401
    assert (
        client.post(
            "/api/v1/health/ingest/ios",
            json={"steps": 5000},
            headers={"Authorization": "Bearer wrong"},
        ).status_code
        == 401
    )

    setup = client.post(
        "/api/v1/finance/auth/setup", json={"password": "StrongUniquePassword!2027"}
    ).json()
    totp = pyotp.TOTP(setup["totp_secret"])
    client.post("/api/v1/finance/auth/verify-setup", json={"totp_code": totp.now()})
    ingest_token = setup["ingest_token"]

    # Apple Shortcuts JSON ingest
    r1 = client.post(
        "/api/v1/health/ingest/ios",
        json={"steps": 7420, "sleep_hours": 7.5, "water_ml": 1600, "workout": "Walk 30m"},
        headers={"Authorization": f"Bearer {ingest_token}"},
    )
    assert r1.status_code == 200
    assert r1.json()["metrics"]["steps"] == 7420

    # Health Auto Export JSON format
    r2 = client.post(
        "/api/v1/health/ingest/ios",
        json={
            "data": {
                "metrics": [{"name": "step_count", "data": [{"qty": 4000}, {"qty": 4500}]}],
                "workouts": [{"name": "Pilates", "duration": 1800}],
            }
        },
        headers={"Authorization": f"Bearer {ingest_token}"},
    )
    assert r2.status_code == 200
    assert r2.json()["metrics"]["steps"] == 8500
    assert "Pilates (30m)" in r2.json()["metrics"]["workouts"]

    # Meal photo calorie estimation
    p_resp = client.post(
        "/api/v1/health/photo",
        files={"file": ("breakfast.png", _make_png_bytes(), "image/png")},
        data={"caption": "breakfast!"},
    )
    assert p_resp.status_code == 200
    body = p_resp.json()
    assert body["logged"] is True
    assert body["meal"]["calories"] == 460
    assert body["summary"]["totals"]["calories"] == 460

    # Chat commands
    hs = app.state.health_service
    assert "Logged" in (hs.handle_chat_command("/ate Greek yogurt bowl 220") or "")
    assert "Hydration updated" in (hs.handle_chat_command("/water 500") or "")
    assert "Health Snapshot" in (hs.handle_chat_command("/health") or "")


def test_universal_imessage_photo_vision_and_health_logging(tmp_path: Path) -> None:
    app = _build_app(tmp_path)
    pdir = tmp_path / "personas_msg"
    pdir.mkdir(exist_ok=True)
    (pdir / "coach.yaml").write_text(
        """
agent_id: alpha_coach
display_name: Alpha Coach
system_prompt: Encouraging health friend.
apple_id_handle: "+15551112222"
memory_namespace: ns_alpha_coach
voice_model_id: kokoro_af_bella
metadata:
  health_enabled: true
""",
        encoding="utf-8",
    )
    (pdir / "buddy.yaml").write_text(
        """
agent_id: beta_buddy
display_name: Beta Buddy
system_prompt: Warm friend.
apple_id_handle: "+15553334444"
memory_namespace: ns_beta_buddy
voice_model_id: kokoro_af_bella
""",
        encoding="utf-8",
    )
    registry = PersonaRegistry(pdir)
    registry.load_all()
    mem = AgentMemoryStore(backend="obsidian_vault", obsidian_vault_path=tmp_path / "vault2")
    fake_llm = _FakeVisionLLM()
    fake_photon = _FakePhotonClient(_make_png_bytes())
    router = PhotonMessageRouter(
        persona_registry=registry,
        llm_client=fake_llm,  # type: ignore[arg-type]
        memory_store=mem,
        photon_client=fake_photon,  # type: ignore[arg-type]
        health_service=app.state.health_service,
    )

    # Attachment-only message to health_enabled persona logs meal & passes image to LLM
    att_event = {
        "type": "message.received",
        "data": {
            "object": {
                "id": "m-img-1",
                "spaceId": "pho_spc_coach",
                "sentBy": {"address": "+14165550000", "kind": "user"},
                "receivedBy": {"address": "+15551112222", "id": "pho_usr_coach"},
                "content": {
                    "type": "attachment",
                    "id": "spc-att-123",
                    "contentType": "image/png",
                    "filename": "lunch.png",
                },
            }
        },
    }
    res = asyncio.run(router.process_event(att_event, explicit_agent_id="alpha_coach", bubble_delay_ms=0))
    assert res["status"] == "processed"
    assert fake_llm.saw_image is True
    assert any("MEAL PHOTO LOGGED" in line for line in fake_llm.last_memory_context)
    assert app.state.health_service.store.get_today_summary()["totals"]["calories"] == 460

    # Non-health persona STILL sees photo via vision model, without logging food
    fake_llm.saw_image = False
    att_event_2 = {
        "type": "message.received",
        "data": {
            "object": {
                "id": "m-img-2",
                "spaceId": "pho_spc_buddy",
                "sentBy": {"address": "+14165550000", "kind": "user"},
                "receivedBy": {"address": "+15553334444", "id": "pho_usr_buddy"},
                "content": {
                    "type": "attachment",
                    "id": "spc-att-456",
                    "contentType": "image/png",
                    "filename": "outfit.png",
                },
            }
        },
    }
    res2 = asyncio.run(router.process_event(att_event_2, explicit_agent_id="beta_buddy", bubble_delay_ms=0))
    assert res2["status"] == "processed"
    assert fake_llm.saw_image is True


def test_morning_news_show_auth_and_generation(tmp_path: Path) -> None:
    app = _build_app(tmp_path)
    client = TestClient(app)

    assert client.get("/show").status_code == 200
    assert client.get("/api/v1/show/latest").status_code == 401
    assert client.post("/api/v1/show/generate", json={"zodiac_sign": "Capricorn"}).status_code == 401

    setup = client.post(
        "/api/v1/finance/auth/setup", json={"password": "StrongUniquePassword!2027"}
    ).json()
    totp = pyotp.TOTP(setup["totp_secret"])
    client.post("/api/v1/finance/auth/verify-setup", json={"totp_code": totp.now()})

    ep = asyncio.run(
        app.state.news_show_producer.generate_episode(
            zodiac_sign="Capricorn",
            synthesize_audio=False,
            headlines_override={"hope_core": [{"source": "Good News", "title": "Kids plant 500 trees", "summary": "", "link": ""}]},
        )
    )
    assert len(ep["segments"]) == 8
    assert ep["segments"][6]["prop"] == "snorkel_moustache"

    latest = client.get("/api/v1/show/latest")
    assert latest.status_code == 200
    assert latest.json()["episode"]["episode_id"] == ep["episode_id"]
