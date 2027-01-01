"""Tests for in-chat iMessage training commands and automatic passive learning."""

from __future__ import annotations

import base64
import json
import time
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from config import Settings
from gateway.photon_bridge import sign_standard_webhook
from main import create_app
from .conftest import FakeLLMClient, PERSONAS_DIR


class _CapturePhoton:
    def __init__(self) -> None:
        self.sent: list[dict[str, Any]] = []

    async def send_multi_bubble(
        self,
        space_id: str,
        bubbles: list[str],
        sender_id: str | None = None,
        delay_ms: int = 0,
    ) -> list[dict[str, Any]]:
        self.sent.append({"space_id": space_id, "bubbles": list(bubbles), "sender_id": sender_id})
        return [{"ok": True}]


def _post_signed(client: TestClient, secret: str, event_id: str, text: str, path: str = "/webhooks/photon", space_id: str = "pho_spc_t01", sender_id: str = "pho_usr_a01", handle: str = "+15550100001") -> Any:
    evt = {
        "id": event_id,
        "apiVersion": "2026-07-01",
        "type": "message.received",
        "data": {
            "object": {
                "id": f"msg_{event_id}",
                "platform": "imessage",
                "status": "received",
                "content": {"type": "text", "text": text, "format": "plain"},
                "space": {"id": space_id, "kind": "direct"},
                "sentBy": {"id": "pho_usr_h01", "handle": "+15550000543", "kind": "human"},
                "receivedBy": {"id": sender_id, "handle": handle, "kind": "agent"},
            }
        },
    }
    raw = json.dumps(evt)
    ts = str(int(time.time()))
    sig = sign_standard_webhook(raw, f"wh_{event_id}", ts, secret)
    return client.post(
        path,
        content=raw.encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "webhook-id": f"wh_{event_id}",
            "webhook-timestamp": ts,
            "webhook-signature": sig,
        },
    )


def test_train_remember_ooc_and_undo_commands_via_photon(tmp_path: Path) -> None:
    secret = "whsec_" + base64.b64encode(b"trainer-test-signing-key-32bytes").decode("ascii")
    settings = Settings(
        PERSONAS_DIR=PERSONAS_DIR,
        MEM0_BACKEND="obsidian_vault",
        OBSIDIAN_VAULT_PATH=tmp_path / "train_vault",
        SCHEDULER_ENABLED=False,
        DEFAULT_TYPING_DELAY_MS=0,
        PASSIVE_LEARNING_INTERVAL=0,
        PHOTON_WEBHOOK_SECRET=secret,
        PHOTON_API_KEY="pho_test_key",
        PHOTON_PROJECT_ID="pho_prj_test",
    )
    fake_llm = FakeLLMClient(responses=["got it, keeping it chill."])
    fake_photon = _CapturePhoton()
    app = create_app(settings=settings, llm_client=fake_llm, photon_client=fake_photon)

    with TestClient(app) as client:
        # /train activates starter Personality.md in append mode
        r1 = _post_signed(client, secret, "evt_tr_1", "/train Always text in lowercase and keep replies under 2 sentences", path="/webhooks/photon?sync=true")
        assert r1.status_code == 200
        assert r1.json()["status"] == "trained"
        p_note = app.state.obsidian_vault.read_note("ns_test_tutor", "Personality.md")
        assert p_note["frontmatter"]["active"] is True
        assert p_note["frontmatter"]["mode"] == "append"
        assert "Always text in lowercase" in p_note["content"]

        # (OOC: ...) appends another rule cleanly
        r2 = _post_signed(client, secret, "evt_tr_2", "(OOC: Avoid using exclamation marks)", path="/webhooks/photon?sync=true")
        assert r2.status_code == 200
        assert r2.json()["status"] == "trained"
        assert "Avoid using exclamation marks" in app.state.obsidian_vault.read_note("ns_test_tutor", "Personality.md")["content"]

        # /remember pins fact to Profile.md
        r3 = _post_signed(client, secret, "evt_tr_3", "/remember Favorite drink is iced matcha", path="/webhooks/photon?sync=true")
        assert r3.status_code == 200
        assert r3.json()["status"] == "trained"
        assert "iced matcha" in app.state.obsidian_vault.read_note("ns_test_tutor", "Profile.md")["content"]

        # Normal message receives learned rules in system_prompt
        r4 = _post_signed(client, secret, "evt_tr_4", "hey whats up", path="/webhooks/photon?sync=true")
        assert r4.status_code == 200
        assert "Always text in lowercase" in fake_llm.calls[0]["system_prompt"]
        assert "Avoid using exclamation marks" in fake_llm.calls[0]["system_prompt"]

        # /undo-train removes only the last learned rule
        r5 = _post_signed(client, secret, "evt_tr_5", "/undo-train", path="/webhooks/photon?sync=true")
        assert r5.status_code == 200
        assert "Avoid using exclamation marks" in r5.json()["bubbles"][0]
        p_after = app.state.obsidian_vault.read_note("ns_test_tutor", "Personality.md")["content"]
        assert "Always text in lowercase" in p_after
        assert "Avoid using exclamation marks" not in p_after

        # Active mode: replace preserves mode: replace when /train appends
        app.state.obsidian_vault.write_note(
            "ns_test_tutor",
            "Personality.md",
            "---\ntitle: Personality\nactive: true\nmode: replace\n---\n\nCustom base voice.\n",
        )
        r6 = _post_signed(client, secret, "evt_tr_6", "/train Keep replies witty", path="/webhooks/photon?sync=true")
        assert r6.status_code == 200
        p_rep = app.state.obsidian_vault.read_note("ns_test_tutor", "Personality.md")
        assert p_rep["frontmatter"]["mode"] == "replace"
        assert "Custom base voice." in p_rep["content"]
        assert "Keep replies witty" in p_rep["content"]


def test_passive_learning_consolidates_after_interval(tmp_path: Path) -> None:
    secret = "whsec_" + base64.b64encode(b"passive-test-signing-key-32bytes").decode("ascii")
    extra_dir = tmp_path / "extra_personas"
    settings = Settings(
        PERSONAS_DIR=PERSONAS_DIR,
        EXTRA_PERSONAS_DIR=extra_dir,
        MEM0_BACKEND="obsidian_vault",
        OBSIDIAN_VAULT_PATH=tmp_path / "passive_vault",
        SCHEDULER_ENABLED=False,
        DEFAULT_TYPING_DELAY_MS=0,
        PASSIVE_LEARNING_INTERVAL=2,
        PHOTON_WEBHOOK_SECRET=secret,
        PHOTON_API_KEY="pho_test_key",
        PHOTON_PROJECT_ID="pho_prj_test",
    )

    class _PassiveFakeLLM(FakeLLMClient):
        async def chat_completion(self, messages, model=None, temperature=0.7, max_tokens=1024, response_format=None):
            return json.dumps(
                {
                    "new_facts": ["User prefers late-night jazz playlists"],
                    "style_preferences": ["Use shorter cozy sentences at night"],
                    "topic_note": {
                        "title": "Music Taste",
                        "summary": "User enjoys relaxing to late-night jazz playlists while winding down.",
                    },
                }
            )

    fake_llm = _PassiveFakeLLM(responses=["Sounds cozy!", "Jazz hits different at night."])
    fake_photon = _CapturePhoton()
    app = create_app(settings=settings, llm_client=fake_llm, photon_client=fake_photon)

    with TestClient(app) as client:
        client.post(
            "/api/v1/personas/save",
            json={
                "agent_id": "other_agent",
                "display_name": "Other Agent",
                "system_prompt": "Independent persona.",
                "apple_id_handle": "+16285559999",
                "memory_namespace": "ns_other_agent",
                "voice_model_id": "kokoro_af_bella",
            },
        )
        p1 = _post_signed(client, secret, "evt_p1", "I love late-night jazz", path="/webhooks/photon/test_tutor?sync=true")
        p2 = _post_signed(client, secret, "evt_p2", "Keep it cozy and short at night", path="/webhooks/photon/test_tutor?sync=true")
        assert p1.json()["status"] == "processed"
        assert p2.json()["status"] == "processed"

        profile = app.state.obsidian_vault.read_note("ns_test_tutor", "Profile.md")["content"]
        personality = app.state.obsidian_vault.read_note("ns_test_tutor", "Personality.md")["content"]
        topic = app.state.obsidian_vault.read_note("ns_test_tutor", "Topics/Music-Taste.md")
        assert "late-night jazz playlists" in profile
        assert "shorter cozy sentences at night" in personality
        assert "Profile" in topic["links"]

        # Strict isolation: nothing leaked into ns_other_agent
        other_profile = app.state.obsidian_vault.read_note("ns_other_agent", "Profile.md")["content"]
        assert "jazz" not in other_profile.lower()
