"""Tests for Photon managed iMessage webhook bridge and Standard Webhooks verification."""

from __future__ import annotations

import asyncio
import base64
import json
import time
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
import httpx

from config import Settings
from gateway.photon_bridge import PhotonClient, sign_standard_webhook, verify_standard_webhook
from main import create_app
from scripts.deploy_check import run_preflight_checks
from .conftest import FakeLLMClient, PERSONAS_DIR


class FakePhotonClient:
    def __init__(self) -> None:
        self.sent: list[dict[str, Any]] = []

    async def send_multi_bubble(
        self,
        space_id: str,
        bubbles: list[str],
        sender_id: str | None = None,
        delay_ms: int = 0,
    ) -> list[dict[str, Any]]:
        record = {"space_id": space_id, "bubbles": list(bubbles), "sender_id": sender_id}
        self.sent.append(record)
        return [{"ok": True, "text": b} for b in bubbles]


def _make_whsec() -> str:
    return "whsec_" + base64.b64encode(b"photon-test-signing-key-32-bytes").decode("ascii")


def test_standard_webhook_signature_verification() -> None:
    secret = _make_whsec()
    body = '{"type":"message.received","id":"evt_1"}'
    now_ts = str(int(time.time()))
    sig = sign_standard_webhook(body, "msg_1", now_ts, secret)

    assert verify_standard_webhook(body, "msg_1", now_ts, sig, secret) is True
    assert verify_standard_webhook(body + " ", "msg_1", now_ts, sig, secret) is False
    assert verify_standard_webhook(body, "msg_1", now_ts, sig, "whsec_d3JvbmdrZXk=") is False

    old_ts = str(int(time.time()) - 900)
    old_sig = sign_standard_webhook(body, "msg_1", old_ts, secret)
    assert verify_standard_webhook(body, "msg_1", old_ts, old_sig, secret, tolerance_seconds=300) is False


def test_photon_webhook_end_to_end_signed_and_unsigned(tmp_path: Path) -> None:
    secret = _make_whsec()
    settings = Settings(
        PERSONAS_DIR=PERSONAS_DIR,
        MEM0_BACKEND="sqlite_fallback",
        MEM0_SQLITE_PATH=tmp_path / "photon.db",
        SCHEDULER_ENABLED=False,
        DEFAULT_TYPING_DELAY_MS=0,
        PHOTON_WEBHOOK_SECRET=secret,
        PHOTON_API_KEY="pho_test_key",
        PHOTON_PROJECT_ID="pho_prj_test",
    )
    fake_llm = FakeLLMClient(
        responses=["[SFX: chime] Got your blue bubble! || Ready to help."]
    )
    fake_photon = FakePhotonClient()
    app = create_app(settings=settings, llm_client=fake_llm, photon_client=fake_photon)

    with TestClient(app) as client:
        event = {
            "id": "evt_01",
            "type": "message.received",
            "apiVersion": "2026-07-01",
            "data": {
                "object": {
                    "id": "msg_01",
                    "platform": "imessage",
                    "status": "received",
                    "spaceId": "pho_spc_01TESTSPACE",
                    "sender": {"address": "+15551234567"},
                    "recipient": {"address": "test.tutor@example.local"},
                    "content": {"type": "text", "text": "Help me review derivatives"},
                }
            },
        }
        raw = json.dumps(event)
        ts = str(int(time.time()))
        sig = sign_standard_webhook(raw, "wh_01", ts, secret)

        # Valid signed inbound message (returns immediate 200 accepted; background task completes)
        ok = client.post(
            "/webhooks/photon",
            content=raw.encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "webhook-id": "wh_01",
                "webhook-timestamp": ts,
                "webhook-signature": sig,
            },
        )
        assert ok.status_code == 200
        body = ok.json()
        assert body["status"] == "accepted"
        assert body["event_id"] == "evt_01"
        assert body["space_id"] == "pho_spc_01TESTSPACE"
        assert fake_photon.sent == [
            {
                "space_id": "pho_spc_01TESTSPACE",
                "bubbles": ["Got your blue bubble!", "Ready to help."],
                "sender_id": None,
            }
        ]
        mems = app.state.memory_store.get_recent_memories(
            "ns_test_tutor", user_id="+15551234567"
        )
        assert len(mems) == 1
        assert "derivatives" in mems[0].text

        # Synchronous mode with fresh event ID returns processed payload directly
        sync_event = json.loads(raw)
        sync_event["id"] = "evt_01_sync"
        sync_raw = json.dumps(sync_event)
        sync_sig = sign_standard_webhook(sync_raw, "wh_01_sync", ts, secret)
        sync_resp = client.post(
            "/webhooks/photon?sync=true",
            content=sync_raw.encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "webhook-id": "wh_01_sync",
                "webhook-timestamp": ts,
                "webhook-signature": sync_sig,
            },
        )
        assert sync_resp.status_code == 200
        sync_body = sync_resp.json()
        assert sync_body["status"] == "processed"
        assert sync_body["agent_id"] == "test_tutor"
        assert sync_body["space_id"] == "pho_spc_01TESTSPACE"
        assert len(fake_photon.sent) == 2

        # Bad signature rejected with 401
        bad = client.post(
            "/webhooks/photon",
            content=raw.encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "webhook-id": "wh_01",
                "webhook-timestamp": ts,
                "webhook-signature": "v1,aW52YWxpZA==",
            },
        )
        assert bad.status_code == 401

        # Delivery status event ignored cleanly
        status_event = {
            "id": "evt_02",
            "type": "message.delivered",
            "data": {"object": {"id": "msg_01", "status": "delivered", "spaceId": "pho_spc_01TESTSPACE"}},
        }
        s_raw = json.dumps(status_event)
        s_sig = sign_standard_webhook(s_raw, "wh_02", ts, secret)
        ignored = client.post(
            "/webhooks/photon",
            content=s_raw.encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "webhook-id": "wh_02",
                "webhook-timestamp": ts,
                "webhook-signature": s_sig,
            },
        )
        assert ignored.status_code == 200
        assert ignored.json()["status"] == "ignored"
        assert len(fake_photon.sent) == 2


def test_photon_2026_07_01_live_envelope_and_deduplication(tmp_path: Path) -> None:
    secret = _make_whsec()
    settings = Settings(
        PERSONAS_DIR=PERSONAS_DIR,
        MEM0_BACKEND="sqlite_fallback",
        MEM0_SQLITE_PATH=tmp_path / "photon_live.db",
        SCHEDULER_ENABLED=False,
        DEFAULT_TYPING_DELAY_MS=0,
        PHOTON_WEBHOOK_SECRET=secret,
        PHOTON_API_KEY="pho_test_key",
        PHOTON_PROJECT_ID="pho_prj_test",
    )
    fake_llm = FakeLLMClient(responses=["Hey! Live envelope received."])
    fake_photon = FakePhotonClient()
    app = create_app(settings=settings, llm_client=fake_llm, photon_client=fake_photon)

    with TestClient(app) as client:
        ts = str(int(time.time()))
        live_event = {
            "id": "pho_evt_live_01",
            "apiVersion": "2026-07-01",
            "type": "message.received",
            "source": "imessage.photon",
            "timestamp": "2026-12-25T11:47:20.932Z",
            "data": {
                "projectId": "pho_prj_test",
                "object": {
                    "id": "pho_msg_live_01",
                    "platform": "imessage",
                    "status": "received",
                    "content": {"type": "text", "text": "Hi ", "format": "plain"},
                    "space": {"id": "pho_spc_2ykjtf2406hqd87pv5ndwx6ffc", "kind": "direct"},
                    "sentBy": {
                        "id": "pho_usr_5bft991t6wgssvrxs19rnhnf6m",
                        "handle": "+15550000543",
                        "kind": "human",
                    },
                    "receivedBy": {
                        "id": "pho_usr_5jtj1bhp0qghvagqb0j79q7nha",
                        "handle": "+15550100001",
                        "kind": "agent",
                    },
                },
            },
        }
        raw = json.dumps(live_event)
        sig = sign_standard_webhook(raw, "wh_live_01", ts, secret)
        headers = {
            "Content-Type": "application/json",
            "webhook-id": "wh_live_01",
            "webhook-timestamp": ts,
            "webhook-signature": sig,
        }

        first = client.post("/webhooks/photon", content=raw.encode("utf-8"), headers=headers)
        assert first.status_code == 200
        assert first.json()["status"] == "accepted"
        assert fake_photon.sent == [
            {
                "space_id": "pho_spc_2ykjtf2406hqd87pv5ndwx6ffc",
                "bubbles": ["Hey! Live envelope received."],
                "sender_id": "pho_usr_5jtj1bhp0qghvagqb0j79q7nha",
            }
        ]

        # Duplicate event ID must be ignored without sending a second reply
        dup = client.post("/webhooks/photon", content=raw.encode("utf-8"), headers=headers)
        assert dup.status_code == 200
        assert dup.json() == {"status": "duplicate", "event_id": "pho_evt_live_01"}
        assert len(fake_photon.sent) == 1

        # Agent echo (sentBy.kind == "agent") must be ignored
        echo_event = json.loads(raw)
        echo_event["id"] = "pho_evt_echo_02"
        echo_event["data"]["object"]["sentBy"]["kind"] = "agent"
        echo_raw = json.dumps(echo_event)
        echo_sig = sign_standard_webhook(echo_raw, "wh_echo_02", ts, secret)
        echo = client.post(
            "/webhooks/photon",
            content=echo_raw.encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "webhook-id": "wh_echo_02",
                "webhook-timestamp": ts,
                "webhook-signature": echo_sig,
            },
        )
        assert echo.status_code == 200
        assert echo.json()["status"] == "ignored"
        assert len(fake_photon.sent) == 1


def test_photon_client_send_text_includes_plain_format_and_sender(monkeypatch) -> None:
    captured: dict[str, Any] = {}
    orig_async_client = httpx.AsyncClient

    def _client_factory(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
        def _handler(request: httpx.Request) -> httpx.Response:
            captured["url"] = str(request.url)
            captured["json"] = json.loads(request.content.decode("utf-8"))
            captured["auth"] = request.headers.get("Authorization")
            return httpx.Response(200, json={"id": "pho_msg_out"})

        kwargs["transport"] = httpx.MockTransport(_handler)
        return orig_async_client(*args, **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", _client_factory)
    client = PhotonClient(
        api_base_url="https://api.photon.codes",
        api_key="pho_test_key",
        project_id="pho_prj_test",
    )
    res = asyncio.run(client.send_text("pho_spc_123", "Hello", sender_id="pho_usr_456"))
    assert res == {"id": "pho_msg_out"}
    assert captured["url"] == "https://api.photon.codes/v1/projects/pho_prj_test/messages"
    assert captured["auth"] == "Bearer pho_test_key"
    assert captured["json"] == {
        "spaceId": "pho_spc_123",
        "senderId": "pho_usr_456",
        "content": {"type": "text", "text": "Hello", "format": "plain"},
    }


def test_proactive_checkin_routes_via_photon_default_space(tmp_path: Path) -> None:
    settings = Settings(
        PERSONAS_DIR=PERSONAS_DIR,
        MEM0_BACKEND="sqlite_fallback",
        MEM0_SQLITE_PATH=tmp_path / "proactive.db",
        SCHEDULER_ENABLED=False,
        DEFAULT_TYPING_DELAY_MS=0,
        PHOTON_API_KEY="pho_test_key",
        PHOTON_PROJECT_ID="pho_prj_test",
        PHOTON_DEFAULT_SPACE_ID="pho_spc_01PROACTIVE",
        PHOTON_DEFAULT_SENDER_ID="pho_usr_01AGENT",
    )
    fake_llm = FakeLLMClient(responses=["Quick check-in from Photon!"])
    fake_photon = FakePhotonClient()
    app = create_app(settings=settings, llm_client=fake_llm, photon_client=fake_photon)

    with TestClient(app) as client:
        res = client.post("/api/v1/scheduler/trigger/test_tutor", json={})
        assert res.status_code == 200
        body = res.json()
        assert body["dispatched"] is True
        assert body["chat_guid"] == "pho_spc_01PROACTIVE"
        assert fake_photon.sent == [
            {
                "space_id": "pho_spc_01PROACTIVE",
                "bubbles": ["Quick check-in from Photon!"],
                "sender_id": "pho_usr_01AGENT",
            }
        ]


def test_deploy_check_recognizes_photon() -> None:
    settings = Settings(
        PERSONAS_DIR=PERSONAS_DIR,
        LLM_PROVIDER="vast_serverless",
        VAST_API_KEY="vast-secret-token",
        VAST_ENDPOINT_NAME="visi-llm-serverless",
        PHOTON_API_KEY="pho_key",
        PHOTON_PROJECT_ID="pho_prj_123",
        OPENBUBBLES_SERVER_URL="http://localhost:1234",
    )
    report = run_preflight_checks(settings)
    assert report["ready"] is True
    assert report["checks"]["photon_configured"] is True


def test_multi_persona_separate_photon_projects_and_numbers(tmp_path: Path) -> None:
    primary_secret = _make_whsec()
    second_secret = "whsec_" + base64.b64encode(b"second-persona-webhook-key-32byt").decode("ascii")
    extra_dir = tmp_path / "extra_personas"
    clients_cfg = json.dumps(
        {
            "friend_two": {
                "project_id": "pho_prj_SECOND",
                "api_key": "pho_key_second",
                "webhook_secret": second_secret,
                "space_id": "pho_spc_SECOND",
                "sender_id": "pho_usr_SECOND",
            }
        }
    )
    settings = Settings(
        PERSONAS_DIR=PERSONAS_DIR,
        EXTRA_PERSONAS_DIR=extra_dir,
        MEM0_BACKEND="obsidian_vault",
        OBSIDIAN_VAULT_PATH=tmp_path / "multi_vault",
        SCHEDULER_ENABLED=False,
        DEFAULT_TYPING_DELAY_MS=0,
        PHOTON_WEBHOOK_SECRET=primary_secret,
        PHOTON_API_KEY="pho_key_primary",
        PHOTON_PROJECT_ID="pho_prj_PRIMARY",
        PHOTON_DEFAULT_SPACE_ID="pho_spc_PRIMARY",
        PHOTON_DEFAULT_SENDER_ID="pho_usr_PRIMARY",
        PHOTON_CLIENTS_JSON=clients_cfg,
    )
    primary_photon = FakePhotonClient()
    second_photon = FakePhotonClient()
    fake_llm = FakeLLMClient(
        responses=[
            "Hello from friend two!",
            "Hello from primary!",
            "Proactive ping from friend two!",
        ]
    )
    app = create_app(settings=settings, llm_client=fake_llm, photon_client=primary_photon)
    app.state.photon_router.agent_clients["friend_two"]["client"] = second_photon

    with TestClient(app) as client:
        saved = client.post(
            "/api/v1/personas/save",
            json={
                "agent_id": "friend_two",
                "display_name": "Friend Two",
                "system_prompt": "You are Friend Two, upbeat and curious.",
                "apple_id_handle": "+16285550002",
                "memory_namespace": "ns_friend_two",
                "voice_model_id": "kokoro_af_bella",
                "proactive_schedule_cron": "0 20 * * *",
            },
        )
        assert saved.status_code == 200
        assert saved.json()["webhook_path"] == "/webhooks/photon/friend_two"
        assert (extra_dir / "friend_two.yaml").is_file()
        assert (tmp_path / "multi_vault" / "ns_friend_two" / "Personality.md").is_file()

        ts = str(int(time.time()))
        evt_two = {
            "id": "evt_two_01",
            "apiVersion": "2026-07-01",
            "type": "message.received",
            "data": {
                "projectId": "pho_prj_SECOND",
                "object": {
                    "id": "msg_two_01",
                    "platform": "imessage",
                    "status": "received",
                    "content": {"type": "text", "text": "Hey friend two!", "format": "plain"},
                    "space": {"id": "pho_spc_SECOND", "kind": "direct"},
                    "sentBy": {"id": "pho_usr_human", "handle": "+15550000543", "kind": "human"},
                    "receivedBy": {"id": "pho_usr_SECOND", "handle": "+16285550002", "kind": "agent"},
                },
            },
        }
        raw_two = json.dumps(evt_two)
        sig_two = sign_standard_webhook(raw_two, "wh_two_01", ts, second_secret)
        # Wrong secret rejected
        bad = client.post(
            "/webhooks/photon/friend_two",
            content=raw_two.encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "webhook-id": "wh_two_01",
                "webhook-timestamp": ts,
                "webhook-signature": sign_standard_webhook(raw_two, "wh_two_01", ts, primary_secret),
            },
        )
        assert bad.status_code == 401

        ok_two = client.post(
            "/webhooks/photon/friend_two",
            content=raw_two.encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "webhook-id": "wh_two_01",
                "webhook-timestamp": ts,
                "webhook-signature": sig_two,
            },
        )
        assert ok_two.status_code == 200
        assert ok_two.json()["status"] == "accepted"
        assert len(second_photon.sent) == 1
        assert second_photon.sent[0]["space_id"] == "pho_spc_SECOND"
        assert second_photon.sent[0]["sender_id"] == "pho_usr_SECOND"
        assert primary_photon.sent == []

        # Primary webhook still routes cleanly to test_tutor even with 2 personas loaded
        evt_one = {
            "id": "evt_one_01",
            "apiVersion": "2026-07-01",
            "type": "message.received",
            "data": {
                "projectId": "pho_prj_PRIMARY",
                "object": {
                    "id": "msg_one_01",
                    "platform": "imessage",
                    "status": "received",
                    "content": {"type": "text", "text": "Hey primary!", "format": "plain"},
                    "space": {"id": "pho_spc_PRIMARY", "kind": "direct"},
                    "sentBy": {"id": "pho_usr_human", "handle": "+15550000543", "kind": "human"},
                    "receivedBy": {"id": "pho_usr_PRIMARY", "handle": "+15550100001", "kind": "agent"},
                },
            },
        }
        raw_one = json.dumps(evt_one)
        sig_one = sign_standard_webhook(raw_one, "wh_one_01", ts, primary_secret)
        ok_one = client.post(
            "/webhooks/photon",
            content=raw_one.encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "webhook-id": "wh_one_01",
                "webhook-timestamp": ts,
                "webhook-signature": sig_one,
            },
        )
        assert ok_one.status_code == 200
        assert ok_one.json()["status"] == "accepted"
        assert len(primary_photon.sent) == 1
        assert primary_photon.sent[0]["space_id"] == "pho_spc_PRIMARY"

        # Proactive check-in for friend_two uses ONLY friend_two's space and client
        trig = client.post("/api/v1/scheduler/trigger/friend_two", json={})
        assert trig.status_code == 200
        assert trig.json()["chat_guid"] == "pho_spc_SECOND"
        assert trig.json()["dispatched"] is True
        assert len(second_photon.sent) == 2
        assert len(primary_photon.sent) == 1

        # Isolated Obsidian memory
        assert any("Hey friend two!" in r.text for r in app.state.memory_store.get_recent_memories("ns_friend_two", user_id="+15550000543"))
        assert not any("Hey friend two!" in r.text for r in app.state.memory_store.get_recent_memories("ns_test_tutor", user_id="+15550000543"))

        # /hub exposes New Persona creator
        hub = client.get("/hub")
        assert hub.status_code == 200
        assert "Create New Persona" in hub.text


def test_photon_empty_reply_does_not_corrupt_memory(tmp_path: Path) -> None:
    secret = _make_whsec()
    settings = Settings(
        PERSONAS_DIR=PERSONAS_DIR,
        MEM0_BACKEND="obsidian_vault",
        OBSIDIAN_VAULT_PATH=tmp_path / "empty_vault",
        SCHEDULER_ENABLED=False,
        DEFAULT_TYPING_DELAY_MS=0,
        PHOTON_WEBHOOK_SECRET=secret,
        PHOTON_API_KEY="pho_test_key",
        PHOTON_PROJECT_ID="pho_prj_test",
    )

    class EmptyLLM(FakeLLMClient):
        async def generate_reply(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
            return {"raw_text": "", "bubbles": []}

    fake_photon = FakePhotonClient()
    app = create_app(settings=settings, llm_client=EmptyLLM(), photon_client=fake_photon)
    with TestClient(app) as client:
        evt = {
            "id": "evt_empty_01",
            "apiVersion": "2026-07-01",
            "type": "message.received",
            "data": {
                "object": {
                    "id": "msg_empty_01",
                    "platform": "imessage",
                    "status": "received",
                    "content": {"type": "text", "text": "Hello?", "format": "plain"},
                    "space": {"id": "pho_spc_empty01", "kind": "direct"},
                    "sentBy": {"id": "pho_usr_h01", "handle": "+15550000543", "kind": "human"},
                    "receivedBy": {"id": "pho_usr_a01", "handle": "+15550100001", "kind": "agent"},
                }
            },
        }
        raw = json.dumps(evt)
        ts = str(int(time.time()))
        sig = sign_standard_webhook(raw, "wh_empty_01", ts, secret)
        res = client.post(
            "/webhooks/photon?sync=true",
            content=raw.encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "webhook-id": "wh_empty_01",
                "webhook-timestamp": ts,
                "webhook-signature": sig,
            },
        )
        assert res.status_code == 200
        assert res.json()["status"] == "empty_reply"
        assert fake_photon.sent == []
        assert app.state.memory_store.get_recent_conversation_turns("ns_test_tutor", user_id="+15550000543") == []
