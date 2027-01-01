"""Tests for Vast.ai Serverless adapter, Twilio SMS fallback, persona save API, and preflight."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from brain.llm_client import LLMClient, VastServerlessTransport
from config import Settings
from main import create_app
from scripts.deploy_check import run_preflight_checks
from .conftest import FakeLLMClient, PERSONAS_DIR


def test_vast_serverless_transport_and_llm_client() -> None:
    recorded: dict[str, Any] = {}

    class FakeEndpoint:
        async def request(self, route: str, body: dict[str, Any], cost: float = 0.0) -> dict[str, Any]:
            recorded["route"] = route
            recorded["body"] = body
            recorded["cost"] = cost
            return {
                "response": {
                    "choices": [
                        {"message": {"content": "Hey there! Checking in from Vast Serverless."}}
                    ]
                }
            }

    class FakeVastSDK:
        async def get_endpoint(self, name: str) -> FakeEndpoint:
            recorded["endpoint_name"] = name
            return FakeEndpoint()

    settings = Settings(
        LLM_PROVIDER="vast_serverless",
        VAST_API_KEY="test-key",
        VAST_ENDPOINT_NAME="visi-llm-serverless",
        VAST_DEFAULT_COST=85.0,
        TEXT_MODEL="Qwen/Qwen2.5-32B-Instruct-AWQ",
    )
    transport = VastServerlessTransport(
        api_key="test-key",
        endpoint_name="visi-llm-serverless",
        default_cost=85.0,
        sdk_client=FakeVastSDK(),
    )
    llm = LLMClient(settings, vast_transport=transport)
    out = asyncio.run(
        llm.chat_completion([{"role": "user", "content": "Hello!"}])
    )
    assert out == "Hey there! Checking in from Vast Serverless."
    assert recorded["endpoint_name"] == "visi-llm-serverless"
    assert recorded["route"] == "/v1/chat/completions"
    assert recorded["cost"] == 85.0
    assert recorded["body"]["input"]["model"] == "Qwen/Qwen2.5-32B-Instruct-AWQ"


def test_vast_serverless_transport_enters_async_context_manager() -> None:
    events: list[str] = []

    class FakeEndpoint:
        async def request(self, route: str, body: dict[str, Any], cost: float = 0.0) -> dict[str, Any]:
            events.append(f"request:{route}:{cost}")
            return {
                "response": {
                    "choices": [{"message": {"content": "Context manager works."}}]
                }
            }

    class FakeAsyncSDK:
        async def __aenter__(self) -> "FakeAsyncSDK":
            events.append("enter")
            return self

        async def __aexit__(self, exc_type, exc, tb) -> None:
            events.append("exit")

        async def get_endpoint(self, name: str) -> FakeEndpoint:
            events.append(f"get_endpoint:{name}")
            return FakeEndpoint()

    transport = VastServerlessTransport(
        api_key="test-key",
        endpoint_name="visi-llm-serverless",
        default_cost=50.0,
        sdk_client=FakeAsyncSDK(),
    )
    out = asyncio.run(
        transport.chat_completion(
            messages=[{"role": "user", "content": "Hi"}],
            model="Qwen/Qwen2.5-32B-Instruct-AWQ",
        )
    )
    assert out == "Context manager works."
    assert events == [
        "enter",
        "get_endpoint:visi-llm-serverless",
        "request:/v1/chat/completions:50.0",
        "exit",
    ]


def test_twilio_sms_webhook_routes_and_returns_twiml(app_client) -> None:
    client, app = app_client
    app.state.llm_client.responses = [
        "[SFX: chime] First law keeps things moving! || Want a quick force problem?"
    ]
    resp = client.post(
        "/webhooks/twilio",
        data={
            "From": "+15550001111",
            "To": "test.tutor@example.local",
            "Body": "Quiz me on Newton's laws",
            "MessageSid": "SM12345",
        },
    )
    assert resp.status_code == 200
    assert "application/xml" in resp.headers["content-type"]
    xml = resp.text
    assert "<Response>" in xml
    assert "<Message>First law keeps things moving!</Message>" in xml
    assert "<Message>Want a quick force problem?</Message>" in xml
    assert "[SFX:" not in xml

    memories = app.state.memory_store.get_recent_memories(
        "ns_test_tutor", user_id="+15550001111"
    )
    assert len(memories) == 1
    assert "Newton" in memories[0].text


def test_save_persona_endpoint_hot_reloads_and_schedules(tmp_path: Path) -> None:
    pdir = tmp_path / "personas"
    pdir.mkdir()
    settings = Settings(
        PERSONAS_DIR=pdir,
        MEM0_BACKEND="sqlite_fallback",
        MEM0_SQLITE_PATH=tmp_path / "mem.db",
        SCHEDULER_ENABLED=False,
    )
    app = create_app(settings=settings, llm_client=FakeLLMClient())
    with TestClient(app) as client:
        payload = {
            "agent_id": "study_pal",
            "display_name": "Study Pal",
            "system_prompt": "Friendly study buddy.",
            "apple_id_handle": "studypal@example.local",
            "memory_namespace": "ns_study_pal",
            "voice_model_id": "kokoro_af_bella",
            "proactive_schedule_cron": "0 18 * * *",
            "available_sfx_tags": ["chime"],
        }
        res = client.post("/api/v1/personas/save", json=payload)
        assert res.status_code == 200
        body = res.json()
        assert body["status"] == "saved"
        assert "proactive_study_pal" in body["scheduled_jobs"]
        assert (pdir / "study_pal.yaml").is_file()

        listed = client.get("/api/lab/personas").json()["personas"]
        assert [p["agent_id"] for p in listed] == ["study_pal"]


def test_deploy_preflight_check() -> None:
    missing_vast = Settings(
        PERSONAS_DIR=PERSONAS_DIR,
        LLM_PROVIDER="vast_serverless",
        VAST_API_KEY="",
        OPENBUBBLES_SERVER_URL="http://localhost:1234",
    )
    report_missing = run_preflight_checks(missing_vast)
    assert report_missing["ready"] is False
    assert any("VAST_API_KEY" in w for w in report_missing["warnings"])

    configured = Settings(
        PERSONAS_DIR=PERSONAS_DIR,
        LLM_PROVIDER="vast_serverless",
        VAST_API_KEY="vast-secret-token",
        VAST_ENDPOINT_NAME="visi-llm-serverless",
        TWILIO_ACCOUNT_SID="AC123",
        TWILIO_AUTH_TOKEN="tok",
        TWILIO_FROM_NUMBER="+15551234567",
    )
    report_ok = run_preflight_checks(configured)
    assert report_ok["ready"] is True
    assert report_ok["checks"]["llm_ready"] is True
    assert report_ok["checks"]["twilio_configured"] is True


def test_llm_client_venice_parameters_think_strip_and_empty_retry() -> None:
    from types import SimpleNamespace
    from core.persona_loader import PersonaRegistry

    calls: list[dict[str, Any]] = []
    replies = ["", "<think>hidden reasoning</think>Hey there! || Missed you."]

    class FakeCompletions:
        async def create(self, **kwargs: Any) -> Any:
            calls.append(kwargs)
            content = replies.pop(0)
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        finish_reason="stop",
                        message=SimpleNamespace(
                            content=content,
                            reasoning_content=None,
                            refusal=None,
                        ),
                    )
                ],
                usage=SimpleNamespace(prompt_tokens=100, completion_tokens=12),
            )

    fake_openai = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
    settings = Settings(
        LLM_PROVIDER="openai_compat",
        LLM_BASE_URL="https://api.venice.ai/api/v1",
        LLM_API_KEY="test-venice-key",
        TEXT_MODEL="deepseek-v4-1-flash-uncensored",
    )
    reg = PersonaRegistry(PERSONAS_DIR)
    reg.load_all()
    persona = reg.require("test_tutor")
    history = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"msg {i}"} for i in range(10)]

    llm = LLMClient(settings, client=fake_openai)  # type: ignore[arg-type]
    result = asyncio.run(llm.generate_reply(persona, "Hey!", history=history))

    assert len(calls) == 2
    for c in calls:
        assert c["extra_body"]["venice_parameters"] == {
            "include_venice_system_prompt": False,
            "disable_thinking": True,
            "strip_thinking_response": True,
        }
    # Retry trims history to at most 6 turns (+ system + current user = 8)
    assert len(calls[1]["messages"]) == 8
    assert result["raw_text"] == "Hey there! || Missed you."
    assert result["bubbles"] == ["Hey there!", "Missed you."]
