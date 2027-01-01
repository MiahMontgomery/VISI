"""Shared fixtures and lightweight fakes for offline unit & API testing."""

from __future__ import annotations

import io
import json
import wave
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from audio.mixer import SpatialAudioMixer
from brain.llm_client import chunk_into_bubbles
from config import Settings
from core.persona_loader import PersonaConfig, PersonaRegistry
from main import create_app
from memory.mem0_client import AgentMemoryStore

REPO_ROOT = Path(__file__).resolve().parent.parent
PERSONAS_DIR = REPO_ROOT / "personas"
AUDIO_ASSETS_DIR = REPO_ROOT / "assets" / "audio"


def make_test_png_bytes(width: int = 240, height: int = 120) -> bytes:
    """Create a valid non-trivial PNG image simulating handwritten math work."""
    img = Image.new("RGB", (width, height), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.line([(20, 40), (140, 40)], fill=(15, 23, 42), width=3)
    draw.text((25, 20), "2x + 4 = 10", fill=(15, 23, 42))
    draw.text((25, 60), "x = 3", fill=(29, 78, 216))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def make_sine_wav_bytes(
    duration_s: float = 0.25, freq_hz: float = 440.0, sample_rate: int = 24000
) -> bytes:
    t = np.linspace(0, duration_s, int(sample_rate * duration_s), endpoint=False)
    samples = 0.4 * np.sin(2 * np.pi * freq_hz * t)
    pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


class FakeLLMClient:
    """Deterministic async mock matching the `LLMClient` interface."""

    def __init__(self, responses: list[str] | None = None) -> None:
        self.responses = list(responses or [])
        self.calls: list[dict[str, Any]] = []
        self.vision_calls: list[dict[str, Any]] = []
        self.text_model = "fake-text-model"
        self.vision_model = "fake-vision-model"

    def _next(self, default: str) -> str:
        return self.responses.pop(0) if self.responses else default

    async def chat_completion(
        self,
        messages: list[dict[str, Any]],
        model: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 1024,
        response_format: dict[str, Any] | None = None,
    ) -> str:
        self.calls.append({"messages": messages, "model": model or self.text_model})
        return self._next('{"move": "4", "reasoning": "Center square", "commentary": "Taking center!"}')

    async def generate_reply(
        self,
        persona: PersonaConfig,
        user_message: str,
        memory_context: Sequence[str] | None = None,
        history: Sequence[dict[str, str]] | None = None,
        multi_bubble: bool = True,
        max_bubble_chars: int = 280,
        temperature: float = 0.7,
    ) -> dict[str, Any]:
        self.calls.append(
            {
                "persona": persona.agent_id,
                "system_prompt": persona.render_system_prompt(),
                "user_message": user_message,
                "memory_context": list(memory_context or []),
                "history": list(history or []),
            }
        )
        raw = self._next(
            f"[SFX: chime] Hi from {persona.display_name}! || Let's solve that step by step."
        )
        bubbles = chunk_into_bubbles(raw, max_chars=max_bubble_chars) if multi_bubble else [raw]
        return {"raw_text": raw, "bubbles": bubbles}

    async def grade_handwriting(
        self,
        persona: PersonaConfig,
        image_bytes: bytes,
        subject_hint: str = "",
        student_note: str = "",
        simulator_context: str = "",
        mime_type: str = "image/png",
    ) -> dict[str, Any]:
        self.vision_calls.append(
            {
                "agent_id": persona.agent_id,
                "system_prompt": persona.render_system_prompt(),
                "image_size": len(image_bytes),
                "mime_type": mime_type,
                "subject": subject_hint,
                "student_note": student_note,
                "simulator_context": simulator_context,
            }
        )
        return {
            "summary": "Clean algebra work — you isolated x correctly.",
            "final_verdict": "correct",
            "steps": [
                {
                    "step": 1,
                    "work_observed": "2x + 4 = 10",
                    "status": "correct",
                    "feedback": "Problem setup matches cleanly.",
                },
                {
                    "step": 2,
                    "work_observed": "x = 3",
                    "status": "correct",
                    "feedback": "Subtracting 4 and dividing by 2 gives 3.",
                },
            ],
            "next_hint": "Try checking by plugging x = 3 back into the original equation.",
            "raw_feedback": json.dumps({"final_verdict": "correct"}),
        }


class FakeOpenBubblesClient:
    def __init__(self) -> None:
        self.sent_bubbles: list[dict[str, Any]] = []
        self.sent_games: list[dict[str, Any]] = []

    async def send_multi_bubble(
        self,
        chat_guid: str,
        bubbles: list[str],
        delay_ms: int = 0,
    ) -> list[dict[str, Any]]:
        record = {"chat_guid": chat_guid, "bubbles": list(bubbles), "delay_ms": delay_ms}
        self.sent_bubbles.append(record)
        return [{"status": 200, "message": b} for b in bubbles]

    async def send_game_payload(
        self,
        chat_guid: str,
        game_payload: dict[str, Any],
        caption: str = "",
    ) -> dict[str, Any]:
        record = {"chat_guid": chat_guid, "game_payload": game_payload, "caption": caption}
        self.sent_games.append(record)
        return {"status": 200, "data": record}


class FakeTTSClient:
    def __init__(self, wav_bytes: bytes | None = None) -> None:
        self.wav_bytes = wav_bytes or make_sine_wav_bytes(duration_s=0.30, freq_hz=440.0)
        self.calls: list[dict[str, str]] = []

    async def synthesize(self, text: str, voice_model_id: str) -> bytes:
        self.calls.append({"text": text, "voice_model_id": voice_model_id})
        return self.wav_bytes


@pytest.fixture
def test_settings(tmp_path: Path) -> Settings:
    return Settings(
        PERSONAS_DIR=PERSONAS_DIR,
        AUDIO_ASSETS_DIR=AUDIO_ASSETS_DIR,
        MEM0_BACKEND="sqlite_fallback",
        MEM0_SQLITE_PATH=tmp_path / "memory.db",
        SCHEDULER_ENABLED=False,
        DEFAULT_TYPING_DELAY_MS=0,
    )


@pytest.fixture
def fake_llm() -> FakeLLMClient:
    return FakeLLMClient()


@pytest.fixture
def fake_bubbles() -> FakeOpenBubblesClient:
    return FakeOpenBubblesClient()


@pytest.fixture
def fake_tts() -> FakeTTSClient:
    return FakeTTSClient()


@pytest.fixture
def memory_store(tmp_path: Path) -> AgentMemoryStore:
    return AgentMemoryStore(backend="sqlite_fallback", sqlite_path=tmp_path / "memory.db")


@pytest.fixture
def registry() -> PersonaRegistry:
    reg = PersonaRegistry(PERSONAS_DIR)
    reg.load_all()
    return reg


@pytest.fixture
def app_client(
    test_settings: Settings,
    registry: PersonaRegistry,
    fake_llm: FakeLLMClient,
    memory_store: AgentMemoryStore,
    fake_bubbles: FakeOpenBubblesClient,
    fake_tts: FakeTTSClient,
):
    mixer = SpatialAudioMixer(
        tts_client=fake_tts,
        assets_dir=AUDIO_ASSETS_DIR,
        sample_rate=24000,
        crossfade_ms=100,
    )
    app = create_app(
        settings=test_settings,
        persona_registry=registry,
        llm_client=fake_llm,
        memory_store=memory_store,
        openbubbles_client=fake_bubbles,
        audio_mixer=mixer,
    )
    with TestClient(app) as client:
        yield client, app
