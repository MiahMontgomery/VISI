"""FaceTime-style Neural Video Avatar bridge and call session orchestrator.

Supports LivePortrait, MuseTalk, HeyGen, and Simli payload builders plus a
zero-dependency Pillow offline `mock` renderer synchronized with WAV audio
synthesis and Oculus/VRChat viseme frames.
"""

from __future__ import annotations

import base64
import io
import logging
import uuid
from datetime import datetime, timezone
from typing import Any, Literal, Sequence

import httpx
import numpy as np
from fastapi import APIRouter, HTTPException
from PIL import Image, ImageDraw
from pydantic import BaseModel, Field

from audio.mixer import SpatialAudioMixer, encode_wav_bytes, strip_sfx_tags
from brain.llm_client import LLMClient
from config import Settings
from core.activity_engine import ActivityEngine, AgentActivityState
from core.persona_loader import PersonaConfig, PersonaRegistry
from memory.mem0_client import AgentMemoryStore
from vr.osc_bridge import (
    EMO_TAG_PATTERN,
    VRActionRequest,
    VRAvatarBridge,
    extract_viseme_frames,
    parse_emotion_tags,
)

logger = logging.getLogger(__name__)

AvatarProvider = Literal["mock", "liveportrait", "musetalk", "heygen", "simli"]


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _strip_all_stage_tags(text: str) -> str:
    cleaned = EMO_TAG_PATTERN.sub(" ", text or "")
    return strip_sfx_tags(cleaned)


def _hex_to_rgb(hex_color: str, fallback: tuple[int, int, int] = (30, 41, 59)) -> tuple[int, int, int]:
    cleaned = (hex_color or "").lstrip("#")
    if len(cleaned) != 6:
        return fallback
    try:
        return (int(cleaned[0:2], 16), int(cleaned[2:4], 16), int(cleaned[4:6], 16))
    except ValueError:
        return fallback


def _make_silence_wav(duration_s: float = 0.25, sample_rate: int = 24000) -> bytes:
    samples = np.zeros(max(1, int(sample_rate * duration_s)), dtype=np.float32)
    return encode_wav_bytes(samples, sample_rate=sample_rate)


def _render_mock_call_frame(
    persona: PersonaConfig,
    activity: AgentActivityState,
    emotion: str,
    visemes: Sequence[dict[str, float | int]],
) -> bytes:
    """Render a stylized 480x360 PNG video-call preview frame for offline mode."""
    width, height = 480, 360
    bg = _hex_to_rgb(activity.bg_hex)
    img = Image.new("RGB", (width, height), color=bg)
    draw = ImageDraw.Draw(img)

    # Subtle room window glow & horizon band
    lighter = tuple(min(255, c + 28) for c in bg)
    darker = tuple(max(0, c - 18) for c in bg)
    draw.rectangle([0, int(height * 0.68), width, height], fill=darker)
    draw.rounded_rectangle([32, 32, 138, 170], radius=12, fill=lighter)

    # Stylized portrait silhouette synced to peak voice openness
    cx, cy = width // 2, int(height * 0.48)
    # Shoulders
    draw.ellipse([cx - 102, cy + 54, cx + 102, cy + 210], fill=(45, 55, 72))
    # Head
    draw.ellipse([cx - 60, cy - 72, cx + 60, cy + 62], fill=(235, 200, 178))
    # Hair halo
    draw.arc([cx - 66, cy - 82, cx + 66, cy + 28], start=175, end=365, fill=(38, 30, 36), width=22)

    # Eyes (slightly squinted when happy/celebrate, higher brows when surprised/thinking)
    eye_y = cy - 12
    brow_offset = -22
    if emotion in {"surprised", "excited"}:
        brow_offset = -28
    elif emotion == "thinking":
        brow_offset = -25

    draw.ellipse([cx - 28, eye_y - 6, cx - 14, eye_y + 8], fill=(24, 24, 27))
    draw.ellipse([cx + 14, eye_y - 6, cx + 28, eye_y + 8], fill=(24, 24, 27))
    draw.line([(cx - 32, eye_y + brow_offset), (cx - 12, eye_y + brow_offset - 2)], fill=(38, 30, 36), width=4)
    draw.line([(cx + 12, eye_y + brow_offset - 2), (cx + 32, eye_y + brow_offset)], fill=(38, 30, 36), width=4)

    # Mouth openness driven by peak viseme energy
    peak_voice = max((float(v.get("voice", 0.0)) for v in visemes), default=0.15)
    mouth_h = int(6 + peak_voice * 22)
    mouth_w = 24 if emotion in {"happy", "excited", "celebrate"} else 18
    mouth_y = cy + 26
    draw.rounded_rectangle(
        [cx - mouth_w, mouth_y - mouth_h // 2, cx + mouth_w, mouth_y + mouth_h // 2],
        radius=max(3, mouth_h // 2),
        fill=(180, 72, 82),
    )

    # HUD overlays
    draw.rounded_rectangle([14, 14, 290, 62], radius=10, fill=(15, 23, 42))
    draw.text((26, 22), persona.display_name, fill=(248, 250, 252))
    draw.text((26, 40), activity.label[:38], fill=(148, 163, 184))

    draw.rounded_rectangle([width - 132, 14, width - 14, 42], radius=10, fill=(15, 23, 42))
    draw.text((width - 118, 22), f"EMO: {emotion}", fill=(56, 189, 248))

    draw.rounded_rectangle([14, height - 42, width - 14, height - 12], radius=8, fill=(15, 23, 42))
    draw.text((24, height - 33), f"Room: {activity.camera_framing} | Mock Live Video Preview", fill=(203, 213, 225))

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class NeuralVideoAvatarClient:
    """Adapter for real-time neural video avatar APIs with offline mock renderer."""

    def __init__(
        self,
        provider: AvatarProvider = "mock",
        api_url: str = "",
        api_key: str = "",
        timeout_seconds: float = 45.0,
    ) -> None:
        self.provider: AvatarProvider = provider
        self.api_url = api_url.rstrip("/")
        self.api_key = api_key
        self.timeout_seconds = timeout_seconds

    @classmethod
    def from_settings(cls, settings: Settings) -> "NeuralVideoAvatarClient":
        return cls(
            provider=settings.avatar_provider,
            api_url=settings.avatar_api_url,
            api_key=settings.avatar_api_key,
        )

    def build_provider_payload(
        self,
        agent_id: str,
        wav_bytes: bytes,
        emotion: str,
        activity: AgentActivityState,
        reference_image_url: str = "",
    ) -> dict[str, Any]:
        audio_b64 = base64.b64encode(wav_bytes).decode("ascii")
        if self.provider == "liveportrait":
            return {
                "avatar_id": agent_id,
                "reference_image": reference_image_url,
                "driving_audio_base64": audio_b64,
                "emotion": emotion,
                "scene_hint": activity.room_setting,
            }
        if self.provider == "musetalk":
            return {
                "avatar_id": agent_id,
                "audio_wav_base64": audio_b64,
                "fps": 25,
                "expression_preset": emotion,
            }
        if self.provider == "heygen":
            return {
                "avatar_name": agent_id,
                "audio": audio_b64,
                "emotion": emotion,
                "background": activity.room_setting,
            }
        if self.provider == "simli":
            return {
                "faceId": agent_id,
                "audioBase64": audio_b64,
                "emotion": emotion,
            }
        return {
            "provider": "mock",
            "agent_id": agent_id,
            "emotion": emotion,
            "activity_id": activity.activity_id,
        }

    async def render_turn_frame(
        self,
        persona: PersonaConfig,
        wav_bytes: bytes,
        emotion: str,
        activity: AgentActivityState,
        visemes: Sequence[dict[str, float | int]],
    ) -> dict[str, Any]:
        if self.provider == "mock" or not self.api_url:
            png_bytes = _render_mock_call_frame(persona, activity, emotion, visemes)
            return {
                "provider": "mock",
                "frame_mime_type": "image/png",
                "frame_base64": base64.b64encode(png_bytes).decode("ascii"),
                "stream_url": None,
                "viseme_frames": list(visemes),
            }

        ref_url = str(persona.metadata.get("reference_portrait_url") or "")
        payload = self.build_provider_payload(
            agent_id=persona.agent_id,
            wav_bytes=wav_bytes,
            emotion=emotion,
            activity=activity,
            reference_image_url=ref_url,
        )
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
            resp = await client.post(self.api_url, json=payload, headers=headers)
            resp.raise_for_status()
            data = resp.json()

        return {
            "provider": self.provider,
            "frame_mime_type": str(data.get("frame_mime_type", "image/png")),
            "frame_base64": str(data.get("frame_base64", "")),
            "stream_url": data.get("stream_url"),
            "viseme_frames": list(visemes),
        }


class VideoCallSession(BaseModel):
    """In-memory state for an active FaceTime-style video call."""

    session_id: str
    agent_id: str
    user_id: str = "default"
    started_at: str
    active: bool = True
    turn_count: int = 0
    history: list[dict[str, str]] = Field(default_factory=list)


class VideoCallOrchestrator:
    """Coordinates LLM replies, ambient activity, TTS/SFX audio, visemes, and video frames."""

    def __init__(
        self,
        persona_registry: PersonaRegistry,
        llm_client: LLMClient,
        memory_store: AgentMemoryStore,
        audio_mixer: SpatialAudioMixer,
        activity_engine: ActivityEngine,
        avatar_client: NeuralVideoAvatarClient,
        vr_osc_bridge: VRAvatarBridge | None = None,
    ) -> None:
        self.persona_registry = persona_registry
        self.llm_client = llm_client
        self.memory_store = memory_store
        self.audio_mixer = audio_mixer
        self.activity_engine = activity_engine
        self.avatar_client = avatar_client
        self.vr_osc_bridge = vr_osc_bridge
        self._sessions: dict[str, VideoCallSession] = {}

    async def _synthesize_turn_audio(self, raw_text: str, persona: PersonaConfig) -> bytes:
        try:
            wav_bytes, _tokens = await self.audio_mixer.mix_response(
                text=raw_text,
                persona=persona,
                stereo=False,
            )
            if wav_bytes:
                return wav_bytes
        except Exception as exc:
            logger.warning("TTS synthesis unavailable for video call turn, using silence fallback: %s", exc)
        return _make_silence_wav(duration_s=0.3, sample_rate=self.audio_mixer.sample_rate)

    async def _produce_turn_media(
        self,
        *,
        session: VideoCallSession,
        persona: PersonaConfig,
        user_message: str,
        memories: Sequence[str],
    ) -> dict[str, Any]:
        activity = self.activity_engine.get_activity(persona)
        activity_ctx = self.activity_engine.render_prompt_context(activity)
        combined_memory = [activity_ctx, *memories]

        effective_persona = self.memory_store.apply_vault_personality(persona)
        reply = await self.llm_client.generate_reply(
            persona=effective_persona,
            user_message=user_message,
            memory_context=combined_memory,
            history=session.history[-8:],
            multi_bubble=False,
        )
        raw_text = str(reply.get("raw_text") or "").strip()
        transcript = _strip_all_stage_tags(raw_text) or f"Hey! Just {activity.label.lower()}."

        emo_tags = parse_emotion_tags(raw_text)
        emotion = emo_tags[-1] if emo_tags else "happy"

        # Pass tag-bearing text without [EMO: ...] markers into TTS/SFX mixer
        tts_text = EMO_TAG_PATTERN.sub("", raw_text).strip() or transcript
        wav_bytes = await self._synthesize_turn_audio(tts_text, persona)
        visemes = extract_viseme_frames(wav_bytes, sample_rate=self.audio_mixer.sample_rate)
        rendered = await self.avatar_client.render_turn_frame(
            persona=persona,
            wav_bytes=wav_bytes,
            emotion=emotion,
            activity=activity,
            visemes=visemes,
        )

        # Mirror emotion & lip-sync parameters to VR bridge when configured
        if self.vr_osc_bridge is not None:
            await self.vr_osc_bridge.dispatch_action(
                VRActionRequest(
                    agent_id=persona.agent_id,
                    text=raw_text,
                    emotion=emotion,
                    send_udp=False,
                ),
                persona=persona,
            )

        session.turn_count += 1
        session.history.append({"role": "user", "content": user_message})
        session.history.append({"role": "assistant", "content": transcript})

        return {
            "session_id": session.session_id,
            "agent_id": persona.agent_id,
            "display_name": persona.display_name,
            "turn_count": session.turn_count,
            "activity": activity.model_dump(),
            "emotion": emotion,
            "transcript": transcript,
            "raw_text": raw_text,
            "audio_wav_base64": base64.b64encode(wav_bytes).decode("ascii"),
            "audio_mime_type": "audio/wav",
            "frame_base64": rendered["frame_base64"],
            "frame_mime_type": rendered["frame_mime_type"],
            "stream_url": rendered["stream_url"],
            "avatar_provider": rendered["provider"],
            "viseme_frames": rendered["viseme_frames"],
            "memories_used": list(memories),
        }

    async def start_call(
        self,
        agent_id: str,
        user_id: str = "default",
        activity_id: str | None = None,
    ) -> dict[str, Any]:
        persona = self.persona_registry.require(agent_id)
        if activity_id:
            self.activity_engine.set_activity(agent_id, activity_id)

        recent = self.memory_store.get_recent_memories(
            namespace=persona.memory_namespace,
            user_id=user_id,
            limit=5,
        )
        memory_lines = [m.text for m in recent]

        session = VideoCallSession(
            session_id=f"call-{uuid.uuid4().hex[:10]}",
            agent_id=persona.agent_id,
            user_id=user_id,
            started_at=_utc_now_iso(),
        )
        self._sessions[session.session_id] = session

        payload = await self._produce_turn_media(
            session=session,
            persona=persona,
            user_message="[Incoming video call connected — greet the user naturally from your room!]",
            memories=memory_lines,
        )
        self.memory_store.add_memory(
            namespace=persona.memory_namespace,
            content=f"[video call started] {payload['transcript']}",
            user_id=user_id,
            metadata={"kind": "video_call_start", "session_id": session.session_id},
        )
        return payload

    async def send_turn(self, session_id: str, user_message: str) -> dict[str, Any]:
        session = self._sessions.get(session_id)
        if session is None or not session.active:
            raise KeyError(f"Active video call session not found: {session_id}")
        persona = self.persona_registry.require(session.agent_id)

        relevant = self.memory_store.search_memories(
            namespace=persona.memory_namespace,
            query=user_message,
            user_id=session.user_id,
            limit=5,
        )
        memory_lines = [m.text for m in relevant]

        payload = await self._produce_turn_media(
            session=session,
            persona=persona,
            user_message=user_message.strip(),
            memories=memory_lines,
        )
        self.memory_store.add_memory(
            namespace=persona.memory_namespace,
            content=f"[video call] User: {user_message.strip()}\nAssistant: {payload['transcript']}",
            user_id=session.user_id,
            metadata={"kind": "video_call_turn", "session_id": session.session_id},
        )
        return payload

    def end_call(self, session_id: str) -> dict[str, Any]:
        session = self._sessions.get(session_id)
        if session is None:
            raise KeyError(f"Video call session not found: {session_id}")
        session.active = False
        persona = self.persona_registry.get(session.agent_id)
        if persona is not None:
            self.memory_store.add_memory(
                namespace=persona.memory_namespace,
                content=f"[video call ended] session={session.session_id}, turns={session.turn_count}",
                user_id=session.user_id,
                metadata={"kind": "video_call_end", "session_id": session.session_id},
            )
        return {
            "session_id": session.session_id,
            "agent_id": session.agent_id,
            "active": False,
            "turn_count": session.turn_count,
        }


class PresenceUpdateRequest(BaseModel):
    activity_id: str
    custom_note: str = ""


class CallStartRequest(BaseModel):
    agent_id: str
    user_id: str = "default"
    activity_id: str | None = None


class CallTurnRequest(BaseModel):
    message: str


def create_avatar_router(
    orchestrator: VideoCallOrchestrator,
    persona_registry: PersonaRegistry,
) -> APIRouter:
    router = APIRouter(tags=["avatar_presence"])

    @router.get("/api/v1/presence/activities")
    async def list_activities() -> dict[str, Any]:
        return {"activities": orchestrator.activity_engine.list_available_activities()}

    @router.get("/api/v1/presence/{agent_id}")
    async def get_presence(agent_id: str) -> dict[str, Any]:
        persona = persona_registry.get(agent_id)
        if persona is None:
            raise HTTPException(status_code=404, detail=f"Unknown agent_id: {agent_id}")
        return orchestrator.activity_engine.get_activity(persona).model_dump()

    @router.post("/api/v1/presence/{agent_id}")
    async def update_presence(agent_id: str, req: PresenceUpdateRequest) -> dict[str, Any]:
        persona = persona_registry.get(agent_id)
        if persona is None:
            raise HTTPException(status_code=404, detail=f"Unknown agent_id: {agent_id}")
        try:
            state = orchestrator.activity_engine.set_activity(
                agent_id=persona.agent_id,
                activity_id=req.activity_id,
                custom_note=req.custom_note,
            )
        except KeyError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return state.model_dump()

    @router.post("/api/v1/call/start")
    async def start_video_call(req: CallStartRequest) -> dict[str, Any]:
        if persona_registry.get(req.agent_id) is None:
            raise HTTPException(status_code=404, detail=f"Unknown agent_id: {req.agent_id}")
        try:
            return await orchestrator.start_call(
                agent_id=req.agent_id,
                user_id=req.user_id,
                activity_id=req.activity_id,
            )
        except KeyError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post("/api/v1/call/{session_id}/turn")
    async def video_call_turn(session_id: str, req: CallTurnRequest) -> dict[str, Any]:
        try:
            return await orchestrator.send_turn(session_id=session_id, user_message=req.message)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @router.post("/api/v1/call/{session_id}/end")
    async def end_video_call(session_id: str) -> dict[str, Any]:
        try:
            return orchestrator.end_call(session_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    return router
