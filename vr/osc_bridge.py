"""VR Avatar & Spatial Embodiment Bridge for VRChat (OSC 9000/9001) and Resonite.

Uses `python-osc` when installed and falls back cleanly to a spec-compliant
pure-stdlib OSC 1.0 binary encoder/decoder so packet formatting and UDP
dispatch work deterministically in any environment.
"""

from __future__ import annotations

import asyncio
import base64
import math
import re
import socket
import struct
from typing import Any, Literal, Sequence

import numpy as np
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from audio.mixer import load_wav_mono, parse_sfx_segments
from core.persona_loader import PersonaConfig, PersonaRegistry

EMO_TAG_PATTERN = re.compile(r"\[EMO:\s*([a-zA-Z0-9_-]+)\s*\]", re.IGNORECASE)

EMOTION_PRESETS: dict[str, dict[str, Any]] = {
    "neutral": {"expression_id": 0, "smile": 0.1, "brow_raise": 0.0, "blink_rate": 0.25, "head_tilt": 0.0, "emote_id": 0},
    "happy": {"expression_id": 1, "smile": 0.85, "brow_raise": 0.25, "blink_rate": 0.30, "head_tilt": 0.12, "emote_id": 1},
    "excited": {"expression_id": 2, "smile": 1.0, "brow_raise": 0.65, "blink_rate": 0.40, "head_tilt": 0.18, "emote_id": 2},
    "thinking": {"expression_id": 3, "smile": 0.0, "brow_raise": 0.45, "blink_rate": 0.18, "head_tilt": -0.22, "emote_id": 3},
    "sad": {"expression_id": 4, "smile": 0.0, "brow_raise": 0.15, "blink_rate": 0.15, "head_tilt": -0.15, "emote_id": 4},
    "surprised": {"expression_id": 5, "smile": 0.2, "brow_raise": 1.0, "blink_rate": 0.08, "head_tilt": 0.05, "emote_id": 5},
    "wink": {"expression_id": 6, "smile": 0.75, "brow_raise": 0.3, "blink_rate": 0.55, "head_tilt": 0.2, "emote_id": 6},
    "celebrate": {"expression_id": 7, "smile": 1.0, "brow_raise": 0.75, "blink_rate": 0.35, "head_tilt": 0.1, "emote_id": 7},
    "focused": {"expression_id": 8, "smile": 0.05, "brow_raise": -0.15, "blink_rate": 0.20, "head_tilt": 0.0, "emote_id": 0},
}

SFX_AVATAR_MAP: dict[str, dict[str, Any]] = {
    "chime": {"emotion": "happy", "emote": "nod"},
    "applause": {"emotion": "celebrate", "emote": "clap"},
    "thinking": {"emotion": "thinking", "emote": "ponder"},
}

EMOTE_IDS: dict[str, int] = {
    "none": 0,
    "wave": 1,
    "clap": 2,
    "nod": 3,
    "dance": 4,
    "point": 5,
    "ponder": 6,
    "cheer": 7,
}


def _pad_osc_bytes(data: bytes) -> bytes:
    """Pad bytes with null terminators to a 4-byte boundary per OSC 1.0."""
    rem = len(data) % 4
    return data if rem == 0 else data + (b"\x00" * (4 - rem))


def _encode_osc_string(value: str) -> bytes:
    return _pad_osc_bytes(value.encode("utf-8") + b"\x00")


def encode_osc_packet(address: str, args: Sequence[Any] = ()) -> bytes:
    """Encode an OSC 1.0 message packet using `python-osc` or pure stdlib fallback."""
    if not address.startswith("/"):
        raise ValueError(f"OSC address must start with '/': {address!r}")

    try:
        from pythonosc.osc_message_builder import OscMessageBuilder  # type: ignore[import-not-found]

        builder = OscMessageBuilder(address=address)
        for arg in args:
            builder.add_arg(arg)
        return builder.build().dgram
    except ImportError:
        pass

    type_tags = [","]
    payload = bytearray()
    for arg in args:
        if isinstance(arg, bool):
            type_tags.append("T" if arg else "F")
        elif isinstance(arg, int):
            type_tags.append("i")
            payload.extend(struct.pack(">i", arg))
        elif isinstance(arg, float):
            type_tags.append("f")
            payload.extend(struct.pack(">f", arg))
        elif isinstance(arg, (bytes, bytearray)):
            type_tags.append("b")
            raw = bytes(arg)
            payload.extend(struct.pack(">i", len(raw)))
            payload.extend(_pad_osc_bytes(raw))
        else:
            type_tags.append("s")
            payload.extend(_encode_osc_string(str(arg)))

    return _encode_osc_string(address) + _encode_osc_string("".join(type_tags)) + bytes(payload)


def _read_osc_string(data: bytes, offset: int) -> tuple[str, int]:
    end = data.index(b"\x00", offset)
    text = data[offset:end].decode("utf-8")
    next_offset = end + 1
    rem = next_offset % 4
    if rem != 0:
        next_offset += 4 - rem
    return text, next_offset


def decode_osc_packet(data: bytes) -> tuple[str, list[Any]]:
    """Decode an OSC 1.0 binary message into `(address, args)`."""
    if not data or len(data) % 4 != 0:
        raise ValueError("Invalid OSC packet length (must be non-empty multiple of 4).")
    address, offset = _read_osc_string(data, 0)
    tags, offset = _read_osc_string(data, offset)
    if not tags.startswith(","):
        raise ValueError(f"Invalid OSC type tag string: {tags!r}")

    args: list[Any] = []
    for tag in tags[1:]:
        if tag == "i":
            (val,) = struct.unpack_from(">i", data, offset)
            args.append(val)
            offset += 4
        elif tag == "f":
            (val,) = struct.unpack_from(">f", data, offset)
            args.append(val)
            offset += 4
        elif tag == "s":
            val, offset = _read_osc_string(data, offset)
            args.append(val)
        elif tag == "T":
            args.append(True)
        elif tag == "F":
            args.append(False)
        elif tag == "b":
            (size,) = struct.unpack_from(">i", data, offset)
            offset += 4
            args.append(data[offset : offset + size])
            offset += size
            rem = size % 4
            if rem != 0:
                offset += 4 - rem
        else:
            raise ValueError(f"Unsupported OSC type tag: {tag!r}")
    return address, args


def parse_emotion_tags(text: str) -> list[str]:
    """Extract normalized `[EMO: <tag>]` markers from LLM output."""
    return [m.group(1).strip().lower() for m in EMO_TAG_PATTERN.finditer(text or "")]


def extract_viseme_frames(
    wav_bytes: bytes,
    sample_rate: int = 24000,
    fps: int = 20,
) -> list[dict[str, float | int]]:
    """Derive VRChat/Oculus lip-sync viseme indices and amplitude from WAV audio."""
    samples = load_wav_mono(wav_bytes, target_sr=sample_rate)
    if len(samples) == 0:
        return []
    frame_size = max(1, int(sample_rate / max(1, fps)))
    frames: list[dict[str, float | int]] = []

    for start in range(0, len(samples), frame_size):
        chunk = samples[start : start + frame_size]
        rms = float(np.sqrt(np.mean(chunk * chunk)))
        if rms < 0.015:
            viseme = 0  # sil
        else:
            zcr = float(np.mean(np.abs(np.diff(np.signbit(chunk).astype(np.float32)))))
            if zcr < 0.04:
                viseme = 13  # O / rounded vowel
            elif zcr < 0.08:
                viseme = 10  # aa / open vowel
            elif zcr < 0.13:
                viseme = 11  # E
            else:
                viseme = 12  # I / sibilant
        frames.append(
            {
                "t": round(start / sample_rate, 3),
                "viseme": viseme,
                "voice": round(min(1.0, rms * 2.5), 3),
            }
        )
    return frames


class MovementVector(BaseModel):
    forward: float = Field(default=0.0, ge=-1.0, le=1.0)
    strafe: float = Field(default=0.0, ge=-1.0, le=1.0)
    turn: float = Field(default=0.0, ge=-1.0, le=1.0)
    jump: bool = False


class GazeVector(BaseModel):
    x: float = Field(default=0.0, ge=-1.0, le=1.0)
    y: float = Field(default=0.0, ge=-1.0, le=1.0)


class SpatialPosition(BaseModel):
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0


class VRActionRequest(BaseModel):
    agent_id: str
    platform: Literal["vrchat", "resonite"] = "vrchat"
    emotion: str | None = None
    emote: str | None = None
    movement: MovementVector | None = None
    gaze: GazeVector | None = None
    blink: bool | None = None
    spatial_position: SpatialPosition | None = None
    text: str = ""
    audio_wav_base64: str | None = None
    send_udp: bool = False


class OSCMessageRecord(BaseModel):
    address: str
    args: list[Any]
    packet_size: int
    packet_hex: str


class VRAvatarBridge:
    """Maps LLM emotion/SFX tags and audio streams to VRChat/Resonite OSC packets."""

    def __init__(
        self,
        vrchat_host: str = "127.0.0.1",
        vrchat_send_port: int = 9000,
        vrchat_recv_port: int = 9001,
        resonite_host: str = "127.0.0.1",
        resonite_port: int = 9010,
        sample_rate: int = 24000,
        transport: Any | None = None,
    ) -> None:
        self.vrchat_host = vrchat_host
        self.vrchat_send_port = vrchat_send_port
        self.vrchat_recv_port = vrchat_recv_port
        self.resonite_host = resonite_host
        self.resonite_port = resonite_port
        self.sample_rate = sample_rate
        self._transport = transport

    def map_text_and_audio(
        self,
        text: str,
        *,
        emotion_override: str | None = None,
        emote_override: str | None = None,
        audio_bytes: bytes | None = None,
        persona: PersonaConfig | None = None,
    ) -> dict[str, Any]:
        """Resolve emotional tags, SFX cues, and audio waveform into avatar parameters."""
        emo_tags = parse_emotion_tags(text)
        allowed_sfx = persona.available_sfx_tags if persona else None
        sfx_tokens = [
            tok.value
            for tok in parse_sfx_segments(text, allowed_tags=allowed_sfx)
            if tok.kind == "sfx"
        ]

        chosen_emotion = (emotion_override or "").strip().lower()
        chosen_emote = (emote_override or "").strip().lower()
        if not chosen_emotion and emo_tags:
            chosen_emotion = emo_tags[-1]
        for sfx in sfx_tokens:
            mapped = SFX_AVATAR_MAP.get(sfx)
            if mapped:
                if not chosen_emotion:
                    chosen_emotion = mapped["emotion"]
                if not chosen_emote:
                    chosen_emote = mapped["emote"]

        if chosen_emotion not in EMOTION_PRESETS:
            chosen_emotion = "neutral"
        preset = dict(EMOTION_PRESETS[chosen_emotion])
        emote_id = EMOTE_IDS.get(chosen_emote, preset["emote_id"])

        visemes = (
            extract_viseme_frames(audio_bytes, sample_rate=self.sample_rate)
            if audio_bytes
            else []
        )
        return {
            "emotion": chosen_emotion,
            "expression_id": preset["expression_id"],
            "smile": preset["smile"],
            "brow_raise": preset["brow_raise"],
            "blink_rate": preset["blink_rate"],
            "head_tilt": preset["head_tilt"],
            "emote": chosen_emote or "none",
            "emote_id": emote_id,
            "sfx_triggered": sfx_tokens,
            "viseme_frames": visemes,
        }

    def _build_parameter_tuples(
        self,
        action: VRActionRequest,
        mapped: dict[str, Any],
    ) -> list[tuple[str, list[Any]]]:
        prefix = (
            "/avatar/parameters"
            if action.platform == "vrchat"
            else f"/resonite/avatar/{action.agent_id}/parameters"
        )
        input_prefix = (
            "/input"
            if action.platform == "vrchat"
            else f"/resonite/avatar/{action.agent_id}/input"
        )

        messages: list[tuple[str, list[Any]]] = [
            (f"{prefix}/ExpressionID", [int(mapped["expression_id"])]),
            (f"{prefix}/Smile", [float(mapped["smile"])]),
            (f"{prefix}/BrowRaise", [float(mapped["brow_raise"])]),
            (f"{prefix}/BlinkRate", [float(mapped["blink_rate"])]),
            (f"{prefix}/HeadTilt", [float(mapped["head_tilt"])]),
            (f"{prefix}/VRCEmote", [int(mapped["emote_id"])]),
        ]

        if action.gaze is not None:
            messages.append((f"{prefix}/EyeGazeX", [float(action.gaze.x)]))
            messages.append((f"{prefix}/EyeGazeY", [float(action.gaze.y)]))
        if action.blink is not None:
            messages.append((f"{prefix}/EyesClosed", [bool(action.blink)]))

        if action.movement is not None:
            messages.append((f"{input_prefix}/Vertical", [float(action.movement.forward)]))
            messages.append((f"{input_prefix}/Horizontal", [float(action.movement.strafe)]))
            messages.append((f"{input_prefix}/LookHorizontal", [float(action.movement.turn)]))
            if action.movement.jump:
                messages.append((f"{input_prefix}/Jump", [1]))

        if action.spatial_position is not None:
            messages.append(
                (
                    f"{prefix}/AudioPosition",
                    [
                        float(action.spatial_position.x),
                        float(action.spatial_position.y),
                        float(action.spatial_position.z),
                    ],
                )
            )

        if mapped["viseme_frames"]:
            peak = max(mapped["viseme_frames"], key=lambda f: f["voice"])
            messages.append((f"{prefix}/Viseme", [int(peak["viseme"])]))
            messages.append((f"{prefix}/Voice", [float(peak["voice"])]))

        return messages

    def _build_resonite_link_commands(
        self, action: VRActionRequest, mapped: dict[str, Any]
    ) -> list[dict[str, Any]]:
        commands: list[dict[str, Any]] = [
            {
                "type": "setAvatarParameters",
                "agent_id": action.agent_id,
                "parameters": {
                    "emotion": mapped["emotion"],
                    "expression_id": mapped["expression_id"],
                    "smile": mapped["smile"],
                    "brow_raise": mapped["brow_raise"],
                    "blink_rate": mapped["blink_rate"],
                    "emote": mapped["emote"],
                },
            }
        ]
        if action.spatial_position is not None:
            commands.append(
                {
                    "type": "setAudioEmitterPosition",
                    "agent_id": action.agent_id,
                    "position": action.spatial_position.model_dump(),
                }
            )
        return commands

    def _send_udp_packet(self, host: str, port: int, packet: bytes) -> None:
        if self._transport is not None:
            self._transport(host, port, packet)
            return
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.sendto(packet, (host, port))

    async def dispatch_action(
        self,
        action: VRActionRequest,
        persona: PersonaConfig | None = None,
    ) -> dict[str, Any]:
        """Convert a VR action request into OSC packets (and ResoniteLink commands)."""
        audio_bytes: bytes | None = None
        if action.audio_wav_base64:
            raw = action.audio_wav_base64.strip()
            if raw.startswith("data:") and "," in raw:
                raw = raw.split(",", 1)[1]
            audio_bytes = base64.b64decode(raw)

        mapped = self.map_text_and_audio(
            text=action.text,
            emotion_override=action.emotion,
            emote_override=action.emote,
            audio_bytes=audio_bytes,
            persona=persona,
        )
        raw_messages = self._build_parameter_tuples(action, mapped)

        host = self.vrchat_host if action.platform == "vrchat" else self.resonite_host
        port = self.vrchat_send_port if action.platform == "vrchat" else self.resonite_port

        encoded_records: list[dict[str, Any]] = []
        sent_count = 0
        for address, args in raw_messages:
            packet = encode_osc_packet(address, args)
            if action.send_udp or self._transport is not None:
                await asyncio.to_thread(self._send_udp_packet, host, port, packet)
                sent_count += 1
            encoded_records.append(
                OSCMessageRecord(
                    address=address,
                    args=args,
                    packet_size=len(packet),
                    packet_hex=packet.hex(),
                ).model_dump()
            )

        resonite_commands = (
            self._build_resonite_link_commands(action, mapped)
            if action.platform == "resonite"
            else []
        )

        return {
            "agent_id": action.agent_id,
            "platform": action.platform,
            "target": f"{host}:{port}",
            "recv_port": self.vrchat_recv_port if action.platform == "vrchat" else None,
            "udp_sent": sent_count,
            "avatar_state": {k: v for k, v in mapped.items() if k != "viseme_frames"},
            "viseme_frame_count": len(mapped["viseme_frames"]),
            "osc_messages": encoded_records,
            "resonite_link_commands": resonite_commands,
        }


def get_vr_mcp_tool_schemas() -> list[dict[str, Any]]:
    """Return MCP-compatible tool descriptors for avatar control and scene direction."""
    return [
        {
            "name": "vr_avatar_action",
            "description": "Drive VRChat or Resonite avatar expressions, emotes, movement, gaze, and lip-sync visemes.",
            "inputSchema": VRActionRequest.model_json_schema(),
        },
        {
            "name": "set_lighting_mood",
            "description": "Change Unreal Engine 5 environment lighting mood, color temperature, and fog density.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "mood": {"type": "string"},
                    "color_temp_k": {"type": "integer"},
                    "intensity": {"type": "number"},
                    "fog_density": {"type": "number"},
                },
                "required": ["mood"],
            },
        },
        {
            "name": "spawn_asset",
            "description": "Spawn a 3D asset actor into the active Unreal Engine 5 scene.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "asset_path": {"type": "string"},
                    "location": {"type": "array", "items": {"type": "number"}},
                    "rotation": {"type": "array", "items": {"type": "number"}},
                    "scale": {"type": "array", "items": {"type": "number"}},
                    "label": {"type": "string"},
                },
                "required": ["asset_path"],
            },
        },
        {
            "name": "arrange_room_preset",
            "description": "Apply a curated room layout preset for a VR hangout, mountain hike, or chemistry lab.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "preset_name": {"type": "string"},
                    "clear_existing": {"type": "boolean"},
                },
                "required": ["preset_name"],
            },
        },
        {
            "name": "load_gaussian_splat",
            "description": "Load a 3D Gaussian Splat scan into the Unreal Engine 5 scene for photographic realism.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "splat_path": {"type": "string"},
                    "location": {"type": "array", "items": {"type": "number"}},
                    "scale": {"type": "number"},
                    "label": {"type": "string"},
                },
                "required": ["splat_path"],
            },
        },
        {
            "name": "drive_metahuman_audio2face",
            "description": "Convert WAV speech and emotion into ARKit/MetaHuman Audio2Face Live Link blendshapes.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "agent_id": {"type": "string"},
                    "wav_base64": {"type": "string"},
                    "emotion": {"type": "string"},
                    "activity": {"type": "string"},
                },
                "required": ["agent_id"],
            },
        },
        {
            "name": "trigger_chemistry_reaction",
            "description": "Trigger a Niagara VFX chemistry reaction inside the VR chemistry lab.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "reaction_name": {"type": "string"},
                    "intensity": {"type": "number"},
                },
                "required": ["reaction_name"],
            },
        },
    ]


def create_vr_router(
    osc_bridge: VRAvatarBridge,
    persona_registry: PersonaRegistry,
    unreal_client: Any | None = None,
) -> APIRouter:
    router = APIRouter(tags=["vr"])

    @router.post("/api/v1/vr/action")
    async def trigger_vr_action(request: VRActionRequest) -> dict[str, Any]:
        persona = persona_registry.get(request.agent_id)
        if persona is None:
            raise HTTPException(status_code=404, detail=f"Unknown agent_id: {request.agent_id}")
        return await osc_bridge.dispatch_action(request, persona=persona)

    @router.get("/api/v1/vr/mcp/tools")
    async def list_vr_mcp_tools() -> dict[str, Any]:
        return {"tools": get_vr_mcp_tool_schemas()}

    @router.post("/api/v1/vr/scene/{tool_name}")
    async def call_scene_tool(tool_name: str, payload: dict[str, Any]) -> dict[str, Any]:
        if unreal_client is None:
            raise HTTPException(status_code=503, detail="Unreal MCP client is not configured.")
        allowed = {
            "set_lighting_mood",
            "spawn_asset",
            "arrange_room_preset",
            "capture_viewport_screenshot",
            "load_gaussian_splat",
            "drive_metahuman_audio2face",
            "trigger_chemistry_reaction",
        }
        if tool_name not in allowed:
            raise HTTPException(status_code=404, detail=f"Unknown scene tool: {tool_name}")
        method = getattr(unreal_client, tool_name)
        return await method(**payload)

    return router
