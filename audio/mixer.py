"""Tag-based SFX parser, open-source TTS client, and pure-NumPy spatial mixer.

Supports Orpheus, Kokoro, F5-TTS, and generic OpenAI-compatible speech endpoints
without requiring external `ffmpeg` or `pydub` binaries.
"""

from __future__ import annotations

import io
import math
import re
import wave
from pathlib import Path
from typing import Any, Literal, Sequence

import httpx
import numpy as np
from pydantic import BaseModel
from scipy.signal import resample_poly

from config import Settings
from core.persona_loader import PersonaConfig

SFX_TAG_PATTERN = re.compile(r"\[SFX:\s*([a-zA-Z0-9_-]+)\s*\]", re.IGNORECASE)
_VALID_TAG_RE = re.compile(r"^[a-zA-Z0-9_-]+$")
_MULTI_SPACE_RE = re.compile(r"\s{2,}")


class AudioSegmentToken(BaseModel):
    """Ordered speech or SFX token parsed from an LLM reply."""

    kind: Literal["speech", "sfx"]
    value: str


def parse_sfx_segments(
    text: str,
    allowed_tags: Sequence[str] | None = None,
) -> list[AudioSegmentToken]:
    """Split text into ordered speech and ``[SFX: <tag>]`` tokens.

    When ``allowed_tags`` is provided (case-insensitive), unrecognized tags are
    dropped while surrounding speech segments remain intact.
    """
    if not text:
        return []

    allowlist = (
        {tag.strip().lower() for tag in allowed_tags if tag and tag.strip()}
        if allowed_tags is not None
        else None
    )

    tokens: list[AudioSegmentToken] = []
    cursor = 0
    for match in SFX_TAG_PATTERN.finditer(text):
        speech_chunk = text[cursor : match.start()].strip()
        if speech_chunk:
            tokens.append(AudioSegmentToken(kind="speech", value=speech_chunk))

        tag = match.group(1).strip().lower()
        if allowlist is None or tag in allowlist:
            tokens.append(AudioSegmentToken(kind="sfx", value=tag))

        cursor = match.end()

    trailing = text[cursor:].strip()
    if trailing:
        tokens.append(AudioSegmentToken(kind="speech", value=trailing))

    # Merge adjacent speech tokens left behind when an unallowed SFX tag is dropped
    merged: list[AudioSegmentToken] = []
    for token in tokens:
        if token.kind == "speech" and merged and merged[-1].kind == "speech":
            merged[-1] = AudioSegmentToken(
                kind="speech", value=f"{merged[-1].value} {token.value}".strip()
            )
        else:
            merged.append(token)
    return merged


def strip_sfx_tags(text: str) -> str:
    """Remove all ``[SFX: <tag>]`` markers for plain-text chat delivery."""
    if not text:
        return ""
    without_tags = SFX_TAG_PATTERN.sub(" ", text)
    lines = [_MULTI_SPACE_RE.sub(" ", line).strip() for line in without_tags.splitlines()]
    return "\n".join(line for line in lines if line).strip()


def load_wav_mono(source: Path | bytes, target_sr: int = 24000) -> np.ndarray:
    """Decode PCM WAV (8/16/32-bit, mono or stereo) into float32 mono samples."""
    handle = io.BytesIO(source) if isinstance(source, (bytes, bytearray)) else str(source)
    with wave.open(handle, "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        framerate = wf.getframerate()
        nframes = wf.getnframes()
        raw = wf.readframes(nframes)

    if nframes == 0:
        return np.zeros(0, dtype=np.float32)

    if sampwidth == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sampwidth == 2:
        data = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sampwidth == 4:
        data = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth} bytes")

    if channels > 1:
        data = data.reshape(-1, channels).mean(axis=1)

    if framerate != target_sr and len(data) > 0:
        divisor = math.gcd(int(target_sr), int(framerate))
        up = int(target_sr) // divisor
        down = int(framerate) // divisor
        data = resample_poly(data, up, down).astype(np.float32)

    return np.clip(data.astype(np.float32), -1.0, 1.0)


def apply_stereo_pan(mono: np.ndarray, pan: float = 0.0) -> np.ndarray:
    """Apply constant-power stereo panning (-1.0 left, 0.0 center, +1.0 right)."""
    clamped = max(-1.0, min(1.0, float(pan)))
    angle = (clamped + 1.0) * (math.pi / 4.0)
    left = mono * math.cos(angle)
    right = mono * math.sin(angle)
    return np.stack([left, right], axis=-1).astype(np.float32)


def crossfade_concat(
    clips: Sequence[np.ndarray],
    sample_rate: int = 24000,
    crossfade_ms: int = 120,
) -> np.ndarray:
    """Concatenate mono (N,) or stereo (N, 2) clips with equal-power crossfades."""
    non_empty = [np.asarray(c, dtype=np.float32) for c in clips if len(c) > 0]
    if not non_empty:
        return np.zeros(0, dtype=np.float32)
    if len(non_empty) == 1:
        return np.clip(non_empty[0], -1.0, 1.0)

    xfade_target = max(0, int(round(sample_rate * crossfade_ms / 1000.0)))
    result = non_empty[0]

    for nxt in non_empty[1:]:
        if result.ndim != nxt.ndim:
            raise ValueError("All clips passed to crossfade_concat must share dimensionality.")
        overlap = min(xfade_target, len(result) // 2, len(nxt) // 2)
        if overlap <= 0:
            result = np.concatenate([result, nxt], axis=0)
            continue

        theta = np.linspace(0.0, math.pi / 2.0, overlap, endpoint=False, dtype=np.float32)
        fade_out = np.cos(theta)
        fade_in = np.sin(theta)
        if result.ndim == 2:
            fade_out = fade_out[:, None]
            fade_in = fade_in[:, None]

        blended = (result[-overlap:] * fade_out) + (nxt[:overlap] * fade_in)
        result = np.concatenate([result[:-overlap], blended, nxt[overlap:]], axis=0)

    return np.clip(result.astype(np.float32), -1.0, 1.0)


def encode_wav_bytes(samples: np.ndarray, sample_rate: int = 24000) -> bytes:
    """Encode mono (N,) or stereo (N, 2) float32 samples as 16-bit PCM WAV bytes."""
    arr = np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0)
    if arr.ndim == 1:
        channels = 1
        pcm = (arr * 32767.0).astype("<i2")
    elif arr.ndim == 2:
        channels = arr.shape[1]
        pcm = (arr.reshape(-1) * 32767.0).astype("<i2")
    else:
        raise ValueError(f"Expected 1D or 2D audio array, got shape {arr.shape}")

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


class TTSClient:
    """Configurable HTTP client for Orpheus, Kokoro, F5-TTS, or OpenAI-compat TTS."""

    def __init__(
        self,
        provider: Literal["kokoro", "orpheus", "f5_tts", "openai_compat"] = "kokoro",
        base_url: str = "http://localhost:8880/v1/audio/speech",
        api_key: str = "",
        timeout_seconds: float = 60.0,
    ) -> None:
        self.provider = provider
        self.base_url = base_url
        self.api_key = api_key
        self.timeout_seconds = timeout_seconds

    @classmethod
    def from_settings(cls, settings: Settings) -> "TTSClient":
        return cls(
            provider=settings.tts_provider,
            base_url=settings.tts_base_url,
            api_key=settings.tts_api_key,
        )

    def build_payload(self, text: str, voice_model_id: str) -> dict[str, Any]:
        if self.provider == "kokoro":
            return {
                "model": "kokoro",
                "input": text,
                "voice": voice_model_id,
                "response_format": "wav",
            }
        if self.provider == "orpheus":
            return {
                "model": "orpheus",
                "input": text,
                "voice": voice_model_id,
                "response_format": "wav",
            }
        if self.provider == "f5_tts":
            return {
                "text": text,
                "ref_voice_id": voice_model_id,
                "format": "wav",
            }
        return {
            "model": voice_model_id,
            "input": text,
            "voice": voice_model_id,
            "response_format": "wav",
        }

    async def synthesize(self, text: str, voice_model_id: str) -> bytes:
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload = self.build_payload(text=text, voice_model_id=voice_model_id)
        async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
            response = await client.post(self.base_url, json=payload, headers=headers)
            response.raise_for_status()
            return response.content


class SpatialAudioMixer:
    """Synthesizes speech segments and seamlessly crossfades tagged WAV SFX cues."""

    def __init__(
        self,
        tts_client: TTSClient,
        assets_dir: Path | str = Path("assets/audio"),
        sample_rate: int = 24000,
        crossfade_ms: int = 120,
    ) -> None:
        self.tts_client = tts_client
        self.assets_dir = Path(assets_dir)
        self.sample_rate = sample_rate
        self.crossfade_ms = crossfade_ms

    def resolve_sfx_path(self, tag: str) -> Path | None:
        cleaned = (tag or "").strip().lower()
        if not cleaned or not _VALID_TAG_RE.match(cleaned):
            return None
        candidate = (self.assets_dir / f"{cleaned}.wav").resolve()
        try:
            candidate.relative_to(self.assets_dir.resolve())
        except ValueError:
            return None
        return candidate if candidate.is_file() else None

    async def mix_response(
        self,
        text: str,
        persona: PersonaConfig,
        stereo: bool = False,
        sfx_pan: float = 0.25,
    ) -> tuple[bytes, list[AudioSegmentToken]]:
        """Render ``text`` using ``persona``'s voice model and allowed SFX tags."""
        tokens = parse_sfx_segments(text, allowed_tags=persona.available_sfx_tags)
        clips: list[np.ndarray] = []

        for token in tokens:
            if token.kind == "speech":
                wav_bytes = await self.tts_client.synthesize(
                    text=token.value,
                    voice_model_id=persona.voice_model_id,
                )
                mono = load_wav_mono(wav_bytes, target_sr=self.sample_rate)
                clips.append(apply_stereo_pan(mono, 0.0) if stereo else mono)
            else:
                sfx_path = self.resolve_sfx_path(token.value)
                if sfx_path is None:
                    continue
                mono = load_wav_mono(sfx_path, target_sr=self.sample_rate)
                clips.append(apply_stereo_pan(mono, sfx_pan) if stereo else mono)

        mixed = crossfade_concat(
            clips, sample_rate=self.sample_rate, crossfade_ms=self.crossfade_ms
        )
        return encode_wav_bytes(mixed, sample_rate=self.sample_rate), tokens
