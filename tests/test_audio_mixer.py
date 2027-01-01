"""Tests for SFX tag parsing, pure-NumPy crossfade mixing, and audio endpoint."""

from __future__ import annotations

import asyncio
import io
import wave

import numpy as np

from audio.mixer import (
    SpatialAudioMixer,
    load_wav_mono,
    parse_sfx_segments,
    strip_sfx_tags,
)
from core.persona_loader import PersonaRegistry
from .conftest import AUDIO_ASSETS_DIR


def test_parse_sfx_segments_and_allowlist(registry: PersonaRegistry) -> None:
    tutor = registry.require("test_tutor")
    sample = "[SFX: chime] Great job! [SFX: UNKNOWN] Keep going [sfx: APPLAUSE]"

    tokens = parse_sfx_segments(sample, allowed_tags=tutor.available_sfx_tags)
    assert [(t.kind, t.value) for t in tokens] == [
        ("sfx", "chime"),
        ("speech", "Great job! Keep going"),
        ("sfx", "applause"),
    ]

    assert strip_sfx_tags(sample) == "Great job! Keep going"


def test_spatial_mixer_crossfades_wav_streams(registry: PersonaRegistry, fake_tts) -> None:
    tutor = registry.require("test_tutor")
    mixer = SpatialAudioMixer(
        tts_client=fake_tts,
        assets_dir=AUDIO_ASSETS_DIR,
        sample_rate=24000,
        crossfade_ms=100,
    )

    text = "[SFX: chime] Nice derivation! [SFX: applause]"
    wav_bytes, tokens = asyncio.run(mixer.mix_response(text, tutor, stereo=False))
    assert wav_bytes[:4] == b"RIFF"
    assert len(tokens) == 3
    assert len(fake_tts.calls) == 1
    assert fake_tts.calls[0]["voice_model_id"] == tutor.voice_model_id

    # Verify duration reflects crossfade overlap (shorter than naive sum)
    chime_len = len(load_wav_mono(AUDIO_ASSETS_DIR / "chime.wav", 24000))
    applause_len = len(load_wav_mono(AUDIO_ASSETS_DIR / "applause.wav", 24000))
    speech_len = len(load_wav_mono(fake_tts.wav_bytes, 24000))
    naive_sum = chime_len + speech_len + applause_len

    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getframerate() == 24000
        out_frames = wf.getnframes()
        raw = np.frombuffer(wf.readframes(out_frames), dtype="<i2")

    assert 0 < out_frames < naive_sum
    assert np.isfinite(raw).all()
    assert np.max(np.abs(raw)) > 100

    # Stereo panning mode outputs 2 channels
    stereo_bytes, _ = asyncio.run(mixer.mix_response(text, tutor, stereo=True, sfx_pan=0.4))
    with wave.open(io.BytesIO(stereo_bytes), "rb") as wf:
        assert wf.getnchannels() == 2


def test_audio_synthesize_endpoint(app_client) -> None:
    client, _app = app_client
    resp = client.post(
        "/api/v1/audio/synthesize",
        json={"agent_id": "test_tutor", "text": "[SFX: chime] Ready to begin."},
    )
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "audio/wav"
    assert resp.content[:4] == b"RIFF"
