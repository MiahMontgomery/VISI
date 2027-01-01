"""Tests for Mindcraft co-op profile JSON generation from YAML personas."""

from __future__ import annotations

import json
from pathlib import Path

from gaming.mindcraft_bridge import build_mindcraft_profile, export_mindcraft_profiles


def test_mindcraft_profile_generation_from_test_tutor(
    registry, test_settings, tmp_path: Path
) -> None:
    tutor = registry.require("test_tutor")
    profile = build_mindcraft_profile(tutor, test_settings)

    assert profile["name"] == "test_tutor"
    assert profile["display_name"] == "Test STEM Tutor"
    assert profile["model"]["api"] == "openai"
    assert profile["model"]["url"] == test_settings.llm_base_url.rstrip("/")
    assert profile["model"]["model"] == test_settings.text_model
    assert profile["speak_model"] == tutor.voice_model_id
    assert profile["visi_bridge"]["memory_namespace"] == "ns_test_tutor"
    assert "ns_test_tutor" in profile["saving_memory"]
    assert "Socratic STEM tutor" in profile["conversing"]

    exported = export_mindcraft_profiles(registry, test_settings, tmp_path)
    assert len(exported) == 1
    assert exported[0].name == "test_tutor.json"
    loaded = json.loads(exported[0].read_text(encoding="utf-8"))
    assert loaded["visi_bridge"]["agent_id"] == "test_tutor"


def test_mindcraft_profiles_endpoint(app_client) -> None:
    client, _app = app_client
    resp = client.get("/api/v1/gaming/mindcraft/profiles/test_tutor")
    assert resp.status_code == 200
    body = resp.json()
    assert body["name"] == "test_tutor"
    assert body["visi_bridge"]["memory_namespace"] == "ns_test_tutor"
