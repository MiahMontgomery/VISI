"""Tests for dynamic YAML persona loading and routing metadata."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from core.persona_loader import PersonaConfig, PersonaRegistry


def test_loads_test_tutor_yaml(registry: PersonaRegistry) -> None:
    tutor = registry.get("test_tutor")
    assert tutor is not None
    assert tutor.agent_id == "test_tutor"
    assert tutor.display_name == "Test STEM Tutor"
    assert tutor.apple_id_handle == "test.tutor@example.local"
    assert tutor.memory_namespace == "ns_test_tutor"
    assert tutor.voice_model_id == "kokoro_af_bella"
    assert tutor.proactive_schedule_cron == "0 16 * * 1-5"
    assert set(tutor.available_sfx_tags) == {"chime", "applause", "thinking"}
    assert "Socratic STEM tutor" in tutor.system_prompt
    assert "[SFX: chime]" in tutor.render_system_prompt()


def test_handle_and_namespace_lookups(registry: PersonaRegistry) -> None:
    by_handle = registry.get_by_handle("  TEST.TUTOR@EXAMPLE.LOCAL ")
    assert by_handle is not None and by_handle.agent_id == "test_tutor"

    by_ns = registry.get_by_namespace("ns_test_tutor")
    assert by_ns is not None and by_ns.agent_id == "test_tutor"

    assert registry.get_by_handle("nobody@example.local") is None


def test_group_mention_and_dynamic_reload(tmp_path: Path) -> None:
    p1 = {
        "agent_id": "alpha",
        "display_name": "Alpha",
        "system_prompt": "Alpha prompt",
        "apple_id_handle": "alpha@example.local",
        "memory_namespace": "ns_alpha",
        "voice_model_id": "voice_a",
        "group_trigger_aliases": ["@al"],
        "available_sfx_tags": ["chime"],
    }
    p2 = {
        "agent_id": "beta",
        "display_name": "Beta Bot",
        "system_prompt": "Beta prompt",
        "apple_id_handle": "beta@example.local",
        "memory_namespace": "ns_beta",
        "voice_model_id": "voice_b",
        "available_sfx_tags": [],
    }
    (tmp_path / "alpha.yaml").write_text(yaml.safe_dump(p1), encoding="utf-8")

    reg = PersonaRegistry(tmp_path)
    reg.load_all()
    assert [p.agent_id for p in reg.list_personas()] == ["alpha"]

    (tmp_path / "beta.yml").write_text(yaml.safe_dump(p2), encoding="utf-8")
    reg.reload()
    assert sorted(p.agent_id for p in reg.list_personas()) == ["alpha", "beta"]

    # Explicit alias mention routes only to Alpha
    targets = reg.resolve_group_targets("Hey @al can you help?")
    assert [p.agent_id for p in targets] == ["alpha"]

    # Explicit @agent_id mentions route to both
    both = reg.resolve_group_targets("@alpha and @beta check this out")
    assert sorted(p.agent_id for p in both) == ["alpha", "beta"]

    # Fallback to participant handles when no explicit mention
    fallback = reg.resolve_group_targets(
        "Hello everyone!", participant_handles=["beta@example.local"]
    )
    assert [p.agent_id for p in fallback] == ["beta"]


def test_rejects_duplicate_agent_id_and_invalid_cron(tmp_path: Path) -> None:
    base = {
        "agent_id": "dup",
        "display_name": "Dup",
        "system_prompt": "Prompt",
        "apple_id_handle": "dup1@example.local",
        "memory_namespace": "ns_dup1",
        "voice_model_id": "v1",
    }
    second = {**base, "apple_id_handle": "dup2@example.local", "memory_namespace": "ns_dup2"}
    (tmp_path / "a.yaml").write_text(yaml.safe_dump(base), encoding="utf-8")
    (tmp_path / "b.yaml").write_text(yaml.safe_dump(second), encoding="utf-8")

    with pytest.raises(ValueError, match="Duplicate agent_id"):
        PersonaRegistry(tmp_path).load_all()

    with pytest.raises(ValueError, match="5 crontab fields"):
        PersonaConfig(**{**base, "proactive_schedule_cron": "invalid cron"})
