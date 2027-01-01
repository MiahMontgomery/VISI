"""Tests for zero-LLM Obsidian Markdown Vault memory backend, graph search, and API."""

from __future__ import annotations

import base64
import json
import time
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from config import Settings
from core.persona_loader import PersonaRegistry
from gateway.photon_bridge import sign_standard_webhook
from main import create_app
from memory.mem0_client import AgentMemoryStore
from memory.obsidian_vault import ObsidianVaultMemory
from .conftest import FakeLLMClient, PERSONAS_DIR


def test_obsidian_vault_scaffold_and_namespace_isolation(tmp_path: Path) -> None:
    vault_dir = tmp_path / "vault"
    store = AgentMemoryStore(backend="obsidian_vault", obsidian_vault_path=vault_dir)

    assert store.backend == "obsidian_vault"
    assert (vault_dir / ".obsidian" / "app.json").is_file()

    store.add_memory("ns_alpha", "Loves iced oat lattes #coffee")
    store.add_memory("ns_beta", "Studying orbital mechanics #physics")

    assert (vault_dir / "ns_alpha" / "Profile.md").is_file()
    assert (vault_dir / "ns_beta" / "Profile.md").is_file()

    alpha_hits = store.search_memories("ns_alpha", "coffee orbital")
    assert len(alpha_hits) >= 1
    assert all(r.namespace == "ns_alpha" for r in alpha_hits)
    assert any("iced oat lattes" in r.text for r in alpha_hits)
    assert not any("orbital" in r.text for r in alpha_hits)

    beta_recent = store.get_recent_memories("ns_beta")
    assert any("orbital mechanics" in r.text for r in beta_recent)
    assert store.delete_namespace("ns_beta") >= 2
    assert store.get_recent_memories("ns_beta") == []


def test_obsidian_vault_wikilink_graph_boost_and_pinned(tmp_path: Path) -> None:
    vault = ObsidianVaultMemory(tmp_path / "vault")
    vault.write_note(
        "ns_graph",
        "Profile.md",
        "---\ntitle: Profile\npinned: true\nimportance: 1.0\ntags:\n  - profile\n---\n\n# Profile\nCore companion notes.",
    )
    vault.write_note(
        "ns_graph",
        "Topics/Coffee.md",
        "---\ntitle: Coffee\ntags:\n  - drinks\n---\n\nFavorite espresso order. Usually goes to [[CafeSpot]].",
    )
    vault.write_note(
        "ns_graph",
        "Topics/CafeSpot.md",
        "---\ntitle: CafeSpot\ntags:\n  - places\n---\n\nQuiet patio downtown with string lights.",
    )
    vault.write_note(
        "ns_graph",
        "Topics/Unrelated.md",
        "---\ntitle: Unrelated\ntags:\n  - misc\n---\n\nTax paperwork and printer ink reminder.",
    )

    hits = vault.search_memories("ns_graph", "espresso", limit=4)
    paths = [h.metadata["path"] for h in hits]
    assert paths[0] == "Topics/Coffee.md"
    assert "Topics/CafeSpot.md" in paths
    assert "Profile.md" in paths
    assert paths.index("Topics/CafeSpot.md") < paths.index("Topics/Unrelated.md") if "Topics/Unrelated.md" in paths else True

    spot = vault.read_note("ns_graph", "Topics/CafeSpot.md")
    assert "Topics/Coffee.md" in spot["backlinks"]


def test_obsidian_vault_rejects_path_traversal(tmp_path: Path) -> None:
    vault = ObsidianVaultMemory(tmp_path / "vault")
    with pytest.raises(ValueError):
        vault.write_note("ns_safe", "../secrets.md", "nope")
    with pytest.raises(ValueError):
        vault.read_note("ns_safe", "../../etc/passwd")


def test_obsidian_vault_api_endpoints_and_hub_ui(tmp_path: Path) -> None:
    settings = Settings(
        PERSONAS_DIR=PERSONAS_DIR,
        MEM0_BACKEND="obsidian_vault",
        OBSIDIAN_VAULT_PATH=tmp_path / "api_vault",
        SCHEDULER_ENABLED=False,
    )
    app = create_app(settings=settings, llm_client=FakeLLMClient())

    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["memory_backend"] == "obsidian_vault"

        listed = client.get("/api/v1/vault/test_tutor/notes")
        assert listed.status_code == 200
        assert any(n["path"] == "Profile.md" for n in listed.json()["notes"])

        saved = client.put(
            "/api/v1/vault/test_tutor/note",
            json={
                "path": "Topics/StudyGoals.md",
                "content": "---\ntitle: Study Goals\ntags:\n  - stem\n---\n\nFocus on [[Profile]] and calculus integrals.",
            },
        )
        assert saved.status_code == 200
        assert saved.json()["path"] == "Topics/StudyGoals.md"

        read = client.get("/api/v1/vault/test_tutor/note?path=Topics/StudyGoals.md")
        assert read.status_code == 200
        assert "calculus integrals" in read.json()["content"]
        assert "Profile" in read.json()["links"]

        search = client.get("/api/v1/vault/test_tutor/search?q=integrals")
        assert search.status_code == 200
        assert search.json()["results"][0]["metadata"]["path"] == "Topics/StudyGoals.md"

        bad = client.get("/api/v1/vault/test_tutor/note?path=../escape.md")
        assert bad.status_code == 400

        hub = client.get("/hub")
        assert hub.status_code == 200
        assert "Obsidian Memory Vault" in hub.text
        assert "Activate as Personality" in hub.text
        assert "Upload .md / .txt" in hub.text


def test_obsidian_personality_override_replace_and_append(tmp_path: Path) -> None:
    vault_dir = tmp_path / "vault"
    store = AgentMemoryStore(backend="obsidian_vault", obsidian_vault_path=vault_dir)
    reg = PersonaRegistry(PERSONAS_DIR)
    reg.load_all()
    base_persona = reg.require("test_tutor")

    # Starter Personality.md (active: false) leaves persona untouched
    store.obsidian_vault.ensure_starter_profile(base_persona.memory_namespace)
    assert (vault_dir / base_persona.memory_namespace / "Personality.md").is_file()
    unchanged = store.apply_vault_personality(base_persona)
    assert unchanged.system_prompt == base_persona.system_prompt
    assert unchanged.display_name == base_persona.display_name

    # active: true, mode: replace overrides prompt, display_name, and avoids duplicate memory hit
    store.obsidian_vault.write_note(
        base_persona.memory_namespace,
        "Personality.md",
        (
            "---\n"
            "title: Personality\n"
            "active: true\n"
            "mode: replace\n"
            "display_name: Nova\n"
            "tags:\n  - personality\n"
            "---\n\n"
            "You are Nova, a warm witty music producer who loves vinyl records.\n"
        ),
    )
    replaced = store.apply_vault_personality(base_persona)
    assert replaced.display_name == "Nova"
    assert "music producer" in replaced.system_prompt
    assert "Socratic STEM tutor" not in replaced.system_prompt
    assert replaced.communication_style_rules == []
    assert "check-in" in replaced.proactive_prompt.lower()
    mem_hits = store.search_memories(base_persona.memory_namespace, "music producer vinyl")
    assert all(h.metadata.get("path") != "Personality.md" for h in mem_hits)

    # active: true, mode: append keeps base prompt and adds custom rules
    store.obsidian_vault.write_note(
        base_persona.memory_namespace,
        "Personality.md",
        (
            "---\n"
            "title: Personality\n"
            "active: true\n"
            "mode: append\n"
            "---\n\n"
            "Also reference coffee jokes occasionally.\n"
        ),
    )
    appended = store.apply_vault_personality(base_persona)
    assert "Socratic STEM tutor" in appended.system_prompt
    assert "coffee jokes" in appended.system_prompt


def test_photon_webhook_uses_active_vault_personality(tmp_path: Path) -> None:
    secret = "whsec_" + base64.b64encode(b"personality-signing-key-32-bytes").decode("ascii")
    settings = Settings(
        PERSONAS_DIR=PERSONAS_DIR,
        MEM0_BACKEND="obsidian_vault",
        OBSIDIAN_VAULT_PATH=tmp_path / "p_vault",
        SCHEDULER_ENABLED=False,
        DEFAULT_TYPING_DELAY_MS=0,
        PHOTON_WEBHOOK_SECRET=secret,
        PHOTON_API_KEY="pho_test_key",
        PHOTON_PROJECT_ID="pho_prj_test",
    )

    class _NoopPhoton:
        async def send_multi_bubble(self, space_id, bubbles, sender_id=None, delay_ms=0):
            return [{"ok": True}]

    fake_llm = FakeLLMClient(responses=["Hey! Spinning a record right now."])
    app = create_app(settings=settings, llm_client=fake_llm, photon_client=_NoopPhoton())

    with TestClient(app) as client:
        saved = client.put(
            "/api/v1/vault/test_tutor/note",
            json={
                "path": "Personality.md",
                "content": (
                    "---\n"
                    "title: Personality\n"
                    "active: true\n"
                    "mode: replace\n"
                    "display_name: Kai\n"
                    "---\n\n"
                    "You are Kai, a laid-back surfer friend who texts in lowercase."
                ),
            },
        )
        assert saved.status_code == 200

        evt = {
            "id": "evt_p1",
            "apiVersion": "2026-07-01",
            "type": "message.received",
            "data": {
                "object": {
                    "id": "msg_p1",
                    "platform": "imessage",
                    "status": "received",
                    "content": {"type": "text", "text": "Hey!", "format": "plain"},
                    "space": {"id": "pho_spc_p01", "kind": "direct"},
                    "sentBy": {"id": "pho_usr_h01", "handle": "+15550000543", "kind": "human"},
                    "receivedBy": {"id": "pho_usr_a01", "handle": "+15550100001", "kind": "agent"},
                }
            },
        }
        raw = json.dumps(evt)
        ts = str(int(time.time()))
        sig = sign_standard_webhook(raw, "wh_p1", ts, secret)
        res = client.post(
            "/webhooks/photon",
            content=raw.encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "webhook-id": "wh_p1",
                "webhook-timestamp": ts,
                "webhook-signature": sig,
            },
        )
        assert res.status_code == 200
        assert res.json()["status"] == "accepted"
        used_prompt = fake_llm.calls[0]["system_prompt"]
        assert "laid-back surfer friend" in used_prompt
        assert "Socratic STEM tutor" not in used_prompt


def test_daily_note_tail_truncation_keeps_newest_entries(tmp_path: Path) -> None:
    vault = ObsidianVaultMemory(tmp_path / "vault")
    older_lines = "\n".join(
        f"- **08:{i:02d} UTC** — Older filler message number {i} about routine algebra homework review."
        for i in range(12)
    )
    newest_line = "- **13:05 UTC** — [proactive check-in] UNIQUE_LATEST_RESISTANCE_QUESTION"
    vault.write_note(
        "ns_tail",
        "Daily/2026-12-25.md",
        f"---\ntitle: '2026-12-25'\ntags:\n  - daily\n---\n\n{older_lines}\n{newest_line}\n",
    )
    recent = vault.get_recent_memories("ns_tail", limit=1)
    assert len(recent) == 1
    assert "UNIQUE_LATEST_RESISTANCE_QUESTION" in recent[0].text
    assert recent[0].text.startswith("[2026-12-25] ...")


def test_proactive_checkin_and_photon_reply_preserve_history(tmp_path: Path) -> None:
    secret = "whsec_" + base64.b64encode(b"history-test-signing-key-32bytes").decode("ascii")
    settings = Settings(
        PERSONAS_DIR=PERSONAS_DIR,
        MEM0_BACKEND="obsidian_vault",
        OBSIDIAN_VAULT_PATH=tmp_path / "hist_vault",
        SCHEDULER_ENABLED=False,
        DEFAULT_TYPING_DELAY_MS=0,
        PHOTON_WEBHOOK_SECRET=secret,
        PHOTON_API_KEY="pho_test_key",
        PHOTON_PROJECT_ID="pho_prj_test",
        PHOTON_DEFAULT_SPACE_ID="pho_spc_hist01",
        PHOTON_DEFAULT_SENDER_ID="pho_usr_agent01",
    )

    class _NoopPhoton:
        def __init__(self) -> None:
            self.sent: list[list[str]] = []

        async def send_multi_bubble(self, space_id, bubbles, sender_id=None, delay_ms=0):
            self.sent.append(list(bubbles))
            return [{"ok": True}]

    fake_llm = FakeLLMClient(
        responses=[
            "If you double the resistance while keeping voltage constant, what happens to the current?",
            "Not quite tripping — doubling resistance cuts current in half by Ohm's law!",
            "Yep, I remember asking about doubling resistance and your 'It trips?' guess!",
        ]
    )
    app = create_app(settings=settings, llm_client=fake_llm, photon_client=_NoopPhoton())

    def _signed_post(client: TestClient, event_id: str, text: str) -> None:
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
                    "space": {"id": "pho_spc_hist01", "kind": "direct"},
                    "sentBy": {"id": "pho_usr_human01", "handle": "+15550000543", "kind": "human"},
                    "receivedBy": {"id": "pho_usr_agent01", "handle": "+15550100001", "kind": "agent"},
                }
            },
        }
        raw = json.dumps(evt)
        ts = str(int(time.time()))
        sig = sign_standard_webhook(raw, f"wh_{event_id}", ts, secret)
        res = client.post(
            "/webhooks/photon",
            content=raw.encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "webhook-id": f"wh_{event_id}",
                "webhook-timestamp": ts,
                "webhook-signature": sig,
            },
        )
        assert res.status_code == 200
        assert res.json()["status"] == "accepted"

    with TestClient(app) as client:
        trig = client.post("/api/v1/scheduler/trigger/test_tutor", json={})
        assert trig.status_code == 200
        assert trig.json()["dispatched"] is True

        _signed_post(client, "evt_h1", "It trips?")
        turn1_history = fake_llm.calls[1]["history"]
        assert any(
            m["role"] == "assistant" and "double the resistance" in m["content"]
            for m in turn1_history
        )

        _signed_post(client, "evt_h2", "You asked me a question")
        turn2_history = fake_llm.calls[2]["history"]
        assert any(
            m["role"] == "assistant" and "double the resistance" in m["content"]
            for m in turn2_history
        )
        assert any(
            m["role"] == "user" and m["content"] == "It trips?"
            for m in turn2_history
        )
        assert any(
            m["role"] == "assistant" and "cuts current in half" in m["content"]
            for m in turn2_history
        )
