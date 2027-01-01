"""Tests for the strictly blind Obsidian-native distillation pipeline."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from core.persona_loader import PersonaConfig
from memory.mem0_client import AgentMemoryStore
from memory.obsidian_vault import ObsidianVaultMemory
from scripts.distill_obsidian_vault import distill_to_obsidian, split_transcript_chunks


def test_split_transcript_chunks_preserves_message_boundaries() -> None:
    blocks = [f"User: msg {i}\nAssistant: reply {i}" for i in range(6)]
    text = "\n\n".join(blocks)
    chunks = split_transcript_chunks(text, max_chars=75)
    assert len(chunks) >= 2
    # Each block stays intact when it fits under max_chars
    joined = "\n\n".join(chunks)
    assert joined == text


def test_distill_to_obsidian_writes_graph_and_stays_blind(
    tmp_path: Path, fake_llm, capsys
) -> None:
    secret_marker = "TOP_SECRET_MARKER_XYZ_991"
    transcript = tmp_path / "sample.txt"
    transcript.write_text(
        f"[2026-01-01 00:00:00 UTC] User: Remember {secret_marker} and my coffee routine.\n\n"
        f"[2026-01-01 00:01:00 UTC] Assistant: Always got you, {secret_marker} stays safe.",
        encoding="utf-8",
    )
    vault_dir = tmp_path / "vault"
    checkpoint = tmp_path / "ckpt.json"

    fake_llm.responses = [
        json.dumps(
            {
                "voice_and_persona": [f"Warm playful tone noting {secret_marker}"],
                "texting_style_rules": ["Short multi-bubble texts"],
                "boundaries_and_dynamics": ["Protective and attentive"],
                "example_exchanges": [f"User: hey\nAssistant: hey, {secret_marker}"],
                "core_user_facts": [f"Loves espresso and tracks {secret_marker}"],
                "topic_memories": [
                    {
                        "topic": "Coffee Ritual",
                        "tags": ["coffee", "routine"],
                        "summary": f"Morning espresso ritual linked to {secret_marker} every day before work.",
                        "importance": 0.9,
                    }
                ],
            }
        ),
        (
            "# Personality\n\n"
            "## Who You Are\n"
            f"You are a warm, grounded companion who keeps {secret_marker} in mind.\n\n"
            "## Relationship Dynamic\n"
            "Attentive, playful, and deeply consistent across every conversation.\n\n"
            "## How You Text\n"
            "Keep messages punchy and split distinct thoughts with `||`.\n\n"
            "## Voice & Cadence Examples\n"
            "- hey || how are you holding up?\n\n"
            "## Boundaries & Consistency\n"
            "Stay in character and honor established preferences.\n"
        ),
        json.dumps(
            {
                "profile_summary": f"User loves morning espresso and keeps {secret_marker} private.",
                "topics": [
                    {
                        "title": "Coffee Ritual",
                        "tags": ["coffee", "morning"],
                        "body": f"Starts every morning with double espresso and {secret_marker}.",
                        "importance": 0.9,
                        "pinned": False,
                        "related_titles": ["Late Night Chats"],
                    },
                    {
                        "title": "Late Night Chats",
                        "tags": ["evening", "winddown"],
                        "body": "Often checks in late at night to unwind and talk through the day.",
                        "importance": 0.8,
                        "pinned": False,
                        "related_titles": ["Coffee Ritual"],
                    },
                ],
            }
        ),
    ]

    stats = asyncio.run(
        distill_to_obsidian(
            input_path=transcript,
            namespace="ns_test_blind",
            vault_path=vault_dir,
            llm_client=fake_llm,
            chunk_size=10000,
            concurrency=1,
            checkpoint_path=checkpoint,
            verbose=True,
        )
    )

    # Privacy: stdout must contain ZERO transcript text, facts, or topic titles
    captured = capsys.readouterr().out
    assert secret_marker not in captured
    assert "Coffee Ritual" not in captured
    assert "Late Night Chats" not in captured
    assert "espresso" not in captured.lower()

    assert stats["segments_processed"] == 1
    assert stats["topic_notes_written"] == 2
    assert stats["personality_chars"] >= 200
    assert stats["profile_bytes"] > 0

    vault = ObsidianVaultMemory(vault_dir)
    override = vault.get_active_personality_override("ns_test_blind")
    assert override is not None
    assert override["mode"] == "replace"
    assert len(override["system_prompt"]) == stats["personality_chars"]

    # Active override integrates seamlessly with AgentMemoryStore & PersonaConfig
    persona = PersonaConfig(
        agent_id="blind_test",
        display_name="Blind Test",
        system_prompt="original",
        apple_id_handle="blind@example.local",
        memory_namespace="ns_test_blind",
        voice_model_id="kokoro_af_bella",
    )
    mem = AgentMemoryStore(backend="obsidian_vault", obsidian_vault_path=vault_dir)
    effective = mem.apply_vault_personality(persona)
    assert effective.system_prompt == override["system_prompt"]

    # Frontmatter must omit user_id so arbitrary incoming handles match
    hits = vault.search_memories(
        "ns_test_blind",
        "espresso morning",
        user_id="+15551234567",
        limit=5,
    )
    hit_paths = [h.metadata["path"] for h in hits]
    assert "Topics/Coffee-Ritual.md" in hit_paths
    assert "Personality.md" not in hit_paths

    # Verify cross-note wikilinks exist between Topics and Profile
    coffee_note = vault.read_note("ns_test_blind", "Topics/Coffee-Ritual.md")
    assert "Profile" in coffee_note["links"]
    assert "Topics/Late-Night-Chats" in coffee_note["links"]
    assert "user_id" not in coffee_note["frontmatter"]

    profile_note = vault.read_note("ns_test_blind", "Profile.md")
    assert profile_note["frontmatter"]["pinned"] is True
    assert "user_id" not in profile_note["frontmatter"]
    assert "Topics/Coffee-Ritual" in profile_note["links"]
