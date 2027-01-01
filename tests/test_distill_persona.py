"""Tests for the automated persona distillation CLI pipeline."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from core.persona_loader import PersonaRegistry
from memory.mem0_client import AgentMemoryStore
from scripts.distill_persona import chunk_text, distill_from_logs, load_raw_logs


def test_distill_persona_pipeline(tmp_path: Path, fake_llm) -> None:
    logs_dir = tmp_path / "raw_logs"
    out_dir = tmp_path / "personas"
    logs_dir.mkdir()

    (logs_dir / "chat_a.txt").write_text(
        "User: I am studying thermodynamics.\nGuide: Let's start with energy conservation.",
        encoding="utf-8",
    )
    (logs_dir / "chat_b.json").write_text(
        json.dumps(
            {
                "messages": [
                    {"sender": "User", "text": "I prefer concise hints and real examples."},
                    {"sender": "Guide", "text": "Sure! Think of a bicycle pump warming up."},
                ]
            }
        ),
        encoding="utf-8",
    )

    loaded = load_raw_logs(logs_dir)
    assert "thermodynamics" in loaded
    assert "bicycle pump" in loaded
    assert len(chunk_text(loaded, max_chars=80, overlap=10)) >= 2

    fake_llm.responses = [
        json.dumps(
            {
                "tone_and_voice_observations": ["Warm and practical"],
                "communication_style_rules": ["Use everyday analogies"],
                "user_facts": ["Studying thermodynamics", "Prefers concise hints"],
                "topics_and_domains": ["physics"],
            }
        ),
        json.dumps(
            {
                "system_prompt": "You are a practical physics mentor using real-world analogies.",
                "communication_style_rules": ["Use everyday analogies", "Give concise hints"],
                "proactive_prompt": "Check in on thermodynamics practice.",
                "user_facts": ["Studying thermodynamics", "Prefers concise hints"],
            }
        ),
    ]

    memory = AgentMemoryStore(backend="sqlite_fallback", sqlite_path=tmp_path / "mem.db")
    result = asyncio.run(
        distill_from_logs(
            logs_path=logs_dir,
            output_dir=out_dir,
            agent_id="thermo_mentor",
            display_name="Thermo Mentor",
            apple_id_handle="thermo@example.local",
            voice_model_id="kokoro_af_bella",
            proactive_schedule_cron="0 17 * * *",
            available_sfx_tags=["chime"],
            llm_client=fake_llm,
            memory_store=memory,
            chunk_size=8000,
        )
    )
    assert result["facts_seeded"] == 2
    yaml_path = Path(result["yaml_path"])
    assert yaml_path.is_file()

    # Generated YAML loads cleanly through PersonaRegistry
    reg = PersonaRegistry(out_dir)
    reg.load_all()
    persona = reg.require("thermo_mentor")
    assert persona.display_name == "Thermo Mentor"
    assert persona.memory_namespace == "ns_thermo_mentor"
    assert "everyday analogies" in persona.render_system_prompt()

    seeded = memory.get_recent_memories("ns_thermo_mentor")
    assert len(seeded) == 2
