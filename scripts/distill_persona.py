"""Automated Persona Distillation CLI.

Reads raw conversation exports (JSON/TXT) from `/raw_logs/`, chunks them, calls
the configured OpenAI-compatible LLM endpoint with a neutral extraction prompt,
synthesizes a ready-to-use `/personas/<agent_id>.yaml` profile, and seeds
extracted user facts into the agent's isolated Mem0 namespace.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import yaml

# Allow running directly as `python3 scripts/distill_persona.py`
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from brain.llm_client import LLMClient, extract_json_object
from config import get_settings
from core.persona_loader import PersonaConfig
from memory.mem0_client import AgentMemoryStore


def _format_json_messages(payload: Any) -> list[str]:
    """Convert common JSON chat export shapes into readable `sender: text` lines."""
    if isinstance(payload, dict):
        for key in ("messages", "conversations", "items", "data"):
            if isinstance(payload.get(key), list):
                return _format_json_messages(payload[key])
        return [json.dumps(payload, ensure_ascii=False)]

    if isinstance(payload, list):
        lines: list[str] = []
        for entry in payload:
            if isinstance(entry, dict):
                sender = (
                    entry.get("sender")
                    or entry.get("role")
                    or entry.get("author")
                    or entry.get("from")
                    or "speaker"
                )
                text = (
                    entry.get("text")
                    or entry.get("content")
                    or entry.get("message")
                    or entry.get("body")
                    or ""
                )
                ts = entry.get("timestamp") or entry.get("date") or ""
                prefix = f"[{ts}] " if ts else ""
                if str(text).strip():
                    lines.append(f"{prefix}{sender}: {str(text).strip()}")
            elif str(entry).strip():
                lines.append(str(entry).strip())
        return lines

    return [str(payload)]


def load_raw_logs(source: Path) -> str:
    """Load and concatenate `.txt` and `.json` log files from a file or directory."""
    if not source.exists():
        raise FileNotFoundError(f"Log source does not exist: {source}")

    files: list[Path]
    if source.is_file():
        files = [source]
    else:
        files = sorted(
            [p for p in source.iterdir() if p.is_file() and p.suffix.lower() in {".txt", ".json"}],
            key=lambda p: p.name.lower(),
        )

    if not files:
        raise ValueError(f"No .txt or .json log files found in {source}")

    sections: list[str] = []
    for path in files:
        raw = path.read_text(encoding="utf-8")
        if path.suffix.lower() == ".json":
            parsed = json.loads(raw)
            content = "\n".join(_format_json_messages(parsed))
        else:
            content = raw.strip()
        if content:
            sections.append(f"=== SOURCE: {path.name} ===\n{content}")

    return "\n\n".join(sections).strip()


def chunk_text(text: str, max_chars: int = 8000, overlap: int = 400) -> list[str]:
    """Split text into line-aware chunks with optional character overlap."""
    if not text or not text.strip():
        return []
    if max_chars <= 0:
        raise ValueError("max_chars must be positive.")
    overlap = max(0, min(overlap, max_chars // 2))

    lines = text.splitlines()
    chunks: list[str] = []
    current = ""

    for line in lines:
        candidate = f"{current}\n{line}" if current else line
        if len(candidate) <= max_chars:
            current = candidate
            continue

        if current:
            chunks.append(current)
            tail = current[-overlap:] if overlap > 0 else ""
            current = f"{tail}\n{line}".strip() if tail else line
        else:
            # Single line exceeds max_chars; slice directly
            step = max(1, max_chars - overlap)
            for idx in range(0, len(line), step):
                chunks.append(line[idx : idx + max_chars])
            current = ""

        while len(current) > max_chars:
            chunks.append(current[:max_chars])
            current = current[max_chars - overlap :].strip()

    if current.strip():
        chunks.append(current.strip())
    return chunks


async def extract_chunk_profile(
    llm_client: LLMClient,
    chunk: str,
    display_name: str,
) -> dict[str, Any]:
    """Run a neutral extraction prompt over a single conversation chunk."""
    system_prompt = (
        "You are a neutral conversation analyst. Extract objective observations "
        "about communication style, recurring topics, and explicit user facts "
        "from the provided transcript excerpt without inventing details."
    )
    user_prompt = (
        f"Target profile label: {display_name}\n\n"
        "Analyze the transcript excerpt below and return ONLY valid JSON with:\n"
        "{\n"
        '  "tone_and_voice_observations": ["..."],\n'
        '  "communication_style_rules": ["..."],\n'
        '  "user_facts": ["..."],\n'
        '  "topics_and_domains": ["..."]\n'
        "}\n\n"
        f"EXCERPT:\n{chunk}"
    )
    raw = await llm_client.chat_completion(
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.2,
        max_tokens=1200,
    )
    parsed = extract_json_object(raw) or {}
    return {
        "tone_and_voice_observations": list(parsed.get("tone_and_voice_observations") or []),
        "communication_style_rules": list(parsed.get("communication_style_rules") or []),
        "user_facts": list(parsed.get("user_facts") or []),
        "topics_and_domains": list(parsed.get("topics_and_domains") or []),
    }


def _dedupe_strings(values: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in values:
        cleaned = str(item).strip()
        if not cleaned:
            continue
        key = cleaned.lower()
        if key not in seen:
            seen.add(key)
            result.append(cleaned)
    return result


async def synthesize_persona(
    llm_client: LLMClient,
    extractions: list[dict[str, Any]],
    *,
    agent_id: str,
    display_name: str,
    apple_id_handle: str,
    voice_model_id: str,
    proactive_schedule_cron: str | None = None,
    available_sfx_tags: list[str] | None = None,
    memory_namespace: str | None = None,
) -> tuple[PersonaConfig, list[str]]:
    """Synthesize chunk extractions into a validated `PersonaConfig` and fact list."""
    merged_facts = _dedupe_strings(
        [fact for ext in extractions for fact in ext.get("user_facts", [])]
    )
    merged_rules = _dedupe_strings(
        [rule for ext in extractions for rule in ext.get("communication_style_rules", [])]
    )
    merged_tones = _dedupe_strings(
        [obs for ext in extractions for obs in ext.get("tone_and_voice_observations", [])]
    )
    merged_topics = _dedupe_strings(
        [topic for ext in extractions for topic in ext.get("topics_and_domains", [])]
    )

    synth_prompt = (
        "Synthesize these objective transcript observations into a cohesive, "
        "ready-to-use agent configuration. Return ONLY valid JSON:\n"
        "{\n"
        '  "system_prompt": "Concise, actionable persona system prompt",\n'
        '  "communication_style_rules": ["Rule 1", "Rule 2"],\n'
        '  "proactive_prompt": "Warm check-in instruction referencing memory",\n'
        '  "user_facts": ["Deduplicated user fact 1"]\n'
        "}\n\n"
        f"Display Name: {display_name}\n"
        f"Observations:\n{json.dumps({'tones': merged_tones, 'rules': merged_rules, 'topics': merged_topics, 'user_facts': merged_facts}, indent=2)}"
    )

    raw = await llm_client.chat_completion(
        messages=[
            {
                "role": "system",
                "content": "You are a neutral persona configuration synthesizer.",
            },
            {"role": "user", "content": synth_prompt},
        ],
        temperature=0.25,
        max_tokens=1500,
    )
    parsed = extract_json_object(raw) or {}

    system_prompt = str(parsed.get("system_prompt") or "").strip() or (
        f"You are {display_name}. Respond naturally, clearly, and helpfully based on "
        "the established communication style rules and remembered context."
    )
    final_rules = _dedupe_strings(list(parsed.get("communication_style_rules") or merged_rules))
    final_facts = _dedupe_strings(list(parsed.get("user_facts") or merged_facts))
    proactive_prompt = str(parsed.get("proactive_prompt") or "").strip() or (
        f"As {display_name}, send a brief, thoughtful check-in referencing recent memories."
    )

    persona = PersonaConfig(
        agent_id=agent_id,
        display_name=display_name,
        system_prompt=system_prompt,
        apple_id_handle=apple_id_handle,
        memory_namespace=memory_namespace or f"ns_{agent_id}",
        voice_model_id=voice_model_id,
        proactive_schedule_cron=proactive_schedule_cron,
        available_sfx_tags=list(available_sfx_tags or []),
        communication_style_rules=final_rules,
        proactive_prompt=proactive_prompt,
        metadata={"distilled_topics": merged_topics, "source": "distill_persona_cli"},
    )
    return persona, final_facts


def write_persona_yaml(persona: PersonaConfig, output_dir: Path) -> Path:
    """Serialize `persona` as clean YAML under `<output_dir>/<agent_id>.yaml`."""
    output_dir.mkdir(parents=True, exist_ok=True)
    target_path = output_dir / f"{persona.agent_id}.yaml"
    data = persona.model_dump(exclude_none=True)
    target_path.write_text(
        yaml.safe_dump(data, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    return target_path


def seed_facts_to_memory(
    memory_store: AgentMemoryStore,
    persona: PersonaConfig,
    facts: Sequence[str],
    user_id: str = "default",
) -> int:
    """Seed extracted user facts into the agent's isolated memory namespace."""
    seeded = 0
    for fact in facts:
        cleaned = fact.strip()
        if not cleaned:
            continue
        memory_store.add_memory(
            namespace=persona.memory_namespace,
            content=cleaned,
            user_id=user_id,
            metadata={"source": "distill_persona", "agent_id": persona.agent_id},
        )
        seeded += 1
    return seeded


async def distill_from_logs(
    *,
    logs_path: Path,
    output_dir: Path,
    agent_id: str,
    display_name: str,
    apple_id_handle: str,
    voice_model_id: str,
    proactive_schedule_cron: str | None,
    available_sfx_tags: list[str],
    llm_client: LLMClient,
    memory_store: AgentMemoryStore,
    memory_namespace: str | None = None,
    user_id: str = "default",
    chunk_size: int = 8000,
    chunk_overlap: int = 400,
    seed_memory: bool = True,
) -> dict[str, Any]:
    """End-to-end distillation pipeline from raw logs to YAML + seeded memory."""
    raw_text = load_raw_logs(logs_path)
    chunks = chunk_text(raw_text, max_chars=chunk_size, overlap=chunk_overlap)
    if not chunks:
        raise ValueError("No readable text content found in raw logs.")

    extractions: list[dict[str, Any]] = []
    for chunk in chunks:
        ext = await extract_chunk_profile(llm_client, chunk, display_name)
        extractions.append(ext)

    persona, facts = await synthesize_persona(
        llm_client,
        extractions,
        agent_id=agent_id,
        display_name=display_name,
        apple_id_handle=apple_id_handle,
        voice_model_id=voice_model_id,
        proactive_schedule_cron=proactive_schedule_cron,
        available_sfx_tags=available_sfx_tags,
        memory_namespace=memory_namespace,
    )
    yaml_path = write_persona_yaml(persona, output_dir)

    seeded_count = 0
    if seed_memory and facts:
        seeded_count = seed_facts_to_memory(memory_store, persona, facts, user_id=user_id)

    return {
        "agent_id": persona.agent_id,
        "yaml_path": str(yaml_path),
        "chunks_processed": len(chunks),
        "facts_extracted": len(facts),
        "facts_seeded": seeded_count,
        "memory_namespace": persona.memory_namespace,
    }


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    settings = get_settings()
    parser = argparse.ArgumentParser(
        description="Distill raw JSON/TXT conversation logs into an agent YAML profile."
    )
    parser.add_argument("--logs", type=Path, default=settings.raw_logs_dir, help="File or directory of raw logs")
    parser.add_argument("--output-dir", type=Path, default=settings.personas_dir, help="Output personas directory")
    parser.add_argument("--agent-id", required=True, help="Unique slug for the generated persona")
    parser.add_argument("--display-name", required=True, help="Human-readable display name")
    parser.add_argument("--handle", required=True, help="Apple ID / email handle for routing")
    parser.add_argument("--voice-id", required=True, help="TTS voice model identifier")
    parser.add_argument("--namespace", default=None, help="Optional memory namespace (default: ns_<agent_id>)")
    parser.add_argument("--cron", default=None, help="Optional 5-field proactive schedule cron")
    parser.add_argument("--sfx", default="", help="Comma-separated allowed SFX tags (e.g. chime,applause)")
    parser.add_argument("--user-id", default="default", help="Target user_id when seeding facts into memory")
    parser.add_argument("--chunk-size", type=int, default=8000, help="Max characters per log chunk")
    parser.add_argument("--no-seed-memory", action="store_true", help="Skip seeding extracted facts into memory")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = _parse_args(argv)
    settings = get_settings()
    llm_client = LLMClient(settings)
    memory_store = AgentMemoryStore.from_settings(settings)
    sfx_tags = [tag.strip() for tag in args.sfx.split(",") if tag.strip()]

    result = asyncio.run(
        distill_from_logs(
            logs_path=args.logs,
            output_dir=args.output_dir,
            agent_id=args.agent_id,
            display_name=args.display_name,
            apple_id_handle=args.handle,
            voice_model_id=args.voice_id,
            proactive_schedule_cron=args.cron,
            available_sfx_tags=sfx_tags,
            llm_client=llm_client,
            memory_store=memory_store,
            memory_namespace=args.namespace,
            user_id=args.user_id,
            chunk_size=args.chunk_size,
            seed_memory=not args.no_seed_memory,
        )
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
