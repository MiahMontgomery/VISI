"""Strictly blind Obsidian-native persona & memory distillation CLI.

Reads a raw plain-text transcript (e.g. ``raw_logs/chat_export.txt``), extracts
persona traits and factual memories across large chronological segments using
the configured OpenAI-compatible LLM, and writes directly into the active
Obsidian vault namespace:

- ``Personality.md`` (active ``mode: replace`` system prompt compatible with ``/hub``)
- ``Profile.md`` (pinned core user & relationship summary with ``[[wikilinks]]``)
- ``Topics/*.md`` (compact BM25-friendly notes sized for VISI's 460-char snippet limit)

Privacy guarantee: stdout, stderr, and returned summary dicts contain **only**
numeric counts, booleans, and byte/character sizes — never transcript text,
extracted facts, personality prose, or topic titles/filenames.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any, Sequence

# Allow running directly as `python3 scripts/distill_obsidian_vault.py`
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from brain.llm_client import LLMClient, extract_json_object
from config import get_settings
from memory.obsidian_vault import (
    ObsidianVaultMemory,
    _render_markdown,
    _slugify,
    _utc_now_iso,
)

_PERSONALITY_FRONTMATTER = (
    "---\n"
    "title: Personality\n"
    "active: true\n"
    "mode: replace\n"
    "tags:\n"
    "  - personality\n"
    "  - persona\n"
    "---\n\n"
)


def split_transcript_chunks(text: str, max_chars: int = 300_000) -> list[str]:
    """Split transcript text on ``\\n\\n`` message boundaries without breaking turns."""
    if not text or not text.strip():
        return []
    if max_chars <= 0:
        raise ValueError("max_chars must be positive.")

    blocks = [b.strip() for b in text.split("\n\n") if b.strip()]
    chunks: list[str] = []
    current_parts: list[str] = []
    current_len = 0

    def flush() -> None:
        nonlocal current_parts, current_len
        if current_parts:
            chunks.append("\n\n".join(current_parts))
            current_parts = []
            current_len = 0

    for block in blocks:
        if len(block) <= max_chars:
            sep_len = 2 if current_parts else 0
            if current_len + sep_len + len(block) <= max_chars:
                current_parts.append(block)
                current_len += sep_len + len(block)
            else:
                flush()
                current_parts.append(block)
                current_len = len(block)
            continue

        # Fallback: split oversized block on single lines, then hard-slice if needed.
        flush()
        line_buf = ""
        for line in block.splitlines():
            if len(line) > max_chars:
                if line_buf:
                    chunks.append(line_buf)
                    line_buf = ""
                for idx in range(0, len(line), max_chars):
                    piece = line[idx : idx + max_chars].strip()
                    if piece:
                        chunks.append(piece)
                continue
            candidate_len = (len(line_buf) + 1 + len(line)) if line_buf else len(line)
            if candidate_len <= max_chars:
                line_buf = f"{line_buf}\n{line}" if line_buf else line
            else:
                if line_buf:
                    chunks.append(line_buf)
                line_buf = line
        if line_buf:
            chunks.append(line_buf)

    flush()
    return chunks


def _dedupe_strings(values: Sequence[Any], *, max_items: int | None = None) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in values:
        cleaned = str(item or "").strip()
        if not cleaned:
            continue
        key = cleaned.lower()
        if key not in seen:
            seen.add(key)
            result.append(cleaned)
    if max_items is not None and len(result) > max_items:
        # Sample evenly across timeline to preserve early/mid/late observations.
        step = len(result) / max_items
        return [result[int(i * step)] for i in range(max_items)]
    return result


def _safe_float(value: Any, default: float = 0.7) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    return max(0.0, min(1.0, parsed))


def _normalize_tags(raw_tags: Any) -> list[str]:
    if isinstance(raw_tags, list):
        items = raw_tags
    elif isinstance(raw_tags, str):
        items = [p.strip() for p in raw_tags.replace("#", " ").replace(",", " ").split()]
    else:
        items = []
    seen: set[str] = set()
    tags: list[str] = []
    for item in items:
        cleaned = str(item or "").strip().lstrip("#").lower()
        cleaned = "".join(ch if (ch.isalnum() or ch in "-_/") else "-" for ch in cleaned).strip("-_/")
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            tags.append(cleaned)
    return tags[:8]


def _normalize_extraction(parsed: dict[str, Any] | None) -> dict[str, Any]:
    data = parsed if isinstance(parsed, dict) else {}

    raw_topics = data.get("topic_memories")
    topics: list[dict[str, Any]] = []
    if isinstance(raw_topics, list):
        for entry in raw_topics:
            if not isinstance(entry, dict):
                continue
            topic = str(entry.get("topic") or entry.get("title") or "").strip()
            summary = str(entry.get("summary") or entry.get("body") or "").strip()
            if not topic or not summary:
                continue
            topics.append(
                {
                    "topic": topic[:80],
                    "tags": _normalize_tags(entry.get("tags")),
                    "summary": summary[:420],
                    "importance": round(_safe_float(entry.get("importance"), 0.7), 2),
                }
            )

    return {
        "voice_and_persona": _dedupe_strings(
            data.get("voice_and_persona") if isinstance(data.get("voice_and_persona"), list) else []
        ),
        "texting_style_rules": _dedupe_strings(
            data.get("texting_style_rules") if isinstance(data.get("texting_style_rules"), list) else []
        ),
        "boundaries_and_dynamics": _dedupe_strings(
            data.get("boundaries_and_dynamics")
            if isinstance(data.get("boundaries_and_dynamics"), list)
            else []
        ),
        "example_exchanges": _dedupe_strings(
            data.get("example_exchanges") if isinstance(data.get("example_exchanges"), list) else [],
            max_items=3,
        ),
        "core_user_facts": _dedupe_strings(
            data.get("core_user_facts") if isinstance(data.get("core_user_facts"), list) else []
        ),
        "topic_memories": topics,
    }


def _has_extraction_signal(ext: dict[str, Any]) -> bool:
    return bool(
        ext.get("voice_and_persona")
        or ext.get("texting_style_rules")
        or ext.get("boundaries_and_dynamics")
        or ext.get("core_user_facts")
        or ext.get("topic_memories")
    )


async def extract_segment(
    llm_client: LLMClient,
    chunk: str,
    index: int,
    total: int,
) -> dict[str, Any]:
    """Extract persona voice traits and factual memories from one transcript segment."""
    system_prompt = (
        "You are an objective, non-censoring conversation analyst distilling a private "
        "companion transcript into structured personality and long-term memory notes. "
        "Capture the Assistant's authentic voice, nicknames, relationship dynamic, cadence, "
        "and tone faithfully without sanitizing or generalizing. "
        "Capture concrete, durable facts about the User and recurring topics. "
        "Return ONLY valid JSON."
    )
    user_prompt = (
        f"Segment {index + 1} of {total}.\n\n"
        "Return ONLY a valid JSON object matching this exact schema:\n"
        "{\n"
        '  "voice_and_persona": ["specific observation about voice, personality, tone, nicknames, cadence, emotional dynamic"],\n'
        '  "texting_style_rules": ["concrete texting habit: length, pacing, punctuation, slang, reactions"],\n'
        '  "boundaries_and_dynamics": ["relationship dynamic, preference, or standing consistency rule"],\n'
        '  "example_exchanges": ["short representative 1-2 line cadence snippet"],\n'
        '  "core_user_facts": ["durable fact about the user: identity, routines, work, preferences, people, goals"],\n'
        '  "topic_memories": [\n'
        '    {"topic": "Short 2-4 word title", "tags": ["tag1", "tag2"], "summary": "Dense 200-380 char factual memory", "importance": 0.8}\n'
        "  ]\n"
        "}\n\n"
        "Limit example_exchanges to at most 3 short snippets.\n\n"
        f"TRANSCRIPT SEGMENT:\n{chunk}"
    )

    last_normalized = _normalize_extraction(None)
    for attempt in range(2):
        raw = await llm_client.chat_completion(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.2 if attempt == 0 else 0.1,
            max_tokens=4000,
        )
        parsed = extract_json_object(raw)
        if parsed is not None:
            normalized = _normalize_extraction(parsed)
            if _has_extraction_signal(normalized) or attempt == 1:
                return normalized
            last_normalized = normalized
    return last_normalized


def _strip_leading_frontmatter(text: str) -> str:
    cleaned = (text or "").strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    if cleaned.startswith("---\n"):
        end_idx = cleaned.find("\n---", 4)
        if end_idx != -1:
            after = cleaned.find("\n", end_idx + 4)
            cleaned = cleaned[after + 1 :].strip() if after != -1 else ""
    return cleaned.strip()


async def synthesize_personality_markdown(
    llm_client: LLMClient,
    extractions: list[dict[str, Any]],
) -> str:
    """Synthesize active ``Personality.md`` with ``/hub``-compatible frontmatter."""
    voice = _dedupe_strings(
        [item for ext in extractions for item in ext.get("voice_and_persona", [])],
        max_items=180,
    )
    rules = _dedupe_strings(
        [item for ext in extractions for item in ext.get("texting_style_rules", [])],
        max_items=140,
    )
    dynamics = _dedupe_strings(
        [item for ext in extractions for item in ext.get("boundaries_and_dynamics", [])],
        max_items=140,
    )
    examples = _dedupe_strings(
        [item for ext in extractions for item in ext.get("example_exchanges", [])],
        max_items=40,
    )

    payload = {
        "voice_and_persona": voice,
        "texting_style_rules": rules,
        "boundaries_and_dynamics": dynamics,
        "example_exchanges": examples,
    }
    system_prompt = (
        "You are an expert persona writer crafting a faithful, uncensored system prompt "
        "in Markdown for a private messaging companion. Preserve the exact voice, nicknames, "
        "emotional dynamic, humor, cadence, and relationship rules from the observations "
        "without sanitizing, lecturing, or turning it into a generic assistant."
    )
    user_prompt = (
        "Write ONLY the Markdown body (no YAML frontmatter, no outer code fences) using "
        "these exact headings:\n"
        "# Personality\n"
        "## Who You Are\n"
        "## Relationship Dynamic\n"
        "## How You Text\n"
        "## Voice & Cadence Examples\n"
        "## Boundaries & Consistency\n\n"
        "Requirements:\n"
        "- Write in clear second-person instructions ('You are...', 'Text like...').\n"
        "- Under '## How You Text', explicitly note that distinct conversational thoughts "
        "or rapid follow-up texts should be separated with `||` for multi-bubble delivery.\n"
        "- Keep it crisp, high-signal, and richly faithful (roughly 2,500 to 9,000 characters).\n"
        "- Do NOT list every historical event here — factual history lives in Obsidian memory notes.\n\n"
        f"OBSERVATIONS:\n{json.dumps(payload, ensure_ascii=False, indent=2)}"
    )

    body = ""
    for attempt in range(2):
        raw = await llm_client.chat_completion(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.3 if attempt == 0 else 0.2,
            max_tokens=4000,
        )
        candidate = _strip_leading_frontmatter(raw)
        if len(candidate) >= 200:
            body = candidate
            break

    if len(body) < 200:
        raise RuntimeError("Personality synthesis failed validation (output too short).")

    return _PERSONALITY_FRONTMATTER + body.strip() + "\n"


def _dedupe_topic_memories(extractions: list[dict[str, Any]], max_items: int = 160) -> list[dict[str, Any]]:
    seen: set[str] = set()
    result: list[dict[str, Any]] = []
    for ext in extractions:
        for item in ext.get("topic_memories", []):
            if not isinstance(item, dict):
                continue
            topic = str(item.get("topic") or "").strip()
            summary = str(item.get("summary") or "").strip()
            if not topic or not summary:
                continue
            key = f"{topic.lower()}::{summary[:60].lower()}"
            if key in seen:
                continue
            seen.add(key)
            result.append(
                {
                    "topic": topic[:80],
                    "tags": _normalize_tags(item.get("tags")),
                    "summary": summary[:420],
                    "importance": round(_safe_float(item.get("importance"), 0.7), 2),
                }
            )
    if len(result) > max_items:
        result.sort(key=lambda x: x["importance"], reverse=True)
        result = result[:max_items]
    return result


def _normalize_memory_graph(parsed: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(parsed, dict):
        return None
    profile_summary = str(parsed.get("profile_summary") or "").strip()
    raw_topics = parsed.get("topics")
    if not isinstance(raw_topics, list):
        return None

    topics: list[dict[str, Any]] = []
    for item in raw_topics:
        if not isinstance(item, dict):
            continue
        title = str(item.get("title") or item.get("topic") or "").strip()
        body = str(item.get("body") or item.get("summary") or "").strip()
        if not title or not body:
            continue
        related = item.get("related_titles")
        related_list = (
            [str(r).strip() for r in related if str(r).strip()][:5]
            if isinstance(related, list)
            else []
        )
        topics.append(
            {
                "title": title[:64],
                "tags": _normalize_tags(item.get("tags")),
                "body": body[:420],
                "importance": round(_safe_float(item.get("importance"), 0.75), 2),
                "pinned": bool(item.get("pinned", False)),
                "related_titles": related_list,
            }
        )

    if not topics and not profile_summary:
        return None
    return {"profile_summary": profile_summary[:440], "topics": topics}


def _fallback_memory_graph(
    core_facts: list[str],
    topic_memories: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build a compact Obsidian graph directly from Stage 1 extractions if synthesis JSON fails."""
    profile_summary = "; ".join(core_facts[:10]).strip()
    if len(profile_summary) > 420:
        profile_summary = profile_summary[:417].rstrip() + "..."
    if not profile_summary:
        profile_summary = "Core user profile and shared context distilled from conversation history."

    grouped: dict[str, dict[str, Any]] = {}
    for item in topic_memories:
        title = str(item.get("topic") or "").strip()
        if not title:
            continue
        key = title.lower()
        if key not in grouped:
            grouped[key] = {
                "title": title[:64],
                "tags": list(item.get("tags") or []),
                "body": str(item.get("summary") or "")[:420],
                "importance": float(item.get("importance") or 0.7),
                "pinned": False,
                "related_titles": [],
            }
        else:
            existing = grouped[key]
            existing["tags"] = _normalize_tags(existing["tags"] + list(item.get("tags") or []))
            existing["importance"] = max(existing["importance"], float(item.get("importance") or 0.7))

    topics = sorted(grouped.values(), key=lambda t: t["importance"], reverse=True)[:25]
    return {"profile_summary": profile_summary, "topics": topics}


async def synthesize_obsidian_memory_graph(
    llm_client: LLMClient,
    extractions: list[dict[str, Any]],
) -> dict[str, Any]:
    """Synthesize pinned ``Profile.md`` summary and 12–25 compact wikilinked topic notes."""
    core_facts = _dedupe_strings(
        [item for ext in extractions for item in ext.get("core_user_facts", [])],
        max_items=200,
    )
    topic_memories = _dedupe_topic_memories(extractions, max_items=160)

    payload = {
        "core_user_facts": core_facts,
        "topic_memories": topic_memories,
    }
    system_prompt = (
        "You are an Obsidian knowledge-graph architect consolidating extracted companion "
        "memories into compact, BM25-searchable Markdown notes with clean cross-links. "
        "Keep every note dense, factual, and strictly faithful to the source facts. "
        "Return ONLY valid JSON."
    )
    user_prompt = (
        "Consolidate these facts and topic memories into a single compact Obsidian graph.\n"
        "Target 12 to 25 distinct, non-overlapping topic notes covering the full timeline.\n"
        "Every note body MUST be 250-420 characters so it fits inside a 460-char retrieval snippet.\n\n"
        "Return ONLY valid JSON with this exact schema:\n"
        "{\n"
        '  "profile_summary": "Compact 300-420 char pinned core summary of the most essential always-relevant user & relationship facts",\n'
        '  "topics": [\n'
        "    {\n"
        '      "title": "Short 2-4 word searchable title",\n'
        '      "tags": ["tag1", "tag2", "tag3"],\n'
        '      "body": "Dense factual 250-420 char summary",\n'
        '      "importance": 0.8,\n'
        '      "pinned": false,\n'
        '      "related_titles": ["Other Topic Title"]\n'
        "    }\n"
        "  ]\n"
        "}\n\n"
        f"EXTRACTED MEMORIES:\n{json.dumps(payload, ensure_ascii=False, indent=2)}"
    )

    for attempt in range(2):
        raw = await llm_client.chat_completion(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.2 if attempt == 0 else 0.1,
            max_tokens=8000,
        )
        normalized = _normalize_memory_graph(extract_json_object(raw))
        if normalized is not None and len(normalized.get("topics", [])) >= 1:
            return normalized

    return _fallback_memory_graph(core_facts, topic_memories)


def write_distilled_vault(
    vault: ObsidianVaultMemory,
    namespace: str,
    personality_md: str,
    memory_graph: dict[str, Any],
) -> dict[str, int]:
    """Write ``Personality.md``, ``Profile.md``, and ``Topics/*.md`` into ``namespace``.

    Does NOT set ``user_id`` in frontmatter so ``ObsidianVaultMemory._matches_user()``
    matches any incoming handle across Photon, OpenBubbles, Twilio, and ``/hub``.
    Returns strictly numeric stats only.
    """
    vault.write_note(namespace, "Personality.md", personality_md)
    personality_abs, _ = vault._safe_note_path(namespace, "Personality.md", create_dirs=False)

    # Extract body length strictly as an integer metric.
    override = vault.get_active_personality_override(namespace)
    personality_chars = len(override["system_prompt"]) if override else 0
    personality_bytes = personality_abs.stat().st_size if personality_abs.is_file() else 0

    now_iso = _utc_now_iso()
    raw_topics = memory_graph.get("topics") or []

    # Assign unique slugified paths first so cross-note wikilinks resolve accurately.
    used_slugs: set[str] = set()
    assigned: list[dict[str, Any]] = []
    title_to_slug: dict[str, str] = {}

    for entry in raw_topics:
        if not isinstance(entry, dict):
            continue
        title = str(entry.get("title") or "").strip()
        body = str(entry.get("body") or "").strip()
        if not title or not body:
            continue
        base_slug = _slugify(title)
        slug = base_slug
        counter = 2
        while slug.lower() in used_slugs:
            suffix = f"-{counter}"
            slug = f"{base_slug[: max(1, 64 - len(suffix))]}{suffix}"
            counter += 1
        used_slugs.add(slug.lower())
        item = {
            "title": title,
            "slug": slug,
            "rel_path": f"Topics/{slug}.md",
            "tags": _normalize_tags(entry.get("tags")) or ["memory"],
            "body": body[:420],
            "importance": round(_safe_float(entry.get("importance"), 0.75), 2),
            "pinned": bool(entry.get("pinned", False)),
            "related_titles": list(entry.get("related_titles") or []),
        }
        assigned.append(item)
        title_to_slug[title.lower()] = slug

    # Write each Topics/*.md note without user_id so all handles can retrieve it.
    for item in assigned:
        link_targets = ["[[Profile]]"]
        seen_targets = {"profile"}
        for rel_title in item["related_titles"]:
            key = str(rel_title or "").strip().lower()
            target_slug = title_to_slug.get(key)
            if target_slug and target_slug.lower() != item["slug"].lower() and target_slug.lower() not in seen_targets:
                seen_targets.add(target_slug.lower())
                link_targets.append(f"[[Topics/{target_slug}]]")

        frontmatter: dict[str, Any] = {
            "title": item["title"],
            "namespace": namespace,
            "pinned": item["pinned"],
            "importance": item["importance"],
            "tags": item["tags"],
            "source": "blind_distill",
            "updated_at": now_iso,
        }
        note_body = f"{item['body']}\n\nRelated: {', '.join(link_targets)}"
        vault.write_note(namespace, item["rel_path"], _render_markdown(frontmatter, note_body))

    # Write pinned Profile.md with compact summary and wikilink index.
    profile_summary = str(memory_graph.get("profile_summary") or "").strip()
    if not profile_summary:
        profile_summary = "Core user profile and shared context distilled from conversation history."

    profile_links = [f"- [[Topics/{item['slug']}]]" for item in assigned]
    links_block = "\n".join(profile_links) if profile_links else "- None"
    profile_body = f"{profile_summary}\n\n## Links\n{links_block}"
    profile_fm: dict[str, Any] = {
        "title": "Profile",
        "namespace": namespace,
        "pinned": True,
        "importance": 1.0,
        "tags": ["profile", "memory"],
        "source": "blind_distill",
        "updated_at": now_iso,
    }
    vault.write_note(namespace, "Profile.md", _render_markdown(profile_fm, profile_body))
    profile_abs, _ = vault._safe_note_path(namespace, "Profile.md", create_dirs=False)
    profile_bytes = profile_abs.stat().st_size if profile_abs.is_file() else 0

    return {
        "personality_chars": personality_chars,
        "personality_bytes": personality_bytes,
        "profile_bytes": profile_bytes,
        "topic_notes_written": len(assigned),
    }


def _load_checkpoint(path: Path | None, expected_total: int) -> dict[int, dict[str, Any]]:
    if path is None or not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(data, dict) or data.get("total_segments") != expected_total:
        return {}
    raw_segments = data.get("segments")
    if not isinstance(raw_segments, dict):
        return {}
    loaded: dict[int, dict[str, Any]] = {}
    for k, v in raw_segments.items():
        try:
            idx = int(k)
        except ValueError:
            continue
        if 0 <= idx < expected_total and isinstance(v, dict):
            loaded[idx] = _normalize_extraction(v)
    return loaded


def _save_checkpoint(path: Path | None, total: int, results: dict[int, dict[str, Any]]) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "total_segments": total,
        "segments": {str(k): v for k, v in sorted(results.items())},
    }
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    tmp_path.replace(path)


async def distill_to_obsidian(
    *,
    input_path: Path,
    namespace: str,
    vault_path: Path,
    llm_client: LLMClient,
    chunk_size: int = 300_000,
    concurrency: int = 3,
    checkpoint_path: Path | None = None,
    verbose: bool = True,
) -> dict[str, int]:
    """Run blind multi-stage distillation directly into an Obsidian vault namespace."""
    if not input_path.is_file():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    raw_text = input_path.read_text(encoding="utf-8")
    chunks = split_transcript_chunks(raw_text, max_chars=chunk_size)
    if not chunks:
        raise ValueError("Input transcript contains no text content.")

    total = len(chunks)
    completed = _load_checkpoint(checkpoint_path, total)
    if verbose and completed:
        print(f"resumed {len(completed)}/{total} segments from checkpoint", flush=True)

    sem = asyncio.Semaphore(max(1, concurrency))
    lock = asyncio.Lock()

    async def process_one(idx: int, chunk: str) -> None:
        async with sem:
            try:
                ext = await extract_segment(llm_client, chunk, idx, total)
            except Exception as exc:
                raise RuntimeError(
                    f"segment {idx + 1}/{total} failed ({type(exc).__name__})"
                ) from None
            async with lock:
                completed[idx] = ext
                _save_checkpoint(checkpoint_path, total, completed)
                if verbose:
                    print(f"segment {idx + 1}/{total} ok ({len(completed)}/{total})", flush=True)

    pending = [process_one(i, c) for i, c in enumerate(chunks) if i not in completed]
    if pending:
        await asyncio.gather(*pending)

    ordered = [completed[i] for i in range(total)]

    personality_md = await synthesize_personality_markdown(llm_client, ordered)
    if verbose:
        print("personality synthesis complete", flush=True)

    memory_graph = await synthesize_obsidian_memory_graph(llm_client, ordered)
    if verbose:
        print("memory graph synthesis complete", flush=True)

    vault = ObsidianVaultMemory(vault_path)
    stats = write_distilled_vault(vault, namespace, personality_md, memory_graph)

    result: dict[str, int] = {
        "input_chars": len(raw_text),
        "segments_processed": total,
        **stats,
    }
    if verbose:
        print(json.dumps(result, indent=2), flush=True)
    return result


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    settings = get_settings()
    parser = argparse.ArgumentParser(
        description="Blindly distill a transcript .txt file into an Obsidian vault namespace."
    )
    parser.add_argument("--input", type=Path, required=True, help="Path to transcript .txt file")
    parser.add_argument("--namespace", required=True, help="Target Obsidian vault namespace")
    parser.add_argument(
        "--vault-path",
        type=Path,
        default=settings.obsidian_vault_path,
        help="Path to Obsidian vault root (default: OBSIDIAN_VAULT_PATH)",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=300_000,
        help="Max characters per transcript segment (default: 300000)",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=3,
        help="Maximum concurrent segment extraction requests (default: 3)",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Optional JSON checkpoint file path for resumable extraction",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = _parse_args(argv)
    base_settings = get_settings()
    llm_settings = base_settings.model_copy(
        update={"llm_timeout_seconds": 180.0, "llm_max_retries": 3}
    )
    llm_client = LLMClient(llm_settings)
    asyncio.run(
        distill_to_obsidian(
            input_path=args.input,
            namespace=args.namespace,
            vault_path=args.vault_path,
            llm_client=llm_client,
            chunk_size=args.chunk_size,
            concurrency=args.concurrency,
            checkpoint_path=args.checkpoint,
            verbose=True,
        )
    )


if __name__ == "__main__":
    main()
