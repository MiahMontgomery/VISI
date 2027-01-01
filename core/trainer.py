"""In-chat iMessage training commands and automatic passive background learning.

Lets users teach any persona directly inside its text thread via slash/OOC
commands (`/train`, `/remember`, `/undo-train`, `/help-train`, `(OOC: ...)`)
and quietly consolidates durable facts, communication style preferences, and
topic notes into that persona's isolated Obsidian vault every N exchanges.
"""

from __future__ import annotations

import logging
import re
from datetime import datetime, timezone
from typing import Any

from brain.llm_client import LLMClient, extract_json_object
from core.persona_loader import PersonaConfig
from memory.mem0_client import AgentMemoryStore

logger = logging.getLogger(__name__)

_LEARNED_RULES_HEADING = "## Learned Rules (from chat)"
_AUTO_FACTS_HEADING = "## Learned Facts (auto)"
_CORE_FACTS_HEADING = "## Core Facts"

_COMMAND_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("train", re.compile(r"^/(?:train|style)(?:\s+(.*))?$", re.IGNORECASE | re.DOTALL)),
    ("train", re.compile(r"^\(\s*ooc\s*:\s*(.*?)\s*\)$", re.IGNORECASE | re.DOTALL)),
    ("train", re.compile(r"^ooc\s*:\s*(.+)$", re.IGNORECASE | re.DOTALL)),
    ("remember", re.compile(r"^/(?:remember|pin)(?:\s+(.*))?$", re.IGNORECASE | re.DOTALL)),
    ("undo_train", re.compile(r"^/(?:undo-train|untrain)\s*$", re.IGNORECASE)),
    ("help", re.compile(r"^/(?:help-train|commands)\s*$", re.IGNORECASE)),
]


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def parse_training_command(text: str) -> tuple[str, str] | None:
    """Return `(command, argument)` if `text` is a training command, else `None`."""
    cleaned = (text or "").strip()
    if not cleaned:
        return None
    for cmd, pattern in _COMMAND_PATTERNS:
        match = pattern.match(cleaned)
        if match:
            arg = match.group(1).strip() if match.lastindex else ""
            return cmd, arg
    return None


def _split_frontmatter_and_body(raw: str, fallback_title: str) -> tuple[dict[str, Any], str]:
    from memory.obsidian_vault import _parse_markdown

    fm, body, _, _ = _parse_markdown(raw, fallback_title=fallback_title)
    return dict(fm), body


def _find_section_bounds(lines: list[str], heading: str) -> tuple[int, int] | None:
    target = heading.strip().lower()
    start = -1
    for idx, line in enumerate(lines):
        if line.strip().lower() == target:
            start = idx
            break
    if start == -1:
        return None
    end = len(lines)
    for idx in range(start + 1, len(lines)):
        if lines[idx].strip().startswith("## "):
            end = idx
            break
    return start, end


def _bullet_exists(body: str, candidate: str) -> bool:
    norm = re.sub(r"\s+", " ", candidate.strip().lower())
    for line in body.splitlines():
        s = line.strip()
        if s.startswith("- "):
            existing = re.sub(r"\s+", " ", s[2:].strip().lower())
            if existing == norm:
                return True
    return False


def _append_bullet_to_section(body: str, heading: str, item_text: str) -> str:
    cleaned_item = re.sub(r"\s+", " ", item_text.strip())
    bullet = f"- {cleaned_item}"
    lines = body.splitlines()
    bounds = _find_section_bounds(lines, heading)
    if bounds is None:
        trimmed = body.rstrip()
        if trimmed:
            return f"{trimmed}\n\n{heading}\n{bullet}"
        return f"{heading}\n{bullet}"
    _, end = bounds
    insert_at = end
    while insert_at > bounds[0] + 1 and not lines[insert_at - 1].strip():
        insert_at -= 1
    new_lines = [*lines[:insert_at], bullet, *lines[insert_at:]]
    return "\n".join(new_lines).strip()


def _append_rule_to_personality(vault: Any, namespace: str, rule_text: str) -> bool:
    from memory.obsidian_vault import _render_markdown

    vault.ensure_starter_profile(namespace)
    note = vault.read_note(namespace, "Personality.md")
    fm, body = _split_frontmatter_and_body(note["content"], fallback_title="Personality")
    if _bullet_exists(body, rule_text):
        return False

    if not bool(fm.get("active", False)):
        fm["active"] = True
        fm["mode"] = "append"
    fm["updated_at"] = _utc_now_iso()
    new_body = _append_bullet_to_section(body, _LEARNED_RULES_HEADING, rule_text)
    vault.write_note(namespace, "Personality.md", _render_markdown(fm, new_body))
    return True


def _undo_last_learned_rule(vault: Any, namespace: str) -> str | None:
    from memory.obsidian_vault import _render_markdown

    try:
        note = vault.read_note(namespace, "Personality.md")
    except FileNotFoundError:
        return None
    fm, body = _split_frontmatter_and_body(note["content"], fallback_title="Personality")
    lines = body.splitlines()
    bounds = _find_section_bounds(lines, _LEARNED_RULES_HEADING)
    if bounds is None:
        return None
    start, end = bounds
    remove_idx = -1
    for idx in range(end - 1, start, -1):
        if lines[idx].strip().startswith("- "):
            remove_idx = idx
            break
    if remove_idx == -1:
        return None
    removed_text = lines[remove_idx].strip()[2:].strip()
    del lines[remove_idx]
    fm["updated_at"] = _utc_now_iso()
    vault.write_note(namespace, "Personality.md", _render_markdown(fm, "\n".join(lines).strip()))
    return removed_text


def _append_fact_to_profile(
    vault: Any,
    namespace: str,
    fact_text: str,
    section: str = _CORE_FACTS_HEADING,
) -> bool:
    from memory.obsidian_vault import _render_markdown

    vault.ensure_starter_profile(namespace)
    note = vault.read_note(namespace, "Profile.md")
    fm, body = _split_frontmatter_and_body(note["content"], fallback_title="Profile")
    if _bullet_exists(body, fact_text):
        return False
    fm["updated_at"] = _utc_now_iso()
    new_body = _append_bullet_to_section(body, section, fact_text)
    vault.write_note(namespace, "Profile.md", _render_markdown(fm, new_body))
    return True


class InChatTrainer:
    """Handles explicit in-chat training commands and periodic passive memory extraction."""

    def __init__(
        self,
        memory_store: AgentMemoryStore,
        llm_client: LLMClient,
        passive_interval: int = 6,
    ) -> None:
        self.memory_store = memory_store
        self.llm_client = llm_client
        self.passive_interval = passive_interval
        self._turn_counts: dict[str, int] = {}

    def handle_command(self, persona: PersonaConfig, text: str) -> str | None:
        """Intercept training commands and return an instant reply, or None for normal chat."""
        parsed = parse_training_command(text)
        if parsed is None:
            return None
        cmd, arg = parsed
        vault = self.memory_store.obsidian_vault
        ns = persona.memory_namespace

        if cmd == "help":
            return (
                "Training commands:\n"
                "/train <rule> — add a permanent style or personality rule\n"
                "/remember <fact> — pin a permanent fact to Profile.md\n"
                "/undo-train — remove the last learned rule\n"
                "(OOC: <rule>) — same as /train"
            )

        if cmd == "train":
            if not arg:
                return "Usage: /train <style or personality rule>"
            if vault is not None:
                added = _append_rule_to_personality(vault, ns, arg)
                if not added:
                    return f"Already in {persona.display_name}'s Personality.md."
                return f"Saved to {persona.display_name}'s Personality.md: {arg}"
            self.memory_store.add_memory(
                ns,
                f"[style rule] {arg}",
                metadata={"kind": "style_rule"},
            )
            return f"Saved style rule for {persona.display_name}: {arg}"

        if cmd == "remember":
            if not arg:
                return "Usage: /remember <fact to pin>"
            if vault is not None:
                added = _append_fact_to_profile(vault, ns, arg, section=_CORE_FACTS_HEADING)
                if not added:
                    return f"Already pinned in {persona.display_name}'s Profile.md."
                return f"Pinned to {persona.display_name}'s Profile.md: {arg}"
            self.memory_store.add_memory(
                ns,
                f"[pinned fact] {arg}",
                metadata={"kind": "pinned_fact"},
            )
            return f"Pinned fact for {persona.display_name}: {arg}"

        if cmd == "undo_train":
            if vault is None:
                return "Undo requires the Obsidian vault memory backend."
            removed = _undo_last_learned_rule(vault, ns)
            if removed is None:
                return f"No learned rules to undo for {persona.display_name} yet."
            return f"Removed last learned rule: {removed}"

        return None

    async def maybe_consolidate(
        self,
        persona: PersonaConfig,
        user_id: str = "default",
    ) -> dict[str, Any] | None:
        """Periodically extract durable facts, style preferences, and topics from recent chat."""
        if self.passive_interval <= 0:
            return None
        vault = self.memory_store.obsidian_vault
        if vault is None:
            return None

        ns = persona.memory_namespace
        count = self._turn_counts.get(ns, 0) + 1
        if count < self.passive_interval:
            self._turn_counts[ns] = count
            return None
        self._turn_counts[ns] = 0

        try:
            turns = self.memory_store.get_recent_conversation_turns(
                ns,
                user_id=user_id,
                max_turns=12,
            )
            if len(turns) < 4:
                return None

            transcript = "\n".join(
                f"{'User' if t['role'] == 'user' else persona.display_name}: {t['content']}"
                for t in turns
            )
            extraction = await self.llm_client.chat_completion(
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Extract ONLY genuinely new, durable user facts, explicit user "
                            "style/tone preferences, and an optional topic summary from the "
                            "conversation snippet. Do not invent facts or include fleeting chatter. "
                            'Return ONLY valid JSON: {"new_facts": [], "style_preferences": [], '
                            '"topic_note": null} where topic_note is either null or '
                            '{"title": "Short Title", "summary": "2-4 sentence summary"}. '
                            "Max 3 new_facts, max 2 style_preferences."
                        ),
                    },
                    {"role": "user", "content": transcript},
                ],
                temperature=0.2,
                max_tokens=450,
            )
            parsed = extract_json_object(extraction)
            if not parsed:
                return None

            facts_added = 0
            for fact in (parsed.get("new_facts") or [])[:3]:
                cleaned = str(fact).strip()
                if cleaned and _append_fact_to_profile(
                    vault, ns, cleaned, section=_AUTO_FACTS_HEADING
                ):
                    facts_added += 1

            rules_added = 0
            for pref in (parsed.get("style_preferences") or [])[:2]:
                cleaned = str(pref).strip()
                if cleaned and _append_rule_to_personality(vault, ns, cleaned):
                    rules_added += 1

            topic_written = None
            topic = parsed.get("topic_note")
            if isinstance(topic, dict):
                title = str(topic.get("title") or "").strip()
                summary = str(topic.get("summary") or "").strip()
                if title and summary:
                    from memory.obsidian_vault import _render_markdown, _slugify

                    rel_path = f"Topics/{_slugify(title)}.md"
                    fm = {
                        "title": title,
                        "namespace": ns,
                        "tags": ["topic", "auto"],
                        "pinned": False,
                        "updated_at": _utc_now_iso(),
                    }
                    body = f"# {title}\n\nRelated: [[Profile]]\n\n{summary}"
                    vault.write_note(ns, rel_path, _render_markdown(fm, body))
                    topic_written = rel_path

            logger.info(
                "Passive learning complete ns=%s facts_added=%d rules_added=%d topic=%s",
                ns,
                facts_added,
                rules_added,
                bool(topic_written),
            )
            return {
                "namespace": ns,
                "facts_added": facts_added,
                "rules_added": rules_added,
                "topic_written": topic_written,
            }
        except Exception:
            logger.exception("Passive learning failed ns=%s", ns)
            return None
