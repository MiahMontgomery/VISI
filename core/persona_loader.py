"""Dynamic YAML persona configuration loader and registry.

Strictly decouples agent personalities, handles, memory namespaces, voice IDs,
proactive schedules, and audio SFX allowlists from the core engine.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Sequence

import yaml
from apscheduler.triggers.cron import CronTrigger
from pydantic import BaseModel, Field, field_validator

_AGENT_ID_RE = re.compile(r"^[a-zA-Z0-9_-]+$")
_SFX_TAG_RE = re.compile(r"^[a-zA-Z0-9_-]+$")


class PersonaConfig(BaseModel):
    """Schema for a single external agent profile loaded from YAML."""

    agent_id: str
    display_name: str
    system_prompt: str
    apple_id_handle: str
    memory_namespace: str
    voice_model_id: str
    proactive_schedule_cron: str | None = None
    available_sfx_tags: list[str] = Field(default_factory=list)

    # Optional enrichment fields
    communication_style_rules: list[str] = Field(default_factory=list)
    proactive_prompt: str = (
        "Send a brief, warm, context-aware check-in based on recent memory."
    )
    default_chat_guid: str | None = None
    group_trigger_aliases: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("agent_id")
    @classmethod
    def _validate_agent_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned or not _AGENT_ID_RE.match(cleaned):
            raise ValueError(
                f"Invalid agent_id {value!r}: must match ^[a-zA-Z0-9_-]+$"
            )
        return cleaned

    @field_validator(
        "display_name", "system_prompt", "apple_id_handle", "memory_namespace", "voice_model_id"
    )
    @classmethod
    def _validate_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field must not be empty.")
        return cleaned

    @field_validator("available_sfx_tags", mode="before")
    @classmethod
    def _normalize_sfx_tags(cls, value: Any) -> list[str]:
        if value is None:
            return []
        if not isinstance(value, list):
            raise ValueError("available_sfx_tags must be a list of tag strings.")
        seen: set[str] = set()
        normalized: list[str] = []
        for item in value:
            tag = str(item).strip().lower()
            if not tag:
                continue
            if not _SFX_TAG_RE.match(tag):
                raise ValueError(f"Invalid SFX tag {item!r}: use letters, digits, '_' or '-'.")
            if tag not in seen:
                seen.add(tag)
                normalized.append(tag)
        return normalized

    @field_validator("proactive_schedule_cron", mode="before")
    @classmethod
    def _validate_cron(cls, value: Any) -> str | None:
        if value is None:
            return None
        expr = str(value).strip()
        if not expr:
            return None
        parts = expr.split()
        if len(parts) != 5:
            raise ValueError(
                f"Invalid proactive_schedule_cron {expr!r}: expected 5 crontab fields."
            )
        CronTrigger.from_crontab(expr)
        return expr

    @field_validator("group_trigger_aliases", mode="before")
    @classmethod
    def _normalize_aliases(cls, value: Any) -> list[str]:
        if value is None:
            return []
        if not isinstance(value, list):
            raise ValueError("group_trigger_aliases must be a list.")
        return [str(item).strip() for item in value if str(item).strip()]

    def render_system_prompt(self, extra_context: str = "") -> str:
        """Assemble the effective system prompt including style rules and SFX tags."""
        sections: list[str] = [self.system_prompt.strip()]

        if self.communication_style_rules:
            rules_text = "\n".join(f"- {rule.strip()}" for rule in self.communication_style_rules)
            sections.append(f"Communication Style Rules:\n{rules_text}")

        if self.available_sfx_tags:
            tags_csv = ", ".join(f"[SFX: {tag}]" for tag in self.available_sfx_tags)
            sections.append(
                f"Optional Audio Cue Tags (only use when expressive and helpful): {tags_csv}"
            )

        if extra_context.strip():
            sections.append(extra_context.strip())

        return "\n\n".join(sections)


class PersonaRegistry:
    """In-memory registry loading all `*.yaml` / `*.yml` persona profiles dynamically."""

    def __init__(
        self,
        personas_dir: Path | str,
        extra_dirs: Sequence[Path | str] | None = None,
    ) -> None:
        self.personas_dir = Path(personas_dir)
        self.extra_dirs = [Path(d) for d in (extra_dirs or [])]
        self._by_id: dict[str, PersonaConfig] = {}
        self._by_handle: dict[str, PersonaConfig] = {}
        self._by_namespace: dict[str, PersonaConfig] = {}

    def _load_dir_files(self, directory: Path) -> list[tuple[Path, PersonaConfig]]:
        if not directory.exists():
            return []
        yaml_files = sorted(
            [
                *directory.glob("*.yaml"),
                *directory.glob("*.yml"),
            ],
            key=lambda p: p.name.lower(),
        )
        loaded: list[tuple[Path, PersonaConfig]] = []
        for path in yaml_files:
            try:
                raw = yaml.safe_load(path.read_text(encoding="utf-8"))
            except yaml.YAMLError as exc:
                raise ValueError(f"Invalid YAML in persona file {path}: {exc}") from exc
            if not isinstance(raw, dict):
                raise ValueError(f"Persona file {path} must contain a YAML mapping.")
            loaded.append((path, PersonaConfig.model_validate(raw)))
        return loaded

    def load_all(self) -> dict[str, PersonaConfig]:
        """Load and validate all persona YAML files from `personas_dir` and `extra_dirs`."""
        by_id: dict[str, PersonaConfig] = {}
        by_handle: dict[str, PersonaConfig] = {}
        by_namespace: dict[str, PersonaConfig] = {}

        dirs = [self.personas_dir, *self.extra_dirs]
        for directory in dirs:
            seen_in_dir: set[str] = set()
            for path, persona in self._load_dir_files(directory):
                if persona.agent_id in seen_in_dir:
                    raise ValueError(
                        f"Duplicate agent_id {persona.agent_id!r} detected in {path}."
                    )
                seen_in_dir.add(persona.agent_id)

                # Allow extra_dirs to override an existing agent_id from an earlier directory
                previous = by_id.get(persona.agent_id)
                if previous is not None:
                    prev_handle = previous.apple_id_handle.strip().lower()
                    if by_handle.get(prev_handle) is previous:
                        by_handle.pop(prev_handle, None)
                    if by_namespace.get(previous.memory_namespace) is previous:
                        by_namespace.pop(previous.memory_namespace, None)

                norm_handle = persona.apple_id_handle.strip().lower()
                if norm_handle in by_handle:
                    raise ValueError(
                        f"Duplicate apple_id_handle {persona.apple_id_handle!r} detected in {path}."
                    )

                if persona.memory_namespace in by_namespace:
                    raise ValueError(
                        f"Duplicate memory_namespace {persona.memory_namespace!r} detected in {path}."
                    )

                by_id[persona.agent_id] = persona
                by_handle[norm_handle] = persona
                by_namespace[persona.memory_namespace] = persona

        self._by_id = by_id
        self._by_handle = by_handle
        self._by_namespace = by_namespace
        return dict(self._by_id)

    def reload(self) -> dict[str, PersonaConfig]:
        """Reload all persona definitions from disk."""
        return self.load_all()

    def get(self, agent_id: str) -> PersonaConfig | None:
        return self._by_id.get(agent_id)

    def require(self, agent_id: str) -> PersonaConfig:
        persona = self.get(agent_id)
        if persona is None:
            raise KeyError(f"Unknown agent_id: {agent_id!r}")
        return persona

    def get_by_handle(self, apple_id_handle: str) -> PersonaConfig | None:
        return self._by_handle.get(apple_id_handle.strip().lower())

    def get_by_namespace(self, memory_namespace: str) -> PersonaConfig | None:
        return self._by_namespace.get(memory_namespace.strip())

    def list_personas(self) -> list[PersonaConfig]:
        return list(self._by_id.values())

    def _matches_mention(self, text: str, persona: PersonaConfig) -> bool:
        candidates: list[str] = [
            f"@{persona.agent_id}",
            f"@{persona.display_name}",
            *persona.group_trigger_aliases,
        ]
        for candidate in candidates:
            token = candidate.strip()
            if not token:
                continue
            pattern = r"(?<![\w])" + re.escape(token) + r"(?![\w])"
            if re.search(pattern, text, flags=re.IGNORECASE):
                return True
        return False

    def resolve_group_targets(
        self,
        text: str,
        participant_handles: Sequence[str] | None = None,
    ) -> list[PersonaConfig]:
        """Determine which personas should respond to a group chat message.

        Prefers explicit @agent_id / @display_name / alias mentions. If none are
        present, falls back to personas matching the provided participant handles.
        """
        explicit_matches = [
            persona
            for persona in self._by_id.values()
            if self._matches_mention(text or "", persona)
        ]
        if explicit_matches:
            return explicit_matches

        if not participant_handles:
            return []

        norm_handles = {h.strip().lower() for h in participant_handles if h and h.strip()}
        return [
            persona
            for persona in self._by_id.values()
            if persona.apple_id_handle.strip().lower() in norm_handles
        ]
