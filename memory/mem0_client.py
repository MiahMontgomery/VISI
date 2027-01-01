"""Mem0-compatible long-term memory client with strict namespace isolation.

Supports:
- Injected ``mem0`` client instance (useful for testing or custom wiring)
- ``mem0_cloud`` via ``mem0.MemoryClient``
- ``mem0_local`` via ``mem0.Memory.from_config(...)``
- ``sqlite_fallback``: zero-dependency local persistent SQLite store with strict
  ``WHERE namespace = ?`` isolation and token-overlap relevance ranking when
  ``mem0ai`` is not installed or running in offline local-first mode.
"""

from __future__ import annotations

import json
import re
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from config import Settings

_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+")


class MemoryRecord(BaseModel):
    """Normalized memory entry returned by `AgentMemoryStore`."""

    id: str
    namespace: str
    user_id: str
    text: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: str
    score: float | None = None


def _validate_namespace(namespace: str) -> str:
    cleaned = (namespace or "").strip()
    if not cleaned:
        raise ValueError("Memory namespace must be a non-empty string.")
    return cleaned


def _scoped_user_id(namespace: str, user_id: str) -> str:
    return f"{namespace}::{user_id}"


def _content_to_text(content: str | list[dict[str, str]]) -> str:
    if isinstance(content, str):
        return content.strip()
    lines: list[str] = []
    for msg in content:
        role = str(msg.get("role", "user")).strip()
        text = str(msg.get("content", "")).strip()
        if text:
            lines.append(f"{role}: {text}")
    return "\n".join(lines).strip()


def _tokenize(text: str) -> set[str]:
    return {tok.lower() for tok in _TOKEN_RE.findall(text or "") if len(tok) > 1}


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class AgentMemoryStore:
    """Namespace-isolated long-term memory store backed by Mem0 or SQLite fallback."""

    def __init__(
        self,
        *,
        backend: Literal["sqlite_fallback", "obsidian_vault", "mem0_local", "mem0_cloud"] = "sqlite_fallback",
        sqlite_path: Path | str = Path("data/memory.db"),
        obsidian_vault_path: Path | str = Path("data/vault"),
        mem0_client: Any | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.sqlite_path = Path(sqlite_path)
        self.obsidian_vault_path = Path(obsidian_vault_path)
        self._mem0: Any | None = mem0_client
        self._obsidian: Any | None = None
        self.backend = "mem0_injected" if mem0_client is not None else backend

        if self._mem0 is None and backend == "obsidian_vault":
            from memory.obsidian_vault import ObsidianVaultMemory

            self._obsidian = ObsidianVaultMemory(self.obsidian_vault_path)
            self.backend = "obsidian_vault"
        elif self._mem0 is None and backend == "mem0_cloud":
            self._mem0 = self._init_mem0_cloud(settings)
        elif self._mem0 is None and backend == "mem0_local":
            self._mem0 = self._init_mem0_local(settings)

        if self._mem0 is None and self._obsidian is None:
            self.backend = "sqlite_fallback"
            self._init_sqlite()

    @property
    def obsidian_vault(self) -> Any | None:
        return self._obsidian

    @classmethod
    def from_settings(cls, settings: Settings) -> "AgentMemoryStore":
        return cls(
            backend=settings.mem0_backend,
            sqlite_path=settings.mem0_sqlite_path,
            obsidian_vault_path=settings.obsidian_vault_path,
            settings=settings,
        )

    def _init_mem0_cloud(self, settings: Settings | None) -> Any | None:
        try:
            from mem0 import MemoryClient  # type: ignore[import-not-found]
        except ImportError:
            return None
        api_key = settings.mem0_api_key if settings else ""
        if not api_key:
            return None
        return MemoryClient(api_key=api_key)

    def _init_mem0_local(self, settings: Settings | None) -> Any | None:
        try:
            from mem0 import Memory  # type: ignore[import-not-found]
        except ImportError:
            return None
        vector_path = str(settings.mem0_vector_store_path) if settings else "data/qdrant"
        config: dict[str, Any] = {
            "vector_store": {
                "provider": "qdrant",
                "config": {
                    "collection_name": "visi_agent_memories",
                    "path": vector_path,
                },
            }
        }
        if settings:
            config["llm"] = {
                "provider": "openai",
                "config": {
                    "model": settings.text_model,
                    "api_key": settings.llm_api_key or "not-required",
                    "openai_base_url": settings.llm_base_url,
                },
            }
            config["embedder"] = {
                "provider": "openai",
                "config": {
                    "model": settings.mem0_embedding_model,
                    "api_key": settings.llm_api_key or "not-required",
                    "openai_base_url": settings.llm_base_url,
                },
            }
        return Memory.from_config(config)

    def _connect_sqlite(self) -> sqlite3.Connection:
        self.sqlite_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.sqlite_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_sqlite(self) -> None:
        with self._connect_sqlite() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS agent_memories (
                    id TEXT PRIMARY KEY,
                    namespace TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    text TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_agent_memories_ns_user
                ON agent_memories (namespace, user_id, created_at DESC)
                """
            )
            conn.commit()

    def add_memory(
        self,
        namespace: str,
        content: str | list[dict[str, str]],
        user_id: str = "default",
        metadata: dict[str, Any] | None = None,
    ) -> MemoryRecord:
        ns = _validate_namespace(namespace)
        text = _content_to_text(content)
        if not text:
            raise ValueError("Memory content must not be empty.")
        meta = dict(metadata or {})
        meta["namespace"] = ns
        created_at = _utc_now_iso()

        if self._obsidian is not None:
            return self._obsidian.add_memory(ns, content, user_id=user_id, metadata=meta)

        if self._mem0 is not None:
            result = self._mem0.add(
                content,
                user_id=_scoped_user_id(ns, user_id),
                agent_id=ns,
                metadata=meta,
            )
            record_id = self._extract_mem0_id(result) or str(uuid.uuid4())
            return MemoryRecord(
                id=record_id,
                namespace=ns,
                user_id=user_id,
                text=text,
                metadata=meta,
                created_at=created_at,
            )

        record_id = str(uuid.uuid4())
        with self._connect_sqlite() as conn:
            conn.execute(
                """
                INSERT INTO agent_memories (id, namespace, user_id, text, metadata_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (record_id, ns, user_id, text, json.dumps(meta), created_at),
            )
            conn.commit()

        return MemoryRecord(
            id=record_id,
            namespace=ns,
            user_id=user_id,
            text=text,
            metadata=meta,
            created_at=created_at,
        )

    def _extract_mem0_id(self, result: Any) -> str | None:
        if isinstance(result, dict):
            if "id" in result:
                return str(result["id"])
            results = result.get("results")
            if isinstance(results, list) and results and isinstance(results[0], dict):
                return str(results[0].get("id")) if results[0].get("id") else None
        elif isinstance(result, list) and result and isinstance(result[0], dict):
            return str(result[0].get("id")) if result[0].get("id") else None
        return None

    def _normalize_mem0_items(
        self, raw: Any, namespace: str, user_id: str
    ) -> list[MemoryRecord]:
        items: list[dict[str, Any]] = []
        if isinstance(raw, dict) and isinstance(raw.get("results"), list):
            items = [i for i in raw["results"] if isinstance(i, dict)]
        elif isinstance(raw, list):
            items = [i for i in raw if isinstance(i, dict)]

        records: list[MemoryRecord] = []
        for item in items:
            meta = dict(item.get("metadata") or {})
            item_ns = meta.get("namespace") or item.get("agent_id")
            if item_ns is not None and item_ns != namespace:
                # Strict namespace guard even if backend mis-scopes
                continue
            text = str(item.get("memory") or item.get("text") or "").strip()
            if not text:
                continue
            records.append(
                MemoryRecord(
                    id=str(item.get("id") or uuid.uuid4()),
                    namespace=namespace,
                    user_id=user_id,
                    text=text,
                    metadata={**meta, "namespace": namespace},
                    created_at=str(item.get("created_at") or _utc_now_iso()),
                    score=float(item["score"]) if item.get("score") is not None else None,
                )
            )
        return records

    def search_memories(
        self,
        namespace: str,
        query: str,
        user_id: str = "default",
        limit: int = 5,
    ) -> list[MemoryRecord]:
        ns = _validate_namespace(namespace)
        if self._obsidian is not None:
            return self._obsidian.search_memories(ns, query, user_id=user_id, limit=limit)
        if self._mem0 is not None:
            raw = self._mem0.search(
                query,
                user_id=_scoped_user_id(ns, user_id),
                agent_id=ns,
                limit=limit,
            )
            return self._normalize_mem0_items(raw, ns, user_id)[:limit]

        query_tokens = _tokenize(query)
        with self._connect_sqlite() as conn:
            rows = conn.execute(
                """
                SELECT id, namespace, user_id, text, metadata_json, created_at
                FROM agent_memories
                WHERE namespace = ? AND user_id = ?
                ORDER BY created_at DESC
                """,
                (ns, user_id),
            ).fetchall()

        scored: list[tuple[float, MemoryRecord]] = []
        for row in rows:
            text = row["text"]
            if query_tokens:
                mem_tokens = _tokenize(text)
                overlap = len(query_tokens & mem_tokens)
                substring_bonus = 0.5 if query.strip().lower() in text.lower() else 0.0
                score = (overlap / max(len(query_tokens), 1)) + substring_bonus
            else:
                score = 1.0
            record = MemoryRecord(
                id=row["id"],
                namespace=row["namespace"],
                user_id=row["user_id"],
                text=text,
                metadata=json.loads(row["metadata_json"]),
                created_at=row["created_at"],
                score=round(score, 4),
            )
            scored.append((score, record))

        scored.sort(key=lambda pair: (pair[0], pair[1].created_at), reverse=True)
        return [record for _, record in scored[:limit]]

    def get_recent_memories(
        self,
        namespace: str,
        user_id: str = "default",
        limit: int = 10,
    ) -> list[MemoryRecord]:
        ns = _validate_namespace(namespace)
        if self._obsidian is not None:
            return self._obsidian.get_recent_memories(ns, user_id=user_id, limit=limit)
        if self._mem0 is not None:
            raw = self._mem0.get_all(
                user_id=_scoped_user_id(ns, user_id),
                agent_id=ns,
                limit=limit,
            )
            return self._normalize_mem0_items(raw, ns, user_id)[:limit]

        with self._connect_sqlite() as conn:
            rows = conn.execute(
                """
                SELECT id, namespace, user_id, text, metadata_json, created_at
                FROM agent_memories
                WHERE namespace = ? AND user_id = ?
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (ns, user_id, limit),
            ).fetchall()

        return [
            MemoryRecord(
                id=row["id"],
                namespace=row["namespace"],
                user_id=row["user_id"],
                text=row["text"],
                metadata=json.loads(row["metadata_json"]),
                created_at=row["created_at"],
            )
            for row in rows
        ]

    def get_recent_conversation_turns(
        self,
        namespace: str,
        user_id: str = "default",
        max_turns: int = 16,
    ) -> list[dict[str, str]]:
        """Return recent chronological chat turns for short-term conversational continuity."""
        ns = _validate_namespace(namespace)
        if self._obsidian is not None:
            return self._obsidian.get_recent_conversation_turns(
                ns, user_id=user_id, max_turns=max_turns
            )
        if self._mem0 is not None or max_turns <= 0:
            return []

        with self._connect_sqlite() as conn:
            rows = conn.execute(
                """
                SELECT text
                FROM agent_memories
                WHERE namespace = ? AND user_id IN (?, 'default')
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (ns, user_id, max_turns),
            ).fetchall()

        turns: list[dict[str, str]] = []
        for row in reversed(rows):
            entry = (row["text"] or "").strip()
            if entry.startswith("[proactive check-in] "):
                msg = entry[len("[proactive check-in] ") :].strip()
                if msg:
                    turns.append({"role": "assistant", "content": msg})
                continue
            match = re.match(
                r"^User:\s*(.*?)\s*(?:\||\n)\s*Assistant:\s*(.*)$",
                entry,
                re.DOTALL,
            )
            if match:
                u_text = match.group(1).strip()
                a_text = match.group(2).strip()
                if u_text:
                    turns.append({"role": "user", "content": u_text})
                if a_text:
                    turns.append({"role": "assistant", "content": a_text})
        return turns[-max_turns:]

    def apply_vault_personality(self, persona: Any) -> Any:
        """Apply an active Obsidian `Personality.md` override to `persona` when present."""
        if self._obsidian is None:
            return persona
        override = self._obsidian.get_active_personality_override(persona.memory_namespace)
        if override is None:
            return persona
        updates: dict[str, Any] = {}
        if override["display_name"]:
            updates["display_name"] = override["display_name"]
        if override["mode"] == "append":
            updates["system_prompt"] = (
                f"{persona.system_prompt.strip()}\n\n{override['system_prompt']}"
            )
            if override["proactive_prompt"]:
                updates["proactive_prompt"] = override["proactive_prompt"]
        else:
            updates["system_prompt"] = override["system_prompt"]
            updates["communication_style_rules"] = []
            updates["proactive_prompt"] = override["proactive_prompt"] or (
                "Send a brief, natural check-in in your voice referencing recent "
                "conversation or memory."
            )
        return persona.model_copy(update=updates)

    def delete_namespace(self, namespace: str) -> int:
        ns = _validate_namespace(namespace)
        if self._obsidian is not None:
            return self._obsidian.delete_namespace(ns)
        if self._mem0 is not None:
            if hasattr(self._mem0, "delete_all"):
                self._mem0.delete_all(agent_id=ns)
            return 0

        with self._connect_sqlite() as conn:
            cursor = conn.execute(
                "DELETE FROM agent_memories WHERE namespace = ?",
                (ns,),
            )
            conn.commit()
            return int(cursor.rowcount or 0)
