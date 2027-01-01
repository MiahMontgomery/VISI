"""Zero-LLM Obsidian Flavored Markdown vault memory backend.

Stores per-persona memories as plain Markdown files inside
``<vault_path>/<namespace>/`` with YAML frontmatter, ``#tags``, and
``[[wikilinks]]``. Retrieval uses local BM25-style weighted keyword matching
plus 1-hop wikilink/backlink graph propagation — zero extra LLM or embedding
calls required.
"""

from __future__ import annotations

import json
import math
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from memory.mem0_client import MemoryRecord, _content_to_text, _validate_namespace

_SAFE_NS_RE = re.compile(r"[^A-Za-z0-9._-]+")
_FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*(?:\n|$)", re.DOTALL)
_WIKILINK_RE = re.compile(r"\[\[([^\[\]|#^]+)(?:[#^|][^\[\]]*)?\]\]")
_INLINE_TAG_RE = re.compile(r"(?<!\w)#([A-Za-z][A-Za-z0-9_/-]*)")
_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+")
_SLUG_RE = re.compile(r"[^A-Za-z0-9]+")
_DAILY_BULLET_RE = re.compile(r"^-\s*\*\*[^*]+\*\*\s*[—-]\s*(.+)$")
_EXCHANGE_RE = re.compile(r"^User:\s*(.*?)\s*(?:\||\n)\s*Assistant:\s*(.*)$", re.DOTALL)


def _format_snippet(note: dict[str, Any], max_chars: int = 460) -> str:
    cleaned = note["body"].replace("\n", " ").strip()
    if len(cleaned) <= max_chars:
        return cleaned
    if note["path"].startswith("Daily/") or "daily" in note["tags"]:
        return "..." + cleaned[-(max_chars - 3) :].lstrip()
    return cleaned[: max_chars - 3].rstrip() + "..."


def _parse_daily_entry_turns(raw_entry: str) -> list[dict[str, str]]:
    entry = (raw_entry or "").strip()
    bullet_match = _DAILY_BULLET_RE.match(entry)
    if bullet_match:
        entry = bullet_match.group(1).strip()
    if not entry:
        return []
    if entry.startswith("[proactive check-in] "):
        content = entry[len("[proactive check-in] ") :].strip()
        return [{"role": "assistant", "content": content}] if content else []
    exchange = _EXCHANGE_RE.match(entry)
    if exchange:
        u_text = exchange.group(1).strip()
        a_text = exchange.group(2).strip()
        turns: list[dict[str, str]] = []
        if u_text:
            turns.append({"role": "user", "content": u_text})
        if a_text:
            turns.append({"role": "assistant", "content": a_text})
        return turns
    return []


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _utc_now_iso() -> str:
    return _utc_now().isoformat()


def _tokenize_list(text: str) -> list[str]:
    return [tok.lower() for tok in _TOKEN_RE.findall(text or "") if len(tok) > 1]


def _parse_markdown(raw: str, fallback_title: str) -> tuple[dict[str, Any], str, list[str], list[str]]:
    """Split frontmatter from body and extract normalized tags & wikilinks."""
    frontmatter: dict[str, Any] = {}
    body = raw or ""
    match = _FRONTMATTER_RE.match(body)
    if match:
        try:
            loaded = yaml.safe_load(match.group(1))
            if isinstance(loaded, dict):
                frontmatter = loaded
        except yaml.YAMLError:
            frontmatter = {}
        body = body[match.end() :]

    raw_tags = frontmatter.get("tags")
    tags: list[str] = []
    if isinstance(raw_tags, list):
        tags.extend(str(t).strip().lstrip("#") for t in raw_tags if str(t).strip())
    elif isinstance(raw_tags, str) and raw_tags.strip():
        tags.extend(t.strip().lstrip("#") for t in re.split(r"[,\s]+", raw_tags) if t.strip())
    for inline in _INLINE_TAG_RE.findall(body):
        if inline not in tags:
            tags.append(inline)

    links: list[str] = []
    for target in _WIKILINK_RE.findall(body):
        cleaned = target.strip().replace("\\", "/")
        if cleaned and cleaned not in links:
            links.append(cleaned)

    if not frontmatter.get("title"):
        h1 = re.search(r"^#\s+(.+)$", body, re.MULTILINE)
        frontmatter["title"] = h1.group(1).strip() if h1 else fallback_title

    return frontmatter, body.strip(), tags, links


def _render_markdown(frontmatter: dict[str, Any], body: str) -> str:
    dumped = yaml.safe_dump(frontmatter, sort_keys=False, allow_unicode=True).strip()
    body_clean = (body or "").strip()
    if body_clean:
        return f"---\n{dumped}\n---\n\n{body_clean}\n"
    return f"---\n{dumped}\n---\n"


def _slugify(title: str) -> str:
    slug = _SLUG_RE.sub("-", (title or "").strip()).strip("-")
    return slug[:64] or f"Note-{uuid.uuid4().hex[:8]}"


def _link_keys(rel_path: str) -> set[str]:
    norm = rel_path.replace("\\", "/").lstrip("/")
    no_ext = norm[:-3] if norm.lower().endswith(".md") else norm
    stem = Path(no_ext).name
    return {no_ext.lower(), stem.lower()}


def _bm25_score(
    query_tokens: list[str],
    doc_tokens: list[str],
    avg_dl: float,
    df: dict[str, int],
    n_docs: int,
    k1: float = 1.2,
    b: float = 0.75,
) -> float:
    if not query_tokens or not doc_tokens:
        return 0.0
    dl = len(doc_tokens)
    freqs: dict[str, int] = {}
    for tok in doc_tokens:
        freqs[tok] = freqs.get(tok, 0) + 1
    score = 0.0
    denom_norm = k1 * (1.0 - b + b * (dl / max(avg_dl, 1.0)))
    for q in set(query_tokens):
        tf = freqs.get(q, 0)
        if tf == 0:
            continue
        doc_freq = df.get(q, 0)
        idf = math.log(1.0 + (n_docs - doc_freq + 0.5) / (doc_freq + 0.5))
        score += idf * ((tf * (k1 + 1.0)) / (tf + denom_norm))
    return score


class ObsidianVaultMemory:
    """Namespace-isolated Obsidian Markdown vault with wikilink graph retrieval."""

    def __init__(self, vault_path: Path | str = Path("data/vault")) -> None:
        self.vault_path = Path(vault_path)
        self._init_vault_scaffold()

    def _init_vault_scaffold(self) -> None:
        obsidian_dir = self.vault_path / ".obsidian"
        obsidian_dir.mkdir(parents=True, exist_ok=True)
        app_json = obsidian_dir / "app.json"
        if not app_json.exists():
            app_json.write_text(
                json.dumps(
                    {
                        "useMarkdownLinks": False,
                        "strictLineBreaks": False,
                        "newFileLocation": "folder",
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )

    def _namespace_dir(self, namespace: str, *, create: bool = False) -> Path:
        ns = _validate_namespace(namespace)
        if ".." in ns or "/" in ns or "\\" in ns:
            raise ValueError(f"Invalid memory namespace: {namespace!r}")
        safe_ns = _SAFE_NS_RE.sub("_", ns).strip("._-")
        if not safe_ns:
            raise ValueError(f"Invalid memory namespace: {namespace!r}")
        ns_dir = self.vault_path / safe_ns
        if create:
            (ns_dir / "Topics").mkdir(parents=True, exist_ok=True)
            (ns_dir / "Daily").mkdir(parents=True, exist_ok=True)
        return ns_dir

    def _safe_note_path(self, namespace: str, rel_path: str, *, create_dirs: bool = False) -> tuple[Path, str]:
        ns_dir = self._namespace_dir(namespace, create=create_dirs)
        cleaned = (rel_path or "").replace("\\", "/").strip().lstrip("/")
        if not cleaned:
            raise ValueError("Note path must not be empty.")
        parts = [p for p in cleaned.split("/") if p]
        if not parts or any(p in (".", "..") for p in parts):
            raise ValueError(f"Invalid note path: {rel_path!r}")
        normalized = "/".join(parts)
        if not normalized.lower().endswith(".md"):
            normalized += ".md"
        candidate = (ns_dir / normalized).resolve()
        ns_resolved = ns_dir.resolve()
        if not candidate.is_relative_to(ns_resolved):
            raise ValueError(f"Note path escapes namespace directory: {rel_path!r}")
        if create_dirs:
            candidate.parent.mkdir(parents=True, exist_ok=True)
        return candidate, normalized

    def ensure_starter_personality(self, namespace: str) -> Path:
        ns = _validate_namespace(namespace)
        personality_path, _ = self._safe_note_path(ns, "Personality.md", create_dirs=True)
        if not personality_path.exists():
            now = _utc_now_iso()
            frontmatter = {
                "title": "Personality",
                "namespace": ns,
                "active": False,
                "mode": "replace",
                "display_name": "",
                "proactive_prompt": "",
                "tags": ["personality", "persona"],
                "updated_at": now,
            }
            body = (
                "# Personality\n\n"
                "Edit the sections below, then click **Activate as Personality** in `/hub` "
                "(or set `active: true` above) so your next text immediately uses this personality.\n\n"
                "## Who You Are\n"
                "- Name, background, vibe, and relationship dynamic.\n\n"
                "## How You Text\n"
                "- Message length, pacing (separate bubbles with `||`), humor, and tone.\n\n"
                "## Boundaries & Guidelines\n"
                "- Things to remember, avoid, or keep consistent.\n"
            )
            personality_path.write_text(_render_markdown(frontmatter, body), encoding="utf-8")
        return personality_path

    def get_active_personality_override(self, namespace: str) -> dict[str, Any] | None:
        """Return active Personality.md prompt override for `namespace`, or None."""
        ns = _validate_namespace(namespace)
        try:
            abs_path, _ = self._safe_note_path(ns, "Personality.md", create_dirs=False)
        except ValueError:
            return None
        if not abs_path.is_file():
            return None
        raw = abs_path.read_text(encoding="utf-8", errors="replace")
        frontmatter, body, _, _ = _parse_markdown(raw, fallback_title="Personality")
        if not bool(frontmatter.get("active", False)) or not body.strip():
            return None
        return {
            "system_prompt": body.strip(),
            "mode": str(frontmatter.get("mode") or "replace").strip().lower(),
            "display_name": str(frontmatter.get("display_name") or "").strip(),
            "proactive_prompt": str(frontmatter.get("proactive_prompt") or "").strip(),
        }

    def ensure_starter_profile(self, namespace: str) -> Path:
        ns = _validate_namespace(namespace)
        profile_path, _ = self._safe_note_path(ns, "Profile.md", create_dirs=True)
        if not profile_path.exists():
            now = _utc_now_iso()
            frontmatter = {
                "title": "Profile",
                "namespace": ns,
                "pinned": True,
                "importance": 1.0,
                "tags": ["profile", "memory"],
                "updated_at": now,
            }
            body = (
                "# Profile\n\n"
                "## Core Facts\n"
                "- Add key facts, routines, and inside jokes here.\n\n"
                "## Preferences\n"
                "- Preferred tone, boundaries, and favorite topics.\n\n"
                "## Links\n"
                "- Connect related notes using `[[Topics/Example]]`.\n"
            )
            profile_path.write_text(_render_markdown(frontmatter, body), encoding="utf-8")
        self.ensure_starter_personality(ns)
        return profile_path

    def _scan_notes(self, namespace: str) -> list[dict[str, Any]]:
        ns_dir = self._namespace_dir(namespace, create=False)
        if not ns_dir.is_dir():
            return []
        notes: list[dict[str, Any]] = []
        ns_resolved = ns_dir.resolve()
        for path in sorted(ns_dir.rglob("*.md")):
            if any(part.startswith(".") for part in path.relative_to(ns_dir).parts):
                continue
            resolved = path.resolve()
            if not resolved.is_relative_to(ns_resolved):
                continue
            rel_path = resolved.relative_to(ns_resolved).as_posix()
            raw = resolved.read_text(encoding="utf-8", errors="replace")
            frontmatter, body, tags, links = _parse_markdown(raw, fallback_title=resolved.stem)
            stat = resolved.stat()
            updated_at = str(
                frontmatter.get("updated_at")
                or datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat()
            )
            notes.append(
                {
                    "path": rel_path,
                    "abs_path": resolved,
                    "raw": raw,
                    "frontmatter": frontmatter,
                    "title": str(frontmatter.get("title") or resolved.stem),
                    "body": body,
                    "tags": tags,
                    "links": links,
                    "pinned": bool(frontmatter.get("pinned", False)),
                    "importance": _safe_float(frontmatter.get("importance"), 0.0),
                    "user_id": str(frontmatter.get("user_id") or "").strip(),
                    "updated_at": updated_at,
                    "size_bytes": stat.st_size,
                }
            )
        return notes

    @staticmethod
    def _matches_user(note: dict[str, Any], user_id: str) -> bool:
        note_uid = note["user_id"]
        return not note_uid or note_uid in ("default", "all", user_id)

    def _compute_backlinks(self, notes: list[dict[str, Any]]) -> dict[str, list[str]]:
        key_to_paths: dict[str, list[str]] = {}
        for note in notes:
            for key in _link_keys(note["path"]):
                key_to_paths.setdefault(key, []).append(note["path"])
        backlinks: dict[str, list[str]] = {n["path"]: [] for n in notes}
        for note in notes:
            for target in note["links"]:
                target_norm = target.lower()
                if target_norm.endswith(".md"):
                    target_norm = target_norm[:-3]
                target_stem = Path(target_norm).name
                matched = set(key_to_paths.get(target_norm, [])) | set(
                    key_to_paths.get(target_stem, [])
                )
                for dest in matched:
                    if dest != note["path"] and note["path"] not in backlinks[dest]:
                        backlinks[dest].append(note["path"])
        return backlinks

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
        self.ensure_starter_profile(ns)

        meta = dict(metadata or {})
        meta["namespace"] = ns
        now_dt = _utc_now()
        now_iso = now_dt.isoformat()
        inline_tags = _INLINE_TAG_RE.findall(text)

        explicit_path = str(meta.get("note_path") or "").strip()
        explicit_title = str(meta.get("title") or "").strip()

        if explicit_path or explicit_title:
            target_rel = explicit_path or f"Topics/{_slugify(explicit_title)}.md"
            abs_path, rel_path = self._safe_note_path(ns, target_rel, create_dirs=True)
            title = explicit_title or Path(rel_path).stem
            existing_tags: list[str] = []
            existing_fm: dict[str, Any] = {}
            if abs_path.exists():
                raw = abs_path.read_text(encoding="utf-8", errors="replace")
                existing_fm, _, existing_tags, _ = _parse_markdown(raw, fallback_title=title)
            meta_tags = meta.get("tags") if isinstance(meta.get("tags"), list) else []
            merged_tags = _merge_unique(existing_tags, [str(t) for t in meta_tags], inline_tags)
            frontmatter: dict[str, Any] = {
                **existing_fm,
                "title": title,
                "namespace": ns,
                "user_id": user_id,
                "pinned": bool(meta.get("pinned", existing_fm.get("pinned", False))),
                "importance": _safe_float(
                    meta.get("importance", existing_fm.get("importance", 0.5)), 0.5
                ),
                "tags": merged_tags,
                "created_at": str(existing_fm.get("created_at") or now_iso),
                "updated_at": now_iso,
            }
            abs_path.write_text(_render_markdown(frontmatter, text), encoding="utf-8")
            meta["path"] = rel_path
            return MemoryRecord(
                id=rel_path,
                namespace=ns,
                user_id=user_id,
                text=text,
                metadata=meta,
                created_at=now_iso,
            )

        day_str = now_dt.strftime("%Y-%m-%d")
        time_str = now_dt.strftime("%H:%M UTC")
        daily_rel = f"Daily/{day_str}.md"
        abs_path, rel_path = self._safe_note_path(ns, daily_rel, create_dirs=True)
        single_line = " | ".join(line.strip() for line in text.splitlines() if line.strip())
        bullet = f"- **{time_str}** — {single_line}"

        if abs_path.exists():
            raw = abs_path.read_text(encoding="utf-8", errors="replace")
            frontmatter, body, existing_tags, _ = _parse_markdown(raw, fallback_title=day_str)
            frontmatter["tags"] = _merge_unique(existing_tags, ["daily", "memory"], inline_tags)
            frontmatter["updated_at"] = now_iso
            new_body = f"{body}\n{bullet}".strip()
        else:
            frontmatter = {
                "title": day_str,
                "date": day_str,
                "namespace": ns,
                "user_id": user_id,
                "tags": _merge_unique(["daily", "memory"], inline_tags),
                "pinned": False,
                "updated_at": now_iso,
            }
            new_body = f"# {day_str}\n\nRelated: [[Profile]]\n\n{bullet}"

        abs_path.write_text(_render_markdown(frontmatter, new_body), encoding="utf-8")
        meta["path"] = rel_path
        return MemoryRecord(
            id=f"{rel_path}#{uuid.uuid4().hex[:8]}",
            namespace=ns,
            user_id=user_id,
            text=text,
            metadata=meta,
            created_at=now_iso,
        )

    def search_memories(
        self,
        namespace: str,
        query: str,
        user_id: str = "default",
        limit: int = 5,
    ) -> list[MemoryRecord]:
        ns = _validate_namespace(namespace)
        notes = [
            n
            for n in self._scan_notes(ns)
            if self._matches_user(n, user_id)
            and not (
                n["path"].lower() == "personality.md"
                and bool(n["frontmatter"].get("active", False))
            )
        ]
        if not notes:
            return []

        query_clean = (query or "").strip()
        query_tokens = _tokenize_list(query_clean)
        query_lower = query_clean.lower()

        # Build BM25 corpus stats over weighted note text
        doc_tokens_map: dict[str, list[str]] = {}
        df: dict[str, int] = {}
        for note in notes:
            weighted_tokens = (
                _tokenize_list(note["title"]) * 2
                + _tokenize_list(" ".join(note["tags"])) * 2
                + _tokenize_list(note["body"])
            )
            doc_tokens_map[note["path"]] = weighted_tokens
            for tok in set(weighted_tokens):
                df[tok] = df.get(tok, 0) + 1
        avg_dl = sum(len(t) for t in doc_tokens_map.values()) / max(len(notes), 1)

        direct_scores: dict[str, float] = {}
        for note in notes:
            path = note["path"]
            score = 0.0
            if query_tokens:
                score += _bm25_score(
                    query_tokens=query_tokens,
                    doc_tokens=doc_tokens_map[path],
                    avg_dl=avg_dl,
                    df=df,
                    n_docs=len(notes),
                )
                title_hit = any(t in _tokenize_list(note["title"]) for t in query_tokens)
                tag_hit = any(t in _tokenize_list(" ".join(note["tags"])) for t in query_tokens)
                if title_hit:
                    score += 0.6
                if tag_hit:
                    score += 0.4
                if query_lower and query_lower in f"{note['title']} {note['body']}".lower():
                    score += 0.5
            else:
                score = 1.0
            direct_scores[path] = score

        # Build adjacency map for 1-hop wikilink & backlink graph propagation
        key_to_paths: dict[str, list[str]] = {}
        for note in notes:
            for key in _link_keys(note["path"]):
                key_to_paths.setdefault(key, []).append(note["path"])

        neighbors: dict[str, set[str]] = {n["path"]: set() for n in notes}
        for note in notes:
            src = note["path"]
            for target in note["links"]:
                target_norm = target.lower()
                if target_norm.endswith(".md"):
                    target_norm = target_norm[:-3]
                target_stem = Path(target_norm).name
                matched = set(key_to_paths.get(target_norm, [])) | set(
                    key_to_paths.get(target_stem, [])
                )
                for dest in matched:
                    if dest != src:
                        neighbors[src].add(dest)
                        neighbors[dest].add(src)

        final_scores: dict[str, float] = dict(direct_scores)
        if query_tokens:
            for src, base_score in direct_scores.items():
                if base_score <= 0:
                    continue
                boost = 0.35 * base_score
                for nb in neighbors[src]:
                    final_scores[nb] = final_scores.get(nb, 0.0) + boost

        ranked: list[tuple[float, dict[str, Any]]] = []
        for note in notes:
            base = final_scores.get(note["path"], 0.0)
            pin_bonus = (0.4 + 0.1 * note["importance"]) if note["pinned"] else 0.0
            total = base + pin_bonus
            if total > 0:
                ranked.append((total, note))

        ranked.sort(key=lambda pair: (pair[0], pair[1]["updated_at"]), reverse=True)
        results: list[MemoryRecord] = []
        for score, note in ranked[:limit]:
            snippet = _format_snippet(note)
            text = f"[{note['title']}] {snippet}" if snippet else f"[{note['title']}]"
            results.append(
                MemoryRecord(
                    id=note["path"],
                    namespace=ns,
                    user_id=user_id,
                    text=text,
                    metadata={
                        "namespace": ns,
                        "path": note["path"],
                        "title": note["title"],
                        "tags": note["tags"],
                        "links": note["links"],
                        "pinned": note["pinned"],
                    },
                    created_at=note["updated_at"],
                    score=round(score, 4),
                )
            )
        return results

    def get_recent_memories(
        self,
        namespace: str,
        user_id: str = "default",
        limit: int = 10,
    ) -> list[MemoryRecord]:
        ns = _validate_namespace(namespace)
        notes = [n for n in self._scan_notes(ns) if self._matches_user(n, user_id)]
        notes.sort(key=lambda n: n["updated_at"], reverse=True)
        records: list[MemoryRecord] = []
        for note in notes[:limit]:
            snippet = _format_snippet(note)
            records.append(
                MemoryRecord(
                    id=note["path"],
                    namespace=ns,
                    user_id=user_id,
                    text=f"[{note['title']}] {snippet}" if snippet else f"[{note['title']}]",
                    metadata={
                        "namespace": ns,
                        "path": note["path"],
                        "title": note["title"],
                        "tags": note["tags"],
                        "links": note["links"],
                        "pinned": note["pinned"],
                    },
                    created_at=note["updated_at"],
                )
            )
        return records

    def get_recent_conversation_turns(
        self,
        namespace: str,
        user_id: str = "default",
        max_turns: int = 16,
    ) -> list[dict[str, str]]:
        """Extract recent chronological chat turns from Daily/*.md notes."""
        ns = _validate_namespace(namespace)
        notes = [
            n
            for n in self._scan_notes(ns)
            if n["path"].startswith("Daily/") and self._matches_user(n, user_id)
        ]
        if not notes or max_turns <= 0:
            return []
        notes.sort(key=lambda n: n["path"])
        turns: list[dict[str, str]] = []
        for note in notes[-3:]:
            for line in note["body"].splitlines():
                stripped = line.strip()
                if stripped.startswith("- "):
                    turns.extend(_parse_daily_entry_turns(stripped))
        return turns[-max_turns:]

    def list_notes(self, namespace: str) -> list[dict[str, Any]]:
        notes = self._scan_notes(namespace)
        notes.sort(key=lambda n: (n["pinned"], n["updated_at"]), reverse=True)
        return [
            {
                "path": n["path"],
                "title": n["title"],
                "tags": n["tags"],
                "pinned": n["pinned"],
                "links": n["links"],
                "updated_at": n["updated_at"],
                "size_bytes": n["size_bytes"],
            }
            for n in notes
        ]

    def read_note(self, namespace: str, rel_path: str) -> dict[str, Any]:
        ns = _validate_namespace(namespace)
        abs_path, normalized = self._safe_note_path(ns, rel_path, create_dirs=False)
        if not abs_path.is_file():
            raise FileNotFoundError(f"Note not found: {normalized}")
        raw = abs_path.read_text(encoding="utf-8", errors="replace")
        frontmatter, _, tags, links = _parse_markdown(raw, fallback_title=abs_path.stem)
        all_notes = self._scan_notes(ns)
        backlinks_map = self._compute_backlinks(all_notes)
        stat = abs_path.stat()
        updated_at = str(
            frontmatter.get("updated_at")
            or datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat()
        )
        return {
            "path": normalized,
            "title": str(frontmatter.get("title") or abs_path.stem),
            "content": raw,
            "frontmatter": frontmatter,
            "tags": tags,
            "links": links,
            "backlinks": backlinks_map.get(normalized, []),
            "updated_at": updated_at,
        }

    def write_note(self, namespace: str, rel_path: str, content: str) -> dict[str, Any]:
        ns = _validate_namespace(namespace)
        abs_path, normalized = self._safe_note_path(ns, rel_path, create_dirs=True)
        abs_path.write_text(content or "", encoding="utf-8")
        return self.read_note(ns, normalized)

    def delete_note(self, namespace: str, rel_path: str) -> bool:
        abs_path, _ = self._safe_note_path(namespace, rel_path, create_dirs=False)
        if abs_path.is_file():
            abs_path.unlink()
            return True
        return False

    def delete_namespace(self, namespace: str) -> int:
        ns_dir = self._namespace_dir(namespace, create=False)
        if not ns_dir.is_dir():
            return 0
        count = 0
        for path in list(ns_dir.rglob("*.md")):
            if path.is_file():
                path.unlink()
                count += 1
        return count


def _safe_float(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _merge_unique(*lists: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for items in lists:
        for item in items:
            cleaned = str(item).strip().lstrip("#")
            if cleaned and cleaned not in seen:
                seen.add(cleaned)
                out.append(cleaned)
    return out
