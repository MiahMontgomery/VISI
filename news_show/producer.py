"""Morning News Show producer generating The-Office-vibe multi-anchor 8-min episodes."""

from __future__ import annotations

import json
import logging
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import httpx

from brain.llm_client import LLMClient, extract_json_object
from core.persona_loader import PersonaRegistry
from news_show.feeds import curate_daily_headlines

logger = logging.getLogger(__name__)

_SEGMENT_VOICES: tuple[str, ...] = ("am_michael", "am_adam", "af_bella", "af_sky")


class MorningShowProducer:
    """Curates daily live data + RSS feeds into an 8-segment multi-anchor news episode."""

    def __init__(
        self,
        *,
        data_dir: Path | str = Path("data/news_show"),
        persona_registry: PersonaRegistry,
        llm_client: LLMClient,
        finance_service: Any | None = None,
        health_service: Any | None = None,
        venice_api_key: str = "",
        timezone_name: str = "America/Toronto",
    ) -> None:
        self.data_dir = Path(data_dir)
        self.episodes_dir = self.data_dir / "episodes"
        self.audio_dir = self.data_dir / "audio"
        self.episodes_dir.mkdir(parents=True, exist_ok=True)
        self.audio_dir.mkdir(parents=True, exist_ok=True)
        self.persona_registry = persona_registry
        self.llm_client = llm_client
        self.finance_service = finance_service
        self.health_service = health_service
        self.venice_api_key = (venice_api_key or "").strip()
        try:
            self.tz = ZoneInfo(timezone_name)
        except Exception:
            self.tz = ZoneInfo("UTC")

    def list_episodes(self, limit: int = 20) -> list[dict[str, Any]]:
        files = sorted(self.episodes_dir.glob("*.json"), reverse=True)[:limit]
        items: list[dict[str, Any]] = []
        for path in files:
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                items.append(
                    {
                        "episode_id": data.get("episode_id"),
                        "date": data.get("date"),
                        "title": data.get("title"),
                        "has_audio": bool(data.get("has_audio")),
                        "segment_count": len(data.get("segments") or []),
                        "word_count": data.get("word_count", 0),
                    }
                )
            except Exception:
                continue
        return items

    def get_episode(self, episode_id: str) -> dict[str, Any] | None:
        cleaned = "".join(ch for ch in episode_id if ch.isalnum() or ch in "-_")
        path = self.episodes_dir / f"{cleaned}.json"
        if not path.is_file():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def get_latest_episode(self) -> dict[str, Any] | None:
        files = sorted(self.episodes_dir.glob("*.json"), reverse=True)
        if not files:
            return None
        return json.loads(files[0].read_text(encoding="utf-8"))

    def get_audio_path(self, episode_id: str, segment_idx: int) -> Path | None:
        cleaned = "".join(ch for ch in episode_id if ch.isalnum() or ch in "-_")
        candidate = (self.audio_dir / cleaned / f"{int(segment_idx)}.mp3").resolve()
        try:
            candidate.relative_to(self.audio_dir.resolve())
        except ValueError:
            return None
        return candidate if candidate.is_file() else None

    async def _synthesize_venice_kokoro(self, text: str, voice: str, out_path: Path) -> bool:
        if not self.venice_api_key or not text.strip():
            return False
        payload = {
            "model": "tts-kokoro",
            "voice": voice,
            "input": text[:3800],
            "response_format": "mp3",
            "speed": 1.0,
        }
        headers = {
            "Authorization": f"Bearer {self.venice_api_key}",
            "Content-Type": "application/json",
        }
        try:
            async with httpx.AsyncClient(timeout=60.0) as client:
                resp = await client.post(
                    "https://api.venice.ai/api/v1/audio/speech",
                    json=payload,
                    headers=headers,
                )
                if resp.is_error or not resp.content:
                    logger.warning("Venice TTS segment failed status=%s", resp.status_code)
                    return False
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_bytes(resp.content)
                return True
        except Exception as exc:
            logger.warning("Venice TTS error: %s", exc)
            return False

    def _build_context_packet(
        self,
        *,
        headlines: dict[str, list[dict[str, str]]],
        zodiac_sign: str,
        custom_focus: str,
    ) -> str:
        now_local = datetime.now(self.tz)
        roster = [
            f"{p.display_name} ({p.metadata.get('role', 'friend')})"
            for p in self.persona_registry.list_personas()
        ]
        sections = [
            f"Broadcast Date: {now_local.strftime('%A, %B %d, %Y')} ({self.tz})",
            f"Zodiac Sign for Daily Horoscope: {zodiac_sign}",
            f"Active Persona Desk Roster: {', '.join(roster) if roster else 'Studio Crew'}",
        ]
        if custom_focus.strip():
            sections.append(f"Today's Extra Focus: {custom_focus.strip()}")

        if self.health_service is not None:
            sections.append(self.health_service.render_prompt_context())
        if self.finance_service is not None:
            sections.append(self.finance_service.render_prompt_context())

        for topic, items in headlines.items():
            if not items:
                continue
            bullets = "\n".join(
                f"- [{i['source']}] {i['title']}" + (f" — {i['summary']}" if i.get("summary") else "")
                for i in items[:3]
            )
            sections.append(f"HEADLINES ({topic}):\n{bullets}")

        return "\n\n".join(sections)

    async def generate_episode(
        self,
        *,
        zodiac_sign: str = "Capricorn",
        synthesize_audio: bool = False,
        custom_focus: str = "",
        headlines_override: dict[str, list[dict[str, str]]] | None = None,
    ) -> dict[str, Any]:
        """Generate, persist, and optionally voice a full 8-segment morning show episode."""
        headlines = (
            headlines_override
            if headlines_override is not None
            else await curate_daily_headlines(limit_per_source=2)
        )
        context_packet = self._build_context_packet(
            headlines=headlines,
            zodiac_sign=zodiac_sign,
            custom_focus=custom_focus,
        )

        system_prompt = (
            "You are the head writer for a warm, witty, genuinely informative morning news show "
            "with *The Office* mockumentary comedy vibes (deadpan camera glances, ridiculous props like "
            "moustaches on sticks, tiny reading glasses, oversized mugs, affectionate banter between "
            "co-anchors who are all the viewer's friends first). "
            "Never invent bank account numbers, fake dollar balances, or fake news facts — rely ONLY "
            "on the provided snapshots and headlines. Keep tone hopeful, smart, playful, and energizing."
        )
        user_prompt = (
            f"{context_packet}\n\n"
            "Write a full ~8-minute spoken morning show episode (~1,000 to 1,250 spoken words total) "
            "as STRICT valid JSON matching this schema:\n"
            "{\n"
            '  "title": "Episode title",\n'
            '  "tagline": "Witty show subtitle",\n'
            '  "ticker": ["short breaking ticker item 1", "item 2", "item 3", "item 4"],\n'
            '  "segments": [\n'
            "    {\n"
            '      "title": "Segment name",\n'
            '      "anchor_role": "Lead Anchor | Health Desk | Money Desk | Tech & Lab Desk | World & Atlantic Desk | Hope Core Desk | Bikini Bottom News | Sign-Off",\n'
            '      "prop": "moustache_stick | water_bottle | tiny_glasses | whiteboard | coffee_mug | sparkle_sign | snorkel_moustache",\n'
            '      "office_beat": "[Deadpan look at Camera 2 while holding a giant moustache on a stick]",\n'
            '      "chyron": "Short funny lower-third caption",\n'
            '      "spoken_script": "Full lively spoken script for this segment (120-170 words)",\n'
            '      "sources": ["Source Name"]\n'
            "    }\n"
            "  ]\n"
            "}\n"
            "Include EXACTLY these 8 segments in order:\n"
            "1. Cold Open, Today's Gameplan & Daily Horoscope (prop: moustache_stick)\n"
            "2. Daily Health, Rest, Movement & Fuel Desk (prop: water_bottle)\n"
            "3. Money, Budgets & Wealthsimple/BMO Portfolio Desk (prop: tiny_glasses)\n"
            "4. Projects, Tech, Engineering & Math/Quantum Desk (prop: whiteboard)\n"
            "5. World News, The Atlantic Pick & Women's Health (prop: coffee_mug)\n"
            "6. Hope Core — Faith in Humanity (prop: sparkle_sign)\n"
            "7. Bikini Bottom News — Weird Florida Desk (prop: snorkel_moustache)\n"
            "8. Funny Daily Dose, Outfit/Vibe Check & Sign-Off (prop: moustache_stick)"
        )

        raw = await self.llm_client.chat_completion(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.8,
            max_tokens=3200,
        )
        parsed = extract_json_object(raw) or {}
        raw_segments = parsed.get("segments") if isinstance(parsed.get("segments"), list) else []

        if not raw_segments:
            raw_segments = [
                {
                    "title": "Cold Open & Today's Desk",
                    "anchor_role": "Lead Anchor",
                    "prop": "moustache_stick",
                    "office_beat": "[Adjusts giant cardboard moustache on a wooden stick]",
                    "chyron": "Live From The Living Room Studio",
                    "spoken_script": raw[:1800] or "Good morning! The writers spilled coffee on the teleprompter, so hit Regenerate for a fresh episode.",
                    "sources": [],
                }
            ]

        now_local = datetime.now(self.tz)
        date_str = now_local.strftime("%Y-%m-%d")
        episode_id = f"{date_str}-{uuid.uuid4().hex[:6]}"
        segments: list[dict[str, Any]] = []
        any_audio = False

        for idx, seg in enumerate(raw_segments):
            if not isinstance(seg, dict):
                continue
            script = str(seg.get("spoken_script") or "").strip()
            audio_url: str | None = None
            if synthesize_audio and self.venice_api_key and script:
                voice = _SEGMENT_VOICES[idx % len(_SEGMENT_VOICES)]
                out_path = self.audio_dir / episode_id / f"{idx}.mp3"
                ok = await self._synthesize_venice_kokoro(script, voice, out_path)
                if ok:
                    audio_url = f"/api/v1/show/audio/{episode_id}/{idx}"
                    any_audio = True
            segments.append(
                {
                    "index": idx,
                    "title": str(seg.get("title") or f"Segment {idx + 1}"),
                    "anchor_role": str(seg.get("anchor_role") or "Desk Anchor"),
                    "prop": str(seg.get("prop") or "moustache_stick"),
                    "office_beat": str(seg.get("office_beat") or ""),
                    "chyron": str(seg.get("chyron") or ""),
                    "spoken_script": script,
                    "sources": list(seg.get("sources") or []) if isinstance(seg.get("sources"), list) else [],
                    "audio_url": audio_url,
                }
            )

        word_count = sum(len(s["spoken_script"].split()) for s in segments)
        episode = {
            "episode_id": episode_id,
            "date": date_str,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "title": str(parsed.get("title") or f"Morning Desk — {date_str}"),
            "tagline": str(parsed.get("tagline") or "Hope core, quantum nerdery, and Bikini Bottom breaking news."),
            "zodiac_sign": zodiac_sign,
            "ticker": list(parsed.get("ticker") or []) if isinstance(parsed.get("ticker"), list) else [],
            "segments": segments,
            "word_count": word_count,
            "estimated_minutes": round(max(1.0, word_count / 150.0), 1),
            "has_audio": any_audio,
            "headlines": headlines,
        }
        (self.episodes_dir / f"{episode_id}.json").write_text(
            json.dumps(episode, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return episode
