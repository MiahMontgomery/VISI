"""Async RSS/Atom news curator across world, science, hope-core, and weird Florida feeds."""

from __future__ import annotations

import asyncio
import html
import re
import xml.etree.ElementTree as ET
from typing import Any

import httpx

_TAG_RE = re.compile(r"<[^>]+>")

FEED_SOURCES: dict[str, list[tuple[str, str]]] = {
    "the_atlantic": [
        ("The Atlantic", "https://www.theatlantic.com/feed/all/"),
    ],
    "math_quantum_engineering": [
        ("Quanta Magazine", "https://www.quantamagazine.org/feed/"),
        ("MIT Tech Review", "https://www.technologyreview.com/feed/"),
    ],
    "space": [
        ("NASA Breaking News", "https://www.nasa.gov/rss/dyn/breaking_news.rss"),
        ("Space.com", "https://www.space.com/feeds/all"),
    ],
    "hope_core": [
        ("Good News Network", "https://www.goodnewsnetwork.org/feed/"),
    ],
    "womens_health": [
        ("ScienceDaily Women's Health", "https://www.sciencedaily.com/rss/health_medicine/women's_health.xml"),
    ],
    "world_business_tech": [
        ("NPR News", "https://feeds.npr.org/1001/rss.xml"),
        ("TechCrunch", "https://techcrunch.com/feed/"),
    ],
    "bikini_bottom_florida": [
        ("Florida Weirdness", "https://www.reddit.com/r/FloridaMan/top/.rss?t=day"),
    ],
}

FALLBACK_ITEMS: dict[str, list[dict[str, str]]] = {
    "bikini_bottom_florida": [
        {
            "source": "Bikini Bottom Wire",
            "title": "Florida iguana spotted casually supervising a backyard pool party while refusing to pay HOA dues.",
            "link": "",
            "summary": "Local residents confirmed the iguana remained calm and unbothered throughout the incident.",
        }
    ]
}


def _clean_text(raw: str, max_len: int = 200) -> str:
    txt = _TAG_RE.sub(" ", raw or "")
    txt = html.unescape(txt)
    txt = re.sub(r"\s+", " ", txt).strip()
    return txt[:max_len]


def _parse_feed_xml(source_name: str, xml_bytes: bytes, limit: int = 3) -> list[dict[str, str]]:
    items: list[dict[str, str]] = []
    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError:
        return items

    # RSS 2.0 <item>
    for node in root.findall(".//item")[:limit]:
        title = _clean_text(node.findtext("title") or "", 160)
        link = (node.findtext("link") or "").strip()
        summary = _clean_text(node.findtext("description") or "", 220)
        if title:
            items.append({"source": source_name, "title": title, "link": link, "summary": summary})

    if items:
        return items

    # Atom <entry>
    ns = {"atom": "http://www.w3.org/2005/Atom"}
    for entry in root.findall(".//atom:entry", ns)[:limit]:
        title = _clean_text(entry.findtext("atom:title", default="", namespaces=ns), 160)
        link_el = entry.find("atom:link", ns)
        link = (link_el.attrib.get("href", "") if link_el is not None else "").strip()
        summary = _clean_text(
            entry.findtext("atom:summary", default="", namespaces=ns)
            or entry.findtext("atom:content", default="", namespaces=ns),
            220,
        )
        if title:
            items.append({"source": source_name, "title": title, "link": link, "summary": summary})
    return items


async def _fetch_single_feed(
    client: httpx.AsyncClient,
    source_name: str,
    url: str,
    limit: int = 3,
) -> list[dict[str, str]]:
    try:
        resp = await client.get(url, headers={"User-Agent": "VISI-MorningShow/1.0"})
        if resp.is_error or not resp.content:
            return []
        return _parse_feed_xml(source_name, resp.content, limit=limit)
    except Exception:
        return []


async def curate_daily_headlines(limit_per_source: int = 2) -> dict[str, list[dict[str, str]]]:
    """Fetch curated headlines across all Morning Show desks concurrently."""
    results: dict[str, list[dict[str, str]]] = {}
    async with httpx.AsyncClient(timeout=8.0, follow_redirects=True) as client:
        tasks: list[tuple[str, Any]] = []
        for topic, feeds in FEED_SOURCES.items():
            for source_name, url in feeds:
                tasks.append(
                    (topic, _fetch_single_feed(client, source_name, url, limit=limit_per_source))
                )
        gathered = await asyncio.gather(*(coro for _, coro in tasks), return_exceptions=True)

    for (topic, _), out in zip(tasks, gathered):
        bucket = results.setdefault(topic, [])
        if isinstance(out, list):
            bucket.extend(out)

    for topic, fallback in FALLBACK_ITEMS.items():
        if not results.get(topic):
            results[topic] = list(fallback)

    return results
