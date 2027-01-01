"""Photon managed iMessage API webhook bridge and outbound client.

Implements Standard Webhooks (`whsec_...`) HMAC-SHA256 verification and paced
multi-bubble replies targeting `POST /v1/projects/{project_id}/messages` so any
VISI YAML persona can text in blue bubbles with no Mac online.
"""

from __future__ import annotations

import asyncio
import base64
from collections import deque
import hashlib
import hmac
import json
import logging
import time
from typing import Any

import httpx
from fastapi import APIRouter, BackgroundTasks, Header, HTTPException, Query, Request

from audio.mixer import strip_sfx_tags
from brain.llm_client import LLMClient
from config import Settings
from core.persona_loader import PersonaConfig, PersonaRegistry
from memory.mem0_client import AgentMemoryStore

logger = logging.getLogger(__name__)

_IGNORED_STATUSES = {"dispatched", "delivered", "failed", "accepted", "queued", "sending", "read"}


def _decode_webhook_secret(secret: str) -> bytes:
    cleaned = (secret or "").strip()
    if cleaned.startswith("whsec_"):
        cleaned = cleaned[len("whsec_") :]
    padded = cleaned + "=" * (-len(cleaned) % 4)
    return base64.b64decode(padded.encode("ascii"))


def sign_standard_webhook(
    raw_body: bytes | str,
    webhook_id: str,
    webhook_timestamp: str,
    secret: str,
) -> str:
    """Compute a Standard Webhooks `v1,<base64>` HMAC-SHA256 signature header."""
    body_str = raw_body.decode("utf-8") if isinstance(raw_body, (bytes, bytearray)) else raw_body
    key = _decode_webhook_secret(secret)
    signed_content = f"{webhook_id}.{webhook_timestamp}.{body_str}".encode("utf-8")
    digest = hmac.new(key, signed_content, hashlib.sha256).digest()
    return f"v1,{base64.b64encode(digest).decode('ascii')}"


def verify_standard_webhook(
    raw_body: bytes | str,
    webhook_id: str,
    webhook_timestamp: str,
    webhook_signature: str,
    secret: str,
    tolerance_seconds: int = 300,
) -> bool:
    """Verify Standard Webhooks headers (`webhook-id`, `webhook-timestamp`, `webhook-signature`)."""
    if not (webhook_id and webhook_timestamp and webhook_signature and secret):
        return False
    try:
        ts = int(webhook_timestamp)
    except ValueError:
        return False

    if tolerance_seconds > 0 and abs(time.time() - ts) > tolerance_seconds:
        return False

    try:
        expected = sign_standard_webhook(raw_body, webhook_id, webhook_timestamp, secret)
    except Exception:
        return False

    expected_sig = expected.split(",", 1)[1]
    for token in webhook_signature.split():
        parts = token.split(",", 1)
        if len(parts) == 2 and parts[0] == "v1":
            if hmac.compare_digest(parts[1], expected_sig):
                return True
    return False


class PhotonClient:
    """Async outbound client for Photon's v1/v2 Beta Messaging API."""

    def __init__(
        self,
        api_base_url: str = "https://api.photon.codes",
        api_key: str = "",
        project_id: str = "",
        default_sender_id: str = "",
        timeout_seconds: float = 30.0,
    ) -> None:
        self.api_base_url = api_base_url.rstrip("/")
        self.api_key = api_key
        self.project_id = project_id
        self.default_sender_id = default_sender_id
        self.timeout_seconds = timeout_seconds

    @classmethod
    def from_settings(cls, settings: Settings) -> "PhotonClient":
        return cls(
            api_base_url=settings.photon_api_base_url,
            api_key=settings.photon_api_key,
            project_id=settings.photon_project_id,
            default_sender_id=settings.photon_default_sender_id,
        )

    async def send_text(
        self,
        space_id: str,
        text: str,
        sender_id: str | None = None,
    ) -> dict[str, Any]:
        if not self.api_key or not self.project_id:
            raise RuntimeError(
                "PHOTON_API_KEY and PHOTON_PROJECT_ID must be configured to send Photon messages."
            )
        sender = (sender_id or self.default_sender_id).strip()
        payload: dict[str, Any] = {
            "spaceId": space_id,
            "content": {"type": "text", "text": text, "format": "plain"},
        }
        if sender:
            payload["senderId"] = sender

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        url = f"{self.api_base_url}/v1/projects/{self.project_id}/messages"
        async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
            response = await client.post(url, json=payload, headers=headers)
            if response.is_error:
                logger.error(
                    "Photon send_text failed status=%s url=%s body=%s",
                    response.status_code,
                    url,
                    response.text[:500],
                )
            response.raise_for_status()
            logger.info(
                "Photon send_text ok space_id=%s sender_id=%s chars=%d",
                space_id,
                sender or "<default>",
                len(text),
            )
            return response.json()

    async def send_multi_bubble(
        self,
        space_id: str,
        bubbles: list[str],
        sender_id: str | None = None,
        delay_ms: int = 450,
    ) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        cleaned = [b.strip() for b in bubbles if b and b.strip()]
        for idx, bubble in enumerate(cleaned):
            res = await self.send_text(space_id=space_id, text=bubble, sender_id=sender_id)
            results.append(res)
            if idx < len(cleaned) - 1 and delay_ms > 0:
                await asyncio.sleep(delay_ms / 1000.0)
        return results

    async def download_attachment(
        self,
        attachment_id: str = "",
        direct_url: str = "",
        max_bytes: int = 10 * 1024 * 1024,
    ) -> tuple[bytes, str] | None:
        """Best-effort download of an inbound Photon image attachment."""
        import io
        from PIL import Image

        headers: dict[str, str] = {}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        candidates: list[str] = []
        if direct_url and direct_url.startswith("https://"):
            candidates.append(direct_url)
        if attachment_id and self.project_id:
            candidates.extend(
                [
                    f"{self.api_base_url}/v1/projects/{self.project_id}/attachments/{attachment_id}/content",
                    f"{self.api_base_url}/v1/projects/{self.project_id}/attachments/{attachment_id}",
                ]
            )
        if not candidates:
            return None

        raw_bytes = b""
        mime_type = "image/jpeg"
        async with httpx.AsyncClient(timeout=self.timeout_seconds, follow_redirects=True) as client:
            for url in candidates:
                try:
                    req_headers = headers if ("photon.codes" in url or url.startswith(self.api_base_url)) else {}
                    resp = await client.get(url, headers=req_headers)
                    if resp.is_error:
                        continue
                    ct = (resp.headers.get("content-type") or "").lower()
                    if "application/json" in ct:
                        meta = resp.json()
                        dl_url = str(meta.get("url") or meta.get("downloadUrl") or meta.get("contentUrl") or "")
                        if dl_url.startswith("https://"):
                            dl_resp = await client.get(dl_url)
                            if not dl_resp.is_error and dl_resp.content:
                                raw_bytes = dl_resp.content
                                mime_type = (dl_resp.headers.get("content-type") or "image/jpeg").split(";")[0].strip()
                                break
                        continue
                    if resp.content:
                        raw_bytes = resp.content
                        mime_type = (ct.split(";")[0].strip() or "image/jpeg")
                        break
                except Exception as exc:
                    logger.warning("Photon attachment download attempt failed url=%s err=%s", url, exc)

        if not raw_bytes or len(raw_bytes) > max_bytes:
            return None

        # Normalize to JPEG/PNG for consistent vision model compatibility
        if not mime_type.startswith("image/"):
            mime_type = "image/jpeg"
        try:
            with Image.open(io.BytesIO(raw_bytes)) as img:
                fmt = (img.format or "JPEG").upper()
                if fmt in {"JPEG", "JPG", "PNG", "WEBP"}:
                    return raw_bytes, f"image/{'jpeg' if fmt == 'JPG' else fmt.lower()}"
                buf = io.BytesIO()
                img.convert("RGB").save(buf, format="JPEG", quality=88)
                return buf.getvalue(), "image/jpeg"
        except Exception:
            return None


class PhotonMessageRouter:
    """Routes incoming Photon webhook events to dynamic YAML personas."""

    def __init__(
        self,
        persona_registry: PersonaRegistry,
        llm_client: LLMClient,
        memory_store: AgentMemoryStore,
        photon_client: PhotonClient,
        default_delay_ms: int = 450,
        max_seen_events: int = 500,
        agent_clients: dict[str, dict[str, Any]] | None = None,
        trainer: Any | None = None,
        finance_service: Any | None = None,
        health_service: Any | None = None,
    ) -> None:
        self.persona_registry = persona_registry
        self.llm_client = llm_client
        self.memory_store = memory_store
        self.photon_client = photon_client
        self.default_delay_ms = default_delay_ms
        self.trainer = trainer
        self.finance_service = finance_service
        self.health_service = health_service
        self.agent_clients: dict[str, dict[str, Any]] = dict(agent_clients or {})
        self.last_space_by_agent: dict[str, tuple[str, str]] = {}
        for aid, entry in self.agent_clients.items():
            sp = str(entry.get("space_id") or "").strip()
            uid = str(entry.get("sender_id") or "").strip()
            if sp:
                self.last_space_by_agent[aid] = (sp, uid)
        self._max_seen_events = max_seen_events
        self._seen_event_order: deque[str] = deque()
        self._seen_event_ids: set[str] = set()

    def get_client_for_agent(self, agent_id: str) -> PhotonClient:
        entry = self.agent_clients.get(agent_id)
        if entry and entry.get("client") is not None:
            return entry["client"]
        return self.photon_client

    def get_webhook_secret_for_agent(self, agent_id: str, default_secret: str) -> str:
        entry = self.agent_clients.get(agent_id)
        if entry and str(entry.get("webhook_secret") or "").strip():
            return str(entry["webhook_secret"]).strip()
        return default_secret

    def resolve_agent_for_space(self, space_id: str) -> tuple[str | None, str | None]:
        for aid, (sp, uid) in self.last_space_by_agent.items():
            if sp == space_id:
                return aid, (uid or None)
        for aid, entry in self.agent_clients.items():
            if str(entry.get("space_id") or "").strip() == space_id:
                uid = str(entry.get("sender_id") or "").strip()
                return aid, (uid or None)
        return None, None

    def mark_event_seen(self, event_id: str) -> bool:
        """Record `event_id` in a bounded deduplication cache; return True if already seen."""
        if not event_id:
            return False
        if event_id in self._seen_event_ids:
            return True
        self._seen_event_order.append(event_id)
        self._seen_event_ids.add(event_id)
        if len(self._seen_event_order) > self._max_seen_events:
            evicted = self._seen_event_order.popleft()
            self._seen_event_ids.discard(evicted)
        return False

    @staticmethod
    def _extract_address(value: Any) -> str:
        if isinstance(value, str):
            return value.strip()
        if isinstance(value, dict):
            for key in ("address", "handle", "phone", "email", "id"):
                raw = value.get(key)
                if raw:
                    return str(raw).strip()
        return ""

    def extract_incoming_message(self, event: dict[str, Any]) -> dict[str, Any] | None:
        """Parse an inbound Photon `message.received` envelope, ignoring status events."""
        if not isinstance(event, dict):
            return None

        event_type = str(event.get("type") or "").strip().lower()
        data = event.get("data") if isinstance(event.get("data"), dict) else {}
        obj = data.get("object") if isinstance(data.get("object"), dict) else data
        if not isinstance(obj, dict):
            return None

        status = str(obj.get("status") or "").strip().lower()
        if status in _IGNORED_STATUSES:
            return None
        if event_type and event_type != "message.received" and status != "received":
            return None
        if not event_type and status != "received":
            return None

        content = obj.get("content")
        text = ""
        attachments: list[dict[str, Any]] = []

        def _maybe_add_att(item: Any) -> None:
            if not isinstance(item, dict):
                return
            att_type = str(item.get("type") or item.get("contentType") or item.get("mimeType") or "").lower()
            att_id = str(item.get("id") or item.get("attachmentId") or "").strip()
            att_url = str(item.get("url") or item.get("mediaUrl") or item.get("downloadUrl") or "").strip()
            filename = str(item.get("filename") or item.get("name") or "").strip()
            if att_id or att_url:
                attachments.append(
                    {
                        "id": att_id,
                        "url": att_url,
                        "content_type": att_type,
                        "filename": filename,
                    }
                )

        if isinstance(content, dict):
            text = str(content.get("text") or content.get("body") or content.get("caption") or "").strip()
            c_type = str(content.get("type") or "").lower()
            if c_type in {"attachment", "image", "media", "file"}:
                _maybe_add_att(content)
            for part in content.get("parts") or []:
                if isinstance(part, dict) and str(part.get("type") or "").lower() in {"attachment", "image", "media", "file"}:
                    _maybe_add_att(part)
                elif isinstance(part, dict) and part.get("text") and not text:
                    text = str(part.get("text")).strip()
        elif isinstance(content, str):
            text = content.strip()

        for att in obj.get("attachments") or []:
            _maybe_add_att(att)

        if not text and not attachments:
            return None

        space_obj = obj.get("space") if isinstance(obj.get("space"), dict) else {}
        space_id = str(obj.get("spaceId") or space_obj.get("id") or "").strip()
        if not space_id:
            return None

        sent_by = obj.get("sentBy") if isinstance(obj.get("sentBy"), dict) else None
        received_by = obj.get("receivedBy") if isinstance(obj.get("receivedBy"), dict) else None
        if sent_by and str(sent_by.get("kind") or "").strip().lower() == "agent":
            return None

        sender_handle = (
            self._extract_address(sent_by)
            or self._extract_address(obj.get("sender"))
            or str(obj.get("senderId") or "default").strip()
        )
        recipient_handle = (
            self._extract_address(received_by)
            or self._extract_address(obj.get("recipient"))
            or str(obj.get("recipientId") or "").strip()
        )
        if received_by and received_by.get("id"):
            agent_user_id = str(received_by["id"]).strip()
        elif isinstance(obj.get("recipient"), dict) and obj["recipient"].get("id"):
            agent_user_id = str(obj["recipient"]["id"]).strip()
        else:
            agent_user_id = ""

        return {
            "message_id": str(obj.get("id") or event.get("id") or ""),
            "platform": str(obj.get("platform") or "imessage"),
            "project_id": str(data.get("projectId") or obj.get("projectId") or "").strip(),
            "space_id": space_id,
            "sender_handle": sender_handle or "default",
            "recipient_handle": recipient_handle,
            "agent_user_id": agent_user_id,
            "text": text,
            "attachments": attachments,
        }

    def resolve_persona(
        self,
        recipient_handle: str,
        explicit_agent_id: str | None = None,
        project_id: str = "",
    ) -> PersonaConfig | None:
        if explicit_agent_id:
            return self.persona_registry.get(explicit_agent_id)
        if recipient_handle:
            matched = self.persona_registry.get_by_handle(recipient_handle)
            if matched is not None:
                return matched
        if project_id:
            for aid, entry in self.agent_clients.items():
                if str(entry.get("project_id") or "").strip() == project_id:
                    matched = self.persona_registry.get(aid)
                    if matched is not None:
                        return matched
        personas = self.persona_registry.list_personas()
        if len(personas) == 1:
            return personas[0]
        primary_project_id = str(getattr(self.photon_client, "project_id", "") or "").strip()
        if project_id and primary_project_id and project_id == primary_project_id:
            for p in personas:
                if p.agent_id not in self.agent_clients:
                    return p
        unclaimed = [p for p in personas if p.agent_id not in self.agent_clients]
        if len(unclaimed) == 1:
            return unclaimed[0]
        return None

    async def process_event(
        self,
        event: dict[str, Any],
        explicit_agent_id: str | None = None,
        bubble_delay_ms: int | None = None,
    ) -> dict[str, Any]:
        incoming = self.extract_incoming_message(event)
        if incoming is None:
            return {
                "status": "ignored",
                "event_type": event.get("type") if isinstance(event, dict) else None,
            }

        persona = self.resolve_persona(
            recipient_handle=incoming["recipient_handle"],
            explicit_agent_id=explicit_agent_id,
            project_id=incoming.get("project_id", ""),
        )
        if persona is None:
            return {"status": "ignored", "reason": "no_matching_persona"}

        agent_user_id = incoming.get("agent_user_id", "")
        self.last_space_by_agent[persona.agent_id] = (incoming["space_id"], agent_user_id)
        logger.info(
            "Photon inbound space_id=%s agent_id=%s agent_user_id=%s chars=%d",
            incoming["space_id"],
            persona.agent_id,
            agent_user_id,
            len(incoming["text"]),
        )

        if self.trainer is not None:
            cmd_reply = self.trainer.handle_command(persona, incoming["text"])
            if cmd_reply is not None:
                client = self.get_client_for_agent(persona.agent_id)
                await client.send_multi_bubble(
                    space_id=incoming["space_id"],
                    bubbles=[cmd_reply],
                    sender_id=agent_user_id or None,
                    delay_ms=0,
                )
                return {
                    "status": "trained",
                    "agent_id": persona.agent_id,
                    "space_id": incoming["space_id"],
                    "bubbles": [cmd_reply],
                }

        if self.finance_service is not None and persona.metadata.get("finance_enabled") is True and incoming["text"]:
            fin_reply = self.finance_service.handle_chat_command(incoming["text"])
            if fin_reply is not None:
                client = self.get_client_for_agent(persona.agent_id)
                await client.send_multi_bubble(
                    space_id=incoming["space_id"],
                    bubbles=[fin_reply],
                    sender_id=agent_user_id or None,
                    delay_ms=0,
                )
                self.memory_store.add_memory(
                    namespace=persona.memory_namespace,
                    content=f"User: {incoming['text']}\nAssistant: {fin_reply}",
                    user_id=incoming["sender_handle"],
                    metadata={
                        "kind": "finance_command",
                        "platform": incoming["platform"],
                        "space_id": incoming["space_id"],
                    },
                )
                return {
                    "status": "finance_command",
                    "agent_id": persona.agent_id,
                    "space_id": incoming["space_id"],
                    "bubbles": [fin_reply],
                }

        if self.health_service is not None and persona.metadata.get("health_enabled") is True and incoming["text"]:
            hlth_reply = self.health_service.handle_chat_command(incoming["text"])
            if hlth_reply is not None:
                client = self.get_client_for_agent(persona.agent_id)
                await client.send_multi_bubble(
                    space_id=incoming["space_id"],
                    bubbles=[hlth_reply],
                    sender_id=agent_user_id or None,
                    delay_ms=0,
                )
                self.memory_store.add_memory(
                    namespace=persona.memory_namespace,
                    content=f"User: {incoming['text']}\nAssistant: {hlth_reply}",
                    user_id=incoming["sender_handle"],
                    metadata={
                        "kind": "health_command",
                        "platform": incoming["platform"],
                        "space_id": incoming["space_id"],
                    },
                )
                return {
                    "status": "health_command",
                    "agent_id": persona.agent_id,
                    "space_id": incoming["space_id"],
                    "bubbles": [hlth_reply],
                }

        history = self.memory_store.get_recent_conversation_turns(
            namespace=persona.memory_namespace,
            user_id=incoming["sender_handle"],
            max_turns=16,
        )
        memories = self.memory_store.search_memories(
            namespace=persona.memory_namespace,
            query=incoming["text"] or "photo",
            user_id=incoming["sender_handle"],
            limit=5,
        )
        today_daily = f"Daily/{time.strftime('%Y-%m-%d', time.gmtime())}.md"
        memory_context = [
            m.text
            for m in memories
            if not (history and m.metadata.get("path") == today_daily)
        ]
        if self.finance_service is not None and persona.metadata.get("finance_enabled") is True:
            memory_context.insert(0, self.finance_service.render_prompt_context())
        if self.health_service is not None and persona.metadata.get("health_enabled") is True:
            memory_context.insert(0, self.health_service.render_prompt_context())

        client = self.get_client_for_agent(persona.agent_id)
        image_bytes: bytes | None = None
        image_mime_type = "image/jpeg"
        attachments = incoming.get("attachments") or []
        if attachments:
            first_att = attachments[0]
            downloaded = await client.download_attachment(
                attachment_id=str(first_att.get("id") or ""),
                direct_url=str(first_att.get("url") or ""),
            )
            if downloaded is not None:
                image_bytes, image_mime_type = downloaded
                if self.health_service is not None and persona.metadata.get("health_enabled") is True:
                    meal_analysis = await self.health_service.analyze_and_log_photo(
                        image_bytes=image_bytes,
                        mime_type=image_mime_type,
                        caption=incoming["text"],
                    )
                    if meal_analysis.get("summary_context"):
                        memory_context.insert(0, str(meal_analysis["summary_context"]))
            else:
                memory_context.insert(
                    0,
                    "Note: the user sent a photo attachment that could not be downloaded directly from the relay right now. Warmly acknowledge it and let them know they can also upload meal/general photos straight inside /health-hub.",
                )

        effective_persona = self.memory_store.apply_vault_personality(persona)
        user_msg = incoming["text"] or (
            "I just sent you this photo! Look at it and respond naturally."
            if image_bytes
            else "[sent a photo]"
        )
        reply_kwargs: dict[str, Any] = {
            "persona": effective_persona,
            "user_message": user_msg,
            "memory_context": memory_context,
            "history": history,
            "multi_bubble": True,
        }
        if image_bytes is not None:
            reply_kwargs["image_bytes"] = image_bytes
            reply_kwargs["image_mime_type"] = image_mime_type
        reply = await self.llm_client.generate_reply(**reply_kwargs)
        bubbles = [strip_sfx_tags(b) for b in reply["bubbles"]]
        bubbles = [b for b in bubbles if b]

        if not bubbles:
            logger.warning(
                "Photon reply empty after LLM call; skipping outbound send space_id=%s agent_id=%s",
                incoming["space_id"],
                persona.agent_id,
            )
            return {
                "status": "empty_reply",
                "agent_id": persona.agent_id,
                "space_id": incoming["space_id"],
                "bubbles": [],
            }

        delay = self.default_delay_ms if bubble_delay_ms is None else bubble_delay_ms
        await client.send_multi_bubble(
            space_id=incoming["space_id"],
            bubbles=bubbles,
            sender_id=agent_user_id or None,
            delay_ms=delay,
        )
        logger.info(
            "Photon reply sent space_id=%s agent_id=%s bubbles=%d",
            incoming["space_id"],
            persona.agent_id,
            len(bubbles),
        )

        self.memory_store.add_memory(
            namespace=persona.memory_namespace,
            content=f"User: {incoming['text']}\nAssistant: {' '.join(bubbles)}",
            user_id=incoming["sender_handle"],
            metadata={
                "kind": "photon_imessage",
                "platform": incoming["platform"],
                "space_id": incoming["space_id"],
                "message_id": incoming["message_id"],
            },
        )
        if self.trainer is not None:
            await self.trainer.maybe_consolidate(persona, user_id=incoming["sender_handle"])
        return {
            "status": "processed",
            "agent_id": persona.agent_id,
            "space_id": incoming["space_id"],
            "bubbles": bubbles,
        }

    async def process_event_background(
        self,
        event: dict[str, Any],
        explicit_agent_id: str | None = None,
    ) -> None:
        try:
            await self.process_event(event, explicit_agent_id=explicit_agent_id)
        except Exception:
            logger.exception(
                "Photon background processing failed event_id=%s",
                event.get("id") if isinstance(event, dict) else None,
            )


def parse_photon_clients_config(
    raw_json: str,
    default_base_url: str = "https://api.photon.codes",
) -> dict[str, dict[str, Any]]:
    """Parse `PHOTON_CLIENTS_JSON` into per-agent Photon client configurations."""
    cleaned = (raw_json or "").strip()
    if not cleaned:
        return {}
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        logger.warning("Ignoring invalid PHOTON_CLIENTS_JSON: %s", exc)
        return {}
    if not isinstance(parsed, dict):
        logger.warning("Ignoring PHOTON_CLIENTS_JSON: expected a JSON object.")
        return {}

    result: dict[str, dict[str, Any]] = {}
    for agent_id, cfg in parsed.items():
        if not isinstance(cfg, dict):
            continue
        aid = str(agent_id).strip()
        if not aid:
            continue
        project_id = str(cfg.get("project_id") or "").strip()
        api_key = str(cfg.get("api_key") or "").strip()
        sender_id = str(cfg.get("sender_id") or "").strip()
        space_id = str(cfg.get("space_id") or "").strip()
        base_url = str(cfg.get("api_base_url") or default_base_url).strip()
        wh_secret = str(cfg.get("webhook_secret") or "").strip()
        client = (
            PhotonClient(
                api_base_url=base_url,
                api_key=api_key,
                project_id=project_id,
                default_sender_id=sender_id,
            )
            if (api_key and project_id)
            else None
        )
        result[aid] = {
            "client": client,
            "project_id": project_id,
            "webhook_secret": wh_secret,
            "space_id": space_id,
            "sender_id": sender_id,
        }
    return result


def create_photon_router(
    router_service: PhotonMessageRouter,
    webhook_secret: str = "",
) -> APIRouter:
    router = APIRouter(tags=["photon"])

    async def _handle_photon_webhook(
        *,
        request: Request,
        background_tasks: BackgroundTasks,
        sync: bool,
        webhook_id: str | None,
        webhook_timestamp: str | None,
        webhook_signature: str | None,
        target_agent_id: str | None,
        secret: str,
    ) -> dict[str, Any]:
        raw_body = await request.body()
        if secret:
            valid = verify_standard_webhook(
                raw_body=raw_body,
                webhook_id=webhook_id or "",
                webhook_timestamp=webhook_timestamp or "",
                webhook_signature=webhook_signature or "",
                secret=secret,
            )
            if not valid:
                raise HTTPException(status_code=401, detail="Invalid Photon webhook signature.")

        try:
            event = json.loads(raw_body.decode("utf-8"))
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid JSON payload: {exc}") from exc

        incoming = router_service.extract_incoming_message(event)
        if incoming is None:
            return {
                "status": "ignored",
                "event_type": event.get("type") if isinstance(event, dict) else None,
            }

        event_id = str(
            (event.get("id") if isinstance(event, dict) else "") or webhook_id or ""
        ).strip()
        if router_service.mark_event_seen(event_id):
            return {"status": "duplicate", "event_id": event_id}

        if sync:
            return await router_service.process_event(event, explicit_agent_id=target_agent_id)

        background_tasks.add_task(
            router_service.process_event_background,
            event,
            target_agent_id,
        )
        return {
            "status": "accepted",
            "event_id": event_id,
            "space_id": incoming["space_id"],
        }

    @router.post("/webhooks/photon")
    async def photon_webhook(
        request: Request,
        background_tasks: BackgroundTasks,
        sync: bool = Query(default=False),
        webhook_id: str | None = Header(default=None, alias="webhook-id"),
        webhook_timestamp: str | None = Header(default=None, alias="webhook-timestamp"),
        webhook_signature: str | None = Header(default=None, alias="webhook-signature"),
        x_agent_id: str | None = Header(default=None, alias="X-Agent-Id"),
    ) -> dict[str, Any]:
        return await _handle_photon_webhook(
            request=request,
            background_tasks=background_tasks,
            sync=sync,
            webhook_id=webhook_id,
            webhook_timestamp=webhook_timestamp,
            webhook_signature=webhook_signature,
            target_agent_id=x_agent_id,
            secret=webhook_secret,
        )

    @router.post("/webhooks/photon/{agent_id}")
    async def photon_agent_webhook(
        agent_id: str,
        request: Request,
        background_tasks: BackgroundTasks,
        sync: bool = Query(default=False),
        webhook_id: str | None = Header(default=None, alias="webhook-id"),
        webhook_timestamp: str | None = Header(default=None, alias="webhook-timestamp"),
        webhook_signature: str | None = Header(default=None, alias="webhook-signature"),
    ) -> dict[str, Any]:
        secret = router_service.get_webhook_secret_for_agent(agent_id, webhook_secret)
        return await _handle_photon_webhook(
            request=request,
            background_tasks=background_tasks,
            sync=sync,
            webhook_id=webhook_id,
            webhook_timestamp=webhook_timestamp,
            webhook_signature=webhook_signature,
            target_agent_id=agent_id,
            secret=secret,
        )

    return router
