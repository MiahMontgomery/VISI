"""Cloud-native Twilio SMS fallback bridge for headless 24/7 texting.

Allows agents to send and receive SMS messages without keeping a Mac online
when OpenBubbles/BlueBubbles is unavailable.
"""

from __future__ import annotations

from typing import Any, Sequence
from xml.sax.saxutils import escape

import httpx
from fastapi import APIRouter, Form, Header, HTTPException
from fastapi.responses import Response

from audio.mixer import strip_sfx_tags
from brain.llm_client import LLMClient
from config import Settings
from core.persona_loader import PersonaRegistry
from memory.mem0_client import AgentMemoryStore


def build_twiml_response(bubbles: Sequence[str]) -> str:
    """Serialize one or more plain-text message bubbles as valid TwiML XML."""
    message_tags = "".join(
        f"<Message>{escape(bubble.strip())}</Message>"
        for bubble in bubbles
        if bubble and bubble.strip()
    )
    return f'<?xml version="1.0" encoding="UTF-8"?><Response>{message_tags}</Response>'


class TwilioSMSClient:
    """Outbound async SMS client using Twilio's REST API."""

    def __init__(
        self,
        account_sid: str,
        auth_token: str,
        from_number: str = "",
        timeout_seconds: float = 20.0,
    ) -> None:
        self.account_sid = account_sid
        self.auth_token = auth_token
        self.from_number = from_number
        self.timeout_seconds = timeout_seconds

    @classmethod
    def from_settings(cls, settings: Settings) -> "TwilioSMSClient":
        return cls(
            account_sid=settings.twilio_account_sid,
            auth_token=settings.twilio_auth_token,
            from_number=settings.twilio_from_number,
        )

    async def send_sms(
        self,
        to_number: str,
        body: str,
        from_number: str | None = None,
    ) -> dict[str, Any]:
        sender = (from_number or self.from_number).strip()
        if not self.account_sid or not self.auth_token or not sender:
            raise RuntimeError(
                "TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN, and TWILIO_FROM_NUMBER must be configured."
            )
        url = (
            f"https://api.twilio.com/2010-04-01/Accounts/"
            f"{self.account_sid}/Messages.json"
        )
        async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
            resp = await client.post(
                url,
                auth=(self.account_sid, self.auth_token),
                data={"From": sender, "To": to_number, "Body": body},
            )
            resp.raise_for_status()
            return resp.json()


def create_twilio_router(
    persona_registry: PersonaRegistry,
    llm_client: LLMClient,
    memory_store: AgentMemoryStore,
) -> APIRouter:
    router = APIRouter(tags=["twilio"])

    @router.post("/webhooks/twilio")
    async def twilio_sms_webhook(
        From: str = Form(...),
        To: str = Form(default=""),
        Body: str = Form(default=""),
        MessageSid: str = Form(default=""),
        x_agent_id: str | None = Header(default=None, alias="X-Agent-Id"),
    ) -> Response:
        persona = None
        if x_agent_id:
            persona = persona_registry.get(x_agent_id)
        if persona is None and To:
            persona = persona_registry.get_by_handle(To)
        if persona is None:
            all_personas = persona_registry.list_personas()
            if len(all_personas) == 1:
                persona = all_personas[0]
        if persona is None:
            raise HTTPException(
                status_code=404,
                detail="No matching persona found for Twilio webhook (set X-Agent-Id or matching handle).",
            )

        incoming_text = Body.strip()
        memories = memory_store.search_memories(
            namespace=persona.memory_namespace,
            query=incoming_text,
            user_id=From,
            limit=5,
        )
        effective_persona = memory_store.apply_vault_personality(persona)
        reply = await llm_client.generate_reply(
            persona=effective_persona,
            user_message=incoming_text,
            memory_context=[m.text for m in memories],
            multi_bubble=True,
        )
        bubbles = [strip_sfx_tags(b) for b in reply["bubbles"]]
        bubbles = [b for b in bubbles if b]

        memory_store.add_memory(
            namespace=persona.memory_namespace,
            content=f"User: {incoming_text}\nAssistant: {' '.join(bubbles)}",
            user_id=From,
            metadata={"kind": "twilio_sms", "message_sid": MessageSid, "to": To},
        )
        twiml = build_twiml_response(bubbles)
        return Response(content=twiml, media_type="application/xml")

    return router
