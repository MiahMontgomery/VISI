"""FastAPI webhook listener and outbound client for OpenBubbles / BlueBubbles.

Routes 1-on-1 and group chats dynamically across multiple `agent_id`s loaded
from YAML, dispatches paced multi-bubble replies, and forwards turn-based
OpenPigeon game payloads to `OpenPigeonHandler`.
"""

from __future__ import annotations

import asyncio
import uuid
from typing import Any

import httpx
from fastapi import APIRouter, Header, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from audio.mixer import strip_sfx_tags
from brain.llm_client import LLMClient
from config import Settings
from core.persona_loader import PersonaConfig, PersonaRegistry
from gateway.openpigeon_handler import OpenPigeonHandler
from memory.mem0_client import AgentMemoryStore


class OpenBubblesHandle(BaseModel):
    model_config = ConfigDict(extra="allow")

    address: str


class OpenBubblesChat(BaseModel):
    model_config = ConfigDict(extra="allow")

    guid: str
    chatIdentifier: str | None = None
    style: int | None = None  # BlueBubbles: 45 = DM, 43 = group
    participants: list[OpenBubblesHandle] = Field(default_factory=list)


class OpenBubblesMessageData(BaseModel):
    model_config = ConfigDict(extra="allow")

    guid: str = Field(default_factory=lambda: f"msg-{uuid.uuid4().hex[:8]}")
    text: str | None = ""
    isFromMe: bool = False
    handle: OpenBubblesHandle | None = None
    chats: list[OpenBubblesChat] = Field(default_factory=list)
    balloonBundleId: str | None = None
    payloadData: Any = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class OpenBubblesWebhookEvent(BaseModel):
    model_config = ConfigDict(extra="allow")

    type: str
    data: OpenBubblesMessageData


class OpenBubblesClient:
    """Async outbound client compatible with BlueBubbles / OpenBubbles REST API."""

    def __init__(
        self,
        server_url: str,
        api_password: str = "",
        timeout_seconds: float = 30.0,
    ) -> None:
        self.server_url = server_url.rstrip("/")
        self.api_password = api_password
        self.timeout_seconds = timeout_seconds

    @classmethod
    def from_settings(cls, settings: Settings) -> "OpenBubblesClient":
        return cls(
            server_url=settings.openbubbles_server_url,
            api_password=settings.openbubbles_api_password,
        )

    def _params(self) -> dict[str, str]:
        return {"password": self.api_password} if self.api_password else {}

    async def send_text(
        self,
        chat_guid: str,
        message: str,
        temp_guid: str | None = None,
        method: str = "private-api",
    ) -> dict[str, Any]:
        payload = {
            "chatGuid": chat_guid,
            "tempGuid": temp_guid or f"tmp-{uuid.uuid4().hex}",
            "message": message,
            "method": method,
        }
        async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
            response = await client.post(
                f"{self.server_url}/api/v1/message/text",
                params=self._params(),
                json=payload,
            )
            response.raise_for_status()
            return response.json()

    async def send_multi_bubble(
        self,
        chat_guid: str,
        bubbles: list[str],
        delay_ms: int = 450,
    ) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        cleaned = [b.strip() for b in bubbles if b and b.strip()]
        for idx, bubble in enumerate(cleaned):
            res = await self.send_text(chat_guid=chat_guid, message=bubble)
            results.append(res)
            if idx < len(cleaned) - 1 and delay_ms > 0:
                await asyncio.sleep(delay_ms / 1000.0)
        return results

    async def send_game_payload(
        self,
        chat_guid: str,
        game_payload: dict[str, Any],
        caption: str = "",
    ) -> dict[str, Any]:
        payload = {
            "chatGuid": chat_guid,
            "tempGuid": f"tmp-{uuid.uuid4().hex}",
            "balloonBundleId": game_payload.get("balloonBundleId", "com.openpigeon.game"),
            "url": game_payload.get("url", ""),
            "payloadData": game_payload.get("payloadData", ""),
            "message": caption or game_payload.get("caption", ""),
            "gamePayload": game_payload,
        }
        async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
            response = await client.post(
                f"{self.server_url}/api/v1/message/balloon",
                params=self._params(),
                json=payload,
            )
            response.raise_for_status()
            return response.json()

    async def send_audio(
        self,
        chat_guid: str,
        wav_bytes: bytes,
        filename: str = "voice_note.wav",
    ) -> dict[str, Any]:
        data = {
            "chatGuid": chat_guid,
            "tempGuid": f"tmp-{uuid.uuid4().hex}",
            "name": filename,
        }
        files = {"attachment": (filename, wav_bytes, "audio/wav")}
        async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
            response = await client.post(
                f"{self.server_url}/api/v1/message/attachment",
                params=self._params(),
                data=data,
                files=files,
            )
            response.raise_for_status()
            return response.json()


class MessageRouter:
    """Dispatches OpenBubbles webhook events to matching dynamic personas."""

    def __init__(
        self,
        persona_registry: PersonaRegistry,
        llm_client: LLMClient,
        memory_store: AgentMemoryStore,
        openbubbles_client: OpenBubblesClient,
        openpigeon_handler: OpenPigeonHandler,
        default_delay_ms: int = 450,
        trainer: Any | None = None,
    ) -> None:
        self.persona_registry = persona_registry
        self.llm_client = llm_client
        self.memory_store = memory_store
        self.openbubbles_client = openbubbles_client
        self.openpigeon_handler = openpigeon_handler
        self.default_delay_ms = default_delay_ms
        self.trainer = trainer

    def resolve_target_agents(
        self,
        event: OpenBubblesWebhookEvent,
        explicit_agent_id: str | None = None,
    ) -> list[PersonaConfig]:
        data = event.data
        if event.type != "new-message":
            return []
        if data.isFromMe and not data.metadata.get("allow_from_me"):
            return []

        # 1. Explicit target agent override (header or webhook metadata)
        target_id = explicit_agent_id or data.metadata.get("target_agent_id")
        if target_id:
            persona = self.persona_registry.get(str(target_id))
            return [persona] if persona else []

        chat = data.chats[0] if data.chats else None
        participants = [h.address for h in (chat.participants if chat else []) if h.address]
        is_group = bool(
            chat
            and (
                chat.style == 43
                or ";+;" in chat.guid
                or len(participants) > 1
            )
        )

        # 2. Group chat routing via @mentions / aliases, with participant fallback
        if is_group:
            return self.persona_registry.resolve_group_targets(
                text=data.text or "",
                participant_handles=participants,
            )

        # 3. 1-on-1 DM handle matching
        handle_candidates: list[str] = []
        recipient_handle = data.metadata.get("recipient_handle")
        if recipient_handle:
            handle_candidates.append(str(recipient_handle))
        if chat and chat.chatIdentifier:
            handle_candidates.append(chat.chatIdentifier)
        handle_candidates.extend(participants)

        for candidate in handle_candidates:
            persona = self.persona_registry.get_by_handle(candidate)
            if persona is not None:
                return [persona]

        return []

    async def process_webhook(
        self,
        event: OpenBubblesWebhookEvent,
        explicit_agent_id: str | None = None,
        bubble_delay_ms: int | None = None,
    ) -> dict[str, Any]:
        targets = self.resolve_target_agents(event, explicit_agent_id=explicit_agent_id)
        if not targets:
            return {"status": "ignored", "event_type": event.type, "routed_agents": []}

        data = event.data
        chat_guid = data.chats[0].guid if data.chats else "unknown"
        sender_id = data.handle.address if data.handle else "default"
        delay = self.default_delay_ms if bubble_delay_ms is None else bubble_delay_ms

        is_game = self.openpigeon_handler.is_game_payload(
            balloon_bundle_id=data.balloonBundleId,
            payload_data=data.payloadData,
            text=data.text,
        )

        responses: list[dict[str, Any]] = []
        for persona in targets:
            if is_game:
                raw_game = data.payloadData if data.payloadData is not None else (data.text or "")
                if (
                    isinstance(raw_game, dict)
                    and data.balloonBundleId
                    and "balloonBundleId" not in raw_game
                ):
                    raw_game = {**raw_game, "balloonBundleId": data.balloonBundleId}
                encoded_turn, next_state, chosen_move = await self.openpigeon_handler.handle_turn(
                    raw_payload=raw_game,
                    persona=persona,
                    llm_client=self.llm_client,
                )
                await self.openbubbles_client.send_game_payload(
                    chat_guid=chat_guid,
                    game_payload=encoded_turn,
                    caption=chosen_move.commentary,
                )
                self.memory_store.add_memory(
                    namespace=persona.memory_namespace,
                    content=f"Played {next_state.game_type} move '{chosen_move.move}' (status={next_state.status})",
                    user_id=sender_id,
                    metadata={"kind": "game_turn", "match_id": next_state.match_id},
                )
                responses.append(
                    {
                        "agent_id": persona.agent_id,
                        "mode": "game_turn",
                        "move": chosen_move.move,
                        "commentary": chosen_move.commentary,
                        "game_payload": encoded_turn,
                        "status": next_state.status,
                    }
                )
                continue

            incoming_text = (data.text or "").strip()
            if self.trainer is not None:
                cmd_reply = self.trainer.handle_command(persona, incoming_text)
                if cmd_reply is not None:
                    await self.openbubbles_client.send_multi_bubble(
                        chat_guid=chat_guid,
                        bubbles=[cmd_reply],
                        delay_ms=0,
                    )
                    responses.append(
                        {
                            "agent_id": persona.agent_id,
                            "mode": "trained",
                            "bubbles": [cmd_reply],
                            "raw_text": cmd_reply,
                        }
                    )
                    continue
            history = self.memory_store.get_recent_conversation_turns(
                namespace=persona.memory_namespace,
                user_id=sender_id,
                max_turns=16,
            )
            memories = self.memory_store.search_memories(
                namespace=persona.memory_namespace,
                query=incoming_text,
                user_id=sender_id,
                limit=5,
            )
            memory_lines = [m.text for m in memories]

            effective_persona = self.memory_store.apply_vault_personality(persona)
            reply = await self.llm_client.generate_reply(
                persona=effective_persona,
                user_message=incoming_text,
                memory_context=memory_lines,
                history=history,
                multi_bubble=True,
            )
            bubbles = [strip_sfx_tags(b) for b in reply["bubbles"]]
            bubbles = [b for b in bubbles if b]

            await self.openbubbles_client.send_multi_bubble(
                chat_guid=chat_guid,
                bubbles=bubbles,
                delay_ms=delay,
            )

            self.memory_store.add_memory(
                namespace=persona.memory_namespace,
                content=f"User: {incoming_text}\nAssistant: {' '.join(bubbles)}",
                user_id=sender_id,
                metadata={"kind": "chat_exchange", "chat_guid": chat_guid},
            )
            if self.trainer is not None:
                await self.trainer.maybe_consolidate(persona, user_id=sender_id)
            responses.append(
                {
                    "agent_id": persona.agent_id,
                    "mode": "chat",
                    "bubbles": bubbles,
                    "raw_text": reply["raw_text"],
                }
            )

        return {
            "status": "processed",
            "chat_guid": chat_guid,
            "routed_agents": [p.agent_id for p in targets],
            "responses": responses,
        }


class DirectGameTurnRequest(BaseModel):
    agent_id: str
    payload: dict[str, Any] | str


def create_openbubbles_router(
    router_service: MessageRouter,
    webhook_secret: str = "",
) -> APIRouter:
    router = APIRouter(tags=["gateway"])

    @router.post("/webhooks/openbubbles")
    async def openbubbles_webhook(
        event: OpenBubblesWebhookEvent,
        x_webhook_secret: str | None = Header(default=None, alias="X-Webhook-Secret"),
        x_agent_id: str | None = Header(default=None, alias="X-Agent-Id"),
    ) -> dict[str, Any]:
        if webhook_secret and x_webhook_secret != webhook_secret:
            raise HTTPException(status_code=401, detail="Invalid webhook secret.")
        return await router_service.process_webhook(event, explicit_agent_id=x_agent_id)

    @router.post("/api/v1/game/turn")
    async def process_game_turn(request: DirectGameTurnRequest) -> dict[str, Any]:
        persona = router_service.persona_registry.get(request.agent_id)
        if persona is None:
            raise HTTPException(status_code=404, detail=f"Unknown agent_id: {request.agent_id}")
        encoded, next_state, chosen = await router_service.openpigeon_handler.handle_turn(
            raw_payload=request.payload,
            persona=persona,
            llm_client=router_service.llm_client,
        )
        return {
            "agent_id": persona.agent_id,
            "move": chosen.model_dump(),
            "state": next_state.model_dump(),
            "game_payload": encoded,
        }

    return router
