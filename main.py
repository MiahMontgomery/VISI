"""FastAPI application entrypoint wiring all decoupled engine modules."""

from __future__ import annotations

from contextlib import asynccontextmanager
import logging
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import yaml

from audio.mixer import SpatialAudioMixer, TTSClient
from avatar.video_call_bridge import (
    NeuralVideoAvatarClient,
    VideoCallOrchestrator,
    create_avatar_router,
)
from brain.llm_client import LLMClient
from config import Settings, get_settings
from core.activity_engine import ActivityEngine
from core.persona_loader import PersonaConfig, PersonaRegistry
from core.scheduler import ProactiveScheduler
from core.trainer import InChatTrainer
from finance import FinanceAuditor, FinanceAuthManager, FinanceService, FinanceStore
from finance.connectors.simplefin_client import SimpleFINClient
from finance.connectors.snaptrade_client import SnapTradeClient
from finance.router import create_finance_router
from gaming.mindcraft_bridge import create_gaming_router
from health import HealthService, HealthStore
from health.router import create_health_router
from news_show import MorningShowProducer
from news_show.router import create_news_show_router
from gateway.openbubbles_bridge import (
    MessageRouter,
    OpenBubblesClient,
    create_openbubbles_router,
)
from gateway.openpigeon_handler import OpenPigeonHandler
from gateway.photon_bridge import (
    PhotonClient,
    PhotonMessageRouter,
    create_photon_router,
    parse_photon_clients_config,
)
from gateway.twilio_bridge import create_twilio_router
from memory.mem0_client import AgentMemoryStore
from memory.obsidian_vault import ObsidianVaultMemory
from vr.osc_bridge import VRAvatarBridge, create_vr_router
from vr.unreal_mcp_client import UnrealMCPClient
from vr.world_director import WorldDirector
from vr.world_router import create_world_router
from web_lab.router import STATIC_DIR, create_web_lab_router


class AudioSynthesizeRequest(BaseModel):
    agent_id: str
    text: str
    stereo: bool = False
    sfx_pan: float = 0.25


class ProactiveTriggerRequest(BaseModel):
    chat_guid: str | None = None
    user_id: str = "default"


class VaultNoteWriteRequest(BaseModel):
    path: str
    content: str


def create_app(
    *,
    settings: Settings | None = None,
    persona_registry: PersonaRegistry | None = None,
    llm_client: LLMClient | None = None,
    memory_store: AgentMemoryStore | None = None,
    openbubbles_client: OpenBubblesClient | None = None,
    openpigeon_handler: OpenPigeonHandler | None = None,
    photon_client: PhotonClient | None = None,
    audio_mixer: SpatialAudioMixer | None = None,
    scheduler: ProactiveScheduler | None = None,
    vr_osc_bridge: VRAvatarBridge | None = None,
    unreal_mcp_client: UnrealMCPClient | None = None,
    video_call_orchestrator: VideoCallOrchestrator | None = None,
) -> FastAPI:
    if not logging.getLogger().handlers:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
        )
    cfg = settings or get_settings()

    extra_dirs = [cfg.extra_personas_dir] if cfg.extra_personas_dir else None
    registry = persona_registry or PersonaRegistry(cfg.personas_dir, extra_dirs=extra_dirs)
    registry.load_all()

    llm = llm_client or LLMClient(cfg)
    memory = memory_store or AgentMemoryStore.from_settings(cfg)
    vault_service = memory.obsidian_vault or ObsidianVaultMemory(cfg.obsidian_vault_path)
    trainer = InChatTrainer(
        memory_store=memory,
        llm_client=llm,
        passive_interval=cfg.passive_learning_interval,
    )
    bubbles = openbubbles_client or OpenBubblesClient.from_settings(cfg)
    games = openpigeon_handler or OpenPigeonHandler()
    photon = photon_client or PhotonClient.from_settings(cfg)
    photon_agent_clients = parse_photon_clients_config(
        cfg.photon_clients_json,
        default_base_url=cfg.photon_api_base_url,
    )
    photon_router = PhotonMessageRouter(
        persona_registry=registry,
        llm_client=llm,
        memory_store=memory,
        photon_client=photon,
        default_delay_ms=cfg.default_typing_delay_ms,
        agent_clients=photon_agent_clients,
        trainer=trainer,
    )

    finance_store = FinanceStore(
        data_dir=cfg.finance_data_dir,
        encryption_key=cfg.finance_encryption_key,
        default_tax_rate=cfg.finance_default_tax_rate,
        bank_close_hour=cfg.finance_bank_close_hour,
        bank_reminder_lead_minutes=cfg.finance_bank_reminder_lead_minutes,
    )
    finance_auth = FinanceAuthManager(
        store=finance_store,
        session_secret=cfg.finance_session_secret,
    )
    finance_auditor = FinanceAuditor(
        store=finance_store,
        timezone_name=cfg.finance_timezone,
    )

    def _resolve_default_chat(agent_id: str) -> str | None:
        cached = photon_router.last_space_by_agent.get(agent_id)
        if cached and cached[0]:
            return cached[0]
        if agent_id in photon_router.agent_clients:
            return None
        default_space = cfg.photon_default_space_id.strip()
        if default_space:
            return default_space
        return None

    async def _send_proactive_bubbles(chat_guid: str, msg_bubbles: list[str]) -> Any:
        if chat_guid.startswith("pho_spc_"):
            matched_aid, sender_id = photon_router.resolve_agent_for_space(chat_guid)
            target_client = (
                photon_router.get_client_for_agent(matched_aid)
                if matched_aid
                else photon
            )
            if not sender_id:
                sender_id = cfg.photon_default_sender_id.strip() or None
            return await target_client.send_multi_bubble(
                space_id=chat_guid,
                bubbles=msg_bubbles,
                sender_id=sender_id,
                delay_ms=cfg.default_typing_delay_ms,
            )
        return await bubbles.send_multi_bubble(
            chat_guid=chat_guid,
            bubbles=msg_bubbles,
            delay_ms=cfg.default_typing_delay_ms,
        )

    async def _dispatch_finance_alerts(messages: list[str]) -> int:
        sent_count = 0
        for p in registry.list_personas():
            if p.metadata.get("finance_enabled") is not True:
                continue
            target_chat = p.default_chat_guid or _resolve_default_chat(p.agent_id)
            if not target_chat:
                continue
            await _send_proactive_bubbles(target_chat, messages)
            memory.add_memory(
                namespace=p.memory_namespace,
                content=f"[finance alert] {' '.join(messages)}",
                user_id="default",
                metadata={"kind": "finance_alert"},
            )
            sent_count += 1
        return sent_count

    finance_service = FinanceService(
        store=finance_store,
        auth=finance_auth,
        auditor=finance_auditor,
        simplefin_client=SimpleFINClient(),
        snaptrade_client=SnapTradeClient(
            client_id=cfg.snaptrade_client_id,
            consumer_key=cfg.snaptrade_consumer_key,
        ),
        alert_dispatcher=_dispatch_finance_alerts,
    )
    photon_router.finance_service = finance_service

    health_store = HealthStore(
        data_dir=cfg.health_data_dir,
        timezone_name=cfg.finance_timezone,
    )
    health_service = HealthService(store=health_store, llm_client=llm)
    photon_router.health_service = health_service

    news_show_producer = MorningShowProducer(
        data_dir=cfg.news_show_data_dir,
        persona_registry=registry,
        llm_client=llm,
        finance_service=finance_service,
        health_service=health_service,
        venice_api_key=cfg.venice_api_key or (cfg.llm_api_key if "venice.ai" in cfg.llm_base_url.lower() else ""),
        timezone_name=cfg.finance_timezone,
    )

    proactive_scheduler = scheduler or ProactiveScheduler(
        persona_registry=registry,
        memory_store=memory,
        llm_client=llm,
        outbound_sender=_send_proactive_bubbles,
        timezone=cfg.scheduler_timezone,
        default_chat_resolver=_resolve_default_chat,
    )
    proactive_scheduler.register_finance_job(
        finance_service.run_periodic_audit,
        interval_minutes=cfg.finance_poll_interval_minutes,
    )
    tts = TTSClient.from_settings(cfg)
    mixer = audio_mixer or SpatialAudioMixer(
        tts_client=tts,
        assets_dir=cfg.audio_assets_dir,
        sample_rate=cfg.audio_sample_rate,
        crossfade_ms=cfg.audio_crossfade_ms,
    )

    msg_router = MessageRouter(
        persona_registry=registry,
        llm_client=llm,
        memory_store=memory,
        openbubbles_client=bubbles,
        openpigeon_handler=games,
        default_delay_ms=cfg.default_typing_delay_ms,
        trainer=trainer,
    )
    osc_bridge = vr_osc_bridge or VRAvatarBridge(
        vrchat_host=cfg.vrchat_osc_host,
        vrchat_send_port=cfg.vrchat_osc_send_port,
        vrchat_recv_port=cfg.vrchat_osc_recv_port,
        resonite_host=cfg.resonite_osc_host,
        resonite_port=cfg.resonite_osc_port,
        sample_rate=cfg.audio_sample_rate,
    )
    unreal_client = unreal_mcp_client or UnrealMCPClient(
        base_url=cfg.unreal_mcp_url,
        mock_mode=cfg.unreal_mcp_mock,
    )
    world_director = WorldDirector(
        worlds_dir=cfg.vr_worlds_dir,
        unreal_mcp_url=cfg.unreal_mcp_url,
        unreal_mcp_mock=cfg.unreal_mcp_mock,
        pixel_stream_url=cfg.vr_pixel_stream_url,
    )
    activity_engine = ActivityEngine()
    avatar_client = NeuralVideoAvatarClient.from_settings(cfg)
    call_orchestrator = video_call_orchestrator or VideoCallOrchestrator(
        persona_registry=registry,
        llm_client=llm,
        memory_store=memory,
        audio_mixer=mixer,
        activity_engine=activity_engine,
        avatar_client=avatar_client,
        vr_osc_bridge=osc_bridge,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if cfg.scheduler_enabled:
            proactive_scheduler.start()
        try:
            yield
        finally:
            proactive_scheduler.shutdown(wait=False)

    app = FastAPI(
        title="Multi-Agent Companion, Gaming & STEM Lab Engine",
        version="0.1.0",
        lifespan=lifespan,
    )

    # Expose wired services on app.state for inspection and testing
    app.state.settings = cfg
    app.state.persona_registry = registry
    app.state.llm_client = llm
    app.state.memory_store = memory
    app.state.obsidian_vault = vault_service
    app.state.trainer = trainer
    app.state.openbubbles_client = bubbles
    app.state.openpigeon_handler = games
    app.state.photon_client = photon
    app.state.photon_router = photon_router
    app.state.audio_mixer = mixer
    app.state.scheduler = proactive_scheduler
    app.state.message_router = msg_router
    app.state.vr_osc_bridge = osc_bridge
    app.state.unreal_mcp_client = unreal_client
    app.state.world_director = world_director
    app.state.activity_engine = call_orchestrator.activity_engine
    app.state.video_call_orchestrator = call_orchestrator
    app.state.finance_service = finance_service
    app.state.health_service = health_service
    app.state.news_show_producer = news_show_producer

    app.include_router(
        create_openbubbles_router(
            router_service=msg_router,
            webhook_secret=cfg.openbubbles_webhook_secret,
        )
    )
    app.include_router(
        create_twilio_router(
            persona_registry=registry,
            llm_client=llm,
            memory_store=memory,
        )
    )
    app.include_router(
        create_photon_router(
            router_service=photon_router,
            webhook_secret=cfg.photon_webhook_secret,
        )
    )
    app.include_router(
        create_vr_router(
            osc_bridge=osc_bridge,
            persona_registry=registry,
            unreal_client=unreal_client,
        )
    )
    app.include_router(
        create_world_router(
            world_director=world_director,
            persona_registry=registry,
            llm_client=llm,
            memory_store=memory,
            unreal_client=unreal_client,
        )
    )
    app.include_router(
        create_avatar_router(
            orchestrator=call_orchestrator,
            persona_registry=registry,
        )
    )
    app.include_router(create_gaming_router(registry=registry, settings=cfg))
    app.include_router(create_finance_router(finance_service))
    app.include_router(create_health_router(health_service, finance_auth))
    app.include_router(create_news_show_router(news_show_producer, finance_auth))
    app.include_router(
        create_web_lab_router(
            persona_registry=registry,
            llm_client=llm,
            memory_store=memory,
        )
    )
    if STATIC_DIR.is_dir():
        app.mount("/lab/static", StaticFiles(directory=str(STATIC_DIR)), name="lab_static")

    @app.get("/", include_in_schema=False)
    async def root_redirect() -> RedirectResponse:
        return RedirectResponse(url="/lab")

    @app.get("/health", tags=["system"])
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "personas_loaded": [p.agent_id for p in registry.list_personas()],
            "memory_backend": memory.backend,
            "scheduler_running": proactive_scheduler.scheduler.running,
            "scheduled_jobs": len(proactive_scheduler.list_jobs()),
        }

    @app.post("/api/v1/personas/reload", tags=["personas"])
    async def reload_personas() -> dict[str, Any]:
        loaded = registry.reload()
        jobs = proactive_scheduler.register_personas()
        return {
            "personas_loaded": sorted(loaded.keys()),
            "scheduled_jobs": jobs,
        }

    @app.post("/api/v1/personas/save", tags=["personas"])
    async def save_persona(persona: PersonaConfig) -> dict[str, Any]:
        save_dir = cfg.extra_personas_dir or registry.personas_dir
        save_dir.mkdir(parents=True, exist_ok=True)
        target_path = save_dir / f"{persona.agent_id}.yaml"
        target_path.write_text(
            yaml.safe_dump(
                persona.model_dump(exclude_none=True),
                sort_keys=False,
                allow_unicode=True,
            ),
            encoding="utf-8",
        )
        registry.reload()
        vault_service.ensure_starter_profile(persona.memory_namespace)
        jobs = proactive_scheduler.register_personas()
        return {
            "status": "saved",
            "agent_id": persona.agent_id,
            "memory_namespace": persona.memory_namespace,
            "webhook_path": f"/webhooks/photon/{persona.agent_id}",
            "path": str(target_path),
            "scheduled_jobs": jobs,
        }

    @app.post("/api/v1/audio/synthesize", tags=["audio"])
    async def synthesize_audio(req: AudioSynthesizeRequest) -> Response:
        persona = registry.get(req.agent_id)
        if persona is None:
            raise HTTPException(status_code=404, detail=f"Unknown agent_id: {req.agent_id}")
        wav_bytes, tokens = await mixer.mix_response(
            text=req.text,
            persona=persona,
            stereo=req.stereo,
            sfx_pan=req.sfx_pan,
        )
        return Response(
            content=wav_bytes,
            media_type="audio/wav",
            headers={"X-Audio-Tokens": str(len(tokens))},
        )

    @app.post("/api/v1/scheduler/trigger/{agent_id}", tags=["scheduler"])
    async def trigger_proactive(
        agent_id: str,
        body: ProactiveTriggerRequest | None = None,
    ) -> dict[str, Any]:
        if registry.get(agent_id) is None:
            raise HTTPException(status_code=404, detail=f"Unknown agent_id: {agent_id}")
        req = body or ProactiveTriggerRequest()
        return await proactive_scheduler.trigger_checkin(
            agent_id=agent_id,
            chat_guid=req.chat_guid,
            user_id=req.user_id,
        )

    @app.get("/api/v1/vault/{agent_id}/notes", tags=["vault"])
    async def list_vault_notes(agent_id: str) -> dict[str, Any]:
        persona = registry.get(agent_id)
        if persona is None:
            raise HTTPException(status_code=404, detail=f"Unknown agent_id: {agent_id}")
        vault_service.ensure_starter_profile(persona.memory_namespace)
        return {
            "agent_id": persona.agent_id,
            "memory_namespace": persona.memory_namespace,
            "vault_path": str(vault_service.vault_path),
            "notes": vault_service.list_notes(persona.memory_namespace),
        }

    @app.get("/api/v1/vault/{agent_id}/note", tags=["vault"])
    async def read_vault_note(agent_id: str, path: str) -> dict[str, Any]:
        persona = registry.get(agent_id)
        if persona is None:
            raise HTTPException(status_code=404, detail=f"Unknown agent_id: {agent_id}")
        try:
            return vault_service.read_note(persona.memory_namespace, path)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.put("/api/v1/vault/{agent_id}/note", tags=["vault"])
    async def write_vault_note(agent_id: str, body: VaultNoteWriteRequest) -> dict[str, Any]:
        persona = registry.get(agent_id)
        if persona is None:
            raise HTTPException(status_code=404, detail=f"Unknown agent_id: {agent_id}")
        try:
            return vault_service.write_note(persona.memory_namespace, body.path, body.content)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/v1/vault/{agent_id}/search", tags=["vault"])
    async def search_vault_notes(
        agent_id: str,
        q: str = "",
        limit: int = 5,
        user_id: str = "default",
    ) -> dict[str, Any]:
        persona = registry.get(agent_id)
        if persona is None:
            raise HTTPException(status_code=404, detail=f"Unknown agent_id: {agent_id}")
        hits = vault_service.search_memories(
            namespace=persona.memory_namespace,
            query=q,
            user_id=user_id,
            limit=limit,
        )
        return {
            "agent_id": persona.agent_id,
            "query": q,
            "results": [r.model_dump() for r in hits],
        }

    return app


app = create_app()
