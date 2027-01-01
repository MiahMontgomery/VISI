"""FastAPI router for VISI World v1 (/world) — 3D VR, Science Lab & Cloud VM."""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from brain.llm_client import LLMClient
from core.persona_loader import PersonaRegistry
from memory.mem0_client import AgentMemoryStore
from vr.osc_bridge import extract_viseme_frames
from vr.science_engine import (
    CHEMISTRY_PRESETS,
    plan_glovebox_sequence,
    simulate_bio_math,
    simulate_chemistry_reaction,
    solve_robot_arm_ik,
)
from vr.world_director import WorldDirector
from web_lab.router import STATIC_DIR

logger = logging.getLogger(__name__)


class SelectWorldRequest(BaseModel):
    world_id: str


class ChemistrySimRequest(BaseModel):
    preset: str = "oil_water_convection"
    reagent_a: str | None = None
    reagent_b: str | None = None
    molarity_a: float | None = None
    molarity_b: float | None = None
    volume_ml: float | None = None
    temperature_c: float = 22.0
    uv_365nm: bool | None = None
    elapsed_s: float = 12.0


class RoboticsSimRequest(BaseModel):
    mode: str = "ik"  # "ik" | "sequence"
    target_x: float = 0.34
    target_y: float = 0.0
    target_z: float = 0.14
    payload_kg: float = 0.05
    wells: list[str] = Field(default_factory=lambda: ["A1", "A6", "D6", "H12"])


class BioMathSimRequest(BaseModel):
    mode: str = "dna"  # "dna" | "orbital" | "lotka_volterra"
    base_pairs: int = 24
    orbital: str = "2p_z"
    steps: int = 60


class WorldChatRequest(BaseModel):
    agent_id: str
    message: str
    user_id: str = "default"
    lab_context: str = ""


class VMConnectRequest(BaseModel):
    provider: str = "local_webxr"
    unreal_mcp_url: str = "http://127.0.0.1:8000/mcp"
    pixel_stream_url: str = ""
    mock_mode: bool = True


def create_world_router(
    *,
    world_director: WorldDirector,
    persona_registry: PersonaRegistry,
    llm_client: LLMClient,
    memory_store: AgentMemoryStore,
    unreal_client: Any | None = None,
) -> APIRouter:
    router = APIRouter(tags=["world"])

    # In-memory snapshot of latest science telemetry for room context
    last_state: dict[str, Any] = {
        "chemistry": simulate_chemistry_reaction(preset="oil_water_convection"),
        "robotics": solve_robot_arm_ik(0.34, 0.0, 0.14),
        "bio_math": simulate_bio_math(mode="dna", base_pairs=24),
    }

    @router.get("/world", include_in_schema=False)
    async def world_page() -> FileResponse:
        page = STATIC_DIR / "world.html"
        if not page.is_file():
            raise HTTPException(status_code=404, detail="VISI World UI not found.")
        return FileResponse(page)

    @router.get("/api/v1/world/presets")
    async def list_world_presets() -> dict[str, Any]:
        return {
            "active_world_id": world_director.get_active_world_id(),
            "worlds": world_director.list_worlds(),
            "chemistry_presets": [
                {"id": k, "label": v["label"], "equation": v["equation"], "description": v["description"]}
                for k, v in CHEMISTRY_PRESETS.items()
            ],
        }

    @router.get("/api/v1/world/state")
    async def get_world_state() -> dict[str, Any]:
        return {
            "active_world": world_director.get_active_world(),
            "sim_state": last_state,
            "vm": await world_director.get_vm_status(unreal_client=unreal_client),
        }

    @router.post("/api/v1/world/select")
    async def select_world(req: SelectWorldRequest) -> dict[str, Any]:
        try:
            world = world_director.set_active_world(req.world_id)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        if unreal_client is not None:
            try:
                await unreal_client.arrange_room_preset(world.get("ue5_preset", "cozy_date_lounge"))
                await unreal_client.set_lighting_mood(world.get("mood", "cozy_evening"))
            except Exception as exc:
                logger.info("Unreal sync skipped on world select: %s", exc)
        return {"status": "selected", "active_world": world}

    @router.post("/api/v1/world/generate")
    async def generate_world(
        name: str = Form(...),
        prompt: str = Form(...),
        vibe_image: UploadFile | None = File(default=None),
    ) -> dict[str, Any]:
        img_bytes: bytes | None = None
        mime_type = "image/jpeg"
        if vibe_image is not None:
            img_bytes = await vibe_image.read()
            if vibe_image.content_type and vibe_image.content_type.startswith("image/"):
                mime_type = vibe_image.content_type
            if len(img_bytes) > 15 * 1024 * 1024:
                raise HTTPException(status_code=400, detail="Vibe image exceeds 15 MB limit.")
        try:
            world = await world_director.generate_world_from_prompt(
                name=name,
                prompt=prompt,
                vibe_image_bytes=img_bytes if img_bytes else None,
                mime_type=mime_type,
                llm_client=llm_client,
            )
            world_director.set_active_world(world["world_id"])
            return {"status": "generated", "world": world}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post("/api/v1/world/assets/upload")
    async def upload_world_asset(
        file: UploadFile = File(...),
        world_id: str | None = Form(default=None),
    ) -> dict[str, Any]:
        raw = await file.read()
        try:
            asset = world_director.save_uploaded_asset(
                filename=file.filename or "asset.glb",
                raw_bytes=raw,
                world_id=world_id,
            )
            if unreal_client is not None and asset["ext"] in {".splat", ".spz", ".ply"}:
                try:
                    await unreal_client.load_gaussian_splat(asset["url"], label=asset["filename"])
                except Exception as exc:
                    logger.info("Unreal splat sync skipped: %s", exc)
            return {"status": "uploaded", "asset": asset}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.get("/api/v1/world/assets/{filename}")
    async def serve_world_asset(filename: str) -> FileResponse:
        try:
            path = world_director.resolve_asset_path(filename)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return FileResponse(path)

    @router.post("/api/v1/world/sim/chemistry")
    async def run_chemistry_sim(req: ChemistrySimRequest) -> dict[str, Any]:
        result = simulate_chemistry_reaction(
            preset=req.preset,
            reagent_a=req.reagent_a,
            reagent_b=req.reagent_b,
            molarity_a=req.molarity_a,
            molarity_b=req.molarity_b,
            volume_ml=req.volume_ml,
            temperature_c=req.temperature_c,
            uv_365nm=req.uv_365nm,
            elapsed_s=req.elapsed_s,
        )
        last_state["chemistry"] = result
        if unreal_client is not None:
            try:
                ue_rxn_map = {
                    "oil_water_convection": "elephant_toothpaste",
                    "macro_acid_base_droplet": "acid_base_titration",
                    "uv_chemiluminescence": "luminol_chemiluminescence",
                    "neutralization_titration": "acid_base_titration",
                }
                intensity = max(0.2, min(1.0, result["glow_intensity"] or 0.7))
                await unreal_client.trigger_chemistry_reaction(
                    ue_rxn_map.get(result["preset"], "acid_base_titration"),
                    intensity=intensity,
                )
            except Exception as exc:
                logger.info("Unreal chemistry sync skipped: %s", exc)
        return result

    @router.post("/api/v1/world/sim/robotics")
    async def run_robotics_sim(req: RoboticsSimRequest) -> dict[str, Any]:
        if req.mode.strip().lower() == "sequence":
            seq = plan_glovebox_sequence(req.wells, payload_kg=req.payload_kg)
            if seq["waypoints"]:
                last_state["robotics"] = seq["waypoints"][-1]
            return seq
        solved = solve_robot_arm_ik(
            req.target_x,
            req.target_y,
            req.target_z,
            payload_kg=req.payload_kg,
        )
        last_state["robotics"] = solved
        return solved

    @router.post("/api/v1/world/sim/bio-math")
    async def run_bio_math_sim(req: BioMathSimRequest) -> dict[str, Any]:
        result = simulate_bio_math(
            mode=req.mode,
            base_pairs=req.base_pairs,
            orbital=req.orbital,
            steps=req.steps,
        )
        last_state["bio_math"] = result
        return result

    @router.post("/api/v1/world/chat")
    async def world_persona_chat(req: WorldChatRequest) -> dict[str, Any]:
        persona = persona_registry.get(req.agent_id)
        if persona is None:
            raise HTTPException(status_code=404, detail=f"Unknown agent_id: {req.agent_id}")
        msg = req.message.strip()
        if not msg:
            raise HTTPException(status_code=400, detail="Message cannot be empty.")

        world = world_director.get_active_world()
        effective = memory_store.apply_vault_personality(persona)
        chem_summary = (last_state.get("chemistry") or {}).get("summary", "")
        rob = last_state.get("robotics") or {}
        rob_summary = (
            f"Robot arm tip={rob.get('achieved_target_m')}m err={rob.get('position_error_m')}m "
            f"reachable={rob.get('reachable')}"
        )
        bio_summary = (last_state.get("bio_math") or {}).get("summary", "")

        context = [
            f"[VR World] You are hanging out inside '{world['name']}' ({world['description']}).",
            f"[Live Science Telemetry] {chem_summary} | {rob_summary} | {bio_summary}",
        ]
        if req.lab_context.strip():
            context.append(f"[User Context] {req.lab_context.strip()[:400]}")

        memories = memory_store.search_memories(
            namespace=persona.memory_namespace,
            query=msg,
            user_id=req.user_id,
            limit=4,
        )
        for m in memories:
            context.append(m.text)

        reply_text = ""
        emotion = "happy"
        if getattr(llm_client, "api_key", "not-required") in ("", "not-required"):
            reply_text = (
                f"Hanging out in {world['name']}! Right now the bench reads: {chem_summary}. "
                f"Set LLM_API_KEY in .env anytime for live AI chat."
            )
        else:
            reply = await llm_client.generate_reply(
                persona=effective,
                user_message=msg,
                memory_context=context,
                multi_bubble=False,
            )
            reply_text = str(reply.get("raw_text") or "").strip() or "Right here with you in the room!"

        low = reply_text.lower()
        if any(w in low for w in ("cool", "awesome", "love", "glow", "wow")):
            emotion = "excited"
        elif any(w in low for w in ("think", "equation", "formula", "angle", "torque")):
            emotion = "thinking"

        memory_store.add_memory(
            namespace=persona.memory_namespace,
            content=f"[VR World: {world['name']}] User: {msg}\nAssistant: {reply_text}",
            user_id=req.user_id,
            metadata={"kind": "vr_world_chat", "world_id": world["world_id"]},
        )

        # Synthetic WAV viseme envelope scaled to reply length for real-time lip animation
        import io
        import wave
        import numpy as np

        sr = 8000
        dur = max(0.6, min(4.0, len(reply_text) * 0.04))
        t = np.linspace(0.0, dur, int(sr * dur), endpoint=False)
        env = np.sin(2.0 * np.pi * 220.0 * t) * np.abs(np.sin(2.0 * np.pi * 4.5 * t)) * 0.65
        pcm16 = (np.clip(env, -1.0, 1.0) * 32767.0).astype(np.int16)
        wav_buf = io.BytesIO()
        with wave.open(wav_buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm16.tobytes())
        visemes = extract_viseme_frames(wav_buf.getvalue(), sample_rate=sr, fps=20)

        return {
            "agent_id": persona.agent_id,
            "display_name": persona.display_name,
            "world_id": world["world_id"],
            "reply": reply_text,
            "emotion": emotion,
            "viseme_count": len(visemes),
            "visemes": visemes[:40],
        }

    @router.get("/api/v1/world/vm/status")
    async def vm_status() -> dict[str, Any]:
        return await world_director.get_vm_status(unreal_client=unreal_client)

    @router.post("/api/v1/world/vm/connect")
    async def vm_connect(req: VMConnectRequest) -> dict[str, Any]:
        try:
            status = await world_director.configure_vm(
                provider=req.provider,
                unreal_mcp_url=req.unreal_mcp_url,
                pixel_stream_url=req.pixel_stream_url,
                mock_mode=req.mock_mode,
                unreal_client=unreal_client,
            )
            return {"status": "updated", "vm": status}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return router
