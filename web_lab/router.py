"""FastAPI router for the iPad Interactive STEM Lab & Handwriting Grader."""

from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Any

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from PIL import Image, UnidentifiedImageError

from brain.llm_client import LLMClient
from core.persona_loader import PersonaRegistry
from memory.mem0_client import AgentMemoryStore

STATIC_DIR = Path(__file__).resolve().parent / "static"

SIMULATORS: list[dict[str, Any]] = [
    {
        "id": "phet",
        "name": "PhET",
        "description": "Interactive physics, chemistry, and circuit simulations",
        "default_url": "https://phet.colorado.edu/sims/html/circuit-construction-kit-dc/latest/circuit-construction-kit-dc_en.html",
        "presets": [
            {
                "label": "Circuit Kit (DC)",
                "url": "https://phet.colorado.edu/sims/html/circuit-construction-kit-dc/latest/circuit-construction-kit-dc_en.html",
            },
            {
                "label": "Projectile Motion",
                "url": "https://phet.colorado.edu/sims/html/projectile-motion/latest/projectile-motion_en.html",
            },
            {
                "label": "Forces & Motion",
                "url": "https://phet.colorado.edu/sims/html/forces-and-motion-basics/latest/forces-and-motion-basics_en.html",
            },
            {
                "label": "Pendulum Lab",
                "url": "https://phet.colorado.edu/sims/html/pendulum-lab/latest/pendulum-lab_en.html",
            },
            {
                "label": "Balancing Equations",
                "url": "https://phet.colorado.edu/sims/html/balancing-chemical-equations/latest/balancing-chemical-equations_en.html",
            },
        ],
    },
    {
        "id": "falstad",
        "name": "Falstad Circuits",
        "description": "Real-time analog/digital circuit simulator",
        "default_url": "https://www.falstad.com/circuit/circuitjs.html",
        "presets": [
            {
                "label": "CircuitJS Sandbox",
                "url": "https://www.falstad.com/circuit/circuitjs.html",
            }
        ],
    },
    {
        "id": "desmos",
        "name": "Desmos",
        "description": "Graphing calculator & geometric visualizer",
        "default_url": "https://www.desmos.com/calculator",
        "presets": [
            {
                "label": "Graphing Calculator",
                "url": "https://www.desmos.com/calculator",
            }
        ],
    },
]


def _decode_image_input(raw_bytes: bytes | None, image_base64: str | None) -> tuple[bytes, str]:
    """Extract and validate image bytes from either multipart file or base64 data URL."""
    payload = raw_bytes or b""
    mime_type = "image/png"

    if not payload and image_base64:
        text = image_base64.strip()
        if text.startswith("data:") and "," in text:
            header, b64_part = text.split(",", 1)
            if ";" in header:
                mime_type = header[5:].split(";", 1)[0] or "image/png"
            text = b64_part
        try:
            payload = base64.b64decode(text, validate=True)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid base64 image: {exc}") from exc

    if not payload:
        raise HTTPException(status_code=400, detail="No image data submitted.")

    try:
        with Image.open(io.BytesIO(payload)) as img:
            fmt = (img.format or "PNG").upper()
            img.verify()
    except (UnidentifiedImageError, OSError, SyntaxError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}") from exc

    if fmt == "JPEG":
        mime_type = "image/jpeg"
    elif fmt == "WEBP":
        mime_type = "image/webp"
    else:
        mime_type = "image/png"

    return payload, mime_type


def create_web_lab_router(
    persona_registry: PersonaRegistry,
    llm_client: LLMClient,
    memory_store: AgentMemoryStore,
) -> APIRouter:
    router = APIRouter(tags=["web_lab"])

    @router.get("/lab", include_in_schema=False)
    async def lab_page() -> FileResponse:
        index_path = STATIC_DIR / "index.html"
        if not index_path.is_file():
            raise HTTPException(status_code=404, detail="STEM Lab UI not found.")
        return FileResponse(index_path)

    @router.get("/hub", include_in_schema=False)
    async def hub_page() -> FileResponse:
        hub_path = STATIC_DIR / "hub.html"
        if not hub_path.is_file():
            raise HTTPException(status_code=404, detail="Companion Hub UI not found.")
        return FileResponse(hub_path)

    @router.get("/api/lab/personas")
    async def list_lab_personas() -> dict[str, Any]:
        return {
            "personas": [
                {
                    "agent_id": p.agent_id,
                    "display_name": p.display_name,
                    "available_sfx_tags": p.available_sfx_tags,
                    "memory_namespace": p.memory_namespace,
                }
                for p in persona_registry.list_personas()
            ]
        }

    @router.get("/api/lab/simulators")
    async def list_simulators() -> dict[str, Any]:
        return {"simulators": SIMULATORS}

    @router.post("/api/lab/grade")
    async def grade_submission(
        agent_id: str = Form(...),
        image: UploadFile | None = File(default=None),
        image_base64: str | None = Form(default=None),
        subject: str = Form(default=""),
        student_note: str = Form(default=""),
        simulator_tab: str = Form(default=""),
        user_id: str = Form(default="default"),
    ) -> dict[str, Any]:
        persona = persona_registry.get(agent_id)
        if persona is None:
            raise HTTPException(status_code=404, detail=f"Unknown agent_id: {agent_id}")

        raw_bytes = await image.read() if image is not None else None
        img_bytes, mime_type = _decode_image_input(raw_bytes, image_base64)

        result = await llm_client.grade_handwriting(
            persona=persona,
            image_bytes=img_bytes,
            subject_hint=subject,
            student_note=student_note,
            simulator_context=simulator_tab,
            mime_type=mime_type,
        )

        # Log concise grading summary into the active agent's isolated namespace
        memory_note = (
            f"[STEM Lab grade | subject={subject or 'general'} | "
            f"verdict={result['final_verdict']}] {result['summary']}"
        )
        memory_store.add_memory(
            namespace=persona.memory_namespace,
            content=memory_note,
            user_id=user_id,
            metadata={
                "kind": "stem_lab_grade",
                "subject": subject,
                "simulator_tab": simulator_tab,
                "verdict": result["final_verdict"],
            },
        )

        return {
            "agent_id": persona.agent_id,
            "display_name": persona.display_name,
            "memory_namespace": persona.memory_namespace,
            **result,
        }

    return router
