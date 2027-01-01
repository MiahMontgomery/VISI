"""Mindcraft co-op agent profile JSON generator driven by `/personas/*.yaml`.

Exports ready-to-run Mindcraft configuration files wired to the local VISI
OpenAI-compatible LLM proxy endpoint and each agent's isolated Mem0 namespace.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException

from config import Settings, get_settings
from core.persona_loader import PersonaConfig, PersonaRegistry

DEFAULT_MINDCRAFT_MODES: dict[str, bool] = {
    "self_preservation": True,
    "unstuck": True,
    "cowardice": False,
    "self_defense": True,
    "hunting": True,
    "item_collecting": True,
    "torch_placing": True,
    "elbow_room": True,
    "idle_strolling": True,
}


def build_mindcraft_profile(
    persona: PersonaConfig,
    settings: Settings,
    *,
    model_override: str | None = None,
    base_url_override: str | None = None,
    modes_override: dict[str, bool] | None = None,
    cooldown_ms: int = 3000,
) -> dict[str, Any]:
    """Build a Mindcraft-compatible agent profile JSON dict from a `PersonaConfig`."""
    llm_url = (base_url_override or settings.llm_base_url).rstrip("/")
    model_name = model_override or settings.text_model
    modes = {**DEFAULT_MINDCRAFT_MODES, **(modes_override or {})}
    system_prompt = persona.render_system_prompt(
        "In Minecraft co-op, collaborate warmly, keep chat messages short, "
        "and remember shared builds and player preferences."
    )

    return {
        "name": persona.agent_id,
        "display_name": persona.display_name,
        "model": {
            "api": "openai",
            "model": model_name,
            "url": llm_url,
            "params": {"temperature": 0.7},
        },
        "embedding": {
            "api": "openai",
            "model": settings.mem0_embedding_model,
            "url": llm_url,
        },
        "cooldown": cooldown_ms,
        "speak_model": persona.voice_model_id,
        "conversing": system_prompt,
        "coding": (
            f"You are {persona.display_name} writing clean, safe Mineflayer actions "
            "for cooperative survival and building."
        ),
        "saving_memory": (
            f"Summarize important Minecraft coordinates, resources, and player notes "
            f"for memory namespace '{persona.memory_namespace}'."
        ),
        "modes": modes,
        "visi_bridge": {
            "agent_id": persona.agent_id,
            "memory_namespace": persona.memory_namespace,
            "mem0_backend": settings.mem0_backend,
            "llm_proxy_url": llm_url,
            "available_sfx_tags": persona.available_sfx_tags,
            "apple_id_handle": persona.apple_id_handle,
        },
    }


def export_mindcraft_profiles(
    registry: PersonaRegistry,
    settings: Settings,
    output_dir: Path | str,
    *,
    model_override: str | None = None,
    base_url_override: str | None = None,
) -> list[Path]:
    """Write one Mindcraft profile JSON per loaded YAML persona into `output_dir`."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    for persona in registry.list_personas():
        profile = build_mindcraft_profile(
            persona,
            settings,
            model_override=model_override,
            base_url_override=base_url_override,
        )
        file_path = out_path / f"{persona.agent_id}.json"
        file_path.write_text(json.dumps(profile, indent=2), encoding="utf-8")
        written.append(file_path)

    return written


def create_gaming_router(registry: PersonaRegistry, settings: Settings) -> APIRouter:
    router = APIRouter(tags=["gaming"])

    @router.get("/api/v1/gaming/mindcraft/profiles")
    async def list_mindcraft_profiles() -> dict[str, Any]:
        return {
            "profiles": [
                build_mindcraft_profile(p, settings)
                for p in registry.list_personas()
            ]
        }

    @router.get("/api/v1/gaming/mindcraft/profiles/{agent_id}")
    async def get_mindcraft_profile(agent_id: str) -> dict[str, Any]:
        persona = registry.get(agent_id)
        if persona is None:
            raise HTTPException(status_code=404, detail=f"Unknown agent_id: {agent_id}")
        return build_mindcraft_profile(persona, settings)

    return router


def _main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(
        description="Export Mindcraft JSON agent profiles from /personas/*.yaml"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/mindcraft_profiles"),
        help="Directory where Mindcraft JSON profiles will be written",
    )
    parser.add_argument("--personas-dir", type=Path, default=settings.personas_dir)
    parser.add_argument("--base-url", default=None, help="Override LLM_BASE_URL")
    parser.add_argument("--model", default=None, help="Override TEXT_MODEL")
    args = parser.parse_args()

    reg = PersonaRegistry(args.personas_dir)
    reg.load_all()
    paths = export_mindcraft_profiles(
        reg,
        settings,
        args.output_dir,
        model_override=args.model,
        base_url_override=args.base_url,
    )
    print(json.dumps({"exported": [str(p) for p in paths]}, indent=2))


if __name__ == "__main__":
    _main()
