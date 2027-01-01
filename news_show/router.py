"""FastAPI router for the locked /show Morning News Studio."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel

from finance.auth import SESSION_COOKIE_NAME, FinanceAuthManager
from news_show.producer import MorningShowProducer

STATIC_DIR = Path(__file__).resolve().parent.parent / "web_lab" / "static"


class GenerateShowRequest(BaseModel):
    zodiac_sign: str = "Capricorn"
    synthesize_audio: bool = False
    custom_focus: str = ""


def create_news_show_router(
    producer: MorningShowProducer,
    auth_manager: FinanceAuthManager,
) -> APIRouter:
    router = APIRouter(tags=["news_show"])

    def require_auth(request: Request) -> None:
        token = request.cookies.get(SESSION_COOKIE_NAME)
        if not auth_manager.validate_session_token(token):
            raise HTTPException(status_code=401, detail="Authentication required.")

    @router.get("/show", include_in_schema=False)
    async def show_page() -> FileResponse:
        page = STATIC_DIR / "show.html"
        if not page.is_file():
            raise HTTPException(status_code=404, detail="Morning Show UI not found.")
        return FileResponse(page)

    @router.get("/api/v1/show/episodes")
    async def list_episodes(request: Request) -> dict[str, Any]:
        require_auth(request)
        return {"episodes": producer.list_episodes(limit=20)}

    @router.get("/api/v1/show/latest")
    async def latest_episode(request: Request) -> dict[str, Any]:
        require_auth(request)
        ep = producer.get_latest_episode()
        return {"episode": ep}

    @router.get("/api/v1/show/episodes/{episode_id}")
    async def get_episode(episode_id: str, request: Request) -> dict[str, Any]:
        require_auth(request)
        ep = producer.get_episode(episode_id)
        if ep is None:
            raise HTTPException(status_code=404, detail="Episode not found.")
        return {"episode": ep}

    @router.post("/api/v1/show/generate")
    async def generate_episode(req: GenerateShowRequest, request: Request) -> dict[str, Any]:
        require_auth(request)
        ep = await producer.generate_episode(
            zodiac_sign=req.zodiac_sign.strip() or "Capricorn",
            synthesize_audio=bool(req.synthesize_audio),
            custom_focus=req.custom_focus,
        )
        return {"episode": ep}

    @router.get("/api/v1/show/audio/{episode_id}/{segment_idx}")
    async def get_segment_audio(
        episode_id: str,
        segment_idx: int,
        request: Request,
    ) -> FileResponse:
        require_auth(request)
        audio_path = producer.get_audio_path(episode_id, segment_idx)
        if audio_path is None:
            raise HTTPException(status_code=404, detail="Segment audio not found.")
        return FileResponse(audio_path, media_type="audio/mpeg")

    return router
