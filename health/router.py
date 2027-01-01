"""FastAPI router for the locked /health-hub portal and Apple iOS Health ingest."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import APIRouter, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel

from finance.auth import SESSION_COOKIE_NAME, FinanceAuthManager
from health.service import HealthService

STATIC_DIR = Path(__file__).resolve().parent.parent / "web_lab" / "static"


class MealCreateRequest(BaseModel):
    description: str
    calories: int = 0
    protein_g: int = 0
    carbs_g: int = 0
    fat_g: int = 0
    notes: str = ""


class MetricsUpdateRequest(BaseModel):
    date: str | None = None
    steps: int | None = None
    active_calories: float | None = None
    sleep_hours: float | None = None
    resting_hr: float | None = None
    water_ml: float | None = None
    workout: str | None = None
    cycle_phase: str | None = None
    notes: str | None = None


class GoalsUpdateRequest(BaseModel):
    daily_calories: float | None = None
    daily_protein_g: float | None = None
    daily_steps: float | None = None
    daily_sleep_hours: float | None = None
    daily_water_ml: float | None = None


def create_health_router(
    health_service: HealthService,
    auth_manager: FinanceAuthManager,
) -> APIRouter:
    router = APIRouter(tags=["health"])

    def require_auth(request: Request) -> None:
        token = request.cookies.get(SESSION_COOKIE_NAME)
        if not auth_manager.validate_session_token(token):
            raise HTTPException(status_code=401, detail="Authentication required.")

    @router.get("/health-hub", include_in_schema=False)
    async def health_page() -> FileResponse:
        page = STATIC_DIR / "health.html"
        if not page.is_file():
            raise HTTPException(status_code=404, detail="Health Hub UI not found.")
        return FileResponse(page)

    @router.post("/api/v1/health/ingest/ios")
    async def ingest_ios_health(
        payload: dict[str, Any],
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        raw_auth = (authorization or "").strip()
        token = raw_auth[7:].strip() if raw_auth.lower().startswith("bearer ") else ""
        if not auth_manager.verify_ingest_token(token):
            raise HTTPException(status_code=401, detail="Invalid ingest bearer token.")
        return health_service.ingest_ios_health(payload)

    @router.get("/api/v1/health/dashboard")
    async def get_health_dashboard(request: Request) -> dict[str, Any]:
        require_auth(request)
        return health_service.store.get_today_summary()

    @router.post("/api/v1/health/meal")
    async def log_meal(req: MealCreateRequest, request: Request) -> dict[str, Any]:
        require_auth(request)
        meal = health_service.store.add_meal(
            description=req.description,
            calories=req.calories,
            protein_g=req.protein_g,
            carbs_g=req.carbs_g,
            fat_g=req.fat_g,
            source="manual",
            notes=req.notes,
        )
        return {"meal": meal, "summary": health_service.store.get_today_summary()}

    @router.post("/api/v1/health/photo")
    async def analyze_meal_photo(
        request: Request,
        file: UploadFile = File(...),
        caption: str = Form(default=""),
    ) -> dict[str, Any]:
        require_auth(request)
        raw = await file.read()
        if not raw:
            raise HTTPException(status_code=400, detail="Empty image upload.")
        if len(raw) > 10 * 1024 * 1024:
            raise HTTPException(status_code=413, detail="Image exceeds 10 MB limit.")
        mime = (file.content_type or "image/jpeg").split(";")[0].strip()
        result = await health_service.analyze_and_log_photo(
            image_bytes=raw,
            mime_type=mime if mime.startswith("image/") else "image/jpeg",
            caption=caption,
        )
        result["summary"] = health_service.store.get_today_summary()
        return result

    @router.post("/api/v1/health/metrics")
    async def update_metrics(req: MetricsUpdateRequest, request: Request) -> dict[str, Any]:
        require_auth(request)
        metrics = health_service.store.upsert_daily_metrics(
            date_str=req.date,
            steps=req.steps,
            active_calories=req.active_calories,
            sleep_hours=req.sleep_hours,
            resting_hr=req.resting_hr,
            water_ml=req.water_ml,
            add_workout=req.workout,
            cycle_phase=req.cycle_phase,
            notes=req.notes,
        )
        return {"metrics": metrics, "summary": health_service.store.get_today_summary()}

    @router.put("/api/v1/health/goals")
    async def update_goals(req: GoalsUpdateRequest, request: Request) -> dict[str, Any]:
        require_auth(request)
        goals = health_service.store.update_goals(req.model_dump(exclude_none=True))
        return {"goals": goals, "summary": health_service.store.get_today_summary()}

    return router
