"""FastAPI router for the locked /finance portal, connectors, and live alert ingest."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import APIRouter, File, Header, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from finance.auth import SESSION_COOKIE_NAME
from finance.service import FinanceService

STATIC_DIR = Path(__file__).resolve().parent.parent / "web_lab" / "static"


class SetupRequest(BaseModel):
    password: str


class VerifySetupRequest(BaseModel):
    totp_code: str


class LoginRequest(BaseModel):
    password: str
    totp_code: str


class SimpleFINConnectRequest(BaseModel):
    setup_token: str


class SnapTradeConnectRequest(BaseModel):
    redirect_uri: str = ""


class WiseConnectRequest(BaseModel):
    api_token: str


class ManualTransactionRequest(BaseModel):
    merchant: str
    amount: float
    category: str = ""
    is_cash: bool = False
    kind: str = "purchase"  # purchase | earning | cash_earning


class MarkLedgerRequest(BaseModel):
    amount: float | None = None


class BudgetUpdateRequest(BaseModel):
    category: str
    monthly_limit: float
    alert_threshold_pct: float = 0.8


class MerchantRuleRequest(BaseModel):
    pattern: str
    category: str


class SettingsUpdateRequest(BaseModel):
    tax_rate: float | None = None
    large_purchase_alert_cad: float | None = None
    bank_close_hour: int | None = None
    bank_reminder_lead_minutes: int | None = None
    max_single_order_cad: float | None = None
    max_daily_order_cad: float | None = None
    notify_only_notable: bool | None = None
    total_credit_limit_cad: float | None = None
    trade_execution_enabled: bool | None = None
    totp_code: str = ""


class CreditScoreRequest(BaseModel):
    score: int
    bureau: str = "TransUnion"
    note: str = ""


class AllocationTargetItem(BaseModel):
    symbol: str
    target_pct: float
    asset_class: str = "equity"


class AllocationTargetsRequest(BaseModel):
    targets: list[AllocationTargetItem] = Field(default_factory=list)


class ProposalDecisionRequest(BaseModel):
    action: str  # approve | dismiss
    totp_code: str = ""


class IngestAlertRequest(BaseModel):
    text: str
    subject: str = ""


def _is_https_request(request: Request) -> bool:
    proto = request.headers.get("x-forwarded-proto", "").lower()
    return proto == "https" or request.url.scheme == "https"


def _client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for", "").split(",")[0].strip()
    if forwarded:
        return forwarded
    return request.client.host if request.client else "unknown"


def _set_session_cookie(response: Response, token: str, request: Request) -> None:
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=token,
        max_age=12 * 3600,
        httponly=True,
        samesite="lax",
        secure=_is_https_request(request),
        path="/",
    )


def create_finance_router(finance_service: FinanceService) -> APIRouter:
    router = APIRouter(tags=["finance"])

    def require_auth(request: Request) -> None:
        token = request.cookies.get(SESSION_COOKIE_NAME)
        if not finance_service.auth.validate_session_token(token):
            raise HTTPException(status_code=401, detail="Authentication required.")

    @router.get("/finance", include_in_schema=False)
    async def finance_page() -> FileResponse:
        page_path = STATIC_DIR / "finance.html"
        if not page_path.is_file():
            raise HTTPException(status_code=404, detail="Finance portal UI not found.")
        return FileResponse(page_path)

    # ------------------------------------------------------------------
    # Authentication (Master Password + TOTP 2FA)
    # ------------------------------------------------------------------
    @router.get("/api/v1/finance/auth/status")
    async def auth_status(request: Request) -> dict[str, Any]:
        token = request.cookies.get(SESSION_COOKIE_NAME)
        initialized = finance_service.auth.is_initialized()
        authenticated = finance_service.auth.validate_session_token(token) if initialized else False
        return {
            "initialized": initialized,
            "pending_setup": finance_service.auth.has_pending_setup(),
            "authenticated": authenticated,
            "has_ingest_token": finance_service.auth.has_ingest_token(),
        }

    @router.post("/api/v1/finance/auth/setup")
    async def auth_setup(req: SetupRequest) -> dict[str, Any]:
        try:
            return finance_service.auth.begin_setup(req.password)
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post("/api/v1/finance/auth/verify-setup")
    async def auth_verify_setup(
        req: VerifySetupRequest,
        request: Request,
        response: Response,
    ) -> dict[str, Any]:
        try:
            token = finance_service.auth.complete_setup(req.totp_code)
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        _set_session_cookie(response, token, request)
        return {"status": "authenticated"}

    @router.post("/api/v1/finance/auth/login")
    async def auth_login(
        req: LoginRequest,
        request: Request,
        response: Response,
    ) -> dict[str, Any]:
        try:
            token = finance_service.auth.verify_login(
                password=req.password,
                totp_code=req.totp_code,
                client_ip=_client_ip(request),
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=429, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=401, detail=str(exc)) from exc
        _set_session_cookie(response, token, request)
        return {"status": "authenticated"}

    @router.post("/api/v1/finance/auth/logout")
    async def auth_logout(response: Response) -> dict[str, str]:
        response.delete_cookie(key=SESSION_COOKIE_NAME, path="/")
        return {"status": "logged_out"}

    @router.post("/api/v1/finance/auth/rotate-ingest-token")
    async def rotate_ingest_token(request: Request) -> dict[str, Any]:
        require_auth(request)
        new_token = finance_service.auth.rotate_ingest_token()
        return {"ingest_token": new_token, "endpoint": "/api/v1/finance/ingest/alert"}

    # ------------------------------------------------------------------
    # Bearer-token live bank alert ingest webhook (email forward / Shortcut)
    # ------------------------------------------------------------------
    @router.post("/api/v1/finance/ingest/alert")
    async def ingest_alert(
        req: IngestAlertRequest,
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        raw_auth = (authorization or "").strip()
        token = raw_auth[7:].strip() if raw_auth.lower().startswith("bearer ") else ""
        if not finance_service.auth.verify_ingest_token(token):
            raise HTTPException(status_code=401, detail="Invalid ingest bearer token.")
        return await finance_service.ingest_live_alert(text=req.text, subject=req.subject)

    # ------------------------------------------------------------------
    # Session-protected dashboard & operations
    # ------------------------------------------------------------------
    @router.get("/api/v1/finance/dashboard")
    async def get_dashboard(request: Request) -> dict[str, Any]:
        require_auth(request)
        snap = finance_service.auditor.build_dashboard_snapshot()
        snap["snaptrade_configured"] = finance_service.snaptrade_client.is_configured
        snap["has_ingest_token"] = finance_service.auth.has_ingest_token()
        return snap

    @router.post("/api/v1/finance/connectors/simplefin/connect")
    async def connect_simplefin(
        req: SimpleFINConnectRequest,
        request: Request,
    ) -> dict[str, Any]:
        require_auth(request)
        try:
            return await finance_service.connect_simplefin(req.setup_token)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"SimpleFIN error: {exc}") from exc

    @router.post("/api/v1/finance/connectors/snaptrade/connect")
    async def connect_snaptrade(
        req: SnapTradeConnectRequest,
        request: Request,
    ) -> dict[str, Any]:
        require_auth(request)
        try:
            return await finance_service.connect_snaptrade(redirect_uri=req.redirect_uri)
        except RuntimeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"SnapTrade error: {exc}") from exc

    @router.post("/api/v1/finance/connectors/wise/connect")
    async def connect_wise(
        req: WiseConnectRequest,
        request: Request,
    ) -> dict[str, Any]:
        require_auth(request)
        try:
            return await finance_service.connect_wise(req.api_token)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Wise error: {exc}") from exc

    @router.post("/api/v1/finance/sync")
    async def sync_all(request: Request) -> dict[str, Any]:
        require_auth(request)
        return await finance_service.run_periodic_audit()

    @router.post("/api/v1/finance/import/csv")
    async def import_csv(request: Request, file: UploadFile = File(...)) -> dict[str, Any]:
        require_auth(request)
        raw = await file.read()
        if not raw:
            raise HTTPException(status_code=400, detail="Empty CSV file.")
        if len(raw) > 5 * 1024 * 1024:
            raise HTTPException(status_code=413, detail="CSV exceeds 5 MB limit.")
        return finance_service.import_csv_bytes(raw)

    @router.post("/api/v1/finance/transactions")
    async def add_transaction(
        req: ManualTransactionRequest,
        request: Request,
    ) -> dict[str, Any]:
        require_auth(request)
        mag = abs(float(req.amount))
        if req.kind == "cash_earning":
            signed = mag
            is_cash = True
        elif req.kind == "earning":
            signed = mag
            is_cash = req.is_cash
        else:
            signed = -mag
            is_cash = req.is_cash
        res = finance_service.auditor.record_transaction(
            merchant=req.merchant,
            amount=signed,
            category=req.category,
            is_cash=is_cash,
            emit_purchase_alert=True,
        )
        if res["inserted"] and res["alerts"]:
            await finance_service.dispatch_alerts(res["alerts"])
        return res

    @router.post("/api/v1/finance/earnings/deposit")
    async def mark_deposited(req: MarkLedgerRequest, request: Request) -> dict[str, Any]:
        require_auth(request)
        return finance_service.store.mark_cash_deposited(req.amount)

    @router.post("/api/v1/finance/earnings/tax-moved")
    async def mark_tax_moved(req: MarkLedgerRequest, request: Request) -> dict[str, Any]:
        require_auth(request)
        return finance_service.store.mark_tax_moved(req.amount)

    @router.put("/api/v1/finance/budgets")
    async def update_budget(req: BudgetUpdateRequest, request: Request) -> dict[str, Any]:
        require_auth(request)
        return finance_service.store.upsert_budget(
            category=req.category,
            monthly_limit=req.monthly_limit,
            alert_threshold_pct=req.alert_threshold_pct,
        )

    @router.get("/api/v1/finance/audit/full")
    async def full_account_audit(request: Request, days: int = 3650) -> dict[str, Any]:
        require_auth(request)
        return finance_service.auditor.run_full_account_audit(days=days)

    @router.post("/api/v1/finance/budgets/auto-build")
    async def auto_build_budgets(request: Request, days: int = 3650) -> dict[str, Any]:
        require_auth(request)
        return finance_service.auditor.apply_recommended_budgets(days=days)

    @router.put("/api/v1/finance/categories/rule")
    async def save_merchant_rule(req: MerchantRuleRequest, request: Request) -> dict[str, Any]:
        require_auth(request)
        patterns = [p.strip() for p in (req.pattern or "").split(",") if p.strip()]
        if not patterns:
            raise HTTPException(status_code=400, detail="Enter at least one merchant keyword.")
        saved_rules = []
        try:
            for pat in patterns:
                saved_rules.append(
                    finance_service.store.upsert_merchant_rule(
                        pattern=pat,
                        category=req.category,
                    )
                )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        recategorized = finance_service.auditor.recategorize_all_transactions()
        return {
            "rule": saved_rules[0],
            "rules": saved_rules,
            "recategorized_count": recategorized,
        }

    @router.put("/api/v1/finance/targets")
    async def update_targets(req: AllocationTargetsRequest, request: Request) -> dict[str, Any]:
        require_auth(request)
        saved = finance_service.store.set_allocation_targets(
            [t.model_dump() for t in req.targets]
        )
        drafted = finance_service.auditor.audit_portfolio_and_draft_proposals()
        return {"targets": saved, "proposals_created": len(drafted)}

    @router.put("/api/v1/finance/settings")
    async def update_settings(req: SettingsUpdateRequest, request: Request) -> dict[str, Any]:
        require_auth(request)
        if req.tax_rate is not None:
            finance_service.store.set_setting("tax_rate", str(max(0.0, min(0.75, req.tax_rate))))
        if req.large_purchase_alert_cad is not None:
            finance_service.store.set_setting(
                "large_purchase_alert_cad", str(max(1.0, req.large_purchase_alert_cad))
            )
        if req.bank_close_hour is not None:
            finance_service.store.set_setting(
                "bank_close_hour", str(max(9, min(22, int(req.bank_close_hour))))
            )
        if req.bank_reminder_lead_minutes is not None:
            finance_service.store.set_setting(
                "bank_reminder_lead_minutes",
                str(max(15, min(360, int(req.bank_reminder_lead_minutes)))),
            )
        if req.max_single_order_cad is not None:
            finance_service.store.set_setting(
                "max_single_order_cad", str(max(1.0, req.max_single_order_cad))
            )
        if req.max_daily_order_cad is not None:
            finance_service.store.set_setting(
                "max_daily_order_cad", str(max(1.0, req.max_daily_order_cad))
            )
        if req.notify_only_notable is not None:
            finance_service.store.set_setting(
                "notify_only_notable",
                "true" if req.notify_only_notable else "false",
            )
        if req.total_credit_limit_cad is not None:
            finance_service.store.set_setting(
                "total_credit_limit_cad", str(max(0.0, float(req.total_credit_limit_cad)))
            )
        if req.trade_execution_enabled is not None:
            if not finance_service.auth.verify_totp_code(req.totp_code):
                raise HTTPException(
                    status_code=403,
                    detail="Valid 6-digit 2FA code required to toggle trade execution.",
                )
            finance_service.store.set_setting(
                "trade_execution_enabled",
                "true" if req.trade_execution_enabled else "false",
            )
        return finance_service.auditor.build_dashboard_snapshot()["settings"]

    @router.post("/api/v1/finance/credit-score")
    async def log_credit_score(req: CreditScoreRequest, request: Request) -> dict[str, Any]:
        require_auth(request)
        try:
            entry = finance_service.store.add_credit_score(
                score=req.score,
                bureau=req.bureau,
                source="manual",
                note=req.note,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {
            "entry": entry,
            "credit_summary": finance_service.auditor.get_credit_summary(),
        }

    @router.post("/api/v1/finance/proposals/{proposal_id}/decide")
    async def decide_proposal(
        proposal_id: str,
        req: ProposalDecisionRequest,
        request: Request,
    ) -> dict[str, Any]:
        require_auth(request)
        try:
            return await finance_service.decide_proposal(
                proposal_id=proposal_id,
                action=req.action,
                totp_code=req.totp_code,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return router
