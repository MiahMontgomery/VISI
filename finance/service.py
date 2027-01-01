"""High-level coordinator uniting FinanceStore, Auth, Connectors, Auditor, and Alerts."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable

from finance.auditor import FinanceAuditor
from finance.auth import FinanceAuthManager
from finance.connectors.alert_parser import parse_alert_text, parse_credit_score_alert
from finance.connectors.csv_importer import parse_transactions_csv
from finance.connectors.simplefin_client import SimpleFINClient
from finance.connectors.snaptrade_client import SnapTradeClient
from finance.connectors.wise_client import WiseClient
from finance.storage import FinanceStore

logger = logging.getLogger(__name__)

FinanceAlertDispatcher = Callable[[list[str]], Awaitable[int]]


class FinanceService:
    """Orchestrates syncing, auditing, reminders, chat commands, and guarded approvals."""

    def __init__(
        self,
        *,
        store: FinanceStore,
        auth: FinanceAuthManager,
        auditor: FinanceAuditor,
        simplefin_client: SimpleFINClient | None = None,
        snaptrade_client: SnapTradeClient | None = None,
        wise_client: WiseClient | None = None,
        alert_dispatcher: FinanceAlertDispatcher | None = None,
    ) -> None:
        self.store = store
        self.auth = auth
        self.auditor = auditor
        self.simplefin_client = simplefin_client or SimpleFINClient()
        self.snaptrade_client = snaptrade_client or SnapTradeClient()
        self.wise_client = wise_client or WiseClient()
        self.alert_dispatcher = alert_dispatcher

    def handle_chat_command(self, text: str) -> str | None:
        return self.auditor.handle_chat_command(text)

    def render_prompt_context(self) -> str:
        return self.auditor.render_prompt_context()

    async def dispatch_alerts(self, alerts: list[dict[str, Any]]) -> int:
        if not alerts or self.alert_dispatcher is None:
            return 0
        only_notable = (
            self.store.get_setting("notify_only_notable", "true").lower() == "true"
        )
        filtered = [
            a
            for a in alerts
            if not (only_notable and a.get("kind") == "purchase" and a.get("severity") == "info")
        ]
        messages = [str(a["message"]).strip() for a in filtered if str(a.get("message") or "").strip()]
        if not messages:
            return 0
        if len(messages) > 3:
            summary_lines = messages[:5]
            extra = len(messages) - len(summary_lines)
            if extra > 0:
                summary_lines.append(f"...and {extra} more alert(s) logged in /finance.")
            outbound = ["Finance alerts summary:\n" + "\n".join(f"- {m}" for m in summary_lines)]
        else:
            outbound = messages
        sent = await self.alert_dispatcher(outbound)
        if sent > 0:
            self.store.mark_alerts_dispatched([a["alert_id"] for a in filtered if a.get("alert_id")])
        return sent

    async def connect_simplefin(self, setup_token: str) -> dict[str, Any]:
        access_url = await self.simplefin_client.claim_setup_token(setup_token)
        self.store.set_connector_token("simplefin", {"access_url": access_url})
        sync_res = await self.sync_simplefin(dispatch_new_alerts=False, days=60)
        audit_summary = self.auditor.run_full_account_audit(days=3650)
        return {
            "status": "connected",
            "provider": "simplefin",
            "sync": sync_res,
            "audit": audit_summary,
        }

    async def sync_simplefin(
        self,
        dispatch_new_alerts: bool = True,
        days: int | None = None,
    ) -> dict[str, Any]:
        token_data = self.store.get_connector_token("simplefin")
        if not token_data or not token_data.get("access_url"):
            return {"status": "not_connected", "accounts": 0, "new_transactions": 0, "alerts": []}
        is_initial_backfill = not bool(self.store.list_transactions(limit=1))
        lookback = days if days is not None else (60 if is_initial_backfill else 30)
        try:
            result = await self.simplefin_client.fetch_accounts(
                str(token_data["access_url"]), days=lookback
            )
            for acct in result["accounts"]:
                self.store.upsert_account(**acct)
            new_count = 0
            alerts: list[dict[str, Any]] = []
            for tx in result["transactions"]:
                audit_res = self.auditor.record_transaction(
                    tx_id=tx["tx_id"],
                    account_id=tx["account_id"],
                    provider="simplefin",
                    source="simplefin",
                    posted_at=tx["posted_at"],
                    merchant=tx["merchant"],
                    amount=tx["amount"],
                    raw_note=tx.get("raw_note", ""),
                    emit_purchase_alert=not is_initial_backfill,
                )
                if audit_res["inserted"]:
                    new_count += 1
                    if not is_initial_backfill:
                        alerts.extend(audit_res["alerts"])
            self.store.update_connector_sync_status("simplefin", error="")
            if is_initial_backfill and new_count > 0 and dispatch_new_alerts:
                audit_msg = self.auditor.handle_chat_command("/fullaudit") or (
                    f"Initial BMO sync complete: imported {new_count} transactions. Check /finance for your full breakdown!"
                )
                backfill_alert = self.store.add_alert(
                    severity="info",
                    kind="sync_summary",
                    message=audit_msg,
                    dispatched=False,
                )
                await self.dispatch_alerts([backfill_alert])
            elif dispatch_new_alerts and alerts:
                await self.dispatch_alerts(alerts)
            return {
                "status": "ok",
                "accounts": len(result["accounts"]),
                "new_transactions": new_count,
                "alerts_count": len(alerts),
                "errors": result.get("errors") or [],
            }
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__
            logger.exception("SimpleFIN sync failed: %s", err_msg)
            self.store.update_connector_sync_status("simplefin", error=err_msg)
            return {"status": "error", "error": err_msg, "accounts": 0, "new_transactions": 0}

    async def connect_snaptrade(self, redirect_uri: str = "") -> dict[str, Any]:
        if not self.snaptrade_client.is_configured:
            raise RuntimeError(
                "Add SNAPTRADE_CLIENT_ID and SNAPTRADE_CONSUMER_KEY to Railway env vars to enable Wealthsimple live Connect."
            )
        if getattr(self.snaptrade_client, "is_personal", False):
            sync_res = await self.sync_snaptrade()
            return {
                "status": "connected",
                "provider": "snaptrade",
                "connect_url": "https://dashboard.snaptrade.com/connections",
                "sync": sync_res,
            }
        token_data = self.store.get_connector_token("snaptrade")
        if not token_data or not token_data.get("user_secret"):
            reg = await self.snaptrade_client.register_user(user_id="visi-owner")
            token_data = {"user_id": reg["user_id"], "user_secret": reg["user_secret"]}
            self.store.set_connector_token("snaptrade", token_data)
        portal_url = await self.snaptrade_client.get_connection_portal_url(
            user_id=token_data["user_id"],
            user_secret=token_data["user_secret"],
            broker="WEALTHSIMPLETRADE",
            redirect_uri=redirect_uri,
        )
        return {"status": "ready", "provider": "snaptrade", "connect_url": portal_url}

    async def sync_snaptrade(self) -> dict[str, Any]:
        if not self.snaptrade_client.is_configured:
            return {"status": "not_configured", "accounts": 0, "holdings": 0, "proposals_created": 0}
        is_personal = bool(getattr(self.snaptrade_client, "is_personal", False))
        token_data = self.store.get_connector_token("snaptrade") or {}
        if not is_personal and not token_data.get("user_secret"):
            return {"status": "not_connected", "accounts": 0, "holdings": 0, "proposals_created": 0}
        try:
            result = await self.snaptrade_client.fetch_portfolio(
                user_id=str(token_data.get("user_id") or ""),
                user_secret=str(token_data.get("user_secret") or ""),
            )
            holding_count = 0
            for acct in result["accounts"]:
                self.store.upsert_account(**acct)
                positions = result["holdings_by_account"].get(acct["account_id"], [])
                self.store.replace_holdings_for_account(acct["account_id"], positions)
                holding_count += len(positions)
            if is_personal:
                self.store.set_connector_token("snaptrade", {"mode": "personal_api_key"})
            proposals = self.auditor.audit_portfolio_and_draft_proposals()
            self.store.update_connector_sync_status("snaptrade", error="")
            return {
                "status": "ok",
                "accounts": len(result["accounts"]),
                "holdings": holding_count,
                "proposals_created": len(proposals),
            }
        except Exception as exc:
            logger.exception("SnapTrade sync failed")
            self.store.update_connector_sync_status("snaptrade", error=str(exc))
            return {"status": "error", "error": str(exc), "accounts": 0, "holdings": 0}

    async def connect_wise(self, api_token: str) -> dict[str, Any]:
        cleaned = (api_token or "").strip()
        if not cleaned:
            raise ValueError("Wise read-only API token is required.")
        # Validate token against Wise before storing encrypted
        result = await self.wise_client.fetch_accounts_and_transactions(cleaned, days=90)
        self.store.set_connector_token("wise", {"api_token": cleaned})
        for acct in result["accounts"]:
            self.store.upsert_account(**acct)
        new_count = 0
        for tx in result["transactions"]:
            res = self.auditor.record_transaction(
                tx_id=tx["tx_id"],
                account_id=tx["account_id"],
                provider="wise",
                source="wise",
                posted_at=tx["posted_at"],
                merchant=tx["merchant"],
                amount=tx["amount"],
                raw_note=tx.get("raw_note", ""),
                emit_purchase_alert=False,
            )
            if res["inserted"]:
                new_count += 1
        warn_text = " | ".join(result.get("warnings") or [])
        self.store.update_connector_sync_status("wise", error=warn_text)
        audit_summary = self.auditor.run_full_account_audit(days=90)
        return {
            "status": "connected",
            "provider": "wise",
            "sync": {
                "status": "ok",
                "accounts": len(result["accounts"]),
                "new_transactions": new_count,
                "warnings": result.get("warnings") or [],
            },
            "audit": audit_summary,
        }

    async def sync_wise(
        self,
        dispatch_new_alerts: bool = True,
        days: int = 30,
    ) -> dict[str, Any]:
        token_data = self.store.get_connector_token("wise")
        if not token_data or not token_data.get("api_token"):
            return {"status": "not_connected", "accounts": 0, "new_transactions": 0, "alerts": []}
        try:
            result = await self.wise_client.fetch_accounts_and_transactions(
                str(token_data["api_token"]), days=days
            )
            for acct in result["accounts"]:
                self.store.upsert_account(**acct)
            new_count = 0
            alerts: list[dict[str, Any]] = []
            for tx in result["transactions"]:
                audit_res = self.auditor.record_transaction(
                    tx_id=tx["tx_id"],
                    account_id=tx["account_id"],
                    provider="wise",
                    source="wise",
                    posted_at=tx["posted_at"],
                    merchant=tx["merchant"],
                    amount=tx["amount"],
                    raw_note=tx.get("raw_note", ""),
                    emit_purchase_alert=True,
                )
                if audit_res["inserted"]:
                    new_count += 1
                    alerts.extend(audit_res["alerts"])
            warn_text = " | ".join(result.get("warnings") or [])
            self.store.update_connector_sync_status("wise", error=warn_text)
            if dispatch_new_alerts and alerts:
                await self.dispatch_alerts(alerts)
            return {
                "status": "ok",
                "accounts": len(result["accounts"]),
                "new_transactions": new_count,
                "alerts_count": len(alerts),
                "warnings": result.get("warnings") or [],
            }
        except Exception as exc:
            logger.exception("Wise sync failed")
            self.store.update_connector_sync_status("wise", error=str(exc))
            return {"status": "error", "error": str(exc), "accounts": 0, "new_transactions": 0}

    async def run_periodic_audit(self, now_dt: datetime | None = None) -> dict[str, Any]:
        sfin_res = await self.sync_simplefin(dispatch_new_alerts=True)
        snap_res = await self.sync_snaptrade()
        wise_res = await self.sync_wise(dispatch_new_alerts=True)
        reminder = self.auditor.check_bank_hours_reminder(now_dt=now_dt)
        dispatched = 0
        if reminder is not None:
            dispatched = await self.dispatch_alerts([reminder])
        return {
            "simplefin": sfin_res,
            "snaptrade": snap_res,
            "wise": wise_res,
            "bank_reminder_sent": reminder is not None,
            "dispatched_count": dispatched,
        }

    def import_csv_bytes(self, raw_bytes: bytes) -> dict[str, Any]:
        rows = parse_transactions_csv(raw_bytes)
        inserted = 0
        alerts: list[dict[str, Any]] = []
        for row in rows:
            res = self.auditor.record_transaction(
                tx_id=row["tx_id"],
                account_id=row["account_id"],
                provider="csv",
                source="csv",
                posted_at=row["posted_at"],
                merchant=row["merchant"],
                amount=row["amount"],
                raw_note=row.get("raw_note", ""),
                emit_purchase_alert=False,
            )
            if res["inserted"]:
                inserted += 1
                alerts.extend(res["alerts"])
        return {"parsed_rows": len(rows), "inserted": inserted, "alerts_created": len(alerts)}

    async def ingest_live_alert(self, text: str, subject: str = "") -> dict[str, Any]:
        credit = parse_credit_score_alert(text=text, subject=subject)
        if credit is not None:
            prev_scores = self.store.list_credit_scores(limit=1)
            prev_val = int(prev_scores[0]["score"]) if prev_scores else None
            entry = self.store.add_credit_score(
                score=credit["score"],
                bureau=credit["bureau"],
                source="email_alert",
                note=credit["note"],
            )
            delta = (entry["score"] - prev_val) if prev_val is not None else None
            delta_text = f" ({'+' if delta >= 0 else ''}{delta} pts)" if delta is not None else ""
            sev = "warn" if (delta is not None and delta < 0) else "info"
            alert = self.store.add_alert(
                severity=sev,
                kind="credit_score",
                message=f"Credit score update ({entry['bureau']}): {entry['score']}{delta_text}.",
                dispatched=False,
            )
            dispatched = 0
            if delta is None or delta != 0:
                dispatched = await self.dispatch_alerts([alert])
            return {
                "status": "credit_score_logged",
                "credit_score": entry,
                "alerts": [alert],
                "dispatched": dispatched,
            }

        parsed = parse_alert_text(text=text, subject=subject)
        if parsed is None:
            return {"status": "ignored", "reason": "no_amount_found"}
        res = self.auditor.record_transaction(
            tx_id=parsed["tx_id"],
            account_id=parsed["account_id"],
            provider="email_alert",
            source="email_alert",
            posted_at=parsed["posted_at"],
            merchant=parsed["merchant"],
            amount=parsed["amount"],
            raw_note=parsed["raw_note"],
            emit_purchase_alert=True,
        )
        dispatched = 0
        if res["inserted"] and res["alerts"]:
            dispatched = await self.dispatch_alerts(res["alerts"])
        return {
            "status": "processed" if res["inserted"] else "duplicate",
            "tx": res.get("tx"),
            "alerts": res.get("alerts", []),
            "dispatched": dispatched,
        }

    async def decide_proposal(
        self,
        *,
        proposal_id: str,
        action: str,
        totp_code: str = "",
    ) -> dict[str, Any]:
        proposal = self.store.get_proposal(proposal_id)
        if proposal is None:
            raise KeyError(f"Proposal not found: {proposal_id}")
        if proposal["status"] != "pending":
            raise ValueError(f"Proposal already {proposal['status']}.")

        norm_action = action.strip().lower()
        if norm_action == "dismiss":
            self.store.update_proposal_status(proposal_id, "dismissed")
            return {"proposal_id": proposal_id, "status": "dismissed", "executed": False}
        if norm_action != "approve":
            raise ValueError("Action must be 'approve' or 'dismiss'.")

        trade_enabled = (
            self.store.get_setting("trade_execution_enabled", "false").lower() == "true"
        )
        if proposal["kind"] == "invest_order" and trade_enabled:
            if not self.auth.verify_totp_code(totp_code):
                raise PermissionError("Fresh 6-digit 2FA code required to execute a trade.")
            max_single = float(self.store.get_setting("max_single_order_cad", "250.0"))
            max_daily = float(self.store.get_setting("max_daily_order_cad", "500.0"))
            today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
            spent_today = self.store.daily_executed_order_total(today)
            amt = float(proposal["amount_cad"])
            if amt > max_single:
                raise ValueError(f"Order ${amt:.2f} exceeds single-order cap ${max_single:.2f}.")
            if spent_today + amt > max_daily:
                raise ValueError(f"Order exceeds daily cap ${max_daily:.2f} (${spent_today:.2f} used today).")

            is_personal = bool(getattr(self.snaptrade_client, "is_personal", False))
            token_data = self.store.get_connector_token("snaptrade") or {}
            if not self.snaptrade_client.is_configured or (not is_personal and not token_data.get("user_secret")):
                raise RuntimeError("SnapTrade is not connected for trade execution.")
            accounts = [a for a in self.store.list_accounts() if a["provider"] == "snaptrade"]
            if not accounts:
                raise RuntimeError("No SnapTrade brokerage account synced yet.")
            order_resp = await self.snaptrade_client.place_order_guarded(
                user_id=str(token_data.get("user_id") or ""),
                user_secret=str(token_data.get("user_secret") or ""),
                account_id=accounts[0]["account_id"],
                action=proposal["action"],
                symbol=proposal["symbol"],
                notional_value_cad=amt,
            )
            self.store.update_proposal_status(proposal_id, "executed")
            return {
                "proposal_id": proposal_id,
                "status": "executed",
                "executed": True,
                "order": order_resp,
            }

        self.store.update_proposal_status(proposal_id, "approved")
        return {
            "proposal_id": proposal_id,
            "status": "approved",
            "executed": False,
            "note": "Approved in read-only mode — execute inside Wealthsimple or your bank app.",
        }
