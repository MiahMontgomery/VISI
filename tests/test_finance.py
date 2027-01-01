"""Tests for the encrypted /finance portal, auditor, connectors, and chat integration."""

from __future__ import annotations

import asyncio
import base64
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pyotp
from fastapi.testclient import TestClient

from config import Settings
from core.persona_loader import PersonaConfig, PersonaRegistry
from finance import FinanceAuditor, FinanceAuthManager, FinanceService, FinanceStore
from finance.connectors.alert_parser import parse_alert_text
from finance.connectors.csv_importer import parse_transactions_csv
from gateway.photon_bridge import PhotonMessageRouter
from main import create_app


class _FakeLLM:
    def __init__(self) -> None:
        self.last_memory_context: list[str] = []

    async def generate_reply(self, *, persona, user_message, memory_context=None, history=None, multi_bubble=True):
        self.last_memory_context = list(memory_context or [])
        return {"raw_text": "Got it.", "bubbles": ["Got it."]}


class _FakePhotonClient:
    def __init__(self) -> None:
        self.project_id = "pho_prj_primary"
        self.sent: list[tuple[str, list[str]]] = []

    async def send_multi_bubble(self, *, space_id, bubbles, sender_id=None, delay_ms=0):
        self.sent.append((space_id, list(bubbles)))
        return [{"status": "dispatched"}]


class _FakeSimpleFIN:
    def __init__(self) -> None:
        self.claimed = False

    async def claim_setup_token(self, setup_token: str) -> str:
        decoded = base64.b64decode(setup_token.encode("ascii")).decode("utf-8")
        assert decoded.startswith("https://")
        self.claimed = True
        return "https://user:secretpass@beta-bridge.simplefin.org/simplefin"

    async def fetch_accounts(self, access_url: str, days: int = 30):
        return {
            "accounts": [
                {
                    "account_id": "sfin:acct-1",
                    "provider": "simplefin",
                    "institution": "RBC",
                    "name": "Everyday Chequing",
                    "account_type": "chequing",
                    "currency": "CAD",
                    "balance": 1250.50,
                    "masked_number": "",
                }
            ],
            "transactions": [
                {
                    "tx_id": "sfin:acct-1:tx-1",
                    "account_id": "sfin:acct-1",
                    "provider": "simplefin",
                    "posted_at": datetime.now(ZoneInfo("UTC")).isoformat(),
                    "merchant": "Tim Hortons",
                    "amount": -8.75,
                    "source": "simplefin",
                    "raw_note": "Coffee",
                }
            ],
            "errors": [],
        }


class _FakeSnapTrade:
    def __init__(self) -> None:
        self.is_configured = True
        self.orders_placed: list[dict] = []

    async def register_user(self, user_id: str):
        return {"user_id": user_id, "user_secret": "ultra-secret-snap-user-key"}

    async def get_connection_portal_url(self, *, user_id, user_secret, broker="", redirect_uri=""):
        return "https://app.snaptrade.com/connect?mock=1"

    async def fetch_portfolio(self, *, user_id, user_secret):
        return {
            "accounts": [
                {
                    "account_id": "snap:ws-tfsa",
                    "provider": "snaptrade",
                    "institution": "Wealthsimple",
                    "name": "TFSA",
                    "account_type": "investment",
                    "currency": "CAD",
                    "balance": 1000.0,
                    "masked_number": "9876",
                }
            ],
            "holdings_by_account": {
                "snap:ws-tfsa": [
                    {
                        "symbol": "XEQT",
                        "name": "iShares Core Equity ETF",
                        "quantity": 20.0,
                        "price": 30.0,
                        "market_value": 600.0,
                        "asset_class": "etf",
                        "currency": "CAD",
                    },
                    {
                        "symbol": "VFV",
                        "name": "Vanguard S&P 500 ETF",
                        "quantity": 2.5,
                        "price": 160.0,
                        "market_value": 400.0,
                        "asset_class": "etf",
                        "currency": "CAD",
                    },
                ]
            },
        }

    async def place_order_guarded(self, **kwargs):
        self.orders_placed.append(kwargs)
        return {"order_id": "ord-123", "status": "submitted"}


def _build_test_app(tmp_path: Path):
    cfg = Settings(
        PERSONAS_DIR=tmp_path / "personas",
        OBSIDIAN_VAULT_PATH=tmp_path / "vault",
        FINANCE_DATA_DIR=tmp_path / "finance",
        MEM0_BACKEND="obsidian_vault",
        SCHEDULER_ENABLED=False,
    )
    (tmp_path / "personas").mkdir(parents=True, exist_ok=True)
    app = create_app(settings=cfg)
    return app


def test_finance_auth_gate_encryption_and_totp(tmp_path: Path) -> None:
    app = _build_test_app(tmp_path)
    client = TestClient(app)

    # /finance HTML is reachable, API is strictly locked
    assert client.get("/finance").status_code == 200
    assert client.get("/api/v1/finance/dashboard").status_code == 401

    st = client.get("/api/v1/finance/auth/status").json()
    assert st["initialized"] is False
    assert st["authenticated"] is False

    # Weak password rejected
    assert client.post("/api/v1/finance/auth/setup", json={"password": "short"}).status_code == 400

    # Valid setup returns TOTP secret, local SVG QR code & one-time ingest token
    setup = client.post(
        "/api/v1/finance/auth/setup", json={"password": "StrongUniquePassword!2026"}
    ).json()
    assert setup["qr_svg_data_url"].startswith("data:image/svg+xml")
    totp = pyotp.TOTP(setup["totp_secret"])
    ingest_token = setup["ingest_token"]

    # Wrong TOTP fails
    assert client.post("/api/v1/finance/auth/verify-setup", json={"totp_code": "000000"}).status_code == 400

    # Valid TOTP completes setup & sets session cookie
    assert client.post("/api/v1/finance/auth/verify-setup", json={"totp_code": totp.now()}).status_code == 200
    assert client.get("/api/v1/finance/dashboard").status_code == 200

    # Re-setup blocked once initialized
    assert (
        client.post("/api/v1/finance/auth/setup", json={"password": "AnotherPassword123!"}).status_code
        == 403
    )

    # Fernet encryption check: raw TOTP secret and ingest token must NOT appear in SQLite bytes
    db_bytes = (tmp_path / "finance" / "finance.db").read_bytes()
    assert setup["totp_secret"].encode("utf-8") not in db_bytes
    assert ingest_token.encode("utf-8") not in db_bytes

    # Logout locks dashboard again
    client.post("/api/v1/finance/auth/logout")
    assert client.get("/api/v1/finance/dashboard").status_code == 401

    # Wrong password rejected, valid password + TOTP succeeds
    assert (
        client.post(
            "/api/v1/finance/auth/login",
            json={"password": "WrongPassword123!", "totp_code": totp.now()},
        ).status_code
        == 401
    )
    assert (
        client.post(
            "/api/v1/finance/auth/login",
            json={"password": "StrongUniquePassword!2026", "totp_code": totp.now()},
        ).status_code
        == 200
    )
    assert client.get("/api/v1/finance/dashboard").status_code == 200


def test_auditor_budgets_duplicates_earnings_tax_and_bank_hours(tmp_path: Path) -> None:
    store = FinanceStore(data_dir=tmp_path / "finance", default_tax_rate=0.25)
    auditor = FinanceAuditor(store=store, timezone_name="America/Toronto")
    store.upsert_budget(category="dining", monthly_limit=100.0, alert_threshold_pct=0.8)

    r1 = auditor.record_transaction(merchant="Uber Eats", amount=-45.0)
    assert r1["inserted"] is True
    assert r1["tx"]["category"] == "dining"
    assert r1["alerts"][0]["severity"] == "info"

    # Duplicate charge within 48h flags high severity
    r2 = auditor.record_transaction(merchant="Uber Eats", amount=-45.0)
    assert r2["alerts"][0]["severity"] == "high"
    assert "duplicate" in r2["alerts"][0]["message"].lower()

    # Crossing over budget escalates to high
    r3 = auditor.record_transaction(merchant="Tim Hortons", amount=-20.0)
    assert r3["alerts"][0]["severity"] == "high"
    assert "Over budget" in r3["alerts"][0]["message"]

    # Cash earning logs undeposited cash + 25% tax reserve proposal
    e1 = auditor.record_cash_earning(400.0, "Weekend cash gig")
    assert e1["inserted"] is True
    summary = store.get_cash_and_tax_summary()
    assert summary["undeposited_cash"] == 400.0
    assert summary["unmoved_tax_reserve"] == 100.0
    assert any(p["kind"] == "tax_transfer" and p["amount_cad"] == 100.0 for p in store.list_proposals())

    # Bank-hours reminder skips weekend
    tz = ZoneInfo("America/Toronto")
    saturday_4pm = datetime(2026, 12, 26, 16, 0, tzinfo=tz)
    assert auditor.check_bank_hours_reminder(saturday_4pm) is None

    # Bank-hours reminder skips outside lead window (e.g. 10 AM weekday)
    monday_10am = datetime(2026, 12, 28, 10, 0, tzinfo=tz)
    assert auditor.check_bank_hours_reminder(monday_10am) is None

    # Bank-hours reminder fires on weekday at 4:00 PM (60 min before 5 PM close)
    monday_4pm = datetime(2026, 12, 28, 16, 0, tzinfo=tz)
    rem = auditor.check_bank_hours_reminder(monday_4pm)
    assert rem is not None
    assert "$400.00" in rem["message"]
    assert "$100.00" in rem["message"]

    # Fires at most once per day
    assert auditor.check_bank_hours_reminder(monday_4pm) is None


def test_csv_importer_and_live_alert_parser(tmp_path: Path) -> None:
    csv_data = (
        "Date,Description,Amount,Account\n"
        "2026-12-20,Loblaws Market,-64.25,RBC Chequing\n"
        "2026-12-21,Payroll Deposit,1200.00,RBC Chequing\n"
    ).encode("utf-8")
    rows = parse_transactions_csv(csv_data)
    assert len(rows) == 2
    assert rows[0]["amount"] == -64.25
    assert rows[1]["amount"] == 1200.0

    purchase = parse_alert_text("RBC Alert: A purchase of $42.18 at Uber Eats was charged to your card ending 1234.")
    assert purchase is not None
    assert purchase["amount"] == -42.18
    assert "Uber Eats" in purchase["merchant"]

    deposit = parse_alert_text("Interac e-Transfer: You received $250.00 from Client Co.")
    assert deposit is not None
    assert deposit["amount"] == 250.0


def test_connectors_read_only_guard_and_chat_routing(tmp_path: Path) -> None:
    store = FinanceStore(data_dir=tmp_path / "finance")
    auth = FinanceAuthManager(store=store)
    auditor = FinanceAuditor(store=store)
    fake_sfin = _FakeSimpleFIN()
    fake_snap = _FakeSnapTrade()
    dispatched_msgs: list[list[str]] = []

    async def _dispatch(msgs: list[str]) -> int:
        dispatched_msgs.append(list(msgs))
        return 1

    service = FinanceService(
        store=store,
        auth=auth,
        auditor=auditor,
        simplefin_client=fake_sfin,  # type: ignore[arg-type]
        snaptrade_client=fake_snap,  # type: ignore[arg-type]
        alert_dispatcher=_dispatch,
    )

    setup = auth.begin_setup("VeryStrongPassphrase#99")
    totp = pyotp.TOTP(setup["totp_secret"])
    auth.complete_setup(totp.now())

    # SimpleFIN setup token claimed, encrypted, and synced
    setup_tok = base64.b64encode(b"https://beta-bridge.simplefin.org/simplefin/claim/abc").decode("ascii")
    res_sfin = asyncio.run(service.connect_simplefin(setup_tok))
    assert fake_sfin.claimed is True
    assert res_sfin["sync"]["new_transactions"] == 1
    assert b"secretpass" not in (tmp_path / "finance" / "finance.db").read_bytes()

    # SnapTrade portfolio synced + allocation targets draft capped invest_order proposal
    store.set_connector_token("snaptrade", {"user_id": "visi-owner", "user_secret": "sec"})
    res_snap = asyncio.run(service.sync_snaptrade())
    assert res_snap["holdings"] == 2
    store.set_allocation_targets([{"symbol": "XEQT", "target_pct": 85.0}, {"symbol": "VFV", "target_pct": 15.0}])
    drafts = auditor.audit_portfolio_and_draft_proposals()
    assert len(drafts) == 1
    assert drafts[0]["symbol"] == "XEQT"
    assert drafts[0]["amount_cad"] == 250.0  # capped at max_single_order_cad

    # Default read-only mode approves proposal WITHOUT placing a trade
    decision_ro = asyncio.run(service.decide_proposal(proposal_id=drafts[0]["proposal_id"], action="approve"))
    assert decision_ro["executed"] is False
    assert fake_snap.orders_placed == []

    # When trade execution IS enabled, missing/bad TOTP is blocked; valid TOTP places order
    store.set_setting("trade_execution_enabled", "true")
    p2 = store.create_proposal(
        kind="invest_order",
        title="Buy $100 of XEQT",
        summary="Test",
        amount_cad=100.0,
        symbol="XEQT",
        action="buy",
    )
    try:
        asyncio.run(service.decide_proposal(proposal_id=p2["proposal_id"], action="approve", totp_code="000000"))
        raise AssertionError("Should have raised PermissionError for invalid TOTP")
    except PermissionError:
        pass
    assert fake_snap.orders_placed == []

    decision_live = asyncio.run(
        service.decide_proposal(proposal_id=p2["proposal_id"], action="approve", totp_code=totp.now())
    )
    assert decision_live["executed"] is True
    assert len(fake_snap.orders_placed) == 1

    # PhotonMessageRouter routes finance commands & context ONLY to finance_enabled personas
    from memory.mem0_client import AgentMemoryStore

    reg_dir = tmp_path / "personas"
    reg_dir.mkdir(exist_ok=True)
    (reg_dir / "cfo.yaml").write_text(
        """
agent_id: alpha_cfo
display_name: Alpha CFO
system_prompt: You manage finances cleanly.
apple_id_handle: "+15550001111"
memory_namespace: ns_alpha_cfo
voice_model_id: kokoro_af_bella
metadata:
  finance_enabled: true
""",
        encoding="utf-8",
    )
    (reg_dir / "casual.yaml").write_text(
        """
agent_id: beta_friend
display_name: Beta Friend
system_prompt: You chat casually.
apple_id_handle: "+15550002222"
memory_namespace: ns_beta_friend
voice_model_id: kokoro_af_bella
""",
        encoding="utf-8",
    )
    registry = PersonaRegistry(reg_dir)
    registry.load_all()
    mem = AgentMemoryStore(backend="obsidian_vault", obsidian_vault_path=tmp_path / "vault")
    fake_llm = _FakeLLM()
    fake_photon = _FakePhotonClient()
    router = PhotonMessageRouter(
        persona_registry=registry,
        llm_client=fake_llm,  # type: ignore[arg-type]
        memory_store=mem,
        photon_client=fake_photon,  # type: ignore[arg-type]
        finance_service=service,
    )

    event_cmd = {
        "type": "message.received",
        "data": {
            "object": {
                "id": "m1",
                "spaceId": "pho_spc_cfo",
                "sentBy": {"address": "+14165550000", "kind": "user"},
                "receivedBy": {"address": "+15550001111", "id": "pho_usr_cfo"},
                "content": {"type": "text", "text": "/earned 200 cash tips"},
            }
        },
    }
    res_cmd = asyncio.run(router.process_event(event_cmd, explicit_agent_id="alpha_cfo", bubble_delay_ms=0))
    assert res_cmd["status"] == "finance_command"
    assert "$200.00" in fake_photon.sent[-1][1][0]

    # Casual persona MUST NOT receive live finance snapshot in prompt context
    event_casual = {
        "type": "message.received",
        "data": {
            "object": {
                "id": "m2",
                "spaceId": "pho_spc_casual",
                "sentBy": {"address": "+14165550000", "kind": "user"},
                "receivedBy": {"address": "+15550002222", "id": "pho_usr_casual"},
                "content": {"type": "text", "text": "hey whats up"},
            }
        },
    }
    asyncio.run(router.process_event(event_casual, explicit_agent_id="beta_friend", bubble_delay_ms=0))
    assert not any("LIVE FINANCE SNAPSHOT" in line for line in fake_llm.last_memory_context)

    # Finance persona MUST receive live finance snapshot in normal Q&A
    event_qa = {
        "type": "message.received",
        "data": {
            "object": {
                "id": "m3",
                "spaceId": "pho_spc_cfo",
                "sentBy": {"address": "+14165550000", "kind": "user"},
                "receivedBy": {"address": "+15550001111", "id": "pho_usr_cfo"},
                "content": {"type": "text", "text": "how much cash do I need to deposit?"},
            }
        },
    }
    asyncio.run(router.process_event(event_qa, explicit_agent_id="alpha_cfo", bubble_delay_ms=0))
    assert any("LIVE FINANCE SNAPSHOT" in line for line in fake_llm.last_memory_context)


def test_bearer_ingest_webhook_and_alerts(tmp_path: Path) -> None:
    app = _build_test_app(tmp_path)
    client = TestClient(app)

    setup = client.post(
        "/api/v1/finance/auth/setup", json={"password": "StrongUniquePassword!2026"}
    ).json()
    totp = pyotp.TOTP(setup["totp_secret"])
    client.post("/api/v1/finance/auth/verify-setup", json={"totp_code": totp.now()})
    token = setup["ingest_token"]

    # Bad bearer rejected
    assert (
        client.post(
            "/api/v1/finance/ingest/alert",
            json={"text": "Purchase of $19.99 at Starbucks"},
            headers={"Authorization": "Bearer wrong-token"},
        ).status_code
        == 401
    )

    # Valid bearer parses & logs transaction
    resp = client.post(
        "/api/v1/finance/ingest/alert",
        json={"text": "Purchase of $19.99 at Starbucks was approved."},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "processed"
    assert body["tx"]["category"] == "dining"
    assert body["tx"]["amount"] == -19.99


def test_email_alert_reconciliation_no_double_count(tmp_path: Path) -> None:
    from datetime import timedelta

    store = FinanceStore(data_dir=tmp_path / "finance")
    auditor = FinanceAuditor(store=store, timezone_name="America/Toronto")

    now = datetime.now(ZoneInfo("UTC"))
    # Instant BMO email alert fires immediately
    r_alert = auditor.record_transaction(
        tx_id="alert:live-1",
        account_id="alert:live",
        provider="email_alert",
        source="email_alert",
        posted_at=now.isoformat(),
        merchant="Uber Eats",
        amount=-42.18,
    )
    assert r_alert["inserted"] is True
    assert len(r_alert["alerts"]) == 1

    # 2 days later SimpleFIN posts the authoritative transaction
    r_posted = auditor.record_transaction(
        tx_id="sfin:acct-1:tx-99",
        account_id="sfin:acct-1",
        provider="simplefin",
        source="simplefin",
        posted_at=(now + timedelta(days=2)).isoformat(),
        merchant="UBER EATS CANADA",
        amount=-42.18,
    )
    assert r_posted["inserted"] is False
    assert r_posted.get("reconciled") is True
    assert r_posted["alerts"] == []

    txs = store.list_transactions()
    assert len(txs) == 1
    assert txs[0]["tx_id"] == "sfin:acct-1:tx-99"
    assert txs[0]["source"] == "simplefin"


def test_full_account_audit_auto_budgets_and_merchant_rules(tmp_path: Path) -> None:
    from datetime import timedelta

    app = _build_test_app(tmp_path)
    client = TestClient(app)
    setup = client.post(
        "/api/v1/finance/auth/setup", json={"password": "StrongUniquePassword!2026"}
    ).json()
    totp = pyotp.TOTP(setup["totp_secret"])
    client.post("/api/v1/finance/auth/verify-setup", json={"totp_code": totp.now()})

    auditor = app.state.finance_service.auditor
    now = datetime.now(ZoneInfo("UTC"))
    samples = [
        (now - timedelta(days=55), "Payroll Deposit", 2500.00),
        (now - timedelta(days=25), "Payroll Deposit", 2500.00),
        (now - timedelta(days=52), "Netflix", -16.49),
        (now - timedelta(days=22), "Netflix", -16.49),
        (now - timedelta(days=50), "BMO Monthly Plan Fee", -11.95),
        (now - timedelta(days=48), "Loblaws Market", -120.00),
        (now - timedelta(days=18), "Loblaws Market", -140.00),
        (now - timedelta(days=40), "Corner Bazaar", -18.00),
        (now - timedelta(days=12), "Corner Bazaar", -22.00),
    ]
    for dt, merchant, amt in samples:
        auditor.record_transaction(
            merchant=merchant,
            amount=amt,
            posted_at=dt.isoformat(),
            emit_purchase_alert=False,
        )

    # Custom rule recategorizes 'corner bazaar' -> groceries
    rule_resp = client.put(
        "/api/v1/finance/categories/rule",
        json={"pattern": "corner bazaar", "category": "groceries"},
    )
    assert rule_resp.status_code == 200
    assert rule_resp.json()["recategorized_count"] == 2

    # Full audit endpoint
    audit_resp = client.get("/api/v1/finance/audit/full?days=90")
    assert audit_resp.status_code == 200
    audit = audit_resp.json()
    assert audit["tx_count"] == len(samples)
    assert audit["fees_total"] == 11.95
    assert any(r["merchant"] == "Netflix" for r in audit["recurring_charges"])
    assert audit["avg_monthly_income"] > 2000.0

    # Auto-build budgets endpoint
    build_resp = client.post("/api/v1/finance/budgets/auto-build?days=90")
    assert build_resp.status_code == 200
    assert len(build_resp.json()["applied_budgets"]) >= 3

    # Chat commands
    assert "Full Audit" in (auditor.handle_chat_command("/fullaudit") or "")
    assert "Auto-built monthly budgets" in (auditor.handle_chat_command("/autobudget") or "")
    assert "Saved 1 rule(s) -> groceries: corner shop" in (
        auditor.handle_chat_command("/recat corner shop groceries") or ""
    )


class _FakeWiseClient:
    async def fetch_accounts_and_transactions(self, api_token: str, days: int = 30):
        assert api_token == "wise-ro-secret-token-xyz"
        return {
            "accounts": [
                {
                    "account_id": "wise:101:202",
                    "provider": "wise",
                    "institution": "Wise",
                    "name": "Wise CAD",
                    "account_type": "chequing",
                    "currency": "CAD",
                    "balance": 640.25,
                    "masked_number": "",
                }
            ],
            "transactions": [
                {
                    "tx_id": "wise:202:REF1",
                    "account_id": "wise:101:202",
                    "provider": "wise",
                    "posted_at": datetime.now(ZoneInfo("UTC")).isoformat(),
                    "merchant": "Shoppers Drug Mart",
                    "amount": -24.50,
                    "source": "wise",
                    "raw_note": "Card payment",
                }
            ],
            "warnings": ["Wise USD statement restricted by SCA."],
        }


def test_wise_connector_encryption_alert_parsing_and_auth_gate(tmp_path: Path) -> None:
    app = _build_test_app(tmp_path)
    app.state.finance_service.wise_client = _FakeWiseClient()
    client = TestClient(app)

    # Unauthenticated connect blocked
    assert (
        client.post(
            "/api/v1/finance/connectors/wise/connect",
            json={"api_token": "wise-ro-secret-token-xyz"},
        ).status_code
        == 401
    )

    setup = client.post(
        "/api/v1/finance/auth/setup", json={"password": "StrongUniquePassword!2026"}
    ).json()
    totp = pyotp.TOTP(setup["totp_secret"])
    client.post("/api/v1/finance/auth/verify-setup", json={"totp_code": totp.now()})

    res = client.post(
        "/api/v1/finance/connectors/wise/connect",
        json={"api_token": "wise-ro-secret-token-xyz"},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["sync"]["accounts"] == 1
    assert body["sync"]["new_transactions"] == 1
    assert len(body["sync"]["warnings"]) == 1

    # Raw Wise token must be Fernet-encrypted at rest
    assert b"wise-ro-secret-token-xyz" not in (tmp_path / "finance" / "finance.db").read_bytes()

    # Wise currency-code email alert parsing
    wise_alert = parse_alert_text("Wise: You spent CAD 24.50 at Shoppers Drug Mart.")
    assert wise_alert is not None
    assert wise_alert["amount"] == -24.50
    assert "Shoppers Drug Mart" in wise_alert["merchant"]


def test_snaptrade_personal_api_key_sync(tmp_path: Path) -> None:
    from finance.connectors.snaptrade_client import SnapTradeClient

    class _FakePersonalSnap(SnapTradeClient):
        async def _request(self, method, path, *, params=None, body=None):
            assert params is None  # Personal API keys omit userId/userSecret
            if path == "/accounts/all":
                return {
                    "results": [
                        {
                            "id": "ws-fhsa-1",
                            "kind": "investment",
                            "display_name": "Wealthsimple Trade FHSA",
                            "masked_account_number": "****BGNg",
                        }
                    ]
                }
            if path == "/accounts/ws-fhsa-1/balances/v2":
                return {"net_value": {"amount": "1500.00", "currency": "CAD"}}
            if path == "/accounts/ws-fhsa-1/positions/all":
                return {"results": []}
            raise AssertionError(f"Unexpected path: {path}")

    app = _build_test_app(tmp_path)
    app.state.finance_service.snaptrade_client = _FakePersonalSnap(
        client_id="PERS-TEST123",
        consumer_key="secret-test-key",
    )
    res = asyncio.run(app.state.finance_service.sync_snaptrade())
    assert res["status"] == "ok"
    assert res["accounts"] == 1
    accts = app.state.finance_service.store.list_accounts()
    assert accts[0]["institution"] == "Wealthsimple"
    assert accts[0]["balance"] == 1500.00


def test_notable_only_alerts_and_credit_score_tracker(tmp_path: Path) -> None:
    app = _build_test_app(tmp_path)
    sent_alerts: list[list[str]] = []

    async def _capture(msgs: list[str]) -> int:
        sent_alerts.append(list(msgs))
        return 1

    app.state.finance_service.alert_dispatcher = _capture
    client = TestClient(app)

    # Unauthenticated credit-score endpoint blocked
    assert (
        client.post("/api/v1/finance/credit-score", json={"score": 740}).status_code == 401
    )

    setup = client.post(
        "/api/v1/finance/auth/setup", json={"password": "StrongUniquePassword!2026"}
    ).json()
    totp = pyotp.TOTP(setup["totp_secret"])
    client.post("/api/v1/finance/auth/verify-setup", json={"totp_code": totp.now()})
    ingest_token = setup["ingest_token"]

    # Seed 3 small normal dining charges (avg = $10) -> should NOT ping iMessage
    for amt in (9.0, 10.0, 11.0):
        resp = client.post(
            "/api/v1/finance/ingest/alert",
            json={"text": f"BMO Alert: Purchase of ${amt:.2f} at Local Cafe {int(amt)}"},
            headers={"Authorization": f"Bearer {ingest_token}"},
        )
        assert resp.status_code == 200
        assert resp.json()["dispatched"] == 0
    assert sent_alerts == []

    # Unusual spike ($60 vs $10 avg) IS dispatched!
    spike = client.post(
        "/api/v1/finance/ingest/alert",
        json={"text": "BMO Alert: Purchase of $60.00 at Fancy Bistro"},
        headers={"Authorization": f"Bearer {ingest_token}"},
    )
    assert spike.status_code == 200
    assert spike.json()["dispatched"] == 1
    assert "Unusual spike" in sent_alerts[-1][0]

    # Credit score tracking + Credit Karma email alert + utilization %
    app.state.finance_service.store.upsert_account(
        account_id="sfin:visa",
        provider="simplefin",
        institution="BMO",
        name="CashBack Mastercard",
        account_type="credit",
        currency="CAD",
        balance=-450.0,
    )
    client.put(
        "/api/v1/finance/settings",
        json={"total_credit_limit_cad": 1500.0},
    )
    c1 = client.post(
        "/api/v1/finance/credit-score",
        json={"score": 730, "bureau": "TransUnion", "note": "Baseline"},
    )
    assert c1.status_code == 200
    assert c1.json()["credit_summary"]["utilization_pct"] == 30.0
    assert c1.json()["credit_summary"]["utilization_state"] == "warn"

    ck_resp = client.post(
        "/api/v1/finance/ingest/alert",
        json={
            "subject": "Credit Karma Score Update",
            "text": "Good news! Your TransUnion credit score changed to 742.",
        },
        headers={"Authorization": f"Bearer {ingest_token}"},
    )
    assert ck_resp.status_code == 200
    assert ck_resp.json()["status"] == "credit_score_logged"
    assert ck_resp.json()["credit_score"]["score"] == 742
    assert ck_resp.json()["dispatched"] == 1

    # /credit chat command reports latest score & delta
    chat_out = app.state.finance_service.handle_chat_command("/credit")
    assert chat_out is not None
    assert "742" in chat_out and "+12" in chat_out


def test_category_merchant_drilldown_custom_group_and_canadian_bureaus(tmp_path: Path) -> None:
    from finance.connectors.alert_parser import parse_credit_score_alert

    store = FinanceStore(data_dir=tmp_path / "finance")
    auditor = FinanceAuditor(store=store, timezone_name="America/Toronto")
    now = datetime.now(ZoneInfo("UTC"))

    for merchant, amt in (
        ("CookUnity Weekly", -115.00),
        ("A&W #1234", -16.50),
        ("Swiss Chalet", -28.00),
        ("Tim Hortons", -5.25),
        ("MNP Consumer Proposal", -450.00),
        ("Tesla Financial Auto Loan", -520.00),
        ("Sonnet Car Insurance", -185.00),
        ("ChargePoint EV", -24.00),
    ):
        auditor.record_transaction(
            merchant=merchant,
            amount=amt,
            posted_at=now.isoformat(),
            emit_purchase_alert=False,
        )

    # Multi-keyword /recat groups car payment + insurance + charging under custom category
    recat_msg = auditor.handle_chat_command("/recat tesla,car insurance,chargepoint luna")
    assert recat_msg is not None and "3 rule(s) -> luna" in recat_msg

    audit = auditor.run_full_account_audit(days=3650)
    by_cat = {c["category"]: c for c in audit["category_breakdown"]}
    assert any("CookUnity" in m["merchant"] for m in by_cat["groceries"]["merchants"])
    assert len(by_cat["dining"]["merchants"]) == 3
    assert any("Proposal" in m["merchant"] for m in by_cat["debts"]["merchants"])
    assert len(by_cat["luna"]["merchants"]) == 3

    bd_dining = auditor.handle_chat_command("/breakdown dining") or ""
    assert "A&W" in bd_dining and "Swiss Chalet" in bd_dining and "Tim Hortons" in bd_dining

    bd_luna = auditor.handle_chat_command("/breakdown luna") or ""
    assert "Tesla" in bd_luna and "Insurance" in bd_luna and "ChargePoint" in bd_luna

    # Borrowell (Equifax) & ClearScore (TransUnion) email alerts
    b = parse_credit_score_alert("Borrowell weekly update: Your Equifax score is now 715.")
    assert b is not None and b["score"] == 715 and b["bureau"] == "Equifax"
    c = parse_credit_score_alert("ClearScore alert: your TransUnion credit score moved to 728!")
    assert c is not None and c["score"] == 728 and c["bureau"] == "TransUnion"





