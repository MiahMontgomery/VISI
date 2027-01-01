"""Encrypted SQLite persistence layer for the /finance portal and audit engine."""

from __future__ import annotations

import json
import os
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from cryptography.fernet import Fernet, InvalidToken

DEFAULT_BUDGETS: tuple[tuple[str, float, float], ...] = (
    ("groceries", 450.0, 0.8),
    ("dining", 250.0, 0.8),
    ("shopping", 200.0, 0.8),
    ("transport", 180.0, 0.8),
    ("debts", 500.0, 0.9),
    ("bills", 300.0, 0.85),
    ("subscriptions", 80.0, 0.85),
    ("entertainment", 120.0, 0.8),
    ("other", 150.0, 0.8),
)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _normalize_fernet_key(raw_key: str, key_file: Path) -> bytes:
    cleaned = (raw_key or "").strip()
    if cleaned:
        return cleaned.encode("utf-8")
    if key_file.is_file():
        return key_file.read_bytes().strip()
    key_file.parent.mkdir(parents=True, exist_ok=True)
    generated = Fernet.generate_key()
    key_file.write_bytes(generated)
    try:
        os.chmod(key_file, 0o600)
    except OSError:
        pass
    return generated


class FinanceStore:
    """Thread-safe SQLite store with Fernet encryption for connector tokens and TOTP."""

    def __init__(
        self,
        data_dir: Path | str = Path("data/finance"),
        encryption_key: str = "",
        default_tax_rate: float = 0.25,
        bank_close_hour: int = 17,
        bank_reminder_lead_minutes: int = 90,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.data_dir / "finance.db"
        self.key_file = self.data_dir / ".fernet.key"
        self._fernet = Fernet(_normalize_fernet_key(encryption_key, self.key_file))
        self._default_tax_rate = float(default_tax_rate)
        self._default_bank_close_hour = int(bank_close_hour)
        self._default_bank_reminder_lead_minutes = int(bank_reminder_lead_minutes)
        self._init_schema()

    def encrypt_text(self, plaintext: str) -> str:
        return self._fernet.encrypt(plaintext.encode("utf-8")).decode("ascii")

    def decrypt_text(self, ciphertext: str) -> str:
        if not ciphertext:
            return ""
        try:
            return self._fernet.decrypt(ciphertext.encode("ascii")).decode("utf-8")
        except InvalidToken as exc:
            raise ValueError("Unable to decrypt stored finance secret.") from exc

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA foreign_keys=ON;")
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS auth_config (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    password_hash TEXT NOT NULL,
                    password_salt TEXT NOT NULL,
                    totp_secret_enc TEXT NOT NULL,
                    totp_verified INTEGER NOT NULL DEFAULT 0,
                    ingest_token_hash TEXT NOT NULL DEFAULT '',
                    ingest_token_enc TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS connector_tokens (
                    provider TEXT PRIMARY KEY,
                    payload_enc TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    last_sync_at TEXT NOT NULL DEFAULT '',
                    last_error TEXT NOT NULL DEFAULT ''
                );

                CREATE TABLE IF NOT EXISTS accounts (
                    account_id TEXT PRIMARY KEY,
                    provider TEXT NOT NULL,
                    institution TEXT NOT NULL,
                    name TEXT NOT NULL,
                    account_type TEXT NOT NULL,
                    currency TEXT NOT NULL DEFAULT 'CAD',
                    balance REAL NOT NULL DEFAULT 0.0,
                    masked_number TEXT NOT NULL DEFAULT '',
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS transactions (
                    tx_id TEXT PRIMARY KEY,
                    account_id TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    posted_at TEXT NOT NULL,
                    merchant TEXT NOT NULL,
                    amount REAL NOT NULL,
                    category TEXT NOT NULL,
                    source TEXT NOT NULL,
                    is_cash INTEGER NOT NULL DEFAULT 0,
                    audited INTEGER NOT NULL DEFAULT 0,
                    alert_sent INTEGER NOT NULL DEFAULT 0,
                    raw_note TEXT NOT NULL DEFAULT ''
                );

                CREATE TABLE IF NOT EXISTS budgets (
                    category TEXT PRIMARY KEY,
                    monthly_limit REAL NOT NULL,
                    alert_threshold_pct REAL NOT NULL DEFAULT 0.8,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS earnings_tax_ledger (
                    entry_id TEXT PRIMARY KEY,
                    recorded_at TEXT NOT NULL,
                    source_label TEXT NOT NULL,
                    gross_amount REAL NOT NULL,
                    is_cash INTEGER NOT NULL DEFAULT 0,
                    deposited INTEGER NOT NULL DEFAULT 0,
                    tax_rate REAL NOT NULL,
                    tax_reserved_amount REAL NOT NULL,
                    tax_moved INTEGER NOT NULL DEFAULT 0,
                    tx_id TEXT NOT NULL DEFAULT ''
                );

                CREATE TABLE IF NOT EXISTS holdings (
                    holding_id TEXT PRIMARY KEY,
                    account_id TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    name TEXT NOT NULL,
                    quantity REAL NOT NULL,
                    price REAL NOT NULL,
                    market_value REAL NOT NULL,
                    asset_class TEXT NOT NULL DEFAULT 'equity',
                    currency TEXT NOT NULL DEFAULT 'CAD',
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS allocation_targets (
                    symbol TEXT PRIMARY KEY,
                    target_pct REAL NOT NULL,
                    asset_class TEXT NOT NULL DEFAULT 'equity'
                );

                CREATE TABLE IF NOT EXISTS proposals (
                    proposal_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    title TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    amount_cad REAL NOT NULL DEFAULT 0.0,
                    symbol TEXT NOT NULL DEFAULT '',
                    action TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending',
                    metadata_json TEXT NOT NULL DEFAULT '{}'
                );

                CREATE TABLE IF NOT EXISTS finance_settings (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS audit_alerts (
                    alert_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    message TEXT NOT NULL,
                    dispatched INTEGER NOT NULL DEFAULT 0
                );

                CREATE TABLE IF NOT EXISTS merchant_rules (
                    pattern TEXT PRIMARY KEY,
                    category TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS credit_scores (
                    entry_id TEXT PRIMARY KEY,
                    recorded_at TEXT NOT NULL,
                    score INTEGER NOT NULL,
                    bureau TEXT NOT NULL DEFAULT 'TransUnion',
                    source TEXT NOT NULL DEFAULT 'manual',
                    note TEXT NOT NULL DEFAULT ''
                );
                """
            )
            now = utc_now_iso()
            budget_count = conn.execute("SELECT COUNT(*) FROM budgets").fetchone()[0]
            if budget_count == 0:
                conn.executemany(
                    """
                    INSERT INTO budgets (category, monthly_limit, alert_threshold_pct, updated_at)
                    VALUES (?, ?, ?, ?)
                    """,
                    [(cat, limit, thresh, now) for cat, limit, thresh in DEFAULT_BUDGETS],
                )

            default_settings = {
                "tax_rate": str(self._default_tax_rate),
                "large_purchase_alert_cad": "150.0",
                "bank_close_hour": str(self._default_bank_close_hour),
                "bank_reminder_lead_minutes": str(self._default_bank_reminder_lead_minutes),
                "trade_execution_enabled": "false",
                "max_single_order_cad": "250.0",
                "max_daily_order_cad": "500.0",
                "last_bank_reminder_date": "",
                "notify_only_notable": "true",
                "total_credit_limit_cad": "0.0",
            }
            for key, value in default_settings.items():
                conn.execute(
                    "INSERT OR IGNORE INTO finance_settings (key, value) VALUES (?, ?)",
                    (key, value),
                )

    # ------------------------------------------------------------------
    # Auth configuration helpers
    # ------------------------------------------------------------------
    def get_auth_config(self) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM auth_config WHERE id = 1").fetchone()
            return dict(row) if row else None

    def save_auth_setup(
        self,
        *,
        password_hash: str,
        password_salt: str,
        totp_secret: str,
        ingest_token_hash: str = "",
        ingest_token: str = "",
    ) -> None:
        now = utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO auth_config (
                    id, password_hash, password_salt, totp_secret_enc,
                    totp_verified, ingest_token_hash, ingest_token_enc,
                    created_at, updated_at
                ) VALUES (1, ?, ?, ?, 0, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    password_hash = excluded.password_hash,
                    password_salt = excluded.password_salt,
                    totp_secret_enc = excluded.totp_secret_enc,
                    totp_verified = 0,
                    updated_at = excluded.updated_at
                """,
                (
                    password_hash,
                    password_salt,
                    self.encrypt_text(totp_secret),
                    ingest_token_hash,
                    self.encrypt_text(ingest_token) if ingest_token else "",
                    now,
                    now,
                ),
            )

    def mark_totp_verified(self) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE auth_config SET totp_verified = 1, updated_at = ? WHERE id = 1",
                (utc_now_iso(),),
            )

    def save_ingest_token(self, token_hash: str, raw_token: str) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE auth_config
                SET ingest_token_hash = ?, ingest_token_enc = ?, updated_at = ?
                WHERE id = 1
                """,
                (token_hash, self.encrypt_text(raw_token), utc_now_iso()),
            )

    # ------------------------------------------------------------------
    # Encrypted connector tokens
    # ------------------------------------------------------------------
    def set_connector_token(self, provider: str, payload: dict[str, Any]) -> None:
        enc = self.encrypt_text(json.dumps(payload, separators=(",", ":")))
        now = utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO connector_tokens (provider, payload_enc, updated_at, last_sync_at, last_error)
                VALUES (?, ?, ?, '', '')
                ON CONFLICT(provider) DO UPDATE SET
                    payload_enc = excluded.payload_enc,
                    updated_at = excluded.updated_at,
                    last_error = ''
                """,
                (provider, enc, now),
            )

    def get_connector_token(self, provider: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload_enc FROM connector_tokens WHERE provider = ?",
                (provider,),
            ).fetchone()
        if not row:
            return None
        decoded = self.decrypt_text(row["payload_enc"])
        loaded = json.loads(decoded)
        return loaded if isinstance(loaded, dict) else None

    def update_connector_sync_status(self, provider: str, error: str = "") -> None:
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE connector_tokens
                SET last_sync_at = ?, last_error = ?
                WHERE provider = ?
                """,
                (utc_now_iso(), error[:500], provider),
            )

    def list_connector_statuses(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT provider, updated_at, last_sync_at, last_error FROM connector_tokens ORDER BY provider"
            ).fetchall()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # Finance settings
    # ------------------------------------------------------------------
    def get_settings_map(self) -> dict[str, str]:
        with self._connect() as conn:
            rows = conn.execute("SELECT key, value FROM finance_settings").fetchall()
        return {r["key"]: r["value"] for r in rows}

    def get_setting(self, key: str, default: str = "") -> str:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT value FROM finance_settings WHERE key = ?", (key,)
            ).fetchone()
        return row["value"] if row else default

    def set_setting(self, key: str, value: str) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO finance_settings (key, value) VALUES (?, ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value
                """,
                (key, str(value)),
            )

    # ------------------------------------------------------------------
    # Accounts, transactions, budgets
    # ------------------------------------------------------------------
    def upsert_account(
        self,
        *,
        account_id: str,
        provider: str,
        institution: str,
        name: str,
        account_type: str,
        currency: str = "CAD",
        balance: float = 0.0,
        masked_number: str = "",
    ) -> dict[str, Any]:
        now = utc_now_iso()
        record = {
            "account_id": account_id,
            "provider": provider,
            "institution": institution,
            "name": name,
            "account_type": account_type,
            "currency": currency,
            "balance": round(float(balance), 2),
            "masked_number": masked_number[-4:] if masked_number else "",
            "updated_at": now,
        }
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO accounts (
                    account_id, provider, institution, name, account_type,
                    currency, balance, masked_number, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(account_id) DO UPDATE SET
                    institution = excluded.institution,
                    name = excluded.name,
                    account_type = excluded.account_type,
                    currency = excluded.currency,
                    balance = excluded.balance,
                    masked_number = excluded.masked_number,
                    updated_at = excluded.updated_at
                """,
                (
                    record["account_id"],
                    record["provider"],
                    record["institution"],
                    record["name"],
                    record["account_type"],
                    record["currency"],
                    record["balance"],
                    record["masked_number"],
                    record["updated_at"],
                ),
            )
        return record

    def list_accounts(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM accounts ORDER BY account_type, institution, name"
            ).fetchall()
        return [dict(r) for r in rows]

    def insert_transaction_if_new(self, tx: dict[str, Any]) -> bool:
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT OR IGNORE INTO transactions (
                    tx_id, account_id, provider, posted_at, merchant, amount,
                    category, source, is_cash, audited, alert_sent, raw_note
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    tx["tx_id"],
                    tx["account_id"],
                    tx["provider"],
                    tx["posted_at"],
                    tx["merchant"],
                    round(float(tx["amount"]), 2),
                    tx["category"],
                    tx["source"],
                    1 if tx.get("is_cash") else 0,
                    1 if tx.get("audited") else 0,
                    1 if tx.get("alert_sent") else 0,
                    tx.get("raw_note", "")[:500],
                ),
            )
            return cursor.rowcount > 0

    def list_transactions(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM transactions ORDER BY posted_at DESC, rowid DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
        return [dict(r) for r in rows]

    def list_transactions_since(self, since_iso: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if not (since_iso or "").strip():
                rows = conn.execute(
                    "SELECT * FROM transactions ORDER BY posted_at DESC, rowid DESC"
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM transactions WHERE posted_at >= ? ORDER BY posted_at DESC, rowid DESC",
                    (since_iso,),
                ).fetchall()
        return [dict(r) for r in rows]

    def update_transaction_category(self, tx_id: str, category: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE transactions SET category = ? WHERE tx_id = ?",
                (category.strip().lower(), tx_id),
            )

    def upsert_merchant_rule(self, *, pattern: str, category: str) -> dict[str, Any]:
        pat = (pattern or "").strip().lower()
        cat = (category or "").strip().lower()
        if not pat or not cat:
            raise ValueError("Both merchant keyword and category are required.")
        now = utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO merchant_rules (pattern, category, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(pattern) DO UPDATE SET
                    category = excluded.category,
                    updated_at = excluded.updated_at
                """,
                (pat, cat, now),
            )
        return {"pattern": pat, "category": cat, "updated_at": now}

    def list_merchant_rules(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT pattern, category, updated_at FROM merchant_rules ORDER BY LENGTH(pattern) DESC, pattern ASC"
            ).fetchall()
        return [dict(r) for r in rows]

    def reconcile_posted_with_email_alert(
        self,
        tx: dict[str, Any],
        window_days: int = 5,
    ) -> bool:
        """Upgrade a matching instant email_alert row in place to avoid double-counting."""
        from datetime import timedelta
        import re

        if tx.get("source") not in {"simplefin", "csv", "wise"}:
            return False
        raw_posted = str(tx.get("posted_at") or "")
        try:
            posted_dt = datetime.fromisoformat(raw_posted.replace("Z", "+00:00"))
            if posted_dt.tzinfo is None:
                posted_dt = posted_dt.replace(tzinfo=timezone.utc)
        except ValueError:
            posted_dt = datetime.now(timezone.utc)

        min_iso = (posted_dt - timedelta(days=window_days)).isoformat()
        max_iso = (posted_dt + timedelta(days=window_days)).isoformat()
        amt = float(tx["amount"])
        tx_tokens = {
            tok for tok in re.findall(r"[a-z0-9]{3,}", str(tx.get("merchant") or "").lower())
        }

        with self._connect() as conn:
            # Skip if this exact posted tx_id already exists
            exists = conn.execute(
                "SELECT 1 FROM transactions WHERE tx_id = ?", (tx["tx_id"],)
            ).fetchone()
            if exists:
                return False

            candidates = conn.execute(
                """
                SELECT tx_id, merchant, posted_at
                FROM transactions
                WHERE source = 'email_alert'
                  AND ABS(amount - ?) < 0.01
                  AND posted_at >= ?
                  AND posted_at <= ?
                ORDER BY posted_at ASC
                """,
                (amt, min_iso, max_iso),
            ).fetchall()

            matched_id = None
            for row in candidates:
                alert_merchant = str(row["merchant"] or "").lower()
                alert_tokens = set(re.findall(r"[a-z0-9]{3,}", alert_merchant))
                generic_alert = alert_merchant in {"card purchase", "bank alert deposit"}
                if generic_alert or (tx_tokens and alert_tokens and tx_tokens.intersection(alert_tokens)):
                    matched_id = row["tx_id"]
                    break
                try:
                    alert_dt = datetime.fromisoformat(str(row["posted_at"]).replace("Z", "+00:00"))
                    if alert_dt.tzinfo is None:
                        alert_dt = alert_dt.replace(tzinfo=timezone.utc)
                    if -1.0 <= (posted_dt - alert_dt).total_seconds() / 86400.0 <= 2.0:
                        matched_id = row["tx_id"]
                        break
                except ValueError:
                    continue

            if not matched_id:
                return False

            conn.execute(
                """
                UPDATE transactions
                SET tx_id = ?,
                    account_id = ?,
                    provider = ?,
                    source = ?,
                    posted_at = ?,
                    merchant = ?,
                    category = ?,
                    alert_sent = 1,
                    raw_note = ?
                WHERE tx_id = ?
                """,
                (
                    tx["tx_id"],
                    tx["account_id"],
                    tx["provider"],
                    tx["source"],
                    tx["posted_at"],
                    tx["merchant"],
                    tx["category"],
                    tx.get("raw_note", "")[:500],
                    matched_id,
                ),
            )
            return True

    def find_recent_duplicate_transactions(
        self,
        *,
        tx_id: str,
        merchant: str,
        amount: float,
        since_iso: str,
    ) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM transactions
                WHERE tx_id != ?
                  AND LOWER(merchant) = LOWER(?)
                  AND ABS(amount - ?) < 0.005
                  AND posted_at >= ?
                """,
                (tx_id, merchant, float(amount), since_iso),
            ).fetchall()
        return [dict(r) for r in rows]

    def month_spend_by_category(self, year_month_prefix: str) -> dict[str, float]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT category, SUM(ABS(amount)) AS total
                FROM transactions
                WHERE amount < 0 AND substr(posted_at, 1, 7) = ?
                GROUP BY category
                """,
                (year_month_prefix,),
            ).fetchall()
        return {r["category"]: round(float(r["total"] or 0.0), 2) for r in rows}

    def upsert_budget(
        self,
        *,
        category: str,
        monthly_limit: float,
        alert_threshold_pct: float = 0.8,
    ) -> dict[str, Any]:
        cat = category.strip().lower()
        now = utc_now_iso()
        limit = round(max(0.0, float(monthly_limit)), 2)
        thresh = max(0.1, min(1.0, float(alert_threshold_pct)))
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO budgets (category, monthly_limit, alert_threshold_pct, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(category) DO UPDATE SET
                    monthly_limit = excluded.monthly_limit,
                    alert_threshold_pct = excluded.alert_threshold_pct,
                    updated_at = excluded.updated_at
                """,
                (cat, limit, thresh, now),
            )
        return {
            "category": cat,
            "monthly_limit": limit,
            "alert_threshold_pct": thresh,
            "updated_at": now,
        }

    def list_budgets(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM budgets ORDER BY category").fetchall()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # Earnings & tax reserve ledger
    # ------------------------------------------------------------------
    def add_earning_ledger(
        self,
        *,
        source_label: str,
        gross_amount: float,
        is_cash: bool,
        deposited: bool,
        tax_rate: float,
        tx_id: str = "",
        recorded_at: str | None = None,
    ) -> dict[str, Any]:
        entry_id = f"earn-{uuid.uuid4().hex[:10]}"
        gross = round(float(gross_amount), 2)
        rate = max(0.0, min(0.75, float(tax_rate)))
        tax_reserved = round(gross * rate, 2)
        ts = recorded_at or utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO earnings_tax_ledger (
                    entry_id, recorded_at, source_label, gross_amount,
                    is_cash, deposited, tax_rate, tax_reserved_amount,
                    tax_moved, tx_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, ?)
                """,
                (
                    entry_id,
                    ts,
                    source_label.strip()[:120],
                    gross,
                    1 if is_cash else 0,
                    1 if deposited else 0,
                    rate,
                    tax_reserved,
                    tx_id,
                ),
            )
        return {
            "entry_id": entry_id,
            "recorded_at": ts,
            "source_label": source_label.strip()[:120],
            "gross_amount": gross,
            "is_cash": is_cash,
            "deposited": deposited,
            "tax_rate": rate,
            "tax_reserved_amount": tax_reserved,
            "tax_moved": False,
            "tx_id": tx_id,
        }

    def list_earnings_ledger(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM earnings_tax_ledger ORDER BY recorded_at DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_cash_and_tax_summary(self) -> dict[str, float]:
        with self._connect() as conn:
            undep = conn.execute(
                """
                SELECT COALESCE(SUM(gross_amount), 0.0)
                FROM earnings_tax_ledger
                WHERE is_cash = 1 AND deposited = 0
                """
            ).fetchone()[0]
            unmoved_tax = conn.execute(
                """
                SELECT COALESCE(SUM(tax_reserved_amount), 0.0)
                FROM earnings_tax_ledger
                WHERE tax_moved = 0
                """
            ).fetchone()[0]
            total_earnings = conn.execute(
                "SELECT COALESCE(SUM(gross_amount), 0.0) FROM earnings_tax_ledger"
            ).fetchone()[0]
        return {
            "undeposited_cash": round(float(undep or 0.0), 2),
            "unmoved_tax_reserve": round(float(unmoved_tax or 0.0), 2),
            "total_earnings": round(float(total_earnings or 0.0), 2),
        }

    def mark_cash_deposited(self, amount: float | None = None) -> dict[str, Any]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT entry_id, gross_amount
                FROM earnings_tax_ledger
                WHERE is_cash = 1 AND deposited = 0
                ORDER BY recorded_at ASC
                """
            ).fetchall()
            remaining = None if amount is None else round(max(0.0, float(amount)), 2)
            marked = 0.0
            count = 0
            for row in rows:
                amt = float(row["gross_amount"])
                if remaining is not None and amt > remaining + 0.005:
                    continue
                conn.execute(
                    "UPDATE earnings_tax_ledger SET deposited = 1 WHERE entry_id = ?",
                    (row["entry_id"],),
                )
                marked += amt
                count += 1
                if remaining is not None:
                    remaining = max(0.0, remaining - amt)
        return {"entries_marked": count, "amount_marked": round(marked, 2)}

    def mark_tax_moved(self, amount: float | None = None) -> dict[str, Any]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT entry_id, tax_reserved_amount
                FROM earnings_tax_ledger
                WHERE tax_moved = 0
                ORDER BY recorded_at ASC
                """
            ).fetchall()
            remaining = None if amount is None else round(max(0.0, float(amount)), 2)
            marked = 0.0
            count = 0
            for row in rows:
                amt = float(row["tax_reserved_amount"])
                if remaining is not None and amt > remaining + 0.005:
                    continue
                conn.execute(
                    "UPDATE earnings_tax_ledger SET tax_moved = 1 WHERE entry_id = ?",
                    (row["entry_id"],),
                )
                marked += amt
                count += 1
                if remaining is not None:
                    remaining = max(0.0, remaining - amt)
        return {"entries_marked": count, "amount_marked": round(marked, 2)}

    # ------------------------------------------------------------------
    # Holdings, targets, proposals, alerts
    # ------------------------------------------------------------------
    def replace_holdings_for_account(
        self,
        account_id: str,
        holdings: list[dict[str, Any]],
    ) -> None:
        now = utc_now_iso()
        with self._connect() as conn:
            conn.execute("DELETE FROM holdings WHERE account_id = ?", (account_id,))
            for h in holdings:
                symbol = str(h.get("symbol") or "").upper().strip()
                if not symbol:
                    continue
                holding_id = f"{account_id}:{symbol}"
                conn.execute(
                    """
                    INSERT INTO holdings (
                        holding_id, account_id, symbol, name, quantity,
                        price, market_value, asset_class, currency, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        holding_id,
                        account_id,
                        symbol,
                        str(h.get("name") or symbol)[:100],
                        float(h.get("quantity") or 0.0),
                        float(h.get("price") or 0.0),
                        round(float(h.get("market_value") or 0.0), 2),
                        str(h.get("asset_class") or "equity"),
                        str(h.get("currency") or "CAD"),
                        now,
                    ),
                )

    def list_holdings(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM holdings ORDER BY market_value DESC").fetchall()
        return [dict(r) for r in rows]

    def set_allocation_targets(self, targets: list[dict[str, Any]]) -> list[dict[str, Any]]:
        cleaned: list[dict[str, Any]] = []
        with self._connect() as conn:
            conn.execute("DELETE FROM allocation_targets")
            for t in targets:
                symbol = str(t.get("symbol") or "").upper().strip()
                pct = max(0.0, min(100.0, float(t.get("target_pct") or 0.0)))
                asset_class = str(t.get("asset_class") or "equity").strip()
                if not symbol or pct <= 0:
                    continue
                conn.execute(
                    """
                    INSERT INTO allocation_targets (symbol, target_pct, asset_class)
                    VALUES (?, ?, ?)
                    """,
                    (symbol, round(pct, 2), asset_class),
                )
                cleaned.append({"symbol": symbol, "target_pct": round(pct, 2), "asset_class": asset_class})
        return cleaned

    def list_allocation_targets(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM allocation_targets ORDER BY target_pct DESC"
            ).fetchall()
        return [dict(r) for r in rows]

    def create_proposal(
        self,
        *,
        kind: str,
        title: str,
        summary: str,
        amount_cad: float = 0.0,
        symbol: str = "",
        action: str = "transfer",
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        proposal_id = f"prop-{uuid.uuid4().hex[:10]}"
        now = utc_now_iso()
        meta_json = json.dumps(metadata or {}, separators=(",", ":"))
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO proposals (
                    proposal_id, created_at, kind, title, summary,
                    amount_cad, symbol, action, status, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?)
                """,
                (
                    proposal_id,
                    now,
                    kind,
                    title[:140],
                    summary[:500],
                    round(float(amount_cad), 2),
                    symbol.upper().strip(),
                    action,
                    meta_json,
                ),
            )
        return {
            "proposal_id": proposal_id,
            "created_at": now,
            "kind": kind,
            "title": title[:140],
            "summary": summary[:500],
            "amount_cad": round(float(amount_cad), 2),
            "symbol": symbol.upper().strip(),
            "action": action,
            "status": "pending",
            "metadata": metadata or {},
        }

    def get_proposal(self, proposal_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM proposals WHERE proposal_id = ?", (proposal_id,)
            ).fetchone()
        if not row:
            return None
        item = dict(row)
        item["metadata"] = json.loads(item.pop("metadata_json", "{}") or "{}")
        return item

    def list_proposals(self, status: str | None = None) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if status:
                rows = conn.execute(
                    "SELECT * FROM proposals WHERE status = ? ORDER BY created_at DESC",
                    (status,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM proposals ORDER BY created_at DESC LIMIT 60"
                ).fetchall()
        results: list[dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            item["metadata"] = json.loads(item.pop("metadata_json", "{}") or "{}")
            results.append(item)
        return results

    def update_proposal_status(self, proposal_id: str, status: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE proposals SET status = ? WHERE proposal_id = ?",
                (status, proposal_id),
            )

    def daily_executed_order_total(self, date_prefix: str) -> float:
        with self._connect() as conn:
            total = conn.execute(
                """
                SELECT COALESCE(SUM(amount_cad), 0.0)
                FROM proposals
                WHERE kind = 'invest_order'
                  AND status = 'executed'
                  AND substr(created_at, 1, 10) = ?
                """,
                (date_prefix,),
            ).fetchone()[0]
        return round(float(total or 0.0), 2)

    def add_alert(
        self,
        *,
        severity: str,
        kind: str,
        message: str,
        dispatched: bool = False,
    ) -> dict[str, Any]:
        alert_id = f"alert-{uuid.uuid4().hex[:10]}"
        now = utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO audit_alerts (alert_id, created_at, severity, kind, message, dispatched)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (alert_id, now, severity, kind, message[:500], 1 if dispatched else 0),
            )
        return {
            "alert_id": alert_id,
            "created_at": now,
            "severity": severity,
            "kind": kind,
            "message": message[:500],
            "dispatched": dispatched,
        }

    def list_alerts(self, limit: int = 40) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM audit_alerts ORDER BY created_at DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
        return [dict(r) for r in rows]

    def mark_alerts_dispatched(self, alert_ids: list[str]) -> None:
        if not alert_ids:
            return
        with self._connect() as conn:
            conn.executemany(
                "UPDATE audit_alerts SET dispatched = 1 WHERE alert_id = ?",
                [(aid,) for aid in alert_ids],
            )

    def category_historical_average(
        self,
        category: str,
        exclude_tx_id: str = "",
    ) -> tuple[float, int]:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT COALESCE(AVG(ABS(amount)), 0.0) AS avg_amt, COUNT(*) AS cnt
                FROM transactions
                WHERE amount < 0
                  AND LOWER(category) = LOWER(?)
                  AND tx_id != ?
                """,
                (category.strip(), exclude_tx_id),
            ).fetchone()
        return round(float(row["avg_amt"] or 0.0), 2), int(row["cnt"] or 0)

    def add_credit_score(
        self,
        *,
        score: int,
        bureau: str = "TransUnion",
        source: str = "manual",
        note: str = "",
    ) -> dict[str, Any]:
        val = int(score)
        if not (300 <= val <= 900):
            raise ValueError("Credit score must be between 300 and 900.")
        entry_id = f"cred-{uuid.uuid4().hex[:10]}"
        ts = utc_now_iso()
        clean_bureau = (bureau or "TransUnion").strip()[:40]
        clean_note = (note or "").strip()[:160]
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO credit_scores (entry_id, recorded_at, score, bureau, source, note)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (entry_id, ts, val, clean_bureau, source, clean_note),
            )
        return {
            "entry_id": entry_id,
            "recorded_at": ts,
            "score": val,
            "bureau": clean_bureau,
            "source": source,
            "note": clean_note,
        }

    def list_credit_scores(self, limit: int = 24) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM credit_scores ORDER BY recorded_at DESC, rowid DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
        return [dict(r) for r in rows]
