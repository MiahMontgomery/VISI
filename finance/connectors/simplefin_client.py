"""Read-only SimpleFIN Bridge client for Canadian bank & credit card sync."""

from __future__ import annotations

import base64
import time
from datetime import datetime, timezone
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import httpx


def _split_access_url(access_url: str) -> tuple[str, tuple[str, str] | None]:
    parsed = urlsplit(access_url.strip())
    if not parsed.scheme or not parsed.netloc:
        raise ValueError("Invalid SimpleFIN access URL.")
    auth: tuple[str, str] | None = None
    host = parsed.hostname or ""
    if parsed.port:
        host = f"{host}:{parsed.port}"
    if parsed.username is not None:
        auth = (parsed.username, parsed.password or "")
    clean_url = urlunsplit((parsed.scheme, host, parsed.path.rstrip("/"), "", ""))
    return clean_url, auth


class SimpleFINClient:
    """Claims read-only SimpleFIN setup tokens and pulls normalized accounts/transactions."""

    def __init__(self, timeout_seconds: float = 120.0) -> None:
        self.timeout_seconds = timeout_seconds

    async def claim_setup_token(self, setup_token: str) -> str:
        """Exchange a one-time base64 SimpleFIN setup token for a persistent access URL."""
        cleaned = (setup_token or "").strip()
        if not cleaned:
            raise ValueError("SimpleFIN setup token is required.")
        try:
            padded = cleaned + "=" * (-len(cleaned) % 4)
            claim_url = base64.b64decode(padded.encode("ascii")).decode("utf-8").strip()
        except Exception as exc:
            raise ValueError("Invalid base64 SimpleFIN setup token.") from exc

        if not claim_url.startswith("https://"):
            raise ValueError("SimpleFIN claim URL must use HTTPS.")

        async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
            resp = await client.post(claim_url, content=b"")
            resp.raise_for_status()
            access_url = resp.text.strip()
        if not access_url.startswith("https://"):
            raise ValueError("SimpleFIN did not return a valid HTTPS access URL.")
        return access_url

    async def fetch_accounts(self, access_url: str, days: int = 30) -> dict[str, Any]:
        """Pull read-only balances and transactions from SimpleFIN Bridge."""
        base_url, auth = _split_access_url(access_url)
        start_date = int(time.time()) - (max(1, int(days)) * 86400)
        endpoint = f"{base_url}/accounts"
        async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
            resp = await client.get(
                endpoint,
                params={"start-date": start_date},
                auth=auth,
            )
            resp.raise_for_status()
            payload = resp.json()

        accounts: list[dict[str, Any]] = []
        transactions: list[dict[str, Any]] = []
        for raw_acct in payload.get("accounts") or []:
            acct_id = f"sfin:{raw_acct.get('id', '')}"
            org = raw_acct.get("org") if isinstance(raw_acct.get("org"), dict) else {}
            institution = str(org.get("name") or org.get("domain") or "Bank")
            name = str(raw_acct.get("name") or "Account")
            currency = str(raw_acct.get("currency") or "CAD").upper()
            try:
                balance = float(raw_acct.get("balance") or 0.0)
            except (TypeError, ValueError):
                balance = 0.0

            lower_name = name.lower()
            if any(k in lower_name for k in ("visa", "mastercard", "amex", "credit", "card")):
                acct_type = "credit"
            elif any(k in lower_name for k in ("saving", "tax", "hisa")):
                acct_type = "savings"
            elif any(k in lower_name for k in ("tfsa", "rrsp", "fhsa", "invest", "trade")):
                acct_type = "investment"
            else:
                acct_type = "chequing"

            accounts.append(
                {
                    "account_id": acct_id,
                    "provider": "simplefin",
                    "institution": institution,
                    "name": name,
                    "account_type": acct_type,
                    "currency": currency,
                    "balance": round(balance, 2),
                    "masked_number": "",
                }
            )

            for raw_tx in raw_acct.get("transactions") or []:
                tx_id = f"sfin:{raw_acct.get('id', '')}:{raw_tx.get('id', '')}"
                posted_epoch = raw_tx.get("posted") or raw_tx.get("transacted_at")
                if isinstance(posted_epoch, (int, float)):
                    posted_iso = datetime.fromtimestamp(posted_epoch, tz=timezone.utc).isoformat()
                else:
                    posted_iso = datetime.now(timezone.utc).isoformat()
                try:
                    amount = float(raw_tx.get("amount") or 0.0)
                except (TypeError, ValueError):
                    amount = 0.0
                merchant = str(
                    raw_tx.get("payee") or raw_tx.get("description") or "Transaction"
                ).strip()
                transactions.append(
                    {
                        "tx_id": tx_id,
                        "account_id": acct_id,
                        "provider": "simplefin",
                        "posted_at": posted_iso,
                        "merchant": merchant[:120],
                        "amount": round(amount, 2),
                        "source": "simplefin",
                        "raw_note": str(raw_tx.get("description") or "")[:300],
                    }
                )

        return {"accounts": accounts, "transactions": transactions, "errors": payload.get("errors") or []}
