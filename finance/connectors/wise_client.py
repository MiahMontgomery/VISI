"""Official Wise read-only API client for multi-currency balances and statements."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

import httpx

WISE_API_BASE_URL = "https://api.wise.com"


class WiseClient:
    """Syncs Wise balances (STANDARD & SAVINGS jars) and statements using a read-only token."""

    def __init__(
        self,
        base_url: str = WISE_API_BASE_URL,
        timeout_seconds: float = 30.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds

    async def fetch_accounts_and_transactions(
        self,
        api_token: str,
        days: int = 30,
    ) -> dict[str, Any]:
        token = (api_token or "").strip()
        if not token:
            raise ValueError("Wise read-only API token is required.")

        headers = {
            "Authorization": f"Bearer {token}",
            "Accept": "application/json",
        }
        now_dt = datetime.now(timezone.utc)
        start_dt = now_dt - timedelta(days=max(1, min(365, int(days))))
        interval_start = start_dt.strftime("%Y-%m-%dT%H:%M:%S.000Z")
        interval_end = now_dt.strftime("%Y-%m-%dT%H:%M:%S.000Z")

        accounts: list[dict[str, Any]] = []
        transactions: list[dict[str, Any]] = []
        warnings: list[str] = []

        async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
            prof_resp = await client.get(f"{self.base_url}/v1/profiles", headers=headers)
            prof_resp.raise_for_status()
            profiles = prof_resp.json()
            if not isinstance(profiles, list):
                profiles = []

            for prof in profiles:
                profile_id = prof.get("id")
                if profile_id is None:
                    continue

                bal_resp = await client.get(
                    f"{self.base_url}/v4/profiles/{profile_id}/balances",
                    params={"types": "STANDARD,SAVINGS"},
                    headers=headers,
                )
                bal_resp.raise_for_status()
                balances = bal_resp.json()
                if not isinstance(balances, list):
                    balances = []

                for bal in balances:
                    bal_id = bal.get("id")
                    if bal_id is None:
                        continue
                    currency = str(bal.get("currency") or "CAD").upper()
                    bal_type = str(bal.get("type") or "STANDARD").upper()
                    jar_name = str(bal.get("name") or "").strip()
                    amt_obj = bal.get("amount") if isinstance(bal.get("amount"), dict) else {}
                    try:
                        balance_val = float(amt_obj.get("value") or 0.0)
                    except (TypeError, ValueError):
                        balance_val = 0.0

                    acct_id = f"wise:{profile_id}:{bal_id}"
                    display_name = f"Wise {currency} ({jar_name})" if jar_name else f"Wise {currency}"
                    accounts.append(
                        {
                            "account_id": acct_id,
                            "provider": "wise",
                            "institution": "Wise",
                            "name": display_name,
                            "account_type": "savings" if bal_type == "SAVINGS" else "chequing",
                            "currency": currency,
                            "balance": round(balance_val, 2),
                            "masked_number": "",
                        }
                    )

                    # Statements may require SCA on certain personal regions; fail gracefully
                    stmt_resp = await client.get(
                        f"{self.base_url}/v1/profiles/{profile_id}/balance-statements/{bal_id}/statement.json",
                        params={
                            "currency": currency,
                            "intervalStart": interval_start,
                            "intervalEnd": interval_end,
                            "type": "COMPACT",
                        },
                        headers=headers,
                    )
                    if stmt_resp.status_code in {401, 403}:
                        warnings.append(
                            f"Wise {currency} balance synced; statement history restricted by Wise SCA (use email alerts or CSV for Wise transactions)."
                        )
                        continue
                    if stmt_resp.is_error:
                        warnings.append(
                            f"Wise {currency} statement unavailable (HTTP {stmt_resp.status_code})."
                        )
                        continue

                    stmt_data = stmt_resp.json()
                    for raw_tx in (stmt_data.get("transactions") if isinstance(stmt_data, dict) else []) or []:
                        ref = str(raw_tx.get("referenceNumber") or raw_tx.get("date") or "")
                        tx_amt_obj = raw_tx.get("amount") if isinstance(raw_tx.get("amount"), dict) else {}
                        try:
                            tx_amount = float(tx_amt_obj.get("value") or 0.0)
                        except (TypeError, ValueError):
                            tx_amount = 0.0
                        if abs(tx_amount) < 0.005:
                            continue
                        details = raw_tx.get("details") if isinstance(raw_tx.get("details"), dict) else {}
                        merchant_obj = details.get("merchant") if isinstance(details.get("merchant"), dict) else {}
                        merchant = str(
                            merchant_obj.get("name")
                            or details.get("description")
                            or details.get("paymentReference")
                            or "Wise Transaction"
                        ).strip()
                        posted_at = str(raw_tx.get("date") or now_dt.isoformat())
                        transactions.append(
                            {
                                "tx_id": f"wise:{bal_id}:{ref}",
                                "account_id": acct_id,
                                "provider": "wise",
                                "posted_at": posted_at,
                                "merchant": merchant[:120],
                                "amount": round(tx_amount, 2),
                                "source": "wise",
                                "raw_note": str(details.get("description") or "")[:300],
                            }
                        )

        return {
            "accounts": accounts,
            "transactions": transactions,
            "warnings": warnings,
        }
