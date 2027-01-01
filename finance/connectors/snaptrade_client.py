"""SnapTrade REST v1 client for Wealthsimple portfolio sync (read-only by default)."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time
from typing import Any
from urllib.parse import quote, urlencode

import httpx

SNAPTRADE_BASE_URL = "https://api.snaptrade.com/api/v1"


def sign_snaptrade_request(
    *,
    consumer_key: str,
    request_path: str,
    request_query: str,
    body: dict[str, Any] | None = None,
) -> str:
    """Compute SnapTrade's base64 HMAC-SHA256 `Signature` header."""
    sig_object = {
        "content": body if body is not None else None,
        "path": request_path,
        "query": request_query,
    }
    sig_content = json.dumps(sig_object, separators=(",", ":"), sort_keys=True)
    digest = hmac.new(
        quote(consumer_key, safe="").encode("utf-8"),
        sig_content.encode("utf-8"),
        hashlib.sha256,
    ).digest()
    return base64.b64encode(digest).decode("ascii")


class SnapTradeClient:
    """Connects Wealthsimple via SnapTrade Connect portal without storing passwords."""

    def __init__(
        self,
        client_id: str = "",
        consumer_key: str = "",
        base_url: str = SNAPTRADE_BASE_URL,
        timeout_seconds: float = 30.0,
    ) -> None:
        self.client_id = (client_id or "").strip()
        self.consumer_key = (consumer_key or "").strip()
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds

    @property
    def is_configured(self) -> bool:
        return bool(self.client_id and self.consumer_key)

    @property
    def is_personal(self) -> bool:
        return self.client_id.startswith("PERS-")

    async def _request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, str] | None = None,
        body: dict[str, Any] | None = None,
    ) -> Any:
        if not self.is_configured:
            raise RuntimeError(
                "SNAPTRADE_CLIENT_ID and SNAPTRADE_CONSUMER_KEY are not configured yet."
            )
        query_dict = {
            "clientId": self.client_id,
            "timestamp": str(int(time.time())),
            **(params or {}),
        }
        sorted_query = urlencode(sorted(query_dict.items()))
        full_api_path = f"/api/v1{path}"
        signature = sign_snaptrade_request(
            consumer_key=self.consumer_key,
            request_path=full_api_path,
            request_query=sorted_query,
            body=body,
        )
        headers = {
            "Signature": signature,
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        url = f"{self.base_url}{path}?{sorted_query}"
        async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
            resp = await client.request(method, url, json=body, headers=headers)
            resp.raise_for_status()
            return resp.json() if resp.content else {}

    async def register_user(self, user_id: str) -> dict[str, str]:
        data = await self._request(
            "POST",
            "/snapTrade/registerUser",
            body={"userId": user_id},
        )
        return {
            "user_id": str(data.get("userId") or user_id),
            "user_secret": str(data.get("userSecret") or ""),
        }

    async def get_connection_portal_url(
        self,
        *,
        user_id: str,
        user_secret: str,
        broker: str = "WEALTHSIMPLETRADE",
        redirect_uri: str = "",
    ) -> str:
        body: dict[str, Any] = {
            "broker": broker,
            "immediateRedirect": True,
            "connectionType": "read",
        }
        if redirect_uri:
            body["customRedirect"] = redirect_uri
        data = await self._request(
            "POST",
            "/snapTrade/login",
            params={"userId": user_id, "userSecret": user_secret},
            body=body,
        )
        return str(data.get("redirectURI") or data.get("loginLink") or "")

    async def fetch_portfolio(
        self,
        *,
        user_id: str = "",
        user_secret: str = "",
    ) -> dict[str, Any]:
        """Pull read-only accounts, cash balances, and holdings from SnapTrade."""
        auth_params: dict[str, str] = {}
        if not self.is_personal and user_id and user_secret:
            auth_params = {"userId": user_id, "userSecret": user_secret}

        accounts: list[dict[str, Any]] = []
        holdings_by_account: dict[str, list[dict[str, Any]]] = {}

        if self.is_personal:
            raw_resp = await self._request("GET", "/accounts/all")
            raw_accounts = raw_resp.get("results", []) if isinstance(raw_resp, dict) else []
            for acct in raw_accounts:
                raw_id = str(acct.get("id") or "")
                if not raw_id:
                    continue
                acct_id = f"snap:{raw_id}"
                name = str(acct.get("display_name") or acct.get("name") or "Investment")
                institution = "Wealthsimple" if "wealthsimple" in name.lower() else str(acct.get("institution_name") or "Brokerage")
                kind = str(acct.get("kind") or "investment").lower()
                acct_type = "investment" if kind in {"investment", "brokerage"} else ("chequing" if kind == "deposit" else "investment")
                masked = str(acct.get("masked_account_number") or "")[-4:]

                balance = 0.0
                currency = "CAD"
                try:
                    bal_data = await self._request("GET", f"/accounts/{raw_id}/balances/v2")
                    net_val = bal_data.get("net_value") if isinstance(bal_data, dict) else {}
                    if isinstance(net_val, dict):
                        balance = float(net_val.get("amount") or 0.0)
                        currency = str(net_val.get("currency") or "CAD").upper()
                except Exception:
                    pass

                accounts.append(
                    {
                        "account_id": acct_id,
                        "provider": "snaptrade",
                        "institution": institution,
                        "name": name,
                        "account_type": acct_type,
                        "currency": currency,
                        "balance": round(balance, 2),
                        "masked_number": masked,
                    }
                )

                parsed_positions: list[dict[str, Any]] = []
                try:
                    pos_data = await self._request("GET", f"/accounts/{raw_id}/positions/all")
                    positions = pos_data.get("results", []) if isinstance(pos_data, dict) else []
                except Exception:
                    positions = []
                for pos in positions:
                    sym_obj = pos.get("symbol") if isinstance(pos.get("symbol"), dict) else {}
                    inner = sym_obj.get("symbol") if isinstance(sym_obj.get("symbol"), dict) else sym_obj
                    symbol = str(
                        pos.get("ticker")
                        or inner.get("symbol")
                        or inner.get("raw_symbol")
                        or sym_obj.get("raw_symbol")
                        or ""
                    ).upper()
                    if not symbol:
                        continue
                    units = float(pos.get("units") or pos.get("quantity") or 0.0)
                    price = float(pos.get("price") or pos.get("unit_price") or 0.0)
                    mv_obj = pos.get("market_value")
                    if isinstance(mv_obj, dict):
                        market_value = round(float(mv_obj.get("amount") or units * price), 2)
                    elif mv_obj is not None:
                        market_value = round(float(mv_obj), 2)
                    else:
                        market_value = round(units * price, 2)
                    parsed_positions.append(
                        {
                            "symbol": symbol,
                            "name": str(pos.get("description") or inner.get("description") or symbol),
                            "quantity": units,
                            "price": price,
                            "market_value": market_value,
                            "asset_class": str(pos.get("asset_class") or "equity").lower(),
                            "currency": currency,
                        }
                    )
                holdings_by_account[acct_id] = parsed_positions
            return {"accounts": accounts, "holdings_by_account": holdings_by_account}

        raw_accounts = await self._request("GET", "/accounts", params=auth_params)

        for acct in raw_accounts if isinstance(raw_accounts, list) else []:
            raw_id = str(acct.get("id") or "")
            if not raw_id:
                continue
            acct_id = f"snap:{raw_id}"
            institution = str(acct.get("institution_name") or "Wealthsimple")
            name = str(acct.get("name") or acct.get("meta", {}).get("type") or "Investment")
            balance_obj = acct.get("balance") if isinstance(acct.get("balance"), dict) else {}
            total_obj = balance_obj.get("total") if isinstance(balance_obj.get("total"), dict) else {}
            try:
                balance = float(total_obj.get("amount") or 0.0)
            except (TypeError, ValueError):
                balance = 0.0
            currency = str(total_obj.get("currency") or "CAD").upper()

            accounts.append(
                {
                    "account_id": acct_id,
                    "provider": "snaptrade",
                    "institution": institution,
                    "name": name,
                    "account_type": "investment",
                    "currency": currency,
                    "balance": round(balance, 2),
                    "masked_number": str(acct.get("number") or "")[-4:],
                }
            )

            try:
                raw_holdings = await self._request(
                    "GET",
                    f"/accounts/{raw_id}/holdings",
                    params={"userId": user_id, "userSecret": user_secret},
                )
            except Exception:
                raw_holdings = {}

            parsed_positions: list[dict[str, Any]] = []
            positions = raw_holdings.get("positions") if isinstance(raw_holdings, dict) else []
            for pos in positions or []:
                sym_obj = pos.get("symbol") if isinstance(pos.get("symbol"), dict) else {}
                inner = sym_obj.get("symbol") if isinstance(sym_obj.get("symbol"), dict) else sym_obj
                symbol = str(inner.get("symbol") or inner.get("raw_symbol") or "").upper()
                if not symbol:
                    continue
                units = float(pos.get("units") or 0.0)
                price = float(pos.get("price") or 0.0)
                market_value = round(units * price, 2)
                parsed_positions.append(
                    {
                        "symbol": symbol,
                        "name": str(inner.get("description") or symbol),
                        "quantity": units,
                        "price": price,
                        "market_value": market_value,
                        "asset_class": str(inner.get("type", {}).get("code") or "equity").lower()
                        if isinstance(inner.get("type"), dict)
                        else "equity",
                        "currency": str(
                            inner.get("currency", {}).get("code") or currency
                            if isinstance(inner.get("currency"), dict)
                            else currency
                        ),
                    }
                )
            holdings_by_account[acct_id] = parsed_positions

        return {"accounts": accounts, "holdings_by_account": holdings_by_account}

    async def place_order_guarded(
        self,
        *,
        user_id: str = "",
        user_secret: str = "",
        account_id: str,
        action: str,
        symbol: str,
        notional_value_cad: float,
    ) -> dict[str, Any]:
        """Submit a market notional order (only called after TOTP + cap verification)."""
        raw_account_id = account_id.removeprefix("snap:")
        body = {
            "account_id": raw_account_id,
            "action": action.upper(),
            "order_type": "Market",
            "time_in_force": "Day",
            "universal_symbol_id": symbol.upper(),
            "notional_value": round(float(notional_value_cad), 2),
        }
        params = None if self.is_personal else {"userId": user_id, "userSecret": user_secret}
        return await self._request(
            "POST",
            "/trade/place",
            params=params,
            body=body,
        )
