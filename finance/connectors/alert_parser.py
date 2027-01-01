"""Deterministic parser for real-time Canadian bank & card email/SMS purchase alerts."""

from __future__ import annotations

import hashlib
import re
from datetime import datetime, timezone
from typing import Any

_AMOUNT_RE = re.compile(
    r"(?:(?:CAD|CA|USD|US|EUR|GBP)?\s*\$\s*([0-9][0-9,]*(?:\.[0-9]{1,2})?)|\b(?:CAD|USD|EUR|GBP)\s+([0-9][0-9,]*(?:\.[0-9]{1,2})?))",
    re.IGNORECASE,
)
_MERCHANT_RE = re.compile(
    r"\b(?:at|to|from|merchant[:\s]+)\s+([A-Za-z0-9&'.,*#/\- ]{2,55}?)(?=\s+(?:on|using|with|for|was|has|card|ending|account)\b|[.\n,]|$)",
    re.IGNORECASE,
)
_INCOME_HINTS = (
    "deposit",
    "e-transfer received",
    "interac e-transfer from",
    "direct deposit",
    "received $",
    "payroll",
    "refund",
    "credited",
    "dividend",
)


_CREDIT_SCORE_RE = re.compile(
    r"(?:credit\s+score|transunion|equifax|borrowell|clearscore|creditview).{0,60}?\b([3-8][0-9]{2}|900)\b",
    re.IGNORECASE | re.DOTALL,
)


def parse_credit_score_alert(text: str, subject: str = "") -> dict[str, Any] | None:
    """Extract a Canadian credit score update (300-900) from Borrowell, ClearScore, CreditView, or Credit Karma."""
    combined = f"{subject}\n{text}".strip()
    if not combined:
        return None
    lower = combined.lower()
    if not any(
        k in lower
        for k in (
            "credit score",
            "creditkarma",
            "credit karma",
            "borrowell",
            "clearscore",
            "creditview",
            "transunion",
            "equifax",
        )
    ):
        return None
    match = _CREDIT_SCORE_RE.search(combined)
    if not match:
        return None
    score = int(match.group(1))
    if not (300 <= score <= 900):
        return None
    if "equifax" in lower or "borrowell" in lower:
        bureau = "Equifax"
    elif "transunion" in lower or "clearscore" in lower or "creditview" in lower:
        bureau = "TransUnion"
    else:
        bureau = "Credit Karma"
    return {
        "score": score,
        "bureau": bureau,
        "note": (subject or "Score alert email").strip()[:120],
    }


def parse_alert_text(text: str, subject: str = "") -> dict[str, Any] | None:
    """Extract normalized amount, merchant, and direction from a bank alert email/SMS."""
    combined = f"{subject}\n{text}".strip()
    if not combined:
        return None

    amount_match = _AMOUNT_RE.search(combined)
    if not amount_match:
        return None
    raw_num = amount_match.group(1) or amount_match.group(2)
    try:
        magnitude = float(raw_num.replace(",", ""))
    except ValueError:
        return None
    if magnitude <= 0:
        return None

    lower = combined.lower()
    is_income = any(hint in lower for hint in _INCOME_HINTS)
    amount = round(magnitude if is_income else -magnitude, 2)

    merchant_match = _MERCHANT_RE.search(combined)
    if merchant_match:
        merchant = re.sub(r"\s{2,}", " ", merchant_match.group(1)).strip(" .,-:")
    else:
        merchant = "Bank Alert Deposit" if is_income else "Card Purchase"

    now_iso = datetime.now(timezone.utc).isoformat()
    tx_hash = hashlib.sha256(f"{now_iso[:16]}|{amount:.2f}|{merchant.lower()}".encode("utf-8")).hexdigest()[:16]
    return {
        "tx_id": f"alert:{tx_hash}",
        "account_id": "alert:live",
        "provider": "email_alert",
        "posted_at": now_iso,
        "merchant": merchant[:120],
        "amount": amount,
        "source": "email_alert",
        "raw_note": combined[:300],
    }
