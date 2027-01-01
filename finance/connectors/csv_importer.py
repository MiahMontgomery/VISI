"""CSV statement importer supporting standard Canadian bank & card exports."""

from __future__ import annotations

import csv
import hashlib
import io
from datetime import datetime, timezone
from typing import Any


def _parse_float(raw: str) -> float | None:
    cleaned = (raw or "").strip().replace("$", "").replace(",", "").replace(" ", "")
    if not cleaned:
        return None
    if cleaned.startswith("(") and cleaned.endswith(")"):
        cleaned = "-" + cleaned[1:-1]
    try:
        return float(cleaned)
    except ValueError:
        return None


def _parse_date_iso(raw: str) -> str:
    text = (raw or "").strip()
    for fmt in ("%Y-%m-%d", "%m/%d/%Y", "%d/%m/%Y", "%Y/%m/%d", "%b %d, %Y", "%Y-%m-%d %H:%M:%S"):
        try:
            dt = datetime.strptime(text, fmt).replace(tzinfo=timezone.utc)
            return dt.isoformat()
        except ValueError:
            continue
    return datetime.now(timezone.utc).isoformat()


def _pick(row: dict[str, str], keys: tuple[str, ...]) -> str:
    lower_map = {k.strip().lower(): v for k, v in row.items() if k is not None}
    for key in keys:
        if key in lower_map and str(lower_map[key]).strip():
            return str(lower_map[key]).strip()
    return ""


def parse_transactions_csv(
    raw_bytes: bytes,
    *,
    default_account_id: str = "csv:manual",
) -> list[dict[str, Any]]:
    """Parse bank/card CSV rows into normalized VISI finance transaction dicts."""
    text = raw_bytes.decode("utf-8-sig", errors="replace")
    reader = csv.DictReader(io.StringIO(text))
    parsed: list[dict[str, Any]] = []
    for idx, row in enumerate(reader):
        merchant = _pick(
            row,
            ("description", "merchant", "payee", "name", "memo", "transaction description"),
        )
        date_raw = _pick(row, ("date", "posted date", "transaction date", "posted"))
        if not merchant and not date_raw:
            continue

        amount_raw = _pick(row, ("amount", "cad$", "amount (cad)"))
        debit_raw = _pick(row, ("debit", "withdrawal", "outflow", "charge"))
        credit_raw = _pick(row, ("credit", "deposit", "inflow"))

        amount: float | None = None
        if amount_raw:
            amount = _parse_float(amount_raw)
        elif debit_raw or credit_raw:
            debit = abs(_parse_float(debit_raw) or 0.0)
            credit = abs(_parse_float(credit_raw) or 0.0)
            amount = credit - debit

        if amount is None or abs(amount) < 0.005:
            continue

        acct_label = _pick(row, ("account", "account name", "account type")) or default_account_id
        posted_iso = _parse_date_iso(date_raw)
        sig_input = f"{acct_label}|{posted_iso[:10]}|{merchant.lower()}|{amount:.2f}|{idx}"
        tx_id = "csv:" + hashlib.sha256(sig_input.encode("utf-8")).hexdigest()[:16]

        parsed.append(
            {
                "tx_id": tx_id,
                "account_id": acct_label if acct_label.startswith("csv:") else f"csv:{acct_label[:40]}",
                "provider": "csv",
                "posted_at": posted_iso,
                "merchant": (merchant or "Imported Transaction")[:120],
                "amount": round(float(amount), 2),
                "source": "csv",
                "raw_note": f"CSV import row {idx + 1}",
            }
        )
    return parsed
