"""Deterministic Python financial auditor, budget tracker, tax ledger, and chat commands."""

from __future__ import annotations

import hashlib
import math
import re
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Sequence
from zoneinfo import ZoneInfo

from finance.storage import FinanceStore

_FEE_KEYWORDS: tuple[str, ...] = (
    "bmo fee",
    "monthly plan fee",
    "service charge",
    "nsf fee",
    "overdraft fee",
    "atm fee",
    "account fee",
    "maintenance fee",
    "interest charge",
)

_ESSENTIAL_CATEGORIES = {"bills", "groceries", "transport", "subscriptions", "debts"}

_CATEGORY_KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "groceries",
        (
            "loblaws", "no frills", "nofrills", "metro", "sobeys", "freshco",
            "food basics", "costco", "walmart", "farm boy", "longo", "longos",
            "grocery", "supermarket", "whole foods", "t&t", "save-on",
            "dollarama", "bulk barn", "cookunity", "cook unity", "hellofresh",
            "goodfood", "instacart",
        ),
    ),
    (
        "debts",
        (
            "consumer proposal", "trustee", "lit ", "mnp", "hoyes", "farber",
            "bdo debt", "sands & associates", "bromwich", "grant thornton",
            "loan payment", "debt payment", "debt consolidation",
        ),
    ),
    (
        "dining",
        (
            "uber eats", "ubereats", "doordash", "skip the dishes", "skipthedishes",
            "tim hortons", "tims", "starbucks", "mcdonald", "restaurant", "cafe", "coffee",
            "swiss chalet", "sushi", "pizza", "pizza pizza", "burger", "bar",
            "chipotle", "subway", "dinner", "lunch", "brunch", "a&w", "popeyes",
            "wendy", "harvey", "osmow", "mary brown", "lcbo", "beer store", "bistro",
        ),
    ),
    (
        "transport",
        (
            "uber", "lyft", "presto", "ttc", "go transit", "petro-canada", "esso",
            "shell", "chevron", "gas", "parking", "green p", "via rail", "air canada",
            "transit", "fuel", "supercharger", "tesla", "chargepoint", "flo ",
            "electrify canada", "ivy charging", "shell recharge", "ev charging",
            "car payment", "auto loan", "auto finance", "car insurance", "auto insurance",
        ),
    ),
    (
        "subscriptions",
        (
            "netflix", "spotify", "apple.com/bill", "icloud", "disney+", "crave",
            "amazon prime", "youtube premium", "openai", "patreon", "subscription",
            "adobe", "google storage", "microsoft 365", "gym", "goodlife",
            "fit4less", "planet fitness", "kobo",
        ),
    ),
    (
        "bills",
        (
            "rogers", "bell", "telus", "fido", "koodo", "virgin plus", "freedom",
            "hydro", "enbridge", "rent", "lease", "insurance", "phone bill",
            "internet", "utility", "tuition", "clinic", "pharmacy", "shoppers",
            "shoppers drug mart", "rexall", "bmo fee", "monthly plan fee",
            "service charge", "nsf fee", "overdraft fee", "interac e-transfer",
            "wealthsimple", "questrade",
        ),
    ),
    (
        "entertainment",
        (
            "cineplex", "steam", "playstation", "nintendo", "xbox", "ticketmaster",
            "concert", "movie", "bowling", "arcade", "club", "game", "indigo",
            "chapters",
        ),
    ),
    (
        "shopping",
        (
            "amazon", "amzn", "best buy", "ikea", "apple store", "sephora",
            "zara", "h&m", "uniqlo", "lululemon", "aritzia", "nike", "winners",
            "home depot", "canadian tire", "etsy", "shopify",
        ),
    ),
)

_AMOUNT_PARSE_RE = re.compile(r"^\$?([0-9][0-9,]*(?:\.[0-9]{1,2})?)$")


def _ceil_10(value: float) -> float:
    return float(max(0, math.ceil(value / 10.0) * 10))


def categorize_merchant(
    merchant: str,
    explicit_category: str = "",
    custom_rules: Sequence[dict[str, Any]] | None = None,
) -> str:
    explicit = (explicit_category or "").strip().lower()
    if explicit:
        return explicit
    lower = (merchant or "").lower()
    for rule in custom_rules or ():
        pattern = str(rule.get("pattern") or "").strip().lower()
        cat = str(rule.get("category") or "").strip().lower()
        if pattern and cat and pattern in lower:
            return cat
    for category, keywords in _CATEGORY_KEYWORDS:
        if any(kw in lower for kw in keywords):
            return category
    return "other"


def _fmt_cad(amount: float) -> str:
    sign = "-" if amount < 0 else ""
    return f"{sign}${abs(float(amount)):,.2f}"


class FinanceAuditor:
    """Computes exact budgets, alerts, tax reserves, bank-hours reminders, and proposals."""

    def __init__(self, store: FinanceStore, timezone_name: str = "America/Toronto") -> None:
        self.store = store
        self.timezone_name = timezone_name
        try:
            self.tz = ZoneInfo(timezone_name)
        except Exception:
            self.tz = ZoneInfo("UTC")

    def _current_month_prefix(self) -> str:
        return datetime.now(self.tz).strftime("%Y-%m")

    def get_tax_rate(self) -> float:
        try:
            val = float(self.store.get_setting("tax_rate", "0.25"))
        except ValueError:
            val = 0.25
        return max(0.0, min(0.75, val))

    def get_large_purchase_threshold(self) -> float:
        try:
            return max(1.0, float(self.store.get_setting("large_purchase_alert_cad", "150.0")))
        except ValueError:
            return 150.0

    def get_budget_status(self, year_month: str | None = None) -> list[dict[str, Any]]:
        month = year_month or self._current_month_prefix()
        spent_map = self.store.month_spend_by_category(month)
        budgets = self.store.list_budgets()
        seen: set[str] = set()
        results: list[dict[str, Any]] = []
        for b in budgets:
            cat = b["category"]
            seen.add(cat)
            limit = float(b["monthly_limit"])
            spent = float(spent_map.get(cat, 0.0))
            pct = round((spent / limit) * 100.0, 1) if limit > 0 else 0.0
            thresh_pct = float(b["alert_threshold_pct"]) * 100.0
            state = "over" if (limit > 0 and spent >= limit) else ("warn" if (limit > 0 and pct >= thresh_pct) else "ok")
            results.append(
                {
                    "category": cat,
                    "monthly_limit": round(limit, 2),
                    "spent": round(spent, 2),
                    "remaining": round(limit - spent, 2),
                    "pct_used": pct,
                    "alert_threshold_pct": float(b["alert_threshold_pct"]),
                    "state": state,
                }
            )
        for cat, spent in sorted(spent_map.items()):
            if cat not in seen:
                results.append(
                    {
                        "category": cat,
                        "monthly_limit": 0.0,
                        "spent": round(float(spent), 2),
                        "remaining": round(-float(spent), 2),
                        "pct_used": 0.0,
                        "alert_threshold_pct": 0.8,
                        "state": "unbudgeted",
                    }
                )
        return results

    def record_transaction(
        self,
        *,
        merchant: str,
        amount: float,
        account_id: str = "manual",
        provider: str = "manual",
        source: str = "manual",
        category: str = "",
        posted_at: str | None = None,
        is_cash: bool = False,
        tx_id: str | None = None,
        raw_note: str = "",
        emit_purchase_alert: bool = True,
    ) -> dict[str, Any]:
        """Insert a transaction if new and execute deterministic purchase/earning audits."""
        amt = round(float(amount), 2)
        if abs(amt) < 0.005:
            return {"inserted": False, "alerts": []}

        ts = posted_at or datetime.now(timezone.utc).isoformat()
        custom_rules = self.store.list_merchant_rules()
        cat = (
            categorize_merchant(merchant, explicit_category=category, custom_rules=custom_rules)
            if amt < 0
            else "income"
        )
        resolved_tx_id = tx_id or (
            "tx:"
            + hashlib.sha256(
                f"{account_id}|{ts}|{merchant.lower()}|{amt:.2f}|{uuid.uuid4().hex[:8]}".encode("utf-8")
            ).hexdigest()[:16]
        )

        tx = {
            "tx_id": resolved_tx_id,
            "account_id": account_id,
            "provider": provider,
            "posted_at": ts,
            "merchant": merchant.strip()[:120] or ("Earning" if amt > 0 else "Purchase"),
            "amount": amt,
            "category": cat,
            "source": source,
            "is_cash": is_cash,
            "audited": True,
            "alert_sent": False,
            "raw_note": raw_note,
        }
        if source in {"simplefin", "csv", "wise"} and self.store.reconcile_posted_with_email_alert(tx):
            return {"inserted": False, "reconciled": True, "tx": tx, "alerts": []}

        inserted = self.store.insert_transaction_if_new(tx)
        if not inserted:
            return {"inserted": False, "tx": tx, "alerts": []}

        alerts: list[dict[str, Any]] = []
        if amt < 0 and emit_purchase_alert:
            spend_amt = abs(amt)
            month_prefix = ts[:7]
            budget_rows = {b["category"]: b for b in self.get_budget_status(month_prefix)}
            b_info = budget_rows.get(cat)

            # Check duplicate charge within 48h
            since_dt = datetime.now(timezone.utc) - timedelta(hours=48)
            dups = self.store.find_recent_duplicate_transactions(
                tx_id=resolved_tx_id,
                merchant=tx["merchant"],
                amount=amt,
                since_iso=since_dt.isoformat(),
            )

            severity = "info"
            notes: list[str] = []
            if b_info and b_info["monthly_limit"] > 0:
                notes.append(
                    f"{cat.title()}: {_fmt_cad(b_info['spent'])} / {_fmt_cad(b_info['monthly_limit'])} ({b_info['pct_used']:.0f}%)"
                )
                if b_info["state"] == "over":
                    severity = "high"
                    notes.append("Over budget!")
                elif b_info["state"] == "warn":
                    severity = "warn"
                    notes.append("Nearing budget cap")
            else:
                notes.append(f"Category: {cat.title()}")

            if spend_amt >= self.get_large_purchase_threshold():
                severity = "warn" if severity == "info" else severity
                notes.append("Large purchase flagged")

            hist_avg, hist_cnt = self.store.category_historical_average(
                cat, exclude_tx_id=resolved_tx_id
            )
            if hist_cnt >= 3 and hist_avg > 0 and spend_amt >= max(25.0, hist_avg * 2.5):
                severity = "warn" if severity == "info" else severity
                notes.append(f"Unusual spike vs {_fmt_cad(hist_avg)} avg")

            if dups:
                severity = "high"
                notes.append("Possible duplicate charge within 48h")

            msg = f"Purchase audit: {_fmt_cad(spend_amt)} at {tx['merchant']} — {' • '.join(notes)}."
            alerts.append(
                self.store.add_alert(severity=severity, kind="purchase", message=msg, dispatched=False)
            )
        elif amt > 0:
            tax_rate = self.get_tax_rate()
            entry = self.store.add_earning_ledger(
                source_label=tx["merchant"],
                gross_amount=amt,
                is_cash=is_cash,
                deposited=not is_cash,
                tax_rate=tax_rate,
                tx_id=resolved_tx_id,
                recorded_at=ts,
            )
            tax_amt = entry["tax_reserved_amount"]
            if tax_amt > 0:
                self.store.create_proposal(
                    kind="tax_transfer",
                    title=f"Move {_fmt_cad(tax_amt)} to Tax Savings",
                    summary=(
                        f"{tax_rate * 100:.0f}% tax set-aside from {_fmt_cad(amt)} "
                        f"({tx['merchant']}{' — cash, deposit first' if is_cash else ''})."
                    ),
                    amount_cad=tax_amt,
                    action="transfer",
                    metadata={"entry_id": entry["entry_id"], "is_cash": is_cash},
                )
            msg = (
                f"Earning logged: {_fmt_cad(amt)} from {tx['merchant']}"
                f"{' (CASH — undeposited)' if is_cash else ''}. "
                f"Set aside {_fmt_cad(tax_amt)} ({tax_rate * 100:.0f}%) for taxes."
            )
            alerts.append(
                self.store.add_alert(severity="info", kind="earning", message=msg, dispatched=False)
            )

        return {"inserted": True, "tx": tx, "alerts": alerts}

    def record_cash_earning(self, amount: float, source_label: str = "Cash income") -> dict[str, Any]:
        return self.record_transaction(
            merchant=source_label,
            amount=abs(float(amount)),
            account_id="cash:wallet",
            provider="manual",
            source="manual",
            is_cash=True,
        )

    def check_bank_hours_reminder(self, now_dt: datetime | None = None) -> dict[str, Any] | None:
        """Return a reminder when weekday bank closing approaches and cash/tax needs action."""
        local_now = now_dt.astimezone(self.tz) if now_dt else datetime.now(self.tz)
        # Monday=0 .. Friday=4
        if local_now.weekday() >= 5:
            return None

        today_str = local_now.strftime("%Y-%m-%d")
        if self.store.get_setting("last_bank_reminder_date", "") == today_str:
            return None

        try:
            close_hour = int(self.store.get_setting("bank_close_hour", "17"))
        except ValueError:
            close_hour = 17
        try:
            lead_minutes = int(self.store.get_setting("bank_reminder_lead_minutes", "90"))
        except ValueError:
            lead_minutes = 90

        close_dt = local_now.replace(hour=close_hour, minute=0, second=0, microsecond=0)
        window_start = close_dt - timedelta(minutes=lead_minutes)
        if not (window_start <= local_now < close_dt):
            return None

        summary = self.store.get_cash_and_tax_summary()
        parts: list[str] = []
        if summary["undeposited_cash"] > 0:
            parts.append(f"{_fmt_cad(summary['undeposited_cash'])} in undeposited cash")
        if summary["unmoved_tax_reserve"] > 0:
            parts.append(f"{_fmt_cad(summary['unmoved_tax_reserve'])} waiting for your Tax Savings")
        if not parts:
            return None

        mins_left = max(1, int((close_dt - local_now).total_seconds() // 60))
        close_label = close_dt.strftime("%-I:%M %p") if hasattr(close_dt, "strftime") else f"{close_hour}:00"
        msg = (
            f"Bank-hours reminder (~{mins_left} min until {close_label} close): "
            f"you have {' and '.join(parts)}. Reply /deposited all or /taxmoved all once done."
        )
        self.store.set_setting("last_bank_reminder_date", today_str)
        return self.store.add_alert(
            severity="warn",
            kind="bank_reminder",
            message=msg,
            dispatched=False,
        )

    def audit_portfolio_and_draft_proposals(self) -> list[dict[str, Any]]:
        """Compare current holdings against target allocations and draft capped buy proposals."""
        holdings = self.store.list_holdings()
        targets = self.store.list_allocation_targets()
        if not targets:
            return []

        accounts = self.store.list_accounts()
        invest_cash = sum(
            float(a["balance"])
            for a in accounts
            if a["account_type"] in {"cash", "chequing"} and a["balance"] > 0
        )
        holdings_total = sum(float(h["market_value"]) for h in holdings)
        total_value = holdings_total if holdings_total > 0 else invest_cash
        if total_value <= 0:
            return []

        try:
            max_single = max(1.0, float(self.store.get_setting("max_single_order_cad", "250.0")))
        except ValueError:
            max_single = 250.0

        current_by_sym: dict[str, float] = {}
        for h in holdings:
            sym = str(h["symbol"]).upper()
            current_by_sym[sym] = current_by_sym.get(sym, 0.0) + float(h["market_value"])

        existing_pending = {
            (p["kind"], p["symbol"])
            for p in self.store.list_proposals(status="pending")
            if p["kind"] == "invest_order"
        }

        created: list[dict[str, Any]] = []
        for t in targets:
            sym = str(t["symbol"]).upper()
            target_pct = float(t["target_pct"])
            current_val = current_by_sym.get(sym, 0.0)
            target_val = total_value * (target_pct / 100.0)
            deficit = round(target_val - current_val, 2)
            if deficit < 15.0:
                continue
            if ("invest_order", sym) in existing_pending:
                continue
            order_amt = round(min(deficit, max_single), 2)
            curr_pct = (current_val / total_value) * 100.0 if total_value > 0 else 0.0
            prop = self.store.create_proposal(
                kind="invest_order",
                title=f"Buy {_fmt_cad(order_amt)} of {sym}",
                summary=(
                    f"{sym} is at {curr_pct:.1f}% vs {target_pct:.1f}% target "
                    f"(drift {_fmt_cad(deficit)}). Capped at {_fmt_cad(max_single)} single-order limit; "
                    f"requires your approval in /finance."
                ),
                amount_cad=order_amt,
                symbol=sym,
                action="buy",
                metadata={"current_pct": round(curr_pct, 2), "target_pct": target_pct},
            )
            created.append(prop)
        return created

    def recategorize_all_transactions(self) -> int:
        """Re-apply merchant rules and keyword categorization to all outflow transactions."""
        rules = self.store.list_merchant_rules()
        updated = 0
        for tx in self.store.list_transactions(limit=5000):
            if float(tx.get("amount") or 0.0) >= 0:
                continue
            new_cat = categorize_merchant(str(tx.get("merchant") or ""), custom_rules=rules)
            if new_cat != tx.get("category"):
                self.store.update_transaction_category(str(tx["tx_id"]), new_cat)
                updated += 1
        return updated

    def run_full_account_audit(self, days: int = 3650) -> dict[str, Any]:
        """Run a full historical audit (all history by default) with Category -> Merchant breakdown."""
        recategorized = self.recategorize_all_transactions()
        lookback = int(days)
        if lookback <= 0 or lookback >= 3650:
            txs = self.store.list_transactions_since("")
        else:
            since_dt = datetime.now(timezone.utc) - timedelta(days=max(7, lookback))
            txs = self.store.list_transactions_since(since_dt.isoformat())

        parsed_dates: list[datetime] = []
        total_income = 0.0
        total_spend = 0.0
        fees_total = 0.0
        cat_totals: dict[str, float] = {}
        cat_counts: dict[str, int] = {}
        cat_merchants: dict[str, dict[str, dict[str, Any]]] = {}
        merchant_stats: dict[str, dict[str, Any]] = {}
        merchant_outflows: dict[str, list[tuple[datetime, float]]] = {}

        for tx in txs:
            amt = float(tx.get("amount") or 0.0)
            merchant = str(tx.get("merchant") or "Unknown").strip()
            merchant_key = merchant.lower()
            raw_posted = str(tx.get("posted_at") or "")
            try:
                dt = datetime.fromisoformat(raw_posted.replace("Z", "+00:00"))
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
            except ValueError:
                dt = datetime.now(timezone.utc)
            parsed_dates.append(dt)

            if amt > 0:
                total_income += amt
                continue

            spend = abs(amt)
            total_spend += spend
            cat = str(tx.get("category") or "other").lower()
            cat_totals[cat] = cat_totals.get(cat, 0.0) + spend
            cat_counts[cat] = cat_counts.get(cat, 0) + 1

            cm_map = cat_merchants.setdefault(cat, {})
            cm_entry = cm_map.setdefault(
                merchant_key, {"merchant": merchant, "total_spend": 0.0, "tx_count": 0}
            )
            cm_entry["total_spend"] += spend
            cm_entry["tx_count"] += 1

            m_entry = merchant_stats.setdefault(
                merchant_key, {"merchant": merchant, "total_spend": 0.0, "tx_count": 0}
            )
            m_entry["total_spend"] += spend
            m_entry["tx_count"] += 1
            merchant_outflows.setdefault(merchant_key, []).append((dt, spend))

            if any(kw in merchant_key for kw in _FEE_KEYWORDS):
                fees_total += spend

        if len(parsed_dates) >= 2:
            span_days = max(1, (max(parsed_dates) - min(parsed_dates)).days)
            months_span = max(1.0, span_days / 30.0)
        else:
            months_span = 1.0

        avg_monthly_income = round(total_income / months_span, 2)
        avg_monthly_spend = round(total_spend / months_span, 2)
        savings_rate_pct = (
            round(((avg_monthly_income - avg_monthly_spend) / avg_monthly_income) * 100.0, 1)
            if avg_monthly_income > 0
            else 0.0
        )

        category_breakdown = sorted(
            [
                {
                    "category": cat,
                    "total_spend": round(total, 2),
                    "avg_monthly_spend": round(total / months_span, 2),
                    "tx_count": cat_counts.get(cat, 0),
                    "share_pct": round((total / total_spend) * 100.0, 1) if total_spend > 0 else 0.0,
                    "merchants": sorted(
                        [
                            {
                                "merchant": cm["merchant"],
                                "total_spend": round(cm["total_spend"], 2),
                                "avg_monthly_spend": round(cm["total_spend"] / months_span, 2),
                                "tx_count": cm["tx_count"],
                                "share_of_category_pct": round((cm["total_spend"] / total) * 100.0, 1)
                                if total > 0
                                else 0.0,
                            }
                            for cm in cat_merchants.get(cat, {}).values()
                        ],
                        key=lambda x: x["total_spend"],
                        reverse=True,
                    )[:15],
                }
                for cat, total in cat_totals.items()
            ],
            key=lambda x: x["total_spend"],
            reverse=True,
        )

        top_merchants = sorted(
            [
                {
                    "merchant": entry["merchant"],
                    "total_spend": round(entry["total_spend"], 2),
                    "tx_count": entry["tx_count"],
                }
                for entry in merchant_stats.values()
            ],
            key=lambda x: x["total_spend"],
            reverse=True,
        )[:8]

        recurring_charges: list[dict[str, Any]] = []
        for merchant_key, items in merchant_outflows.items():
            if len(items) < 2:
                continue
            items_sorted = sorted(items, key=lambda x: x[0])
            amounts = [x[1] for x in items_sorted]
            avg_amt = sum(amounts) / len(amounts)
            if avg_amt <= 0:
                continue
            similar = all(abs(a - avg_amt) / avg_amt <= 0.15 for a in amounts)
            if not similar:
                continue
            distinct_months = {(d.year, d.month) for d, _ in items_sorted}
            monthly_spacing = any(
                25 <= (items_sorted[i + 1][0] - items_sorted[i][0]).days <= 35
                for i in range(len(items_sorted) - 1)
            )
            if len(distinct_months) >= 2 or monthly_spacing:
                recurring_charges.append(
                    {
                        "merchant": merchant_stats[merchant_key]["merchant"],
                        "avg_amount": round(avg_amt, 2),
                        "occurrences": len(items_sorted),
                        "estimated_monthly": round(avg_amt, 2),
                    }
                )
        recurring_charges.sort(key=lambda x: x["estimated_monthly"], reverse=True)
        recurring_monthly_total = round(sum(r["estimated_monthly"] for r in recurring_charges), 2)

        current_budgets = {b["category"]: float(b["monthly_limit"]) for b in self.store.list_budgets()}
        recommended_budgets: list[dict[str, Any]] = []
        for row in category_breakdown:
            cat = row["category"]
            avg_m = float(row["avg_monthly_spend"])
            if cat in _ESSENTIAL_CATEGORIES:
                rec = _ceil_10(avg_m * 1.10)
                rationale = "Essential (+10% buffer)"
            else:
                rec = max(50.0, _ceil_10(avg_m * 0.85))
                rationale = "Discretionary (-15% trim target)"
            recommended_budgets.append(
                {
                    "category": cat,
                    "current_limit": round(current_budgets.get(cat, 0.0), 2),
                    "avg_monthly_spend": avg_m,
                    "recommended_limit": rec,
                    "rationale": rationale,
                }
            )

        return {
            "days_analyzed": lookback,
            "months_span": round(months_span, 2),
            "tx_count": len(txs),
            "recategorized_count": recategorized,
            "total_income": round(total_income, 2),
            "avg_monthly_income": avg_monthly_income,
            "total_spend": round(total_spend, 2),
            "avg_monthly_spend": avg_monthly_spend,
            "savings_rate_pct": savings_rate_pct,
            "fees_total": round(fees_total, 2),
            "category_breakdown": category_breakdown,
            "top_merchants": top_merchants,
            "recurring_charges": recurring_charges,
            "recurring_monthly_total": recurring_monthly_total,
            "recommended_budgets": recommended_budgets,
        }

    def apply_recommended_budgets(self, days: int = 3650) -> dict[str, Any]:
        """Compute historical audit and write all recommended monthly budgets into the store."""
        audit = self.run_full_account_audit(days=days)
        applied: list[dict[str, Any]] = []
        for rec in audit["recommended_budgets"]:
            saved = self.store.upsert_budget(
                category=rec["category"],
                monthly_limit=rec["recommended_limit"],
            )
            applied.append(saved)
        return {"audit": audit, "applied_budgets": applied}

    def get_credit_summary(self) -> dict[str, Any]:
        scores = self.store.list_credit_scores(limit=2)
        latest = scores[0] if scores else None
        prev = scores[1] if len(scores) >= 2 else None
        delta = (int(latest["score"]) - int(prev["score"])) if (latest and prev) else None

        accounts = self.store.list_accounts()
        credit_balance = round(
            sum(abs(float(a["balance"])) for a in accounts if a["account_type"] == "credit" and float(a["balance"]) != 0),
            2,
        )
        try:
            limit_cad = max(0.0, float(self.store.get_setting("total_credit_limit_cad", "0.0")))
        except ValueError:
            limit_cad = 0.0
        util_pct = round((credit_balance / limit_cad) * 100.0, 1) if limit_cad > 0 else None
        util_state = (
            "high"
            if (util_pct is not None and util_pct >= 50.0)
            else ("warn" if (util_pct is not None and util_pct >= 30.0) else "ok")
        )
        return {
            "latest_score": int(latest["score"]) if latest else None,
            "previous_score": int(prev["score"]) if prev else None,
            "delta": delta,
            "bureau": str(latest["bureau"]) if latest else "",
            "latest_at": str(latest["recorded_at"]) if latest else "",
            "credit_balance": credit_balance,
            "total_credit_limit_cad": round(limit_cad, 2),
            "utilization_pct": util_pct,
            "utilization_state": util_state,
        }

    def build_dashboard_snapshot(self) -> dict[str, Any]:
        accounts = self.store.list_accounts()
        net_worth = round(sum(float(a["balance"]) for a in accounts), 2)
        cash_total = round(
            sum(
                float(a["balance"])
                for a in accounts
                if a["account_type"] in {"chequing", "savings", "cash", "tax_reserve"}
            ),
            2,
        )
        investments_accounts_total = round(
            sum(float(a["balance"]) for a in accounts if a["account_type"] == "investment"), 2
        )
        holdings = self.store.list_holdings()
        holdings_total = round(sum(float(h["market_value"]) for h in holdings), 2)
        investments_total = max(investments_accounts_total, holdings_total)
        debt_total = round(
            sum(float(a["balance"]) for a in accounts if a["account_type"] == "credit" and a["balance"] < 0),
            2,
        )
        cash_tax = self.store.get_cash_and_tax_summary()
        budgets = self.get_budget_status()
        mtd_spend = round(sum(b["spent"] for b in budgets), 2)
        settings_map = self.store.get_settings_map()

        return {
            "summary": {
                "net_worth": net_worth,
                "cash_total": cash_total,
                "investments_total": investments_total,
                "debt_total": debt_total,
                "mtd_spend": mtd_spend,
                "undeposited_cash": cash_tax["undeposited_cash"],
                "unmoved_tax_reserve": cash_tax["unmoved_tax_reserve"],
                "total_earnings": cash_tax["total_earnings"],
                "tax_rate": self.get_tax_rate(),
                "month": self._current_month_prefix(),
                "timezone": self.timezone_name,
            },
            "accounts": accounts,
            "budgets": budgets,
            "transactions": self.store.list_transactions(limit=60),
            "earnings": self.store.list_earnings_ledger(limit=30),
            "holdings": holdings,
            "allocation_targets": self.store.list_allocation_targets(),
            "proposals": self.store.list_proposals(),
            "alerts": self.store.list_alerts(limit=30),
            "connectors": self.store.list_connector_statuses(),
            "merchant_rules": self.store.list_merchant_rules(),
            "credit_scores": self.store.list_credit_scores(limit=24),
            "credit_summary": self.get_credit_summary(),
            "settings": {
                "tax_rate": self.get_tax_rate(),
                "large_purchase_alert_cad": self.get_large_purchase_threshold(),
                "bank_close_hour": int(settings_map.get("bank_close_hour", "17")),
                "bank_reminder_lead_minutes": int(settings_map.get("bank_reminder_lead_minutes", "90")),
                "trade_execution_enabled": settings_map.get("trade_execution_enabled", "false").lower() == "true",
                "max_single_order_cad": float(settings_map.get("max_single_order_cad", "250.0")),
                "max_daily_order_cad": float(settings_map.get("max_daily_order_cad", "500.0")),
                "notify_only_notable": settings_map.get("notify_only_notable", "true").lower() == "true",
                "total_credit_limit_cad": float(settings_map.get("total_credit_limit_cad", "0.0")),
            },
        }

    def render_prompt_context(self) -> str:
        """Sanitized live numeric snapshot injected into finance-enabled persona prompts."""
        snap = self.build_dashboard_snapshot()
        s = snap["summary"]
        budget_lines = [
            f"- {b['category']}: {_fmt_cad(b['spent'])} / {_fmt_cad(b['monthly_limit'])} ({b['state']})"
            for b in snap["budgets"][:8]
            if b["monthly_limit"] > 0 or b["spent"] > 0
        ]
        recent_tx = [
            f"- {t['posted_at'][:10]} {t['merchant']}: {_fmt_cad(t['amount'])} ({t['category']})"
            for t in snap["transactions"][:6]
        ]
        pending = [
            f"- {p['title']} [{p['kind']}]"
            for p in snap["proposals"]
            if p["status"] == "pending"
        ][:5]

        lines = [
            f"[LIVE FINANCE SNAPSHOT — {s['month']} ({s['timezone']}), exact verified CAD numbers]",
            f"Net worth: {_fmt_cad(s['net_worth'])} | Cash: {_fmt_cad(s['cash_total'])} | Investments: {_fmt_cad(s['investments_total'])}",
            f"Month-to-date spend: {_fmt_cad(s['mtd_spend'])} | Earnings logged: {_fmt_cad(s['total_earnings'])}",
            f"Undeposited cash: {_fmt_cad(s['undeposited_cash'])} | Unmoved tax reserve ({s['tax_rate']*100:.0f}%): {_fmt_cad(s['unmoved_tax_reserve'])}",
        ]
        if budget_lines:
            lines.append("Budgets:\n" + "\n".join(budget_lines))
        audit = self.run_full_account_audit(days=3650)
        if audit["category_breakdown"]:
            bd_lines = []
            for c in audit["category_breakdown"][:8]:
                m_top = ", ".join(
                    f"{m['merchant']} {_fmt_cad(m['total_spend'])}"
                    for m in c.get("merchants", [])[:3]
                )
                bd_lines.append(
                    f"- {c['category']}: {_fmt_cad(c['avg_monthly_spend'])}/mo"
                    + (f" ({m_top})" if m_top else "")
                )
            lines.append("Category -> Top Merchants:\n" + "\n".join(bd_lines))
        if recent_tx:
            lines.append("Recent transactions:\n" + "\n".join(recent_tx))
        if pending:
            lines.append("Pending proposals awaiting approval in /finance:\n" + "\n".join(pending))
        cs = snap.get("credit_summary") or {}
        if cs.get("latest_score") is not None:
            u_str = f" | Utilization: {cs['utilization_pct']:.1f}%" if cs.get("utilization_pct") is not None else ""
            lines.append(f"Credit score ({cs.get('bureau')}): {cs['latest_score']}{u_str}")
        lines.append("Never invent dollar amounts or account numbers; cite only verified figures above.")
        return "\n".join(lines)

    def handle_chat_command(self, text: str) -> str | None:
        """Execute deterministic iMessage finance commands; return None for normal conversation."""
        raw = (text or "").strip()
        if not raw.startswith("/"):
            return None
        parts = raw.split()
        cmd = parts[0].lower()

        if cmd == "/finance-help":
            return (
                "Finance commands:\n"
                "/spent <amt> <merchant> [category]\n"
                "/earned <amt> [cash|bank] [note]\n"
                "/deposited [amt|all]\n"
                "/taxmoved [amt|all]\n"
                "/budget [category] [monthly_limit]\n"
                "/audit\n"
                "/fullaudit\n"
                "/breakdown [category]\n"
                "/autobudget\n"
                "/recat <kw1,kw2> <category>\n"
                "/credit [score] [note]\n"
                "/portfolio"
            )

        if cmd == "/breakdown":
            audit = self.run_full_account_audit(days=3650)
            if audit["tx_count"] == 0:
                return "No transactions synced yet — connect BMO or upload a CSV in /finance."
            if len(parts) >= 2:
                target_cat = parts[1].strip().lower()
                matched = next(
                    (c for c in audit["category_breakdown"] if c["category"] == target_cat),
                    None,
                )
                if matched is None:
                    avail = ", ".join(c["category"] for c in audit["category_breakdown"])
                    return f"No spending found under '{target_cat}'. Categories: {avail or 'none'}."
                m_lines = [
                    f"- {m['merchant']}: {_fmt_cad(m['total_spend'])} ({_fmt_cad(m['avg_monthly_spend'])}/mo, {m['tx_count']} tx)"
                    for m in matched.get("merchants", [])[:12]
                ]
                return (
                    f"{target_cat.title()} Breakdown ({_fmt_cad(matched['total_spend'])} total, "
                    f"{_fmt_cad(matched['avg_monthly_spend'])}/mo):\n" + "\n".join(m_lines)
                )
            lines = []
            for c in audit["category_breakdown"][:10]:
                top_m = ", ".join(
                    f"{m['merchant']} {_fmt_cad(m['total_spend'])}"
                    for m in c.get("merchants", [])[:3]
                )
                lines.append(
                    f"{c['category'].title()}: {_fmt_cad(c['avg_monthly_spend'])}/mo"
                    + (f" — {top_m}" if top_m else "")
                )
            return "Spending Breakdown (by Category):\n" + "\n".join(lines)

        if cmd == "/credit":
            if len(parts) == 1:
                cs = self.get_credit_summary()
                if cs["latest_score"] is None:
                    return "No credit score logged yet. Reply `/credit 750` (or log it in /finance)."
                delta_str = ""
                if cs["delta"] is not None:
                    delta_str = f" ({'+' if cs['delta'] >= 0 else ''}{cs['delta']} vs last)"
                util_str = (
                    f"\nUtilization: {cs['utilization_pct']:.1f}% ({_fmt_cad(cs['credit_balance'])} / {_fmt_cad(cs['total_credit_limit_cad'])})"
                    if cs["utilization_pct"] is not None
                    else ""
                )
                return f"Credit Score ({cs['bureau']}): {cs['latest_score']}{delta_str}{util_str}"
            if not parts[1].isdigit():
                return "Usage: /credit <300-900> [note]"
            note = " ".join(parts[2:]).strip()
            try:
                entry = self.store.add_credit_score(score=int(parts[1]), note=note)
            except ValueError as exc:
                return str(exc)
            cs = self.get_credit_summary()
            delta_str = (
                f" ({'+' if cs['delta'] >= 0 else ''}{cs['delta']} vs last)"
                if cs["delta"] is not None
                else ""
            )
            return f"Logged credit score: {entry['score']}{delta_str}."

        if cmd == "/fullaudit":
            audit = self.run_full_account_audit(days=3650)
            if audit["tx_count"] == 0:
                return "No transactions synced yet — connect BMO (SimpleFIN), forward alerts, or upload a CSV in /finance."
            cats = ", ".join(
                f"{c['category']} {_fmt_cad(c['avg_monthly_spend'])}/mo"
                for c in audit["category_breakdown"][:4]
            )
            merchants = ", ".join(
                f"{m['merchant']} ({_fmt_cad(m['total_spend'])})"
                for m in audit["top_merchants"][:3]
            )
            return (
                f"Full Audit ({audit['tx_count']} tx / ~{audit['months_span']:.1f} mo):\n"
                f"Avg Income: {_fmt_cad(audit['avg_monthly_income'])}/mo\n"
                f"Avg Spend: {_fmt_cad(audit['avg_monthly_spend'])}/mo\n"
                f"Savings Rate: {audit['savings_rate_pct']:.1f}%\n"
                f"Recurring: {_fmt_cad(audit['recurring_monthly_total'])}/mo ({len(audit['recurring_charges'])} found)\n"
                f"Fees Detected: {_fmt_cad(audit['fees_total'])}\n"
                f"Top Categories: {cats}\n"
                f"Top Merchants: {merchants}\n"
                "Reply /breakdown <category> for merchant detail or /autobudget to apply budgets."
            )

        if cmd == "/autobudget":
            res = self.apply_recommended_budgets(days=3650)
            applied = res["applied_budgets"]
            if not applied:
                return "No spending history found yet to build budgets from — upload a CSV or sync BMO first."
            summary_lines = [
                f"{b['category'].title()}: {_fmt_cad(b['monthly_limit'])}/mo"
                for b in applied
            ]
            return "Auto-built monthly budgets from your history:\n" + "\n".join(summary_lines)

        if cmd == "/recat":
            if len(parts) < 3:
                return "Usage: /recat <keyword1,keyword2> <category>"
            category = parts[-1].lower()
            raw_keywords = " ".join(parts[1:-1]).strip().lower()
            patterns = [p.strip() for p in raw_keywords.split(",") if p.strip()]
            if not patterns:
                return "Usage: /recat <keyword1,keyword2> <category>"
            for pat in patterns:
                self.store.upsert_merchant_rule(pattern=pat, category=category)
            updated = self.recategorize_all_transactions()
            return (
                f"Saved {len(patterns)} rule(s) -> {category}: {', '.join(patterns)}. "
                f"Re-categorized {updated} transaction(s)."
            )

        if cmd == "/spent":
            if len(parts) < 3:
                return "Usage: /spent <amount> <merchant> [category]"
            m = _AMOUNT_PARSE_RE.match(parts[1])
            if not m:
                return "Couldn't read that amount. Example: /spent 14.50 Tim Hortons dining"
            amt = float(m.group(1).replace(",", ""))
            known_cats = {b["category"] for b in self.store.list_budgets()} | {"income"}
            if len(parts) >= 4 and parts[-1].lower() in known_cats:
                category = parts[-1].lower()
                merchant = " ".join(parts[2:-1])
            else:
                category = ""
                merchant = " ".join(parts[2:])
            res = self.record_transaction(merchant=merchant, amount=-amt, category=category)
            return res["alerts"][0]["message"] if res["alerts"] else f"Logged {_fmt_cad(amt)} at {merchant}."

        if cmd == "/earned":
            if len(parts) < 2:
                return "Usage: /earned <amount> [cash|bank] [note]"
            m = _AMOUNT_PARSE_RE.match(parts[1])
            if not m:
                return "Couldn't read that amount. Example: /earned 400 cash client shift"
            amt = float(m.group(1).replace(",", ""))
            is_cash = False
            note_start = 2
            if len(parts) >= 3 and parts[2].lower() in {"cash", "bank", "deposit"}:
                is_cash = parts[2].lower() == "cash"
                note_start = 3
            note = " ".join(parts[note_start:]).strip() or ("Cash income" if is_cash else "Income")
            res = self.record_transaction(merchant=note, amount=amt, is_cash=is_cash)
            return res["alerts"][0]["message"] if res["alerts"] else f"Logged {_fmt_cad(amt)} earned."

        if cmd == "/deposited":
            arg = parts[1].lower() if len(parts) >= 2 else "all"
            if arg == "all":
                res = self.store.mark_cash_deposited(None)
            else:
                m = _AMOUNT_PARSE_RE.match(arg)
                if not m:
                    return "Usage: /deposited [amount|all]"
                res = self.store.mark_cash_deposited(float(m.group(1).replace(",", "")))
            summary = self.store.get_cash_and_tax_summary()
            return (
                f"Marked {_fmt_cad(res['amount_marked'])} deposited ({res['entries_marked']} entries). "
                f"Undeposited cash left: {_fmt_cad(summary['undeposited_cash'])}."
            )

        if cmd == "/taxmoved":
            arg = parts[1].lower() if len(parts) >= 2 else "all"
            if arg == "all":
                res = self.store.mark_tax_moved(None)
            else:
                m = _AMOUNT_PARSE_RE.match(arg)
                if not m:
                    return "Usage: /taxmoved [amount|all]"
                res = self.store.mark_tax_moved(float(m.group(1).replace(",", "")))
            summary = self.store.get_cash_and_tax_summary()
            return (
                f"Marked {_fmt_cad(res['amount_marked'])} moved to Tax Savings. "
                f"Remaining tax reserve to move: {_fmt_cad(summary['unmoved_tax_reserve'])}."
            )

        if cmd == "/budget":
            if len(parts) == 1:
                rows = self.get_budget_status()
                lines = [
                    f"{b['category'].title()}: {_fmt_cad(b['spent'])} / {_fmt_cad(b['monthly_limit'])} ({b['pct_used']:.0f}%)"
                    for b in rows
                    if b["monthly_limit"] > 0 or b["spent"] > 0
                ]
                return "Monthly Budgets:\n" + ("\n".join(lines) if lines else "No budgets set yet.")
            if len(parts) < 3:
                return "Usage: /budget <category> <monthly_limit>"
            cat = parts[1].lower()
            m = _AMOUNT_PARSE_RE.match(parts[2])
            if not m:
                return "Example: /budget dining 300"
            limit = float(m.group(1).replace(",", ""))
            self.store.upsert_budget(category=cat, monthly_limit=limit)
            return f"Updated {cat.title()} budget to {_fmt_cad(limit)}/month."

        if cmd == "/audit":
            snap = self.build_dashboard_snapshot()
            s = snap["summary"]
            over = [b for b in snap["budgets"] if b["state"] in {"warn", "over"}]
            pending_count = sum(1 for p in snap["proposals"] if p["status"] == "pending")
            msg = (
                f"Audit ({s['month']}):\n"
                f"Net Worth: {_fmt_cad(s['net_worth'])} | Cash: {_fmt_cad(s['cash_total'])}\n"
                f"Investments: {_fmt_cad(s['investments_total'])}\n"
                f"MTD Spend: {_fmt_cad(s['mtd_spend'])}\n"
                f"Undeposited Cash: {_fmt_cad(s['undeposited_cash'])}\n"
                f"Tax Reserve Unmoved: {_fmt_cad(s['unmoved_tax_reserve'])}\n"
                f"Pending Proposals: {pending_count}"
            )
            if over:
                msg += "\nAlerts: " + ", ".join(f"{b['category']} ({b['pct_used']:.0f}%)" for b in over)
            return msg

        if cmd == "/portfolio":
            holdings = self.store.list_holdings()
            pending = [p for p in self.store.list_proposals(status="pending") if p["kind"] == "invest_order"]
            if not holdings:
                h_text = "No holdings synced yet — connect Wealthsimple (SnapTrade) in /finance."
            else:
                h_text = "\n".join(
                    f"{h['symbol']}: {h['quantity']:.4g} sh = {_fmt_cad(h['market_value'])}"
                    for h in holdings[:10]
                )
            p_text = (
                "\nPending drafts: " + ", ".join(p["title"] for p in pending[:4])
                if pending
                else ""
            )
            return f"Portfolio:\n{h_text}{p_text}"

        return None
