"""SQLite persistence layer for iOS Health metrics, meals, and wellness goals."""

from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator
from zoneinfo import ZoneInfo

DEFAULT_GOALS: dict[str, float] = {
    "daily_calories": 2000.0,
    "daily_protein_g": 100.0,
    "daily_steps": 8000.0,
    "daily_sleep_hours": 8.0,
    "daily_water_ml": 2200.0,
}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class HealthStore:
    """Stores daily Apple Health metrics, meal logs, and personal goals."""

    def __init__(
        self,
        data_dir: Path | str = Path("data/health"),
        timezone_name: str = "America/Toronto",
    ) -> None:
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.data_dir / "health.db"
        try:
            self.tz = ZoneInfo(timezone_name)
        except Exception:
            self.tz = ZoneInfo("UTC")
        self._init_schema()

    def today_str(self) -> str:
        return datetime.now(self.tz).strftime("%Y-%m-%d")

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS daily_metrics (
                    date TEXT PRIMARY KEY,
                    steps INTEGER NOT NULL DEFAULT 0,
                    active_calories REAL NOT NULL DEFAULT 0.0,
                    sleep_hours REAL NOT NULL DEFAULT 0.0,
                    resting_hr REAL NOT NULL DEFAULT 0.0,
                    water_ml REAL NOT NULL DEFAULT 0.0,
                    workouts_json TEXT NOT NULL DEFAULT '[]',
                    cycle_phase TEXT NOT NULL DEFAULT '',
                    notes TEXT NOT NULL DEFAULT '',
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS meals (
                    meal_id TEXT PRIMARY KEY,
                    logged_at TEXT NOT NULL,
                    date TEXT NOT NULL,
                    description TEXT NOT NULL,
                    calories INTEGER NOT NULL DEFAULT 0,
                    protein_g INTEGER NOT NULL DEFAULT 0,
                    carbs_g INTEGER NOT NULL DEFAULT 0,
                    fat_g INTEGER NOT NULL DEFAULT 0,
                    source TEXT NOT NULL DEFAULT 'manual',
                    notes TEXT NOT NULL DEFAULT ''
                );

                CREATE TABLE IF NOT EXISTS health_goals (
                    key TEXT PRIMARY KEY,
                    value REAL NOT NULL
                );
                """
            )
            for k, v in DEFAULT_GOALS.items():
                conn.execute(
                    "INSERT OR IGNORE INTO health_goals (key, value) VALUES (?, ?)",
                    (k, float(v)),
                )

    def get_goals(self) -> dict[str, float]:
        with self._connect() as conn:
            rows = conn.execute("SELECT key, value FROM health_goals").fetchall()
        goals = dict(DEFAULT_GOALS)
        for r in rows:
            goals[str(r["key"])] = float(r["value"])
        return goals

    def update_goals(self, updates: dict[str, float]) -> dict[str, float]:
        with self._connect() as conn:
            for k, v in updates.items():
                if k in DEFAULT_GOALS and v is not None:
                    conn.execute(
                        """
                        INSERT INTO health_goals (key, value) VALUES (?, ?)
                        ON CONFLICT(key) DO UPDATE SET value = excluded.value
                        """,
                        (k, max(0.0, float(v))),
                    )
        return self.get_goals()

    def get_daily_metrics(self, date_str: str | None = None) -> dict[str, Any]:
        target = date_str or self.today_str()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM daily_metrics WHERE date = ?", (target,)
            ).fetchone()
        if not row:
            return {
                "date": target,
                "steps": 0,
                "active_calories": 0.0,
                "sleep_hours": 0.0,
                "resting_hr": 0.0,
                "water_ml": 0.0,
                "workouts": [],
                "cycle_phase": "",
                "notes": "",
                "updated_at": "",
            }
        item = dict(row)
        item["workouts"] = json.loads(item.pop("workouts_json", "[]") or "[]")
        return item

    def upsert_daily_metrics(
        self,
        *,
        date_str: str | None = None,
        steps: int | None = None,
        active_calories: float | None = None,
        sleep_hours: float | None = None,
        resting_hr: float | None = None,
        water_ml: float | None = None,
        add_water_ml: float | None = None,
        workouts: list[str] | None = None,
        add_workout: str | None = None,
        cycle_phase: str | None = None,
        notes: str | None = None,
    ) -> dict[str, Any]:
        current = self.get_daily_metrics(date_str)
        target = current["date"]
        new_steps = int(steps) if steps is not None else int(current["steps"])
        new_active = float(active_calories) if active_calories is not None else float(current["active_calories"])
        new_sleep = float(sleep_hours) if sleep_hours is not None else float(current["sleep_hours"])
        new_rhr = float(resting_hr) if resting_hr is not None else float(current["resting_hr"])
        if water_ml is not None:
            new_water = float(water_ml)
        elif add_water_ml is not None:
            new_water = float(current["water_ml"]) + float(add_water_ml)
        else:
            new_water = float(current["water_ml"])
        new_workouts = list(workouts) if workouts is not None else list(current["workouts"])
        if add_workout and add_workout.strip():
            new_workouts.append(add_workout.strip()[:120])
        new_cycle = cycle_phase.strip()[:60] if cycle_phase is not None else str(current["cycle_phase"])
        new_notes = notes.strip()[:300] if notes is not None else str(current["notes"])
        now = utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO daily_metrics (
                    date, steps, active_calories, sleep_hours, resting_hr,
                    water_ml, workouts_json, cycle_phase, notes, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(date) DO UPDATE SET
                    steps = excluded.steps,
                    active_calories = excluded.active_calories,
                    sleep_hours = excluded.sleep_hours,
                    resting_hr = excluded.resting_hr,
                    water_ml = excluded.water_ml,
                    workouts_json = excluded.workouts_json,
                    cycle_phase = excluded.cycle_phase,
                    notes = excluded.notes,
                    updated_at = excluded.updated_at
                """,
                (
                    target,
                    max(0, new_steps),
                    round(max(0.0, new_active), 1),
                    round(max(0.0, new_sleep), 2),
                    round(max(0.0, new_rhr), 1),
                    round(max(0.0, new_water), 1),
                    json.dumps(new_workouts[-20:]),
                    new_cycle,
                    new_notes,
                    now,
                ),
            )
        return self.get_daily_metrics(target)

    def add_meal(
        self,
        *,
        description: str,
        calories: int = 0,
        protein_g: int = 0,
        carbs_g: int = 0,
        fat_g: int = 0,
        source: str = "manual",
        notes: str = "",
        date_str: str | None = None,
    ) -> dict[str, Any]:
        meal_id = f"meal-{uuid.uuid4().hex[:10]}"
        ts = utc_now_iso()
        target = date_str or self.today_str()
        clean_desc = (description or "Meal").strip()[:160]
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO meals (
                    meal_id, logged_at, date, description, calories,
                    protein_g, carbs_g, fat_g, source, notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    meal_id,
                    ts,
                    target,
                    clean_desc,
                    max(0, int(calories)),
                    max(0, int(protein_g)),
                    max(0, int(carbs_g)),
                    max(0, int(fat_g)),
                    source,
                    (notes or "").strip()[:300],
                ),
            )
        return {
            "meal_id": meal_id,
            "logged_at": ts,
            "date": target,
            "description": clean_desc,
            "calories": max(0, int(calories)),
            "protein_g": max(0, int(protein_g)),
            "carbs_g": max(0, int(carbs_g)),
            "fat_g": max(0, int(fat_g)),
            "source": source,
            "notes": (notes or "").strip()[:300],
        }

    def list_meals(self, date_str: str | None = None, limit: int = 40) -> list[dict[str, Any]]:
        target = date_str or self.today_str()
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM meals WHERE date = ? ORDER BY logged_at DESC LIMIT ?",
                (target, int(limit)),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_today_summary(self) -> dict[str, Any]:
        today = self.today_str()
        metrics = self.get_daily_metrics(today)
        meals = self.list_meals(today)
        goals = self.get_goals()
        return {
            "date": today,
            "metrics": metrics,
            "meals": meals,
            "totals": {
                "calories": sum(int(m["calories"]) for m in meals),
                "protein_g": sum(int(m["protein_g"]) for m in meals),
                "carbs_g": sum(int(m["carbs_g"]) for m in meals),
                "fat_g": sum(int(m["fat_g"]) for m in meals),
                "meal_count": len(meals),
            },
            "goals": goals,
            "averages_7d": self.get_7d_averages(),
        }

    def get_7d_averages(self) -> dict[str, float]:
        since = (datetime.now(self.tz) - timedelta(days=7)).strftime("%Y-%m-%d")
        with self._connect() as conn:
            m_row = conn.execute(
                """
                SELECT
                    COALESCE(AVG(NULLIF(steps, 0)), 0.0) AS avg_steps,
                    COALESCE(AVG(NULLIF(sleep_hours, 0)), 0.0) AS avg_sleep,
                    COALESCE(AVG(NULLIF(water_ml, 0)), 0.0) AS avg_water
                FROM daily_metrics
                WHERE date >= ?
                """,
                (since,),
            ).fetchone()
            meal_days = conn.execute(
                """
                SELECT date, SUM(calories) AS cal, SUM(protein_g) AS pro
                FROM meals
                WHERE date >= ?
                GROUP BY date
                """,
                (since,),
            ).fetchall()
        avg_cal = (
            round(sum(float(r["cal"] or 0.0) for r in meal_days) / len(meal_days), 0)
            if meal_days
            else 0.0
        )
        avg_pro = (
            round(sum(float(r["pro"] or 0.0) for r in meal_days) / len(meal_days), 1)
            if meal_days
            else 0.0
        )
        return {
            "avg_steps": round(float(m_row["avg_steps"] or 0.0), 0),
            "avg_sleep_hours": round(float(m_row["avg_sleep"] or 0.0), 1),
            "avg_water_ml": round(float(m_row["avg_water"] or 0.0), 0),
            "avg_calories": avg_cal,
            "avg_protein_g": avg_pro,
        }
