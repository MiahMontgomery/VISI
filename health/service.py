"""Health service: Apple iOS Health ingest, meal photo calorie estimator, and chat commands."""

from __future__ import annotations

import re
from typing import Any

from brain.llm_client import LLMClient, extract_json_object
from health.storage import HealthStore

_CAL_RE = re.compile(r"\b(\d{2,4})\s*(?:kcal|cal|cals|calories)?\b", re.IGNORECASE)


class HealthService:
    """Coordinates iOS Health syncing, vision meal analysis, and wellness chat commands."""

    def __init__(self, store: HealthStore, llm_client: LLMClient | None = None) -> None:
        self.store = store
        self.llm_client = llm_client

    def ingest_ios_health(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Accept either simple Apple Shortcuts JSON or Health Auto Export app JSON."""
        date_str = str(payload.get("date") or "").strip()[:10] or None
        steps: int | None = None
        active_cal: float | None = None
        sleep_hours: float | None = None
        resting_hr: float | None = None
        water_ml: float | None = None
        workouts: list[str] | None = None
        cycle_phase: str | None = payload.get("cycle_phase")

        if isinstance(payload.get("data"), dict):
            # Health Auto Export JSON format
            data_obj = payload["data"]
            for metric in data_obj.get("metrics") or []:
                if not isinstance(metric, dict):
                    continue
                name = str(metric.get("name") or "").lower()
                entries = metric.get("data") or []
                if not entries:
                    continue
                if "step" in name:
                    steps = int(round(sum(float(e.get("qty") or 0.0) for e in entries)))
                elif "active_energy" in name or "active_calories" in name:
                    active_cal = sum(float(e.get("qty") or 0.0) for e in entries)
                elif "sleep" in name:
                    total_hr = sum(float(e.get("asleep") or e.get("qty") or 0.0) for e in entries)
                    if total_hr > 24:
                        total_hr = total_hr / 60.0
                    sleep_hours = total_hr
                elif "resting_heart_rate" in name:
                    resting_hr = float(entries[-1].get("qty") or 0.0)
                elif "water" in name:
                    water_ml = sum(float(e.get("qty") or 0.0) for e in entries)
            raw_workouts = data_obj.get("workouts") or []
            if raw_workouts:
                workouts = [
                    str(w.get("name") or "Workout")
                    + (f" ({int(round(float(w.get('duration', 0)) / 60.0))}m)" if w.get("duration") else "")
                    for w in raw_workouts
                    if isinstance(w, dict)
                ]
        else:
            # Simple Apple Shortcuts JSON format
            if payload.get("steps") is not None:
                steps = int(float(payload["steps"]))
            if payload.get("active_calories") is not None:
                active_cal = float(payload["active_calories"])
            if payload.get("sleep_hours") is not None:
                sleep_hours = float(payload["sleep_hours"])
            if payload.get("resting_hr") is not None:
                resting_hr = float(payload["resting_hr"])
            if payload.get("water_ml") is not None:
                water_ml = float(payload["water_ml"])
            if isinstance(payload.get("workouts"), list):
                workouts = [str(w) for w in payload["workouts"] if str(w).strip()]
            elif isinstance(payload.get("workout"), str) and payload["workout"].strip():
                workouts = [payload["workout"].strip()]

        updated = self.store.upsert_daily_metrics(
            date_str=date_str,
            steps=steps,
            active_calories=active_cal,
            sleep_hours=sleep_hours,
            resting_hr=resting_hr,
            water_ml=water_ml,
            workouts=workouts,
            cycle_phase=str(cycle_phase) if cycle_phase is not None else None,
            notes=str(payload.get("notes")) if payload.get("notes") is not None else None,
        )
        return {"status": "synced", "metrics": updated}

    async def analyze_and_log_photo(
        self,
        image_bytes: bytes,
        mime_type: str = "image/jpeg",
        caption: str = "",
    ) -> dict[str, Any]:
        """Inspect a photo with VISION_MODEL; if it's food, estimate calories/macros and log it."""
        if self.llm_client is None:
            return {"is_food": False, "logged": False, "summary_context": ""}

        prompt = (
            "Look carefully at this photo. If it shows food, a meal, a snack, or a drink with calories, "
            "estimate realistic portion calories and macros. Return ONLY valid JSON:\n"
            "{\n"
            '  "is_food": true | false,\n'
            '  "description": "Concise meal or photo description",\n'
            '  "calories": 0,\n'
            '  "protein_g": 0,\n'
            '  "carbs_g": 0,\n'
            '  "fat_g": 0,\n'
            '  "confidence": "low" | "medium" | "high",\n'
            '  "encouraging_note": "One warm, supportive, non-shaming observation"\n'
            "}"
        )
        if caption.strip():
            prompt = f"User caption: {caption.strip()}\n\n{prompt}"

        try:
            raw = await self.llm_client.vision_completion(
                image_bytes=image_bytes,
                prompt=prompt,
                mime_type=mime_type,
                max_tokens=500,
            )
            parsed = extract_json_object(raw) or {}
        except Exception as exc:
            return {
                "is_food": False,
                "logged": False,
                "error": str(exc),
                "summary_context": "",
            }

        is_food = bool(parsed.get("is_food"))
        desc = str(parsed.get("description") or caption or "Photo").strip()
        if not is_food:
            return {
                "is_food": False,
                "logged": False,
                "description": desc,
                "summary_context": f"[Photo seen: {desc}]",
            }

        calories = int(round(float(parsed.get("calories") or 0)))
        protein = int(round(float(parsed.get("protein_g") or 0)))
        carbs = int(round(float(parsed.get("carbs_g") or 0)))
        fat = int(round(float(parsed.get("fat_g") or 0)))
        note = str(parsed.get("encouraging_note") or "").strip()

        meal = self.store.add_meal(
            description=desc,
            calories=calories,
            protein_g=protein,
            carbs_g=carbs,
            fat_g=fat,
            source="photo",
            notes=note,
        )
        summary = self.store.get_today_summary()
        goal_cal = int(round(summary["goals"]["daily_calories"]))
        total_cal = int(summary["totals"]["calories"])
        return {
            "is_food": True,
            "logged": True,
            "meal": meal,
            "confidence": str(parsed.get("confidence") or "medium"),
            "encouraging_note": note,
            "today_calories": total_cal,
            "daily_goal_calories": goal_cal,
            "summary_context": (
                f"[MEAL PHOTO LOGGED: {desc} — est. {calories} kcal "
                f"({protein}g protein / {carbs}g carbs / {fat}g fat). "
                f"Today's total is now {total_cal} / {goal_cal} kcal. {note}]"
            ),
        }

    def render_prompt_context(self) -> str:
        s = self.store.get_today_summary()
        m = s["metrics"]
        t = s["totals"]
        g = s["goals"]
        avg = s["averages_7d"]
        workouts = ", ".join(m["workouts"]) if m["workouts"] else "none logged yet"
        meals_lines = [
            f"- {ml['description']} ({ml['calories']} kcal, {ml['protein_g']}g P)"
            for ml in s["meals"][:6]
        ]
        lines = [
            f"[LIVE HEALTH SNAPSHOT — {s['date']}]",
            f"Calories: {t['calories']} / {int(g['daily_calories'])} kcal | Protein: {t['protein_g']} / {int(g['daily_protein_g'])}g",
            f"Steps: {m['steps']} / {int(g['daily_steps'])} | Sleep: {m['sleep_hours']:.1f} / {g['daily_sleep_hours']:.1f}h | Water: {int(m['water_ml'])} / {int(g['daily_water_ml'])}ml",
            f"Active kcal: {int(m['active_calories'])} | Workouts: {workouts}",
        ]
        if m.get("cycle_phase"):
            lines.append(f"Cycle phase: {m['cycle_phase']}")
        if meals_lines:
            lines.append("Meals logged today:\n" + "\n".join(meals_lines))
        lines.append(
            f"7-day averages: {int(avg['avg_calories'])} kcal/day, {avg['avg_sleep_hours']:.1f}h sleep, {int(avg['avg_steps'])} steps."
        )
        lines.append("Be warm, encouraging, and never shaming about food or rest.")
        return "\n".join(lines)

    def handle_chat_command(self, text: str) -> str | None:
        raw = (text or "").strip()
        if not raw.startswith("/"):
            return None
        parts = raw.split()
        cmd = parts[0].lower()

        if cmd == "/health-help":
            return (
                "Health commands:\n"
                "/ate <meal description> [calories]\n"
                "/water <ml>\n"
                "/workout <description>\n"
                "/sleep <hours>\n"
                "/health (today's snapshot)\n"
                "Or just send a photo of your food and I'll estimate the calories & log it!"
            )

        if cmd == "/ate":
            rest = " ".join(parts[1:]).strip()
            if not rest:
                return "Usage: /ate <meal description> [calories]"
            calories = 0
            desc = rest
            if parts[-1].rstrip("kcal").isdigit():
                calories = int(parts[-1].lower().rstrip("kcal"))
                desc = " ".join(parts[1:-1]).strip() or rest
            else:
                match = _CAL_RE.search(rest)
                if match and any(u in rest.lower() for u in ("cal", "kcal")):
                    calories = int(match.group(1))
            meal = self.store.add_meal(description=desc, calories=calories, source="chat")
            s = self.store.get_today_summary()
            return (
                f"Logged {meal['description']}"
                + (f" ({meal['calories']} kcal)" if meal["calories"] else "")
                + f". Today: {s['totals']['calories']} / {int(s['goals']['daily_calories'])} kcal."
            )

        if cmd == "/water":
            if len(parts) < 2:
                return "Usage: /water <ml> (e.g. /water 500)"
            try:
                ml = float(parts[1].lower().replace("ml", ""))
            except ValueError:
                return "Example: /water 500"
            m = self.store.upsert_daily_metrics(add_water_ml=ml)
            g = self.store.get_goals()
            return f"Hydration updated: {int(m['water_ml'])} / {int(g['daily_water_ml'])} ml today."

        if cmd == "/workout":
            desc = " ".join(parts[1:]).strip()
            if not desc:
                return "Usage: /workout <activity & duration>"
            m = self.store.upsert_daily_metrics(add_workout=desc)
            return f"Workout logged: {desc}! Today's workouts: {', '.join(m['workouts'])}."

        if cmd == "/sleep":
            if len(parts) < 2:
                return "Usage: /sleep <hours> (e.g. /sleep 7.5)"
            try:
                hrs = float(parts[1].lower().rstrip("h"))
            except ValueError:
                return "Example: /sleep 7.5"
            m = self.store.upsert_daily_metrics(sleep_hours=hrs)
            return f"Sleep logged: {m['sleep_hours']:.1f}h."

        if cmd == "/health":
            s = self.store.get_today_summary()
            m = s["metrics"]
            t = s["totals"]
            g = s["goals"]
            workouts = ", ".join(m["workouts"]) if m["workouts"] else "none yet"
            return (
                f"Health Snapshot ({s['date']}):\n"
                f"Calories: {t['calories']} / {int(g['daily_calories'])} kcal ({t['meal_count']} meals)\n"
                f"Protein: {t['protein_g']} / {int(g['daily_protein_g'])}g\n"
                f"Steps: {m['steps']} / {int(g['daily_steps'])}\n"
                f"Sleep: {m['sleep_hours']:.1f} / {g['daily_sleep_hours']:.1f}h\n"
                f"Water: {int(m['water_ml'])} / {int(g['daily_water_ml'])} ml\n"
                f"Workouts: {workouts}"
            )

        return None
