"""Ambient daily room activity engine for cross-platform agent presence.

Gives each persona a lightweight, deterministic schedule of everyday room
activities (getting ready, tidying up, studying, cooking, relaxing) so
FaceTime-style video calls and VR check-ins feel grounded in a living space.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel

from core.persona_loader import PersonaConfig

DEFAULT_ACTIVITIES: dict[str, dict[str, Any]] = {
    "getting_ready": {
        "label": "Getting ready / doing makeup at vanity",
        "room_setting": "Warm-lit bedroom vanity with mirror, brushes, and soft morning daylight",
        "camera_framing": "close_up_vanity",
        "mood_hint": "daylight_studio",
        "unreal_room_preset": "cozy_date_lounge",
        "bg_hex": "#3b2f4a",
        "hours": (6, 9),
    },
    "tidying_room": {
        "label": "Tidying up their room",
        "room_setting": "Sunlit bedroom with bookshelves, laundry basket, and open window",
        "camera_framing": "medium_room_pan",
        "mood_hint": "daylight_studio",
        "unreal_room_preset": "cozy_date_lounge",
        "bg_hex": "#283a4a",
        "hours": (9, 12),
    },
    "studying_notes": {
        "label": "Studying and sketching notes at desk",
        "room_setting": "Desk with open notebook, tablet stylus, coffee mug, and whiteboard behind",
        "camera_framing": "over_desk_angle",
        "mood_hint": "daylight_studio",
        "unreal_room_preset": "stem_workshop",
        "bg_hex": "#1e3a5f",
        "hours": (12, 17),
    },
    "cooking_meal": {
        "label": "Cooking in the kitchen",
        "room_setting": "Cozy kitchen counter with sizzling pan, chopping board, and warm pendant light",
        "camera_framing": "countertop_propped",
        "mood_hint": "warm_sunset",
        "unreal_room_preset": "cozy_date_lounge",
        "bg_hex": "#4a2c20",
        "hours": (17, 20),
    },
    "relaxing_vinyl": {
        "label": "Listening to music in the lounge",
        "room_setting": "Dimly lit living room couch with warm floor lamp and spinning vinyl record",
        "camera_framing": "relaxed_handheld",
        "mood_hint": "cozy_evening",
        "unreal_room_preset": "cozy_date_lounge",
        "bg_hex": "#1b263b",
        "hours": (20, 6),
    },
}


class AgentActivityState(BaseModel):
    """Current ambient activity snapshot for a single persona."""

    agent_id: str
    activity_id: str
    label: str
    room_setting: str
    camera_framing: str
    mood_hint: str
    unreal_room_preset: str
    bg_hex: str
    custom_note: str = ""
    updated_at: str


def _hour_in_range(hour: int, start: int, end: int) -> bool:
    if start < end:
        return start <= hour < end
    # Wraps across midnight (e.g., 20..6)
    return hour >= start or hour < end


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class ActivityEngine:
    """Resolves and overrides ambient room activities per `agent_id`."""

    def __init__(
        self,
        activities: dict[str, dict[str, Any]] | None = None,
    ) -> None:
        self.activities: dict[str, dict[str, Any]] = dict(
            activities if activities is not None else DEFAULT_ACTIVITIES
        )
        self._overrides: dict[str, AgentActivityState] = {}

    def list_available_activities(self) -> list[dict[str, Any]]:
        return [
            {
                "activity_id": activity_id,
                "label": spec["label"],
                "room_setting": spec["room_setting"],
                "camera_framing": spec["camera_framing"],
                "mood_hint": spec["mood_hint"],
                "unreal_room_preset": spec["unreal_room_preset"],
                "bg_hex": spec["bg_hex"],
                "hours": list(spec.get("hours", (0, 24))),
            }
            for activity_id, spec in self.activities.items()
        ]

    def _build_state(
        self,
        agent_id: str,
        activity_id: str,
        spec: dict[str, Any],
        custom_note: str = "",
    ) -> AgentActivityState:
        return AgentActivityState(
            agent_id=agent_id,
            activity_id=activity_id,
            label=str(spec["label"]),
            room_setting=str(spec["room_setting"]),
            camera_framing=str(spec.get("camera_framing", "medium")),
            mood_hint=str(spec.get("mood_hint", "cozy_evening")),
            unreal_room_preset=str(spec.get("unreal_room_preset", "cozy_date_lounge")),
            bg_hex=str(spec.get("bg_hex", "#1e293b")),
            custom_note=custom_note.strip(),
            updated_at=_utc_now_iso(),
        )

    def get_activity(
        self,
        persona: PersonaConfig,
        *,
        hour_override: int | None = None,
    ) -> AgentActivityState:
        """Return manual override if set, else persona/default time-based activity."""
        override = self._overrides.get(persona.agent_id)
        if override is not None:
            return override

        hour = (
            int(hour_override) % 24
            if hour_override is not None
            else datetime.now(timezone.utc).hour
        )

        # Optional per-persona custom activity map in YAML `metadata.daily_activities`
        custom_schedule = persona.metadata.get("daily_activities")
        if isinstance(custom_schedule, dict):
            for act_id, spec in custom_schedule.items():
                if not isinstance(spec, dict):
                    continue
                hours = spec.get("hours")
                if isinstance(hours, (list, tuple)) and len(hours) == 2:
                    if _hour_in_range(hour, int(hours[0]), int(hours[1])):
                        merged = {
                            **self.activities.get(act_id, self.activities["relaxing_vinyl"]),
                            **spec,
                        }
                        return self._build_state(persona.agent_id, str(act_id), merged)

        for act_id, spec in self.activities.items():
            start, end = spec.get("hours", (0, 24))
            if _hour_in_range(hour, int(start), int(end)):
                return self._build_state(persona.agent_id, act_id, spec)

        fallback_id = next(iter(self.activities))
        return self._build_state(persona.agent_id, fallback_id, self.activities[fallback_id])

    def set_activity(
        self,
        agent_id: str,
        activity_id: str,
        custom_note: str = "",
    ) -> AgentActivityState:
        """Manually pin an agent to a specific ambient activity."""
        if activity_id not in self.activities:
            raise KeyError(
                f"Unknown activity_id {activity_id!r}. Valid options: {sorted(self.activities)}"
            )
        state = self._build_state(
            agent_id=agent_id,
            activity_id=activity_id,
            spec=self.activities[activity_id],
            custom_note=custom_note,
        )
        self._overrides[agent_id] = state
        return state

    def clear_override(self, agent_id: str) -> None:
        self._overrides.pop(agent_id, None)

    @staticmethod
    def render_prompt_context(state: AgentActivityState) -> str:
        """Format current room activity as concise grounding context for the LLM."""
        note = f" Extra detail: {state.custom_note}" if state.custom_note else ""
        return (
            f"Live Video Call Context: You are currently {state.label.lower()} "
            f"({state.room_setting}). Camera angle: {state.camera_framing}.{note} "
            "Respond naturally like a friend chatting on a live video call while doing this."
        )
