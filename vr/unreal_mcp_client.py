"""Unreal Engine 5.8/5.9 MCP HTTP/JSON-RPC client with built-in mock server mode.

Provides high-level scene-director tools (`set_lighting_mood`, `spawn_asset`,
`arrange_room_preset`, and `capture_viewport_screenshot`) so agents can prepare
custom VR hangout environments and verify layouts visually.
"""

from __future__ import annotations

import base64
import io
import uuid
from typing import Any

import httpx
from PIL import Image, ImageDraw

from vr.osc_bridge import EMOTION_PRESETS, extract_viseme_frames

LIGHTING_MOODS: dict[str, dict[str, Any]] = {
    "cozy_evening": {"color_temp_k": 2900, "intensity": 0.65, "fog_density": 0.02, "sky_tint": "#1e293b"},
    "warm_sunset": {"color_temp_k": 3400, "intensity": 0.85, "fog_density": 0.03, "sky_tint": "#fb923c"},
    "night_hangout": {"color_temp_k": 4200, "intensity": 0.35, "fog_density": 0.025, "sky_tint": "#0f172a"},
    "daylight_studio": {"color_temp_k": 5600, "intensity": 1.1, "fog_density": 0.005, "sky_tint": "#bae6fd"},
    "cyber_neon": {"color_temp_k": 6800, "intensity": 0.75, "fog_density": 0.04, "sky_tint": "#312e81"},
    "stargazing": {"color_temp_k": 5200, "intensity": 0.2, "fog_density": 0.015, "sky_tint": "#020617"},
}

ROOM_PRESETS: dict[str, dict[str, Any]] = {
    "cozy_date_lounge": {
        "mood": "cozy_evening",
        "assets": [
            {"asset_path": "/Game/Furniture/Sofa_Velvet", "location": [0, 0, 0], "label": "main_sofa"},
            {"asset_path": "/Game/Furniture/CoffeeTable_Oak", "location": [0, 120, 0], "label": "coffee_table"},
            {"asset_path": "/Game/Lighting/FloorLamp_Warm", "location": [-180, 30, 0], "label": "corner_lamp"},
            {"asset_path": "/Game/Decor/VinylPlayer", "location": [210, 80, 75], "label": "turntable"},
        ],
    },
    "rooftop_cinema": {
        "mood": "stargazing",
        "assets": [
            {"asset_path": "/Game/Media/ProjectionScreen", "location": [0, 420, 160], "label": "cinema_screen"},
            {"asset_path": "/Game/Furniture/LoungeChair_Pair", "location": [0, 40, 0], "label": "seats"},
            {"asset_path": "/Game/Lighting/StringLights_Arc", "location": [0, 220, 320], "label": "fairy_lights"},
        ],
    },
    "stem_workshop": {
        "mood": "daylight_studio",
        "assets": [
            {"asset_path": "/Game/Lab/Whiteboard_Large", "location": [0, 280, 140], "label": "whiteboard"},
            {"asset_path": "/Game/Lab/Workbench_Electronics", "location": [120, 80, 0], "label": "workbench"},
            {"asset_path": "/Game/Lab/Oscilloscope", "location": [120, 80, 90], "label": "oscilloscope"},
        ],
    },
    "pool_hall_arcade": {
        "mood": "warm_sunset",
        "assets": [
            {"asset_path": "/Game/Games/PoolTable_8Ball", "location": [0, 0, 0], "label": "pool_table"},
            {"asset_path": "/Game/Lighting/PendantLamp_Green", "location": [0, 0, 240], "label": "table_lamp"},
            {"asset_path": "/Game/Decor/Jukebox_Retro", "location": [-280, 180, 0], "label": "jukebox"},
        ],
    },
    "mountain_hike_trail": {
        "mood": "warm_sunset",
        "assets": [
            {"asset_path": "/Game/Megascans/Alpine_Pine_Cluster", "location": [-240, 180, 0], "label": "pine_trees"},
            {"asset_path": "/Game/Megascans/Lookout_Ridge_Rock", "location": [0, 420, 60], "label": "lookout_ridge"},
            {"asset_path": "/Game/Props/Campfire_Pit", "location": [140, 160, 0], "label": "campfire"},
            {"asset_path": "/Game/Props/Trail_Marker_Wood", "location": [-80, 40, 0], "label": "trail_marker"},
        ],
    },
    "chemistry_lab_realistic": {
        "mood": "daylight_studio",
        "assets": [
            {"asset_path": "/Game/ChemLab/FumeHood_Stainless", "location": [0, 320, 0], "label": "fume_hood"},
            {"asset_path": "/Game/ChemLab/GlasswareBench_Borosilicate", "location": [0, 140, 0], "label": "glassware_bench"},
            {"asset_path": "/Game/ChemLab/ReagentShelf_Labeled", "location": [-220, 260, 120], "label": "reagent_shelf"},
            {"asset_path": "/Game/ChemLab/BunsenBurner_Rig", "location": [65, 140, 92], "label": "bunsen_burner"},
            {"asset_path": "/Game/ChemLab/ReactionPedestal_Shielded", "location": [-40, 140, 92], "label": "reaction_pedestal"},
        ],
    },
}

CHEMISTRY_REACTIONS: dict[str, dict[str, Any]] = {
    "elephant_toothpaste": {
        "label": "Elephant Toothpaste",
        "equation": "2 H2O2 -> 2 H2O + O2 (KI catalyst)",
        "vfx_system": "/Game/VFX/Niagara_FoamPlume_Exothermic",
        "primary_color": "#fde68a",
        "glow_tint": "#f59e0b",
        "safety_note": "Exothermic foam decomposition — goggles and spill tray active.",
    },
    "copper_flame_test": {
        "label": "Copper Flame Test",
        "equation": "Cu2+ electronic excitation -> 510nm emerald emission",
        "vfx_system": "/Game/VFX/Niagara_Flame_Emerald",
        "primary_color": "#10b981",
        "glow_tint": "#059669",
        "safety_note": "Run inside fume hood with wire loop sterilization.",
    },
    "luminol_chemiluminescence": {
        "label": "Luminol Blue Glow",
        "equation": "C8H7N3O2 + H2O2 -> 3-APA* -> 425nm blue glow",
        "vfx_system": "/Game/VFX/Niagara_Chemilum_Blue",
        "primary_color": "#38bdf8",
        "glow_tint": "#0284c7",
        "safety_note": "Dim lab lights for peak chemiluminescent visibility.",
    },
    "acid_base_titration": {
        "label": "Acid-Base Titration Endpoint",
        "equation": "HCl + NaOH -> NaCl + H2O (phenolphthalein indicator)",
        "vfx_system": "/Game/VFX/Niagara_Liquid_MagentaShift",
        "primary_color": "#ec4899",
        "glow_tint": "#db2777",
        "safety_note": "Swirl Erlenmeyer flask slowly as pH crosses 8.2.",
    },
    "thermite_spark": {
        "label": "Thermite Spark Cascade",
        "equation": "Fe2O3 + 2 Al -> 2 Fe + Al2O3",
        "vfx_system": "/Game/VFX/Niagara_SparkCascade_Molten",
        "primary_color": "#fb923c",
        "glow_tint": "#ea580c",
        "safety_note": "Blast shield auto-enabled; high-temperature reaction simulation.",
    },
}


class MockUnrealMCPServer:
    """Offline stateful JSON-RPC 2.0 mock mimicking UE 5.8/5.9 Unreal MCP."""

    def __init__(self) -> None:
        self.lighting: dict[str, Any] = {"mood": "daylight_studio", **LIGHTING_MOODS["daylight_studio"]}
        self.actors: list[dict[str, Any]] = []
        self.active_preset: str | None = None
        self.active_splats: list[dict[str, Any]] = []
        self.active_reaction: dict[str, Any] | None = None
        self.last_audio2face: dict[str, Any] | None = None
        self.call_log: list[dict[str, Any]] = []

    def _render_mock_screenshot(self, width: int, height: int) -> str:
        w = max(64, min(width, 1920))
        h = max(64, min(height, 1080))
        img = Image.new("RGB", (w, h), color=self.lighting.get("sky_tint", "#1e293b"))
        draw = ImageDraw.Draw(img)
        if self.active_reaction:
            rx_color = self.active_reaction.get("primary_color", "#38bdf8")
            draw.ellipse([w // 2 - 48, h // 2 - 48, w // 2 + 48, h // 2 + 48], fill=rx_color)
        draw.text((16, 16), f"Mood: {self.lighting.get('mood')}", fill=(248, 250, 252))
        draw.text((16, 36), f"Actors: {len(self.actors)}", fill=(203, 213, 225))
        y = 56
        if self.active_preset:
            draw.text((16, y), f"Preset: {self.active_preset}", fill=(56, 189, 248))
            y += 20
        if self.active_splats:
            draw.text((16, y), f"Splat: {self.active_splats[-1]['label']}", fill=(167, 243, 208))
            y += 20
        if self.active_reaction:
            draw.text((16, y), f"Reaction: {self.active_reaction['label']}", fill=(253, 230, 138))
            y += 20
        if self.last_audio2face:
            draw.text((16, y), f"A2F: {self.last_audio2face['agent_id']}", fill=(196, 181, 253))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("ascii")

    def handle_request(self, rpc_payload: dict[str, Any]) -> dict[str, Any]:
        req_id = rpc_payload.get("id", "1")
        method = rpc_payload.get("method", "")
        params = rpc_payload.get("params") or {}
        self.call_log.append({"method": method, "params": params})

        if method == "tools/list":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "tools": [
                        {"name": "set_lighting_mood"},
                        {"name": "spawn_asset"},
                        {"name": "arrange_room_preset"},
                        {"name": "capture_viewport_screenshot"},
                        {"name": "load_gaussian_splat"},
                        {"name": "drive_metahuman_audio2face"},
                        {"name": "trigger_chemistry_reaction"},
                    ]
                },
            }

        if method != "tools/call":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"Unknown method: {method}"},
            }

        name = params.get("name", "")
        args = params.get("arguments") or {}

        if name == "set_lighting_mood":
            mood = str(args.get("mood", "cozy_evening"))
            preset = LIGHTING_MOODS.get(mood, LIGHTING_MOODS["cozy_evening"])
            self.lighting = {
                "mood": mood,
                "color_temp_k": int(args.get("color_temp_k") or preset["color_temp_k"]),
                "intensity": float(args.get("intensity") if args.get("intensity") is not None else preset["intensity"]),
                "fog_density": float(args.get("fog_density") if args.get("fog_density") is not None else preset["fog_density"]),
                "sky_tint": preset["sky_tint"],
            }
            return {"jsonrpc": "2.0", "id": req_id, "result": {"status": "ok", "lighting": self.lighting}}

        if name == "spawn_asset":
            actor = {
                "actor_id": f"actor-{uuid.uuid4().hex[:8]}",
                "asset_path": args["asset_path"],
                "location": list(args.get("location") or [0.0, 0.0, 0.0]),
                "rotation": list(args.get("rotation") or [0.0, 0.0, 0.0]),
                "scale": list(args.get("scale") or [1.0, 1.0, 1.0]),
                "label": args.get("label") or args["asset_path"].split("/")[-1],
            }
            self.actors.append(actor)
            return {"jsonrpc": "2.0", "id": req_id, "result": {"status": "ok", "actor": actor}}

        if name == "arrange_room_preset":
            preset_name = str(args.get("preset_name", ""))
            if preset_name not in ROOM_PRESETS:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32602, "message": f"Unknown room preset: {preset_name}"},
                }
            if args.get("clear_existing", True):
                self.actors = []
            spec = ROOM_PRESETS[preset_name]
            self.active_preset = preset_name
            mood_cfg = LIGHTING_MOODS[spec["mood"]]
            self.lighting = {"mood": spec["mood"], **mood_cfg}
            spawned: list[dict[str, Any]] = []
            for item in spec["assets"]:
                actor = {
                    "actor_id": f"actor-{uuid.uuid4().hex[:8]}",
                    "asset_path": item["asset_path"],
                    "location": list(item["location"]),
                    "rotation": [0.0, 0.0, 0.0],
                    "scale": [1.0, 1.0, 1.0],
                    "label": item["label"],
                }
                self.actors.append(actor)
                spawned.append(actor)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "status": "ok",
                    "preset_name": preset_name,
                    "lighting": self.lighting,
                    "spawned_count": len(spawned),
                    "actors": spawned,
                },
            }

        if name == "capture_viewport_screenshot":
            width = int(args.get("width", 1280))
            height = int(args.get("height", 720))
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "status": "ok",
                    "width": width,
                    "height": height,
                    "mime_type": "image/png",
                    "image_base64": self._render_mock_screenshot(width, height),
                    "scene_actors_count": len(self.actors),
                    "lighting_mood": self.lighting.get("mood"),
                    "active_preset": self.active_preset,
                    "active_splats": len(self.active_splats),
                    "active_reaction": self.active_reaction["reaction_name"] if self.active_reaction else None,
                },
            }

        if name == "load_gaussian_splat":
            splat = {
                "splat_id": f"splat-{uuid.uuid4().hex[:8]}",
                "splat_path": str(args.get("splat_path", "")),
                "location": list(args.get("location") or [0.0, 0.0, 0.0]),
                "scale": float(args.get("scale", 1.0)),
                "label": str(args.get("label") or "scanned_environment"),
            }
            self.active_splats.append(splat)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "status": "ok",
                    "splat": splat,
                    "total_splats": len(self.active_splats),
                },
            }

        if name == "drive_metahuman_audio2face":
            agent_id = str(args.get("agent_id", "agent"))
            emotion = str(args.get("emotion", "neutral")).lower()
            activity = str(args.get("activity", ""))
            wav_b64 = str(args.get("wav_base64", ""))
            visemes: list[dict[str, float | int]] = []
            if wav_b64:
                raw_wav = base64.b64decode(wav_b64.split(",", 1)[-1])
                visemes = extract_viseme_frames(raw_wav)
            emo_preset = EMOTION_PRESETS.get(emotion, EMOTION_PRESETS["neutral"])
            peak_voice = max((float(v.get("voice", 0.0)) for v in visemes), default=0.0)
            blendshapes = {
                "jawOpen": round(min(1.0, peak_voice * 0.85), 3),
                "mouthSmileLeft": float(emo_preset["smile"]),
                "mouthSmileRight": float(emo_preset["smile"]),
                "browInnerUp": round(max(0.0, float(emo_preset["brow_raise"])), 3),
                "eyeBlinkLeft": float(emo_preset["blink_rate"]),
                "eyeBlinkRight": float(emo_preset["blink_rate"]),
            }
            self.last_audio2face = {
                "agent_id": agent_id,
                "livelink_subject": f"MetaHuman_{agent_id}",
                "emotion": emotion,
                "activity": activity,
                "frame_count": len(visemes),
                "arkit_blendshapes": blendshapes,
            }
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"status": "ok", **self.last_audio2face},
            }

        if name == "trigger_chemistry_reaction":
            reaction_name = str(args.get("reaction_name", "")).strip()
            if reaction_name not in CHEMISTRY_REACTIONS:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {
                        "code": -32602,
                        "message": f"Unknown reaction_name: {reaction_name}. Valid: {sorted(CHEMISTRY_REACTIONS)}",
                    },
                }
            intensity = max(0.1, min(2.0, float(args.get("intensity", 1.0))))
            spec = CHEMISTRY_REACTIONS[reaction_name]
            self.active_reaction = {
                "reaction_name": reaction_name,
                "intensity": intensity,
                **spec,
            }
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"status": "ok", **self.active_reaction},
            }

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Unknown tool: {name}"},
        }


class UnrealMCPClient:
    """Async HTTP/JSON-RPC client for Unreal Engine 5.8/5.9's built-in MCP server."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8000/mcp",
        *,
        mock_mode: bool = False,
        mock_server: MockUnrealMCPServer | None = None,
        timeout_seconds: float = 30.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.mock_mode = mock_mode
        self.mock_server = mock_server if mock_server is not None else (MockUnrealMCPServer() if mock_mode else None)
        self.timeout_seconds = timeout_seconds

    async def _rpc_call(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        payload = {
            "jsonrpc": "2.0",
            "id": uuid.uuid4().hex[:8],
            "method": method,
            "params": params or {},
        }
        if self.mock_mode and self.mock_server is not None:
            response = self.mock_server.handle_request(payload)
        else:
            async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                http_resp = await client.post(self.base_url, json=payload)
                http_resp.raise_for_status()
                response = http_resp.json()

        if "error" in response:
            raise RuntimeError(f"Unreal MCP error: {response['error']}")
        return response.get("result") or {}

    async def list_tools(self) -> list[dict[str, Any]]:
        res = await self._rpc_call("tools/list")
        return list(res.get("tools") or [])

    async def set_lighting_mood(
        self,
        mood: str,
        color_temp_k: int | None = None,
        intensity: float | None = None,
        fog_density: float | None = None,
    ) -> dict[str, Any]:
        args: dict[str, Any] = {"mood": mood}
        if color_temp_k is not None:
            args["color_temp_k"] = color_temp_k
        if intensity is not None:
            args["intensity"] = intensity
        if fog_density is not None:
            args["fog_density"] = fog_density
        return await self._rpc_call("tools/call", {"name": "set_lighting_mood", "arguments": args})

    async def spawn_asset(
        self,
        asset_path: str,
        location: tuple[float, float, float] | list[float] = (0.0, 0.0, 0.0),
        rotation: tuple[float, float, float] | list[float] = (0.0, 0.0, 0.0),
        scale: tuple[float, float, float] | list[float] = (1.0, 1.0, 1.0),
        label: str | None = None,
    ) -> dict[str, Any]:
        args: dict[str, Any] = {
            "asset_path": asset_path,
            "location": list(location),
            "rotation": list(rotation),
            "scale": list(scale),
        }
        if label:
            args["label"] = label
        return await self._rpc_call("tools/call", {"name": "spawn_asset", "arguments": args})

    async def arrange_room_preset(
        self,
        preset_name: str,
        clear_existing: bool = True,
    ) -> dict[str, Any]:
        return await self._rpc_call(
            "tools/call",
            {
                "name": "arrange_room_preset",
                "arguments": {"preset_name": preset_name, "clear_existing": clear_existing},
            },
        )

    async def capture_viewport_screenshot(
        self,
        width: int = 1280,
        height: int = 720,
        camera_location: tuple[float, float, float] | list[float] | None = None,
    ) -> dict[str, Any]:
        args: dict[str, Any] = {"width": width, "height": height}
        if camera_location is not None:
            args["camera_location"] = list(camera_location)
        return await self._rpc_call(
            "tools/call",
            {"name": "capture_viewport_screenshot", "arguments": args},
        )

    async def load_gaussian_splat(
        self,
        splat_path: str,
        location: tuple[float, float, float] | list[float] = (0.0, 0.0, 0.0),
        scale: float = 1.0,
        label: str = "scanned_environment",
    ) -> dict[str, Any]:
        return await self._rpc_call(
            "tools/call",
            {
                "name": "load_gaussian_splat",
                "arguments": {
                    "splat_path": splat_path,
                    "location": list(location),
                    "scale": scale,
                    "label": label,
                },
            },
        )

    async def drive_metahuman_audio2face(
        self,
        agent_id: str,
        wav_base64: str = "",
        emotion: str = "neutral",
        activity: str = "",
    ) -> dict[str, Any]:
        return await self._rpc_call(
            "tools/call",
            {
                "name": "drive_metahuman_audio2face",
                "arguments": {
                    "agent_id": agent_id,
                    "wav_base64": wav_base64,
                    "emotion": emotion,
                    "activity": activity,
                },
            },
        )

    async def trigger_chemistry_reaction(
        self,
        reaction_name: str,
        intensity: float = 1.0,
    ) -> dict[str, Any]:
        return await self._rpc_call(
            "tools/call",
            {
                "name": "trigger_chemistry_reaction",
                "arguments": {
                    "reaction_name": reaction_name,
                    "intensity": intensity,
                },
            },
        )
