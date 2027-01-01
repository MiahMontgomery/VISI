"""World Director & Cloud GPU VM Manager for VISI World.

Manages persistent JSON world presets (starter labs, cozy IMVU/Cyberpunk rooms,
custom prompt + vibe-photo AI worlds), sanitized `.glb`/`.vrm`/`.splat` asset
uploads, and live Unreal Engine 5.5 Cloud GPU VM configuration.
"""

from __future__ import annotations

import io
import json
import logging
import re
import time
from pathlib import Path
from typing import Any

import httpx
from PIL import Image

logger = logging.getLogger(__name__)

ALLOWED_ASSET_EXTS = {".glb", ".gltf", ".vrm", ".splat", ".spz", ".ply", ".hdr"}
MAX_ASSET_BYTES = 100 * 1024 * 1024  # 100 MB
_SLUG_RE = re.compile(r"[^a-z0-9]+")


def _slugify(value: str, fallback: str = "custom_world") -> str:
    slug = _SLUG_RE.sub("_", (value or "").strip().lower()).strip("_")
    return slug[:48] or fallback


def _sanitize_filename(filename: str) -> str:
    base = Path(filename or "").name.strip()
    if not base or base in {".", ".."} or "/" in base or "\\" in base:
        raise ValueError("Invalid asset filename.")
    ext = Path(base).suffix.lower()
    if ext not in ALLOWED_ASSET_EXTS:
        raise ValueError(
            f"Unsupported asset format '{ext}'. Allowed: {', '.join(sorted(ALLOWED_ASSET_EXTS))}."
        )
    stem = _slugify(Path(base).stem, fallback="asset")
    return f"{stem}{ext}"


def extract_palette_from_image(image_bytes: bytes, n_colors: int = 4) -> list[str]:
    """Extract dominant hex palette cleanly using Pillow quantization."""
    with Image.open(io.BytesIO(image_bytes)) as img:
        rgb = img.convert("RGB").resize((96, 96))
        quantized = rgb.quantize(colors=max(2, min(8, n_colors)))
        raw_palette = quantized.getpalette() or []
        counts = sorted(quantized.getcolors() or [], reverse=True)
        hex_colors: list[str] = []
        for _count, idx in counts[:n_colors]:
            base = idx * 3
            if base + 2 < len(raw_palette):
                r, g, b = raw_palette[base], raw_palette[base + 1], raw_palette[base + 2]
                hex_colors.append(f"#{r:02x}{g:02x}{b:02x}")
    return hex_colors or ["#0f172a", "#38bdf8", "#f472b6", "#f59e0b"]


def _starter_worlds() -> list[dict[str, Any]]:
    return [
        {
            "world_id": "precision_chem_robotics_lab",
            "name": "Precision Chem & Robotics Lab",
            "theme": "lab",
            "mood": "daylight_studio",
            "ue5_preset": "chemistry_lab_realistic",
            "description": (
                "Hyperrealistic wet-chem & automated synthesis lab with borosilicate convection "
                "beaker, macro H+ droplet slide, 365 nm UV chemiluminescence flasks, and an "
                "iSynth-inspired 96-well glovebox with a live 4-DOF IK robotic arm."
            ),
            "prompt": (
                "Photorealistic chemistry and robotics automation laboratory, stainless steel fume hood, "
                "blue anodized iSynth 96-well glovebox enclosure, crystal borosilicate glassware, "
                "soft studio daylight with switchable 365 nm UV darkroom mode, Unreal Engine 5 Lumen reflections."
            ),
            "splat_prompt": (
                "Ultra-realistic modern chemistry and robotics lab interior, stainless bench, "
                "clear glassware, clean industrial overhead lights, blue glovebox cabinet, 8k photoreal 360 capture"
            ),
            "palette": ["#0b1220", "#1d4ed8", "#38bdf8", "#f43f5e"],
            "sky_color": "#0e1726",
            "fog_color": "#0e1726",
            "fog_density": 0.025,
            "ambient_intensity": 0.85,
            "floor_color": "#172030",
            "accent_color": "#38bdf8",
            "particle_mode": "cleanroom",
            "features": ["chemistry_bench", "uv_flask", "macro_droplet", "robotics_glovebox", "bio_hologram"],
            "assets": [],
            "created_at": "2027-01-01T00:00:00Z",
        },
        {
            "world_id": "cyberpunk_rainy_penthouse",
            "name": "Cyberpunk Rainy Penthouse",
            "theme": "cyberpunk",
            "mood": "cyber_neon",
            "ue5_preset": "cozy_date_lounge",
            "description": (
                "Rain-streaked floor-to-ceiling skyline penthouse with cyan/magenta rim lights, "
                "wet concrete reflections, velvet lounge sofa, holographic console, and neon cityscape."
            ),
            "prompt": (
                "Cyberpunk 2077 inspired high-rise penthouse lounge at midnight, heavy rain on glass walls, "
                "volumetric cyan and magenta neon reflections on dark polished stone, cozy low velvet sofa, "
                "warm desk lamp contrast, photorealistic ray-traced atmosphere."
            ),
            "splat_prompt": (
                "Moody cyberpunk luxury penthouse living room at night, panoramic rainy city window, "
                "neon cyan and pink bounce lighting, dark marble floor, designer lounge sofa, cinematic photorealism"
            ),
            "palette": ["#070914", "#06b6d4", "#ec4899", "#fbbf24"],
            "sky_color": "#060814",
            "fog_color": "#0c0f24",
            "fog_density": 0.04,
            "ambient_intensity": 0.55,
            "floor_color": "#111626",
            "accent_color": "#ec4899",
            "particle_mode": "rain",
            "features": ["lounge_sofa", "city_skyline", "holo_table", "bio_hologram"],
            "assets": [],
            "created_at": "2027-01-01T00:00:00Z",
        },
        {
            "world_id": "cozy_imvu_candlelit_loft",
            "name": "Cozy Candlelit Hangout Loft",
            "theme": "cozy",
            "mood": "cozy_evening",
            "ue5_preset": "cozy_date_lounge",
            "description": (
                "Warm 2700 K golden-hour loft with fairy string lights, glowing fireplace embers, "
                "plush rugs, oak coffee table, vinyl turntable, and intimate IMVU hangout vibes."
            ),
            "prompt": (
                "Intimate candlelit architectural loft apartment, warm amber tungsten string lights, "
                "crackling fireplace glow, soft bouclé sofa, layered wool rugs, indoor olive tree, "
                "vinyl record corner, ultra-cozy photorealistic depth of field."
            ),
            "splat_prompt": (
                "Cozy evening luxury loft interior, warm golden fairy lights, brick fireplace, plush cream sofa, "
                "oak coffee table with candles, warm cinematic reflections, photorealistic 3D interior"
            ),
            "palette": ["#1c1410", "#f59e0b", "#fb7185", "#fde68a"],
            "sky_color": "#1a120d",
            "fog_color": "#211611",
            "fog_density": 0.028,
            "ambient_intensity": 0.72,
            "floor_color": "#2e2119",
            "accent_color": "#f59e0b",
            "particle_mode": "embers",
            "features": ["lounge_sofa", "fireplace", "string_lights", "vinyl_corner"],
            "assets": [],
            "created_at": "2027-01-01T00:00:00Z",
        },
        {
            "world_id": "quantum_observatory_deck",
            "name": "Quantum Observatory Deck",
            "theme": "observatory",
            "mood": "stargazing",
            "ue5_preset": "rooftop_cinema",
            "description": (
                "Open glass rooftop observatory beneath crisp stars featuring a central holographic "
                "projector for real Hydrogen quantum orbitals, B-DNA double helices, and ODE phase curves."
            ),
            "prompt": (
                "Futuristic minimalist rooftop glass observatory under the Milky Way, crisp indigo starfield, "
                "illuminated brass and glass holographic plinth floating quantum orbitals and DNA helices, "
                "subtle teal perimeter LEDs, quiet contemplative luxury."
            ),
            "splat_prompt": (
                "Modern glass rooftop stargazing deck at night, deep starry sky, sleek dark railing, "
                "glowing blue holographic centerpiece, crisp architectural minimalism, photorealistic"
            ),
            "palette": ["#040712", "#6366f1", "#2dd4bf", "#e2e8f0"],
            "sky_color": "#030612",
            "fog_color": "#060b1d",
            "fog_density": 0.018,
            "ambient_intensity": 0.5,
            "floor_color": "#0f172a",
            "accent_color": "#2dd4bf",
            "particle_mode": "stars",
            "features": ["bio_hologram", "lounge_sofa", "star_dome"],
            "assets": [],
            "created_at": "2027-01-01T00:00:00Z",
        },
    ]


class WorldDirector:
    """Manages VISI World scenes, uploaded 3D assets, and Cloud GPU VM settings."""

    def __init__(
        self,
        worlds_dir: Path | str = "data/vr_worlds",
        unreal_mcp_url: str = "http://127.0.0.1:8000/mcp",
        unreal_mcp_mock: bool = True,
        pixel_stream_url: str = "",
    ) -> None:
        self.worlds_dir = Path(worlds_dir)
        self.assets_dir = self.worlds_dir / "assets"
        self.state_file = self.worlds_dir / "state.json"
        self.vm_config_file = self.worlds_dir / "vm_config.json"
        self.worlds_dir.mkdir(parents=True, exist_ok=True)
        self.assets_dir.mkdir(parents=True, exist_ok=True)

        self._default_vm = {
            "provider": "local_webxr",
            "unreal_mcp_url": unreal_mcp_url,
            "pixel_stream_url": pixel_stream_url,
            "mock_mode": bool(unreal_mcp_mock),
            "updated_at": "",
        }
        self._seed_starters()

    def _seed_starters(self) -> None:
        for world in _starter_worlds():
            target = self.worlds_dir / f"{world['world_id']}.json"
            if not target.exists():
                target.write_text(json.dumps(world, indent=2), encoding="utf-8")
        if not self.state_file.exists():
            self.state_file.write_text(
                json.dumps({"active_world_id": "precision_chem_robotics_lab"}, indent=2),
                encoding="utf-8",
            )
        if not self.vm_config_file.exists():
            self.vm_config_file.write_text(json.dumps(self._default_vm, indent=2), encoding="utf-8")

    def _safe_world_path(self, world_id: str) -> Path:
        slug = _slugify(world_id, fallback="")
        if not slug:
            raise ValueError("Invalid world_id.")
        path = (self.worlds_dir / f"{slug}.json").resolve()
        if not path.is_relative_to(self.worlds_dir.resolve()):
            raise ValueError("Invalid world_id path.")
        return path

    def list_worlds(self) -> list[dict[str, Any]]:
        worlds: list[dict[str, Any]] = []
        skip_names = {"state.json", "vm_config.json"}
        for path in sorted(self.worlds_dir.glob("*.json")):
            if path.name in skip_names:
                continue
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(data, dict) and data.get("world_id"):
                    worlds.append(data)
            except Exception as exc:
                logger.warning("Skipping unreadable world file %s: %s", path.name, exc)
        return worlds

    def get_world(self, world_id: str) -> dict[str, Any] | None:
        try:
            path = self._safe_world_path(world_id)
        except ValueError:
            return None
        if not path.is_file():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def get_active_world_id(self) -> str:
        try:
            data = json.loads(self.state_file.read_text(encoding="utf-8"))
            wid = str(data.get("active_world_id") or "").strip()
            if wid and self.get_world(wid) is not None:
                return wid
        except Exception:
            pass
        return "precision_chem_robotics_lab"

    def get_active_world(self) -> dict[str, Any]:
        wid = self.get_active_world_id()
        world = self.get_world(wid)
        if world is not None:
            return world
        worlds = self.list_worlds()
        return worlds[0] if worlds else _starter_worlds()[0]

    def set_active_world(self, world_id: str) -> dict[str, Any]:
        world = self.get_world(world_id)
        if world is None:
            raise FileNotFoundError(f"Unknown world_id: {world_id}")
        self.state_file.write_text(
            json.dumps({"active_world_id": world["world_id"]}, indent=2),
            encoding="utf-8",
        )
        return world

    async def generate_world_from_prompt(
        self,
        *,
        name: str,
        prompt: str,
        vibe_image_bytes: bytes | None = None,
        mime_type: str = "image/jpeg",
        llm_client: Any | None = None,
    ) -> dict[str, Any]:
        clean_name = (name or "Custom Vibe World").strip()[:80]
        clean_prompt = (prompt or "").strip()
        if not clean_prompt:
            raise ValueError("Please provide a short world description prompt.")

        base_slug = _slugify(clean_name, fallback="custom_world")
        world_id = base_slug
        if self._safe_world_path(world_id).exists():
            world_id = f"{base_slug}_{int(time.time()) % 10000}"

        palette = (
            extract_palette_from_image(vibe_image_bytes, n_colors=4)
            if vibe_image_bytes
            else ["#0f172a", "#38bdf8", "#a855f7", "#f59e0b"]
        )

        # Deterministic theme inference from prompt keywords
        low = clean_prompt.lower()
        if any(k in low for k in ("lab", "chem", "robot", "science", "beaker", "research")):
            theme = "lab"
            ue5_preset = "chemistry_lab_realistic"
            mood = "daylight_studio"
            particle_mode = "cleanroom"
            features = ["chemistry_bench", "uv_flask", "robotics_glovebox", "bio_hologram"]
        elif any(k in low for k in ("cyber", "neon", "rain", "tokyo", "blade", "penthouse")):
            theme = "cyberpunk"
            ue5_preset = "cozy_date_lounge"
            mood = "cyber_neon"
            particle_mode = "rain"
            features = ["lounge_sofa", "city_skyline", "holo_table", "bio_hologram"]
        elif any(k in low for k in ("star", "space", "quantum", "observatory", "galaxy", "moon")):
            theme = "observatory"
            ue5_preset = "rooftop_cinema"
            mood = "stargazing"
            particle_mode = "stars"
            features = ["bio_hologram", "lounge_sofa", "star_dome"]
        else:
            theme = "cozy"
            ue5_preset = "cozy_date_lounge"
            mood = "cozy_evening"
            particle_mode = "embers"
            features = ["lounge_sofa", "fireplace", "string_lights", "vinyl_corner"]

        splat_prompt = (
            f"{clean_prompt}. Photorealistic interior lighting, rich material reflections, "
            f"color harmony {', '.join(palette)}, 360 spatial scene for 3D Gaussian Splatting."
        )
        description = clean_prompt

        # Optional LLM enrichment when a real API key is configured
        if llm_client is not None and getattr(llm_client, "api_key", "not-required") not in ("", "not-required"):
            try:
                from core.persona_loader import PersonaConfig
                from brain.llm_client import extract_json_object

                director_persona = PersonaConfig(
                    agent_id="_world_director",
                    display_name="World Director",
                    system_prompt=(
                        "You are a technical 3D environment director. Return STRICT JSON only with keys: "
                        "description (1 sentence), splat_prompt (photorealistic 3D Gaussian Splatting prompt), "
                        "particle_mode (rain|embers|stars|cleanroom), fog_density (0.01-0.05)."
                    ),
                    apple_id_handle="internal://world_director",
                    voice_model_id="kokoro_af_sky",
                    memory_namespace="_world_director",
                )
                kwargs: dict[str, Any] = {
                    "persona": director_persona,
                    "user_message": (
                        f"World Name: {clean_name}\nPrompt: {clean_prompt}\n"
                        f"Extracted vibe palette: {', '.join(palette)}"
                    ),
                    "multi_bubble": False,
                }
                if vibe_image_bytes:
                    kwargs["image_bytes"] = vibe_image_bytes
                    kwargs["image_mime_type"] = mime_type
                reply = await llm_client.generate_reply(**kwargs)
                parsed = extract_json_object(str(reply.get("raw_text") or ""))
                if parsed:
                    if parsed.get("description"):
                        description = str(parsed["description"]).strip()[:300]
                    if parsed.get("splat_prompt"):
                        splat_prompt = str(parsed["splat_prompt"]).strip()[:450]
                    if str(parsed.get("particle_mode") or "") in {"rain", "embers", "stars", "cleanroom"}:
                        particle_mode = str(parsed["particle_mode"])
            except Exception as exc:
                logger.info("World Director LLM enrichment skipped (using deterministic spec): %s", exc)

        world = {
            "world_id": world_id,
            "name": clean_name,
            "theme": theme,
            "mood": mood,
            "ue5_preset": ue5_preset,
            "description": description,
            "prompt": clean_prompt,
            "splat_prompt": splat_prompt,
            "palette": palette,
            "sky_color": palette[0],
            "fog_color": palette[0],
            "fog_density": 0.03 if theme == "cyberpunk" else 0.022,
            "ambient_intensity": 0.72,
            "floor_color": palette[0],
            "accent_color": palette[1] if len(palette) > 1 else "#38bdf8",
            "particle_mode": particle_mode,
            "features": features,
            "assets": [],
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        self._safe_world_path(world_id).write_text(json.dumps(world, indent=2), encoding="utf-8")
        return world

    def save_uploaded_asset(
        self,
        *,
        filename: str,
        raw_bytes: bytes,
        world_id: str | None = None,
    ) -> dict[str, Any]:
        if not raw_bytes:
            raise ValueError("Empty asset file.")
        if len(raw_bytes) > MAX_ASSET_BYTES:
            raise ValueError(f"Asset exceeds {MAX_ASSET_BYTES // (1024 * 1024)} MB limit.")

        safe_name = _sanitize_filename(filename)
        dest = (self.assets_dir / safe_name).resolve()
        if not dest.is_relative_to(self.assets_dir.resolve()):
            raise ValueError("Invalid asset destination.")
        dest.write_bytes(raw_bytes)

        entry = {
            "filename": safe_name,
            "ext": dest.suffix.lower(),
            "size_bytes": len(raw_bytes),
            "url": f"/api/v1/world/assets/{safe_name}",
            "uploaded_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }

        if world_id:
            world = self.get_world(world_id)
            if world is not None:
                assets = [a for a in (world.get("assets") or []) if a.get("filename") != safe_name]
                assets.append(entry)
                world["assets"] = assets
                self._safe_world_path(world["world_id"]).write_text(
                    json.dumps(world, indent=2), encoding="utf-8"
                )
        return entry

    def resolve_asset_path(self, filename: str) -> Path:
        base = Path(filename or "").name
        if not base or base != filename or "/" in filename or "\\" in filename or ".." in filename:
            raise ValueError("Invalid asset filename.")
        path = (self.assets_dir / base).resolve()
        if not path.is_relative_to(self.assets_dir.resolve()) or not path.is_file():
            raise FileNotFoundError(f"Asset not found: {base}")
        return path

    def get_vm_config(self) -> dict[str, Any]:
        try:
            data = json.loads(self.vm_config_file.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return {**self._default_vm, **data}
        except Exception:
            pass
        return dict(self._default_vm)

    async def get_vm_status(self, unreal_client: Any | None = None) -> dict[str, Any]:
        cfg = self.get_vm_config()
        reachable = False
        probe_detail = "Running local M1 WebGL2/WebXR engine (mock UE5 MCP mode)."
        if not cfg["mock_mode"] and cfg.get("unreal_mcp_url"):
            probe_url = str(cfg["unreal_mcp_url"]).rstrip("/")
            try:
                async with httpx.AsyncClient(timeout=3.0) as client:
                    resp = await client.get(probe_url)
                    reachable = resp.status_code < 500
                    probe_detail = f"Cloud UE5 MCP responded HTTP {resp.status_code}"
            except Exception as exc:
                probe_detail = f"Could not reach Cloud UE5 MCP: {exc}"
        return {
            **cfg,
            "reachable": reachable,
            "detail": probe_detail,
            "bootstrap_scripts": {
                "windows_vm": "scripts/setup_ue5_vm.ps1",
                "runpod_linux_stream": "scripts/setup_runpod_ue5.sh",
                "vast_linux_stream": "scripts/setup_vast_ue5_stream.sh",
                "vr_autosave": "scripts/vr_autosave.sh",
                "runpod_cli": "scripts/runpod_vr_pod.py",
            },
            "recommended_regions": ["Toronto (ca-central)", "Montreal", "US-East (Virginia/Ohio)"],
            "unreal_mock_active": bool(getattr(unreal_client, "mock_mode", cfg["mock_mode"])),
        }

    async def configure_vm(
        self,
        *,
        provider: str,
        unreal_mcp_url: str,
        pixel_stream_url: str,
        mock_mode: bool,
        unreal_client: Any | None = None,
    ) -> dict[str, Any]:
        clean_provider = (provider or "local_webxr").strip()
        clean_mcp = (unreal_mcp_url or "").strip()
        clean_stream = (pixel_stream_url or "").strip()
        if clean_mcp and not clean_mcp.startswith(("http://", "https://")):
            raise ValueError("unreal_mcp_url must start with http:// or https://")
        if clean_stream and not clean_stream.startswith(("http://", "https://")):
            raise ValueError("pixel_stream_url must start with http:// or https://")

        cfg = {
            "provider": clean_provider,
            "unreal_mcp_url": clean_mcp,
            "pixel_stream_url": clean_stream,
            "mock_mode": bool(mock_mode),
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        self.vm_config_file.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        if unreal_client is not None:
            unreal_client.base_url = clean_mcp or unreal_client.base_url
            unreal_client.mock_mode = bool(mock_mode)
        return await self.get_vm_status(unreal_client=unreal_client)
