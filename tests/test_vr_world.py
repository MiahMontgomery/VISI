"""Tests for VISI World v1: science solvers, world director, asset uploads, and FastAPI routes."""

from __future__ import annotations

import asyncio
import io
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
from PIL import Image
import pytest

from config import Settings
from core.persona_loader import PersonaConfig, PersonaRegistry
from main import create_app
from vr.science_engine import (
    plan_glovebox_sequence,
    simulate_bio_math,
    simulate_chemistry_reaction,
    solve_robot_arm_ik,
)
from vr.world_director import WorldDirector


class _DummyLLM:
    api_key = "not-required"

    async def generate_reply(self, **_kwargs: Any) -> dict[str, Any]:
        return {"raw_text": "Looks awesome in the lab!", "bubbles": ["Looks awesome in the lab!"]}


def _make_png_bytes(color: tuple[int, int, int] = (20, 180, 220)) -> bytes:
    img = Image.new("RGB", (64, 64), color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_chemistry_presets_and_physics() -> None:
    oil = simulate_chemistry_reaction(preset="oil_water_convection", molarity_a=0.85, molarity_b=0.80, elapsed_s=5.0)
    assert oil["gas_rate_ml_s"] > 0
    assert 1.0 <= oil["ph"] <= 14.0
    assert oil["fluid_visuals"]["droplet_count"] >= 18

    macro = simulate_chemistry_reaction(preset="macro_acid_base_droplet", molarity_a=0.01, molarity_b=0.5, elapsed_s=20.0)
    assert macro["diffusion_radius_mm"] > 0
    assert 1.0 <= macro["ph"] <= 13.0

    uv_early = simulate_chemistry_reaction(preset="uv_chemiluminescence", uv_365nm=True, elapsed_s=2.0)
    uv_late = simulate_chemistry_reaction(preset="uv_chemiluminescence", uv_365nm=True, elapsed_s=60.0)
    assert uv_early["glow_intensity"] > uv_late["glow_intensity"]
    assert uv_early["emission_nm"] in (425, 515)

    neut = simulate_chemistry_reaction(preset="neutralization_titration", molarity_a=1.0, molarity_b=1.0, volume_ml=200.0)
    assert neut["delta_t_c"] > 0  # exothermic neutralization raises temperature
    assert 6.5 <= neut["ph"] <= 7.5


def test_robotics_ik_and_glovebox_sequence() -> None:
    res = solve_robot_arm_ik(0.34, 0.05, 0.14, payload_kg=0.05)
    assert res["reachable"] is True
    assert res["position_error_m"] < 0.015
    assert len(res["joint_angles_rad"]) == 4
    assert len(res["joint_positions_m"]) == 5
    assert res["joint_torques_nm"]["shoulder"] >= 0.0

    seq = plan_glovebox_sequence(["A1", "A6", "D6", "H12"])
    assert seq["wells"] == ["A1", "A6", "D6", "H12"]
    assert seq["waypoint_count"] == 12
    for wp in seq["waypoints"]:
        assert wp["reachable"] is True
        assert wp["position_error_m"] < 0.015


def test_bio_math_models() -> None:
    dna = simulate_bio_math(mode="dna", base_pairs=24)
    assert dna["base_pairs"] == 24
    assert len(dna["rungs"]) == 24
    assert dna["rise_angstrom"] == 3.4

    orb = simulate_bio_math(mode="orbital", orbital="2p_z")
    assert orb["point_count"] > 50
    assert orb["orbital"] == "2p_z"

    ode = simulate_bio_math(mode="lotka_volterra", steps=40)
    assert len(ode["series"]) == 40
    assert ode["series"][0]["prey"] > 0


def test_world_director_persistence_and_security(tmp_path: Path) -> None:
    director = WorldDirector(worlds_dir=tmp_path / "vr_worlds")
    starters = director.list_worlds()
    ids = {w["world_id"] for w in starters}
    assert {
        "precision_chem_robotics_lab",
        "cyberpunk_rainy_penthouse",
        "cozy_imvu_candlelit_loft",
        "quantum_observatory_deck",
    }.issubset(ids)

    generated = asyncio.run(
        director.generate_world_from_prompt(
            name="Neon Rain Loft",
            prompt="Cyberpunk rainy penthouse with orchids and warm lamps",
            vibe_image_bytes=_make_png_bytes((240, 60, 160)),
        )
    )
    assert generated["theme"] == "cyberpunk"
    assert len(generated["palette"]) >= 1
    assert director.get_world(generated["world_id"]) is not None

    asset = director.save_uploaded_asset(
        filename="my_scan.glb",
        raw_bytes=b"glTF-dummy-bytes",
        world_id=generated["world_id"],
    )
    assert asset["url"].endswith("/my_scan.glb")
    assert director.resolve_asset_path("my_scan.glb").is_file()

    with pytest.raises(ValueError):
        director.save_uploaded_asset(filename="bad.exe", raw_bytes=b"nope")
    with pytest.raises(ValueError):
        director.resolve_asset_path("../secret.txt")


def test_world_router_endpoints(tmp_path: Path) -> None:
    personas_dir = tmp_path / "personas"
    personas_dir.mkdir()
    (personas_dir / "alpha_bot.yaml").write_text(
        "agent_id: alpha_bot\n"
        "display_name: Alpha\n"
        "system_prompt: You are a friendly science companion.\n"
        "apple_id_handle: '+15550001111'\n"
        "voice_model_id: kokoro_af_sky\n"
        "memory_namespace: ns_alpha\n",
        encoding="utf-8",
    )
    reg = PersonaRegistry(personas_dir)

    cfg = Settings(
        _env_file=None,
        PERSONAS_DIR=personas_dir,
        MEM0_BACKEND="sqlite_fallback",
        MEM0_SQLITE_PATH=tmp_path / "mem.db",
        OBSIDIAN_VAULT_PATH=tmp_path / "vault",
        FINANCE_DATA_DIR=tmp_path / "fin",
        HEALTH_DATA_DIR=tmp_path / "hlth",
        NEWS_SHOW_DATA_DIR=tmp_path / "show",
        VR_WORLDS_DIR=tmp_path / "vr_worlds",
        SCHEDULER_ENABLED=False,
        UNREAL_MCP_MOCK=True,
    )
    app = create_app(settings=cfg, persona_registry=reg, llm_client=_DummyLLM())
    client = TestClient(app)

    assert client.get("/world").status_code == 200

    presets = client.get("/api/v1/world/presets")
    assert presets.status_code == 200
    assert len(presets.json()["worlds"]) == 4

    chem = client.post("/api/v1/world/sim/chemistry", json={"preset": "uv_chemiluminescence", "uv_365nm": True})
    assert chem.status_code == 200
    assert chem.json()["uv_365nm"] is True

    rob = client.post("/api/v1/world/sim/robotics", json={"mode": "sequence", "wells": ["A1", "B2"]})
    assert rob.status_code == 200
    assert rob.json()["waypoint_count"] == 6

    bio = client.post("/api/v1/world/sim/bio-math", json={"mode": "dna", "base_pairs": 16})
    assert bio.status_code == 200
    assert bio.json()["base_pairs"] == 16

    gen = client.post(
        "/api/v1/world/generate",
        data={"name": "Cozy Moon Attic", "prompt": "Cozy stargazing loft with golden lamps"},
        files={"vibe_image": ("vibe.png", _make_png_bytes((240, 170, 60)), "image/png")},
    )
    assert gen.status_code == 200
    assert gen.json()["status"] == "generated"

    chat = client.post(
        "/api/v1/world/chat",
        json={"agent_id": "alpha_bot", "message": "How does the UV flask look?"},
    )
    assert chat.status_code == 200
    assert chat.json()["display_name"] == "Alpha"
    assert chat.json()["viseme_count"] > 0

    vm_get = client.get("/api/v1/world/vm/status")
    assert vm_get.status_code == 200
    scripts = vm_get.json()["bootstrap_scripts"]
    assert scripts["runpod_linux_stream"] == "scripts/setup_runpod_ue5.sh"
    assert scripts["vr_autosave"] == "scripts/vr_autosave.sh"
    vm_set = client.post(
        "/api/v1/world/vm/connect",
        json={
            "provider": "runpod_rtx4090",
            "unreal_mcp_url": "http://127.0.0.1:8000/mcp",
            "pixel_stream_url": "http://127.0.0.1:8088",
            "mock_mode": True,
        },
    )
    assert vm_set.status_code == 200
    assert vm_set.json()["vm"]["provider"] == "runpod_rtx4090"

    bad_asset = client.post(
        "/api/v1/world/assets/upload",
        files={"file": ("evil.sh", b"echo hi", "text/plain")},
    )
    assert bad_asset.status_code == 400


def test_runpod_vr_pod_helpers_and_autosave(tmp_path: Path) -> None:
    import subprocess
    from scripts.runpod_vr_pod import build_deploy_input, format_gpu_pricing

    sample_gpus = [
        {
            "id": "NVIDIA GeForce RTX 4090",
            "displayName": "RTX 4090",
            "memoryInGb": 24,
            "securePrice": 0.69,
            "communityPrice": 0.39,
            "secureSpotPrice": 0.35,
            "communitySpotPrice": 0.24,
            "lowestPrice": {"uninterruptablePrice": 0.39, "minimumBidPrice": 0.24, "stockStatus": "High"},
        },
        {
            "id": "NVIDIA A40",
            "displayName": "A40",
            "memoryInGb": 48,
            "securePrice": 0.79,
            "communityPrice": 0.49,
            "lowestPrice": {"uninterruptablePrice": 0.49, "minimumBidPrice": 0.29, "stockStatus": "Medium"},
        },
    ]
    matched = format_gpu_pricing(sample_gpus, "RTX 4090")
    assert len(matched) == 1
    assert matched[0]["community_on_demand_hr"] == 0.39
    assert matched[0]["lowest_spot_hr"] == 0.24

    payload = build_deploy_input(
        name="visi-ue5-world",
        gpu_type_id="NVIDIA GeForce RTX 4090",
        cloud_type="COMMUNITY",
        volume_gb=100,
        container_disk_gb=40,
        network_volume_id="vol_12345",
        image_name="runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04",
    )
    assert payload["networkVolumeId"] == "vol_12345"
    assert payload["volumeInGb"] == 0
    assert "8088/http" in payload["ports"]

    # Verify vr_autosave.sh --once creates a snapshot of vr_worlds & UE5 config
    app_dir = tmp_path / "VISI"
    (app_dir / "data" / "vr_worlds").mkdir(parents=True)
    (app_dir / "data" / "vr_worlds" / "state.json").write_text('{"active_world_id": "test"}', encoding="utf-8")
    ue_dir = tmp_path / "UE5Project"
    (ue_dir / "Config").mkdir(parents=True)
    (ue_dir / "Config" / "DefaultEditorPerProjectUserSettings.ini").write_text("bAutoSaveEnable=True\n", encoding="utf-8")
    backup_dir = tmp_path / "backups"

    script = Path(__file__).resolve().parent.parent / "scripts" / "vr_autosave.sh"
    res = subprocess.run(
        ["bash", str(script), "--once"],
        env={
            "PATH": "/usr/bin:/bin",
            "WORKSPACE_DIR": str(tmp_path),
            "APP_DIR": str(app_dir),
            "UE_PROJECT_DIR": str(ue_dir),
            "BACKUP_DIR": str(backup_dir),
        },
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Snapshot (manual) saved" in res.stdout
    snapshots = list(backup_dir.glob("snapshot_*"))
    assert len(snapshots) == 1
    assert (snapshots[0] / "vr_worlds" / "state.json").is_file()
    assert (snapshots[0] / "ue5" / "Config" / "DefaultEditorPerProjectUserSettings.ini").is_file()

