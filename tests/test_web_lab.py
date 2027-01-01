"""Tests for the iPad Interactive STEM Lab UI and vision handwriting grader API."""

from __future__ import annotations

import base64

from .conftest import make_test_png_bytes


def test_lab_page_and_metadata_endpoints(app_client) -> None:
    client, _app = app_client

    page = client.get("/lab")
    assert page.status_code == 200
    html = page.text
    assert "Excalidraw" in html
    assert "PhET" in html
    assert "Falstad" in html
    assert "Desmos" in html
    assert "Submit Work" in html

    personas = client.get("/api/lab/personas")
    assert personas.status_code == 200
    ids = [p["agent_id"] for p in personas.json()["personas"]]
    assert "test_tutor" in ids

    sims = client.get("/api/lab/simulators")
    assert sims.status_code == 200
    sim_ids = [s["id"] for s in sims.json()["simulators"]]
    assert sim_ids == ["phet", "falstad", "desmos"]


def test_grade_endpoint_with_multipart_png(app_client) -> None:
    client, app = app_client
    png_bytes = make_test_png_bytes()

    resp = client.post(
        "/api/lab/grade",
        data={
            "agent_id": "test_tutor",
            "subject": "mathematics",
            "student_note": "Check my final value",
            "simulator_tab": "desmos",
        },
        files={"image": ("work.png", png_bytes, "image/png")},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["agent_id"] == "test_tutor"
    assert body["final_verdict"] == "correct"
    assert len(body["steps"]) == 2

    # Vision model received persona prompt and image payload
    vcalls = app.state.llm_client.vision_calls
    assert len(vcalls) == 1
    assert vcalls[0]["agent_id"] == "test_tutor"
    assert vcalls[0]["image_size"] == len(png_bytes)
    assert "Socratic STEM tutor" in vcalls[0]["system_prompt"]

    # Grading summary logged to test_tutor's isolated namespace
    memories = app.state.memory_store.get_recent_memories("ns_test_tutor")
    assert any("STEM Lab grade" in m.text for m in memories)


def test_grade_endpoint_accepts_base64_and_validates_errors(app_client) -> None:
    client, _app = app_client
    b64 = base64.b64encode(make_test_png_bytes()).decode("ascii")

    ok = client.post(
        "/api/lab/grade",
        data={"agent_id": "test_tutor", "image_base64": f"data:image/png;base64,{b64}"},
    )
    assert ok.status_code == 200

    missing_agent = client.post(
        "/api/lab/grade",
        data={"agent_id": "does_not_exist", "image_base64": b64},
    )
    assert missing_agent.status_code == 404

    bad_image = client.post(
        "/api/lab/grade",
        data={"agent_id": "test_tutor"},
        files={"image": ("bad.png", b"not-a-real-png", "image/png")},
    )
    assert bad_image.status_code == 400
