"""RunPod Serverless worker forwarding text and vision jobs to a vLLM endpoint.

Expects job input schema:
{
  "input": {
    "messages": [...],               # OpenAI chat messages list
    "model": "qwen2.5:14b-instruct", # Optional model override
    "temperature": 0.7,
    "max_tokens": 1024,
    "image_base64": "...",           # Optional convenience image for vision jobs
    "mime_type": "image/png"
  }
}
"""

from __future__ import annotations

import os
from typing import Any

import httpx

UPSTREAM_BASE_URL = os.getenv("LLM_BASE_URL", "http://localhost:8001/v1").rstrip("/")
UPSTREAM_API_KEY = os.getenv("LLM_API_KEY", "not-required")
DEFAULT_TEXT_MODEL = os.getenv("TEXT_MODEL", "qwen2.5:14b-instruct")
DEFAULT_VISION_MODEL = os.getenv("VISION_MODEL", "qwen2.5-vl:7b-instruct")


def _build_messages(job_input: dict[str, Any]) -> tuple[list[dict[str, Any]], str]:
    messages = list(job_input.get("messages") or [])
    image_b64 = job_input.get("image_base64")
    if image_b64:
        mime_type = str(job_input.get("mime_type") or "image/png")
        prompt = str(job_input.get("prompt") or "Analyze this image.")
        messages.append(
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{image_b64}"}},
                ],
            }
        )
        default_model = DEFAULT_VISION_MODEL
    else:
        default_model = DEFAULT_TEXT_MODEL

    model = str(job_input.get("model") or default_model)
    return messages, model


def handler(event: dict[str, Any]) -> dict[str, Any]:
    job_input = event.get("input") or {}
    messages, model = _build_messages(job_input)
    if not messages:
        return {"error": "Job input must include non-empty 'messages' or 'image_base64'."}

    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": float(job_input.get("temperature", 0.7)),
        "max_tokens": int(job_input.get("max_tokens", 1024)),
    }
    headers = {"Authorization": f"Bearer {UPSTREAM_API_KEY}"}

    with httpx.Client(timeout=120.0) as client:
        resp = client.post(
            f"{UPSTREAM_BASE_URL}/chat/completions",
            json=payload,
            headers=headers,
        )
        resp.raise_for_status()
        data = resp.json()

    choice = (data.get("choices") or [{}])[0]
    content = (choice.get("message") or {}).get("content", "")
    return {
        "model": model,
        "content": content,
        "usage": data.get("usage", {}),
    }


if __name__ == "__main__":
    import runpod  # type: ignore[import-not-found]

    runpod.serverless.start({"handler": handler})
