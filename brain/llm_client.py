"""Async OpenAI-compatible LLM & Vision Router with multi-bubble chunking."""

from __future__ import annotations

import base64
import json
import logging
import re
import time
from typing import Any, Sequence

from openai import AsyncOpenAI

from config import Settings
from core.persona_loader import PersonaConfig

logger = logging.getLogger(__name__)

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL | re.IGNORECASE)


def _clean_model_output(text: str) -> str:
    """Strip hidden `<think>...</think>` reasoning blocks and trim whitespace."""
    if not text:
        return ""
    return _THINK_BLOCK_RE.sub("", text).strip()


def extract_json_object(raw_text: str) -> dict[str, Any] | None:
    """Best-effort extraction of a JSON object from model output."""
    if not raw_text:
        return None
    cleaned = raw_text.strip()
    cleaned = _CODE_FENCE_RE.sub("", cleaned).strip()
    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        pass

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        try:
            parsed = json.loads(cleaned[start : end + 1])
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            return None
    return None


def _split_long_segment(text: str, max_chars: int) -> list[str]:
    """Split a segment longer than `max_chars` along sentence or word boundaries."""
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()]
    chunks: list[str] = []
    current = ""

    for sentence in sentences:
        if len(sentence) <= max_chars:
            candidate = f"{current} {sentence}".strip() if current else sentence
            if len(candidate) <= max_chars:
                current = candidate
            else:
                if current:
                    chunks.append(current)
                current = sentence
            continue

        # Flush current buffer before breaking an oversized single sentence
        if current:
            chunks.append(current)
            current = ""

        words = sentence.split()
        line = ""
        for word in words:
            if not line:
                if len(word) <= max_chars:
                    line = word
                else:
                    # Hard-slice unbroken ultra-long token
                    for i in range(0, len(word), max_chars):
                        chunks.append(word[i : i + max_chars])
            elif len(line) + 1 + len(word) <= max_chars:
                line = f"{line} {word}"
            else:
                chunks.append(line)
                line = word
        if line:
            chunks.append(line)

    if current:
        chunks.append(current)
    return chunks


def chunk_into_bubbles(text: str, max_chars: int = 280) -> list[str]:
    """Split a long reply into natural, paced messaging bubbles.

    Splits on explicit ``||`` delimiters and blank-line paragraph breaks first,
    then packs sentences up to ``max_chars``, falling back to word boundaries.
    """
    if not text or not text.strip():
        return []
    if max_chars <= 0:
        raise ValueError("max_chars must be positive.")

    # Normalize explicit delimiters and paragraph breaks
    parts: list[str] = []
    for raw_part in text.split("||"):
        for paragraph in re.split(r"\n\s*\n", raw_part):
            cleaned = paragraph.strip()
            if cleaned:
                parts.append(cleaned)

    bubbles: list[str] = []
    for part in parts:
        if len(part) <= max_chars:
            bubbles.append(part)
        else:
            bubbles.extend(_split_long_segment(part, max_chars))
    return [b.strip() for b in bubbles if b.strip()]


class VastServerlessTransport:
    """Async adapter routing OpenAI-style chat payloads to Vast.ai Serverless."""

    def __init__(
        self,
        api_key: str,
        endpoint_name: str = "visi-llm-serverless",
        default_cost: float = 100.0,
        sdk_client: Any | None = None,
    ) -> None:
        self.api_key = api_key
        self.endpoint_name = endpoint_name
        self.default_cost = default_cost
        self._sdk_client = sdk_client

    def _create_sdk_client(self) -> Any:
        if not self.api_key:
            raise RuntimeError(
                "VAST_API_KEY must be set when LLM_PROVIDER='vast_serverless'."
            )
        try:
            from vastai import Serverless  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "The 'vastai' package is required for LLM_PROVIDER='vast_serverless'. "
                "Install it with: pip install vastai"
            ) from exc
        return Serverless(api_key=self.api_key)

    @staticmethod
    def _extract_content(response: Any) -> str:
        """Normalize content from top-level or nested Vast PyWorker responses."""
        if isinstance(response, str):
            try:
                parsed = json.loads(response)
            except json.JSONDecodeError:
                return response.strip()
            if isinstance(parsed, dict):
                response = parsed
            else:
                return response.strip()
        if not isinstance(response, dict):
            return str(response or "").strip()
        body = response.get("response")
        if isinstance(body, str):
            try:
                parsed_body = json.loads(body)
            except json.JSONDecodeError:
                return body.strip()
            body = parsed_body if isinstance(parsed_body, dict) else response
        elif not isinstance(body, dict):
            body = response
        choices = body.get("choices") or []
        if not choices:
            return str(body.get("content") or body.get("text") or "").strip()
        message = choices[0].get("message") or {}
        content = message.get("content")
        if isinstance(content, list):
            return "".join(
                part.get("text", "") if isinstance(part, dict) else str(part)
                for part in content
            ).strip()
        if content is not None:
            return str(content).strip()
        return str(choices[0].get("text") or "").strip()

    async def chat_completion(
        self,
        messages: list[dict[str, Any]],
        model: str,
        temperature: float = 0.7,
        max_tokens: int = 1024,
        response_format: dict[str, Any] | None = None,
    ) -> str:
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if response_format is not None:
            payload["response_format"] = response_format

        async def _invoke(sdk: Any) -> Any:
            endpoint = await sdk.get_endpoint(name=self.endpoint_name)
            return await endpoint.request(
                "/v1/chat/completions",
                {"input": payload},
                cost=self.default_cost,
            )

        started = time.monotonic()
        logger.info(
            "VastServerless request start endpoint=%s model=%s",
            self.endpoint_name,
            model,
        )
        try:
            if self._sdk_client is not None:
                if hasattr(self._sdk_client, "__aenter__") and hasattr(
                    self._sdk_client, "__aexit__"
                ):
                    async with self._sdk_client as sdk:
                        response = await _invoke(sdk)
                else:
                    response = await _invoke(self._sdk_client)
            else:
                async with self._create_sdk_client() as sdk:
                    response = await _invoke(sdk)
        except Exception:
            logger.exception(
                "VastServerless request failed endpoint=%s model=%s elapsed=%.2fs",
                self.endpoint_name,
                model,
                time.monotonic() - started,
            )
            raise

        content = self._extract_content(response)
        logger.info(
            "VastServerless request complete endpoint=%s elapsed=%.2fs chars=%d",
            self.endpoint_name,
            time.monotonic() - started,
            len(content),
        )
        if not content:
            logger.warning(
                "VastServerless returned empty content; response_preview=%s",
                str(response)[:300],
            )
        return content


class LLMClient:
    """Async router targeting OpenAI-compatible backends or Vast.ai Serverless."""

    def __init__(
        self,
        settings: Settings,
        client: AsyncOpenAI | None = None,
        vast_transport: VastServerlessTransport | None = None,
    ) -> None:
        self.settings = settings
        self.text_model = settings.text_model
        self.vision_model = settings.vision_model
        self._vast_transport = vast_transport
        if self._vast_transport is None and settings.llm_provider == "vast_serverless":
            self._vast_transport = VastServerlessTransport(
                api_key=settings.vast_api_key,
                endpoint_name=settings.vast_endpoint_name,
                default_cost=settings.vast_default_cost,
            )
        self._client = client or (
            None
            if self._vast_transport is not None
            else AsyncOpenAI(
                base_url=settings.llm_base_url,
                api_key=settings.llm_api_key or "not-required",
                timeout=settings.llm_timeout_seconds,
                max_retries=settings.llm_max_retries,
            )
        )

    async def chat_completion(
        self,
        messages: list[dict[str, Any]],
        model: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 1024,
        response_format: dict[str, Any] | None = None,
    ) -> str:
        target_model = model or self.text_model
        if self._vast_transport is not None:
            return await self._vast_transport.chat_completion(
                messages=messages,
                model=target_model,
                temperature=temperature,
                max_tokens=max_tokens,
                response_format=response_format,
            )

        assert self._client is not None
        kwargs: dict[str, Any] = {
            "model": target_model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if response_format is not None:
            kwargs["response_format"] = response_format
        if "venice.ai" in (self.settings.llm_base_url or "").lower():
            kwargs["extra_body"] = {
                "venice_parameters": {
                    "include_venice_system_prompt": False,
                    "disable_thinking": True,
                    "strip_thinking_response": True,
                }
            }

        response = await self._client.chat.completions.create(**kwargs)
        choice = response.choices[0]
        msg = choice.message
        content = msg.content
        if isinstance(content, list):
            raw_text = "".join(
                part.get("text", "") if isinstance(part, dict) else str(part)
                for part in content
            )
        else:
            raw_text = content or ""
        cleaned = _clean_model_output(raw_text)

        finish_reason = getattr(choice, "finish_reason", None)
        reasoning = getattr(msg, "reasoning_content", None)
        refusal = getattr(msg, "refusal", None)
        usage = getattr(response, "usage", None)
        log_fn = logger.warning if not cleaned else logger.info
        log_fn(
            "LLM completion model=%s finish_reason=%s content_len=%d reasoning_len=%d has_refusal=%s prompt_tokens=%s completion_tokens=%s",
            target_model,
            finish_reason,
            len(cleaned),
            len(reasoning) if isinstance(reasoning, str) else 0,
            bool(refusal),
            getattr(usage, "prompt_tokens", None),
            getattr(usage, "completion_tokens", None),
        )
        return cleaned

    async def generate_reply(
        self,
        persona: PersonaConfig,
        user_message: str,
        memory_context: Sequence[str] | None = None,
        history: Sequence[dict[str, str]] | None = None,
        multi_bubble: bool = True,
        max_bubble_chars: int | None = None,
        temperature: float = 0.7,
        image_bytes: bytes | None = None,
        image_mime_type: str = "image/jpeg",
    ) -> dict[str, Any]:
        """Generate a persona-consistent reply, optionally with an attached photo."""
        extra_sections: list[str] = []
        if memory_context:
            bullets = "\n".join(f"- {item.strip()}" for item in memory_context if item.strip())
            if bullets:
                extra_sections.append(f"Relevant Memory Context:\n{bullets}")

        if multi_bubble:
            extra_sections.append(
                "Messaging format: separate distinct conversational thoughts with `||` "
                "so they can be sent as paced text bubbles."
            )

        system_prompt = persona.render_system_prompt("\n\n".join(extra_sections))
        messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
        if history:
            messages.extend(history)

        prompt_text = (user_message or "").strip() or (
            "What do you see in this photo? Respond naturally as yourself."
            if image_bytes
            else ""
        )
        if image_bytes:
            encoded = base64.b64encode(image_bytes).decode("ascii")
            data_url = f"data:{image_mime_type or 'image/jpeg'};base64,{encoded}"
            user_content: Any = [
                {"type": "text", "text": prompt_text},
                {"type": "image_url", "image_url": {"url": data_url}},
            ]
            target_model = self.vision_model
        else:
            user_content = prompt_text
            target_model = self.text_model

        messages.append({"role": "user", "content": user_content})

        raw = await self.chat_completion(
            messages=messages,
            model=target_model,
            temperature=temperature,
            max_tokens=1536,
        )
        if not raw:
            logger.warning(
                "LLMClient.generate_reply returned empty content on attempt 1; retrying with trimmed history."
            )
            retry_messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
            if history:
                retry_messages.extend(list(history)[-6:])
            retry_messages.append({"role": "user", "content": user_content})
            raw = await self.chat_completion(
                messages=retry_messages,
                model=target_model,
                temperature=min(max(temperature + 0.15, 0.7), 1.0),
                max_tokens=1536,
            )

        cleaned = _clean_model_output(raw)
        limit = max_bubble_chars or self.settings.max_bubble_chars
        bubbles = (
            chunk_into_bubbles(cleaned, max_chars=limit)
            if multi_bubble
            else ([cleaned] if cleaned else [])
        )
        return {"raw_text": cleaned, "bubbles": bubbles}

    async def vision_completion(
        self,
        image_bytes: bytes,
        prompt: str,
        system_prompt: str = "",
        mime_type: str = "image/png",
        model: str | None = None,
        max_tokens: int = 1500,
    ) -> str:
        """Send an image + prompt to the configured multimodal `VISION_MODEL`."""
        encoded = base64.b64encode(image_bytes).decode("ascii")
        data_url = f"data:{mime_type};base64,{encoded}"

        messages: list[dict[str, Any]] = []
        if system_prompt.strip():
            messages.append({"role": "system", "content": system_prompt.strip()})
        messages.append(
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ],
            }
        )
        return await self.chat_completion(
            messages=messages,
            model=model or self.vision_model,
            temperature=0.2,
            max_tokens=max_tokens,
        )

    async def grade_handwriting(
        self,
        persona: PersonaConfig,
        image_bytes: bytes,
        subject_hint: str = "",
        student_note: str = "",
        simulator_context: str = "",
        mime_type: str = "image/png",
    ) -> dict[str, Any]:
        """Grade handwritten STEM work using the active agent's persona and vision model."""
        rubric_prompt = (
            "Carefully inspect the handwritten student work in this image and grade it "
            "step-by-step. Return ONLY valid JSON with this exact schema:\n"
            "{\n"
            '  "summary": "Brief overall assessment",\n'
            '  "final_verdict": "correct" | "partial" | "needs_revision",\n'
            '  "steps": [\n'
            '    {"step": 1, "work_observed": "...", "status": "correct" | "error" | "hint", "feedback": "..."}\n'
            "  ],\n"
            '  "next_hint": "One encouraging next step or guiding question"\n'
            "}"
        )
        context_lines: list[str] = []
        if subject_hint.strip():
            context_lines.append(f"Subject: {subject_hint.strip()}")
        if simulator_context.strip():
            context_lines.append(f"Active simulator tab: {simulator_context.strip()}")
        if student_note.strip():
            context_lines.append(f"Student note: {student_note.strip()}")
        if context_lines:
            rubric_prompt = "\n".join(context_lines) + "\n\n" + rubric_prompt

        raw = await self.vision_completion(
            image_bytes=image_bytes,
            prompt=rubric_prompt,
            system_prompt=persona.render_system_prompt(),
            mime_type=mime_type,
        )
        parsed = extract_json_object(raw)
        if parsed is None:
            return {
                "summary": raw[:280] if raw else "Feedback generated.",
                "final_verdict": "partial",
                "steps": [],
                "next_hint": "",
                "raw_feedback": raw,
            }

        steps = parsed.get("steps")
        if not isinstance(steps, list):
            steps = []

        return {
            "summary": str(parsed.get("summary", "")).strip(),
            "final_verdict": str(parsed.get("final_verdict", "partial")).strip(),
            "steps": steps,
            "next_hint": str(parsed.get("next_hint", "")).strip(),
            "raw_feedback": raw,
        }
