"""Cloud deployment preflight checker for VISI.

Inspects loaded personas, LLM backend credentials (`vast_serverless` vs
`openai_compat`), and messaging bridge configuration (OpenBubbles / Twilio).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from config import Settings, get_settings
from core.persona_loader import PersonaRegistry


def run_preflight_checks(settings: Settings) -> dict[str, Any]:
    warnings: list[str] = []

    registry = PersonaRegistry(settings.personas_dir)
    loaded = registry.load_all()
    persona_ids = sorted(loaded.keys())
    if not persona_ids:
        warnings.append(f"No *.yaml personas found in {settings.personas_dir}.")

    llm_ready = True
    if settings.llm_provider == "vast_serverless":
        if not settings.vast_api_key:
            llm_ready = False
            warnings.append("VAST_API_KEY is empty while LLM_PROVIDER=vast_serverless.")
        if not settings.vast_endpoint_name:
            llm_ready = False
            warnings.append("VAST_ENDPOINT_NAME is empty.")
    else:
        if not settings.llm_base_url:
            llm_ready = False
            warnings.append("LLM_BASE_URL is empty while LLM_PROVIDER=openai_compat.")

    openbubbles_configured = bool(
        settings.openbubbles_server_url
        and "localhost" not in settings.openbubbles_server_url
    )
    twilio_configured = bool(
        settings.twilio_account_sid
        and settings.twilio_auth_token
        and settings.twilio_from_number
    )
    photon_configured = bool(settings.photon_api_key and settings.photon_project_id)
    messaging_ready = openbubbles_configured or twilio_configured or photon_configured
    if not messaging_ready:
        warnings.append(
            "No messaging bridge configured (set PHOTON_API_KEY + PHOTON_PROJECT_ID, a public OPENBUBBLES_SERVER_URL, or TWILIO_*)."
        )

    return {
        "ready": bool(persona_ids) and llm_ready and messaging_ready,
        "warnings": warnings,
        "checks": {
            "personas_dir": str(settings.personas_dir),
            "personas_loaded": persona_ids,
            "llm_provider": settings.llm_provider,
            "llm_ready": llm_ready,
            "text_model": settings.text_model,
            "vast_endpoint_name": settings.vast_endpoint_name,
            "photon_configured": photon_configured,
            "openbubbles_configured": openbubbles_configured,
            "twilio_configured": twilio_configured,
            "memory_backend": settings.mem0_backend,
            "scheduler_enabled": settings.scheduler_enabled,
        },
    }


def main() -> None:
    report = run_preflight_checks(get_settings())
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
