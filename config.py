"""Centralized environment-driven configuration for the multi-agent engine.

All paths, endpoints, and model identifiers are loaded from environment
variables or a local `.env` file. No agent identities live here.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for the backend, LLM router, memory, audio, and gateway."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Server & paths
    app_host: str = Field(default="0.0.0.0", alias="APP_HOST")
    app_port: int = Field(default=8000, alias="APP_PORT")
    personas_dir: Path = Field(default=Path("personas"), alias="PERSONAS_DIR")
    extra_personas_dir: Path | None = Field(default=None, alias="EXTRA_PERSONAS_DIR")
    audio_assets_dir: Path = Field(default=Path("assets/audio"), alias="AUDIO_ASSETS_DIR")
    raw_logs_dir: Path = Field(default=Path("raw_logs"), alias="RAW_LOGS_DIR")

    # LLM & Vision router
    llm_provider: Literal["openai_compat", "vast_serverless"] = Field(
        default="openai_compat", alias="LLM_PROVIDER"
    )
    llm_base_url: str = Field(default="http://localhost:11434/v1", alias="LLM_BASE_URL")
    llm_api_key: str = Field(default="not-required", alias="LLM_API_KEY")
    text_model: str = Field(default="qwen2.5:14b-instruct", alias="TEXT_MODEL")
    vision_model: str = Field(default="qwen2.5-vl:7b-instruct", alias="VISION_MODEL")
    llm_timeout_seconds: float = Field(default=90.0, alias="LLM_TIMEOUT_SECONDS")
    llm_max_retries: int = Field(default=2, alias="LLM_MAX_RETRIES")

    # Vast.ai Serverless LLM settings
    vast_api_key: str = Field(default="", alias="VAST_API_KEY")
    vast_endpoint_name: str = Field(
        default="visi-llm-serverless", alias="VAST_ENDPOINT_NAME"
    )
    vast_default_cost: float = Field(default=100.0, alias="VAST_DEFAULT_COST")

    # OpenBubbles / BlueBubbles gateway
    openbubbles_server_url: str = Field(
        default="http://localhost:1234", alias="OPENBUBBLES_SERVER_URL"
    )
    openbubbles_api_password: str = Field(default="", alias="OPENBUBBLES_API_PASSWORD")
    openbubbles_webhook_secret: str = Field(default="", alias="OPENBUBBLES_WEBHOOK_SECRET")
    default_typing_delay_ms: int = Field(default=450, alias="DEFAULT_TYPING_DELAY_MS")
    max_bubble_chars: int = Field(default=280, alias="MAX_BUBBLE_CHARS")

    # Twilio SMS fallback (optional headless phone texting)
    twilio_account_sid: str = Field(default="", alias="TWILIO_ACCOUNT_SID")
    twilio_auth_token: str = Field(default="", alias="TWILIO_AUTH_TOKEN")
    twilio_from_number: str = Field(default="", alias="TWILIO_FROM_NUMBER")

    # Photon Managed iMessage API ($0 Free Tier, no Mac required)
    photon_api_base_url: str = Field(
        default="https://api.photon.codes", alias="PHOTON_API_BASE_URL"
    )
    photon_api_key: str = Field(default="", alias="PHOTON_API_KEY")
    photon_project_id: str = Field(default="", alias="PHOTON_PROJECT_ID")
    photon_webhook_secret: str = Field(default="", alias="PHOTON_WEBHOOK_SECRET")
    photon_default_sender_id: str = Field(default="", alias="PHOTON_DEFAULT_SENDER_ID")
    photon_default_space_id: str = Field(default="", alias="PHOTON_DEFAULT_SPACE_ID")
    photon_clients_json: str = Field(default="", alias="PHOTON_CLIENTS_JSON")

    # Memory / Mem0 / Obsidian Markdown Vault
    mem0_backend: Literal["sqlite_fallback", "obsidian_vault", "mem0_local", "mem0_cloud"] = Field(
        default="sqlite_fallback", alias="MEM0_BACKEND"
    )
    mem0_api_key: str = Field(default="", alias="MEM0_API_KEY")
    mem0_vector_store_path: Path = Field(
        default=Path("data/qdrant"), alias="MEM0_VECTOR_STORE_PATH"
    )
    mem0_sqlite_path: Path = Field(default=Path("data/memory.db"), alias="MEM0_SQLITE_PATH")
    obsidian_vault_path: Path = Field(default=Path("data/vault"), alias="OBSIDIAN_VAULT_PATH")
    mem0_embedding_model: str = Field(
        default="text-embedding-3-small", alias="MEM0_EMBEDDING_MODEL"
    )

    # TTS & Spatial Audio
    tts_provider: Literal["kokoro", "orpheus", "f5_tts", "openai_compat"] = Field(
        default="kokoro", alias="TTS_PROVIDER"
    )
    tts_base_url: str = Field(
        default="http://localhost:8880/v1/audio/speech", alias="TTS_BASE_URL"
    )
    tts_api_key: str = Field(default="", alias="TTS_API_KEY")
    audio_sample_rate: int = Field(default=24000, alias="AUDIO_SAMPLE_RATE")
    audio_crossfade_ms: int = Field(default=120, alias="AUDIO_CROSSFADE_MS")

    # Scheduler
    scheduler_enabled: bool = Field(default=True, alias="SCHEDULER_ENABLED")
    scheduler_timezone: str = Field(default="UTC", alias="SCHEDULER_TIMEZONE")
    passive_learning_interval: int = Field(default=6, alias="PASSIVE_LEARNING_INTERVAL")

    # RunPod Serverless (optional)
    runpod_api_key: str = Field(default="", alias="RUNPOD_API_KEY")
    runpod_endpoint_id: str = Field(default="", alias="RUNPOD_ENDPOINT_ID")

    # VR Avatar Bridge (VRChat OSC 9000/9001 & Resonite)
    vrchat_osc_host: str = Field(default="127.0.0.1", alias="VRCHAT_OSC_HOST")
    vrchat_osc_send_port: int = Field(default=9000, alias="VRCHAT_OSC_SEND_PORT")
    vrchat_osc_recv_port: int = Field(default=9001, alias="VRCHAT_OSC_RECV_PORT")
    resonite_osc_host: str = Field(default="127.0.0.1", alias="RESONITE_OSC_HOST")
    resonite_osc_port: int = Field(default=9010, alias="RESONITE_OSC_PORT")

    # Unreal Engine 5.8/5.9 MCP Server & VISI World Director
    unreal_mcp_url: str = Field(default="http://127.0.0.1:8000/mcp", alias="UNREAL_MCP_URL")
    unreal_mcp_mock: bool = Field(default=True, alias="UNREAL_MCP_MOCK")
    vr_worlds_dir: Path = Field(default=Path("data/vr_worlds"), alias="VR_WORLDS_DIR")
    vr_pixel_stream_url: str = Field(default="", alias="VR_PIXEL_STREAM_URL")

    # Neural Video Avatar Bridge (FaceTime-style calls)
    avatar_provider: Literal["mock", "liveportrait", "musetalk", "heygen", "simli"] = Field(
        default="mock", alias="AVATAR_PROVIDER"
    )
    avatar_api_url: str = Field(default="", alias="AVATAR_API_URL")
    avatar_api_key: str = Field(default="", alias="AVATAR_API_KEY")
    audio2face_url: str = Field(default="", alias="AUDIO2FACE_URL")

    # Personal Finance & Investment Audit Portal
    finance_data_dir: Path = Field(default=Path("data/finance"), alias="FINANCE_DATA_DIR")
    finance_encryption_key: str = Field(default="", alias="FINANCE_ENCRYPTION_KEY")
    finance_session_secret: str = Field(default="", alias="FINANCE_SESSION_SECRET")
    finance_timezone: str = Field(default="America/Toronto", alias="FINANCE_TIMEZONE")
    finance_bank_close_hour: int = Field(default=17, alias="FINANCE_BANK_CLOSE_HOUR")
    finance_bank_reminder_lead_minutes: int = Field(
        default=90, alias="FINANCE_BANK_REMINDER_LEAD_MINUTES"
    )
    finance_default_tax_rate: float = Field(default=0.25, alias="FINANCE_DEFAULT_TAX_RATE")
    finance_poll_interval_minutes: int = Field(default=30, alias="FINANCE_POLL_INTERVAL_MINUTES")
    snaptrade_client_id: str = Field(default="", alias="SNAPTRADE_CLIENT_ID")
    snaptrade_consumer_key: str = Field(default="", alias="SNAPTRADE_CONSUMER_KEY")

    # Health Hub (Apple iOS Health & Photo Calorie Estimator) + Morning News Show
    health_data_dir: Path = Field(default=Path("data/health"), alias="HEALTH_DATA_DIR")
    news_show_data_dir: Path = Field(default=Path("data/news_show"), alias="NEWS_SHOW_DATA_DIR")
    venice_api_key: str = Field(default="", alias="VENICE_API_KEY")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance loaded from environment / `.env`."""
    return Settings()
