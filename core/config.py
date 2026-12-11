from __future__ import annotations

import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class ProviderSpec:
    name: str
    display_name: str
    kind: str  # "gemini" | "openai_compat"
    api_key_env: str
    models_env: str
    default_models: tuple[str, ...]
    base_url: str = ""
    extra_headers: tuple[tuple[str, str], ...] = ()


PROVIDER_SPECS: tuple[ProviderSpec, ...] = (
    ProviderSpec(
        name="gemini",
        display_name="Google Gemini",
        kind="gemini",
        api_key_env="GEMINI_API_KEY",
        models_env="GEMINI_MODELS",
        default_models=(
            "gemini-4-hydrogen",
            "gemini-3.6-flash",
            "gemini-3.5-flash",
            "gemini-3.7-flash",
            "gemini-3.5-flash-lite",
        ),
    ),
    ProviderSpec(
        name="groq",
        display_name="Groq (Free)",
        kind="openai_compat",
        api_key_env="GROQ_API_KEY",
        models_env="GROQ_MODELS",
        base_url="https://api.groq.com/openai/v1/chat/completions",
        default_models=(
            "llama-3.3-70b-versatile",
            "qwen/qwen3-32b",
            "llama-3.1-8b-instant",
        ),
    ),
    ProviderSpec(
        name="openrouter",
        display_name="OpenRouter (Free)",
        kind="openai_compat",
        api_key_env="OPENROUTER_API_KEY",
        models_env="OPENROUTER_MODELS",
        base_url="https://openrouter.ai/api/v1/chat/completions",
        default_models=(
            "openrouter/free",
            "meta-llama/llama-3.3-70b-instruct:free",
            "google/gemma-3-27b-it:free",
            "mistralai/mistral-small-3.1-24b-instruct:free",
        ),
        extra_headers=(
            ("HTTP-Referer", "https://job-affinity-analyzer.local"),
            ("X-Title", "Job Affinity Analyzer"),
        ),
    ),
    ProviderSpec(
        name="mistral",
        display_name="Mistral AI (Free)",
        kind="openai_compat",
        api_key_env="MISTRAL_API_KEY",
        models_env="MISTRAL_MODELS",
        base_url="https://api.mistral.ai/v1/chat/completions",
        default_models=(
            "mistral-small-latest",
            "open-mistral-nemo",
        ),
    ),
    ProviderSpec(
        name="cerebras",
        display_name="Cerebras (Free)",
        kind="openai_compat",
        api_key_env="CEREBRAS_API_KEY",
        models_env="CEREBRAS_MODELS",
        base_url="https://api.cerebras.ai/v1/chat/completions",
        default_models=(
            "llama-3.3-70b",
            "llama3.1-8b",
        ),
    ),
)


def get_provider_models(spec: ProviderSpec) -> list[str]:
    override = os.getenv(spec.models_env, "").strip()
    if override:
        parsed = [m.strip() for m in override.split(",") if m.strip()]
        if parsed:
            return parsed
    return list(spec.default_models)


def get_active_providers() -> list[tuple[ProviderSpec, str, list[str]]]:
    """Returns list of (spec, api_key, models) for all providers configured via env."""
    load_dotenv(override=False)
    active: list[tuple[ProviderSpec, str, list[str]]] = []
    for spec in PROVIDER_SPECS:
        api_key = os.getenv(spec.api_key_env, "").strip()
        if api_key:
            active.append((spec, api_key, get_provider_models(spec)))
    return active


def get_ai_routing_mode() -> str:
    mode = os.getenv("AI_ROUTING_MODE", "round_robin").strip().lower()
    return mode if mode in ("round_robin", "priority") else "round_robin"


def get_ai_cooldown_seconds() -> int:
    try:
        return max(10, int(os.getenv("AI_COOLDOWN_SECONDS", "60")))
    except ValueError:
        return 60


def get_ai_max_concurrency() -> int:
    try:
        return max(1, min(6, int(os.getenv("AI_MAX_CONCURRENCY", "2"))))
    except ValueError:
        return 2


def get_public_max_jobs_per_link() -> int:
    try:
        return max(1, min(200, int(os.getenv("PUBLIC_MAX_JOBS_PER_LINK", "150"))))
    except ValueError:
        return 150


def get_rate_limit_runs_per_hour() -> int:
    """0 disables hourly IP rate limiting."""
    try:
        return max(0, int(os.getenv("RATE_LIMIT_MAX_RUNS_PER_HOUR", "10")))
    except ValueError:
        return 10


def get_rate_limit_concurrent_per_ip() -> int:
    """0 disables concurrent per-IP limiting."""
    try:
        return max(0, int(os.getenv("RATE_LIMIT_MAX_CONCURRENT_PER_IP", "2")))
    except ValueError:
        return 2


def get_system_status() -> dict:
    """Public-safe status payload (never returns API keys)."""
    active = get_active_providers()
    active_names = {spec.name for spec, _, _ in active}
    providers = [
        {
            "name": spec.name,
            "display_name": spec.display_name,
            "configured": spec.name in active_names,
            "model_count": len(get_provider_models(spec)),
        }
        for spec in PROVIDER_SPECS
    ]
    return {
        "providers": providers,
        "configured_provider_count": len(active),
        "default_routing_mode": get_ai_routing_mode(),
    }
