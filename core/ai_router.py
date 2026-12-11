from __future__ import annotations

import asyncio
import json
import re
import time
from typing import Any

import httpx
from google import genai
from google.genai import types

from core.config import (
    ProviderSpec,
    get_active_providers,
    get_ai_cooldown_seconds,
)
from core.models import JobEvaluation

# Module-level cooldown registry & round-robin counter shared across requests
_COOLDOWN_UNTIL: dict[tuple[str, str], float] = {}
_RR_COUNTER = 0
_RR_LOCK = asyncio.Lock()

TRANSIENT_MARKERS = (
    "429",
    "500",
    "502",
    "503",
    "504",
    "UNAVAILABLE",
    "DEADLINE_EXCEEDED",
    "RESOURCE_EXHAUSTED",
    "quota",
    "rate",
    "overloaded",
    "temporarily",
    "timeout",
    "too many requests",
)

PERMANENT_MARKERS = (
    "401",
    "403",
    "404",
    "NOT_FOUND",
    "PERMISSION_DENIED",
    "INVALID_ARGUMENT",
    "decommissioned",
    "does not exist",
    "invalid_api_key",
)

SYSTEM_JSON_INSTRUCTION = (
    "You are an expert senior technical recruiter and ATS auditor. "
    "Return ONLY a single valid JSON object matching the exact schema requested. "
    "Do not include markdown code fences, commentary, or extra keys."
)


def reset_cooldowns() -> None:
    """Clears cached model cooldowns (useful for testing or manual retry)."""
    _COOLDOWN_UNTIL.clear()


def _is_on_cooldown(provider_name: str, model: str) -> bool:
    until = _COOLDOWN_UNTIL.get((provider_name, model), 0.0)
    return time.monotonic() < until


def _mark_cooldown(provider_name: str, model: str, error_msg: str) -> None:
    lower = error_msg.lower()
    if any(m.lower() in lower for m in PERMANENT_MARKERS):
        duration = 3600.0
    else:
        duration = float(get_ai_cooldown_seconds())
    _COOLDOWN_UNTIL[(provider_name, model)] = time.monotonic() + duration


def _clamp_int(value: Any, default: int = 50) -> int:
    try:
        num = int(round(float(value)))
    except (TypeError, ValueError):
        num = default
    return max(0, min(100, num))


def _normalize_work_mode(value: Any) -> str:
    raw = str(value or "").strip().lower()
    if any(k in raw for k in ("remot", "wfh", "teletrabaj", "home office")):
        return "Remote"
    if any(k in raw for k in ("hybr", "híbr", "hibr")):
        return "Hybrid"
    if any(k in raw for k in ("on-site", "onsite", "on site", "presencial", "in-person", "office")):
        return "On-site"
    return "Not specified"


def _normalize_recommendation(value: Any) -> str:
    raw = str(value or "").strip().lower()
    if any(
        k in raw
        for k in ("optional", "below", "stepback", "step-back", "step back", "overqualif", "debajo", "opcional", "sobrecalif")
    ):
        return "Optional (Below Experience)"
    if "discard" in raw or "descart" in raw or "skip" in raw or "no aplicar" in raw:
        return "Discard"
    if "tailor" in raw or "personaliz" in raw or "custom" in raw:
        return "Apply with Tailored CV"
    if "master" in raw or "aplicar" in raw or "apply" in raw:
        return "Apply with Master CV"
    return "Discard"


def _ensure_list_of_str(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(v).strip() for v in value if str(v).strip()]
    if isinstance(value, str) and value.strip():
        return [p.strip() for p in re.split(r"[|\n;]+", value) if p.strip()]
    return []


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    """Robustly extracts a JSON object even from reasoning or fenced LLM output."""
    text = (raw_text or "").strip()
    # Strip <think>...</think> reasoning tags produced by some open-source models
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE).strip()

    # Strip ```json ... ``` fences
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        text = fenced.group(1).strip()

    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    # Fallback: locate outermost braces
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        parsed = json.loads(text[start : end + 1])
        if isinstance(parsed, dict):
            return parsed

    raise ValueError(f"Model did not return valid JSON: {text[:240]}")


def parse_evaluation_payload(raw_data: dict[str, Any]) -> JobEvaluation:
    """Normalizes slight LLM formatting variations before strict Pydantic validation."""
    normalized = {
        "candidate_fit_summary": str(raw_data.get("candidate_fit_summary") or "").strip()
        or "Evaluated against uploaded CV.",
        "location": str(raw_data.get("location") or "Not specified").strip() or "Not specified",
        "work_mode": _normalize_work_mode(raw_data.get("work_mode")),
        "cv_language": str(raw_data.get("cv_language") or "English").strip() or "English",
        "salary": str(raw_data.get("salary") or "Not specified").strip() or "Not specified",
        "strengths": _ensure_list_of_str(raw_data.get("strengths"))[:5],
        "gaps_or_dealbreakers": _ensure_list_of_str(raw_data.get("gaps_or_dealbreakers"))[:5],
        "has_dealbreaker": bool(raw_data.get("has_dealbreaker", False)),
        "is_career_stepback": bool(raw_data.get("is_career_stepback", False)),
        "score_skills": _clamp_int(raw_data.get("score_skills")),
        "score_requirements": _clamp_int(raw_data.get("score_requirements")),
        "score_seniority": _clamp_int(raw_data.get("score_seniority")),
        "score_evidence": _clamp_int(raw_data.get("score_evidence")),
        "recommendation": _normalize_recommendation(raw_data.get("recommendation")),
        "cv_action_note": str(raw_data.get("cv_action_note") or "").strip()
        or "Review job requirements before applying.",
        "observations": str(raw_data.get("observations") or "").strip(),
        "ats_keywords": _ensure_list_of_str(raw_data.get("ats_keywords"))[:10],
    }
    return JobEvaluation.model_validate(normalized)


async def _call_gemini(api_key: str, model: str, prompt: str) -> JobEvaluation:
    def _sync_call() -> str:
        client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=50000),
        )
        response = client.models.generate_content(
            model=model,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=JobEvaluation,
                temperature=0.1,
            ),
        )
        return response.text or ""

    raw_text = await asyncio.to_thread(_sync_call)
    return parse_evaluation_payload(_extract_json_object(raw_text))


async def _call_openai_compat(
    spec: ProviderSpec,
    api_key: str,
    model: str,
    prompt: str,
    http_client: httpx.AsyncClient,
) -> JobEvaluation:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    for k, v in spec.extra_headers:
        headers[k] = v

    schema_hint = (
        "\n\nReturn ONLY valid JSON with these EXACT keys:\n"
        "{\n"
        '  "candidate_fit_summary": "string (1 line)",\n'
        '  "location": "string",\n'
        '  "work_mode": "Remote | Hybrid | On-site | Not specified",\n'
        '  "cv_language": "string (e.g. English or Spanish)",\n'
        '  "salary": "string",\n'
        '  "strengths": ["point 1", "point 2", "point 3"],\n'
        '  "gaps_or_dealbreakers": ["gap 1", "gap 2"],\n'
        '  "has_dealbreaker": false,\n'
        '  "is_career_stepback": false,\n'
        '  "score_skills": 0,\n'
        '  "score_requirements": 0,\n'
        '  "score_seniority": 0,\n'
        '  "score_evidence": 0,\n'
        '  "recommendation": "Apply with Tailored CV | Apply with Master CV | Optional (Below Experience) | Discard",\n'
        '  "cv_action_note": "string",\n'
        '  "observations": "string (1-2 crisp sentences explaining why affinity is high/low, what to tailor if Apply with Tailored CV, or why it is a career step-back if Optional (Below Experience))",\n'
        '  "ats_keywords": ["kw1", "kw2", "kw3", "kw4", "kw5"]\n'
        "}"
    )

    payload: dict[str, Any] = {
        "model": model,
        "temperature": 0.1,
        "messages": [
            {"role": "system", "content": SYSTEM_JSON_INSTRUCTION},
            {"role": "user", "content": prompt + schema_hint},
        ],
    }

    # Use JSON mode where widely supported; fallback without it if a free model rejects it
    if spec.name in ("groq", "mistral", "cerebras"):
        payload["response_format"] = {"type": "json_object"}

    resp = await http_client.post(spec.base_url, headers=headers, json=payload)

    # Some free OpenRouter/Groq models reject response_format; retry once without it on 400
    if resp.status_code == 400 and "response_format" in payload:
        payload.pop("response_format", None)
        resp = await http_client.post(spec.base_url, headers=headers, json=payload)

    if resp.status_code != 200:
        raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:300]}")

    body = resp.json()
    choices = body.get("choices") or []
    if not choices:
        raise RuntimeError(f"Empty choices returned: {str(body)[:240]}")

    content = choices[0].get("message", {}).get("content", "")
    return parse_evaluation_payload(_extract_json_object(content))


class MultiAIRouter:
    """
    Routes job evaluations across all configured free-tier AI providers with:
    - Round-robin load spreading OR priority order
    - Automatic per-model cooldowns on 429/503/quota/404 errors
    - Zero configuration needed by end users (server-side env keys)
    """

    def __init__(self, routing_mode: str = "round_robin") -> None:
        self.routing_mode = routing_mode
        self.providers = get_active_providers()
        if not self.providers:
            raise RuntimeError(
                "No AI provider API keys are configured on the server. "
                "Add at least one free API key (GEMINI_API_KEY, GROQ_API_KEY, "
                "OPENROUTER_API_KEY, MISTRAL_API_KEY, or CEREBRAS_API_KEY) to .env."
            )

    async def _ordered_candidates(self) -> list[tuple[ProviderSpec, str, str]]:
        """Builds an ordered list of (spec, api_key, model) candidates for the next call."""
        global _RR_COUNTER

        providers_order = list(self.providers)
        if self.routing_mode == "round_robin" and len(providers_order) > 1:
            async with _RR_LOCK:
                offset = _RR_COUNTER % len(providers_order)
                _RR_COUNTER += 1
            providers_order = providers_order[offset:] + providers_order[:offset]

        # Interleave across providers: first try model #0 of each provider, then model #1, etc.
        # That way if Provider A hits rate limits, we immediately switch to Provider B's best model!
        max_depth = max(len(models) for _, _, models in providers_order)
        fresh: list[tuple[ProviderSpec, str, str]] = []
        cooled: list[tuple[ProviderSpec, str, str]] = []

        for depth in range(max_depth):
            for spec, api_key, models in providers_order:
                if depth < len(models):
                    model = models[depth]
                    entry = (spec, api_key, model)
                    if _is_on_cooldown(spec.name, model):
                        cooled.append(entry)
                    else:
                        fresh.append(entry)

        # If every model is currently on cooldown, wait briefly for the soonest transient cooldown
        if not fresh:
            cooled.sort(key=lambda item: _COOLDOWN_UNTIL.get((item[0].name, item[2]), 0.0))
            soonest = _COOLDOWN_UNTIL.get((cooled[0][0].name, cooled[0][2]), 0.0)
            wait_sec = soonest - time.monotonic()
            if 0 < wait_sec <= 65:
                await asyncio.sleep(min(wait_sec + 1.0, 20.0))
            return cooled

        return fresh

    async def evaluate_job(
        self,
        prompt: str,
        http_client: httpx.AsyncClient,
    ) -> tuple[JobEvaluation, str, str]:
        """Returns (JobEvaluation, provider_display_name, model_name)."""
        candidates = await self._ordered_candidates()
        errors: list[str] = []

        for spec, api_key, model in candidates:
            try:
                if spec.kind == "gemini":
                    evaluation = await _call_gemini(api_key, model, prompt)
                else:
                    evaluation = await _call_openai_compat(
                        spec, api_key, model, prompt, http_client
                    )
                return evaluation, spec.display_name, model
            except Exception as exc:
                msg = str(exc)
                errors.append(f"{spec.name}/{model}: {msg[:120]}")
                lower = msg.lower()
                if any(m.lower() in lower for m in TRANSIENT_MARKERS + PERMANENT_MARKERS):
                    _mark_cooldown(spec.name, model, msg)
                else:
                    # Short cooldown even on parsing hiccups so another model gets a shot
                    _COOLDOWN_UNTIL[(spec.name, model)] = time.monotonic() + 15.0
                continue

        raise RuntimeError(
            "All configured AI providers failed or are rate-limited. Last errors: "
            + " | ".join(errors[:4])
        )
