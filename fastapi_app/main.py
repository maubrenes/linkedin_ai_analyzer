from __future__ import annotations

import asyncio
import hashlib
import json
import time
from collections import defaultdict, deque
from datetime import datetime
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from core.analyzer import analyze_jobs, get_dealbreaker_presets_metadata
from core.config import (
    get_public_max_jobs_per_link,
    get_rate_limit_concurrent_per_ip,
    get_rate_limit_runs_per_hour,
    get_system_status,
)
from core.cv_parser import extract_cv_text
from core.exporter import build_excel_bytes
from core.linkedin_scraper import (
    build_linkedin_search_url,
    fetch_linkedin_jobs,
    parse_manual_jobs,
)
from core.models import AnalysisSummary, AnalyzedJob, UserPreferences

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(
    title="Job Affinity Analyzer",
    description="Multi-AI job affinity analyzer with public LinkedIn collection, real-time SSE streaming, and formatted Excel export.",
    version="1.2.0",
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# Lightweight per-IP abuse protection for public deployments
_IP_RUN_TIMESTAMPS: dict[str, deque[float]] = defaultdict(deque)
_IP_ACTIVE_RUNS: dict[str, int] = defaultdict(int)


def reset_rate_limits() -> None:
    _IP_RUN_TIMESTAMPS.clear()
    _IP_ACTIVE_RUNS.clear()


def _get_client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for", "").strip()
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def _acquire_ip_slot(client_ip: str) -> None:
    max_concurrent = get_rate_limit_concurrent_per_ip()
    if max_concurrent > 0 and _IP_ACTIVE_RUNS[client_ip] >= max_concurrent:
        raise HTTPException(
            status_code=429,
            detail=(
                f"You already have {max_concurrent} active analysis run(s) in progress. "
                "Please wait for one to finish or click Stop before starting another."
            ),
        )

    max_per_hour = get_rate_limit_runs_per_hour()
    if max_per_hour > 0:
        now = time.monotonic()
        window = _IP_RUN_TIMESTAMPS[client_ip]
        while window and now - window[0] > 3600:
            window.popleft()
        if len(window) >= max_per_hour:
            raise HTTPException(
                status_code=429,
                detail=(
                    f"Hourly limit reached ({max_per_hour} analyses per hour per user) to keep "
                    "this free public tool available for everyone. Please try again shortly."
                ),
            )
        window.append(now)

    _IP_ACTIVE_RUNS[client_ip] += 1


def _release_ip_slot(client_ip: str) -> None:
    if _IP_ACTIVE_RUNS.get(client_ip, 0) > 0:
        _IP_ACTIVE_RUNS[client_ip] -= 1
        if _IP_ACTIVE_RUNS[client_ip] == 0:
            _IP_ACTIVE_RUNS.pop(client_ip, None)


class ExportPayload(BaseModel):
    results: list[AnalyzedJob]
    summary: AnalysisSummary
    language: Literal["en", "es"] = "en"


def _sse_event(payload: dict) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


@app.get("/", include_in_schema=False)
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
async def health() -> dict:
    return {"status": "ok"}


@app.get("/api/status")
async def system_status() -> dict:
    status = get_system_status()
    presets = get_dealbreaker_presets_metadata()
    return {
        "ai_ready": status["configured_provider_count"] > 0,
        "configured_provider_count": status["configured_provider_count"],
        "max_jobs_limit": get_public_max_jobs_per_link(),
        "strict_filters": presets,
        "dealbreaker_presets": presets,
    }


@app.post("/api/analyze/stream")
async def analyze_stream(
    request: Request,
    cv_file: UploadFile | None = File(default=None),
    cv_text_cached: str = Form(""),
    cv_filename: str = Form(""),
    cached_job_ids: str = Form(""),
    input_mode: str = Form("linkedin"),
    linkedin_urls: str = Form(""),
    location_filter: str = Form(""),
    search_keywords: str = Form(""),
    search_location: str = Form(""),
    search_time_filter: str = Form(""),
    search_work_mode: str = Form(""),
    manual_jobs_text: str = Form(""),
    language: str = Form("en"),
    preferred_location: str = Form(""),
    location_bonus: int = Form(0),
    remote_bonus: int = Form(0),
    hybrid_bonus: int = Form(0),
    exclude_entry_level: bool = Form(False),
    dealbreaker_presets: list[str] = Form(default=[]),
    custom_notes: str = Form(""),
    routing_mode: str = Form("round_robin"),
    max_jobs: int = Form(25),
) -> StreamingResponse:
    if cv_file is not None and (cv_file.filename or "").strip():
        raw_cv_bytes = await cv_file.read()
        filename = cv_file.filename or "resume.txt"
        if len(raw_cv_bytes) > 8 * 1024 * 1024:
            raise HTTPException(status_code=400, detail="CV file exceeds the 8 MB limit.")
        try:
            cv_text = extract_cv_text(filename, raw_cv_bytes)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
    elif cv_text_cached.strip():
        cv_text = cv_text_cached.strip()
        filename = (cv_filename or "saved_cv.txt").strip()
        if len(cv_text) < 80:
            raise HTTPException(status_code=400, detail="Saved CV text is too short (min 80 chars).")
    else:
        raise HTTPException(status_code=400, detail="Please upload a CV or select a saved CV.")

    cv_hash = hashlib.sha256(cv_text.encode("utf-8")).hexdigest()[:16]

    skip_ids: set[str] = set()
    if cached_job_ids.strip():
        try:
            parsed_ids = json.loads(cached_job_ids)
            if isinstance(parsed_ids, list):
                skip_ids = {str(x).strip() for x in parsed_ids if str(x).strip()}
        except json.JSONDecodeError:
            skip_ids = {x.strip() for x in cached_job_ids.split(",") if x.strip()}

    max_jobs_cap = get_public_max_jobs_per_link()
    clean_presets = [p.strip() for p in dealbreaker_presets if p.strip()]
    prefs = UserPreferences(
        language="es" if language == "es" else "en",
        preferred_location=preferred_location.strip(),
        location_bonus=max(0, min(15, location_bonus)),
        remote_bonus=max(0, min(15, remote_bonus)),
        hybrid_bonus=max(0, min(15, hybrid_bonus)),
        exclude_entry_level=exclude_entry_level or ("exclude_entry_level" in clean_presets),
        dealbreaker_presets=clean_presets,
        custom_notes=custom_notes.strip(),
        routing_mode="priority" if routing_mode == "priority" else "round_robin",
        max_jobs=max(1, min(max_jobs_cap, max_jobs)),
    )

    client_ip = _get_client_ip(request)
    _acquire_ip_slot(client_ip)

    queue: asyncio.Queue[dict | None] = asyncio.Queue()

    async def on_progress(event: dict) -> None:
        await queue.put(event)

    async def run_pipeline() -> None:
        try:
            await queue.put(
                {
                    "type": "cv_parsed",
                    "cv_hash": cv_hash,
                    "filename": filename,
                    "char_count": len(cv_text),
                    "cv_text": cv_text,
                }
            )
            await queue.put(
                {
                    "type": "status",
                    "stage": "cv_ready",
                    "message": f"CV ready ({len(cv_text):,} chars from {filename}).",
                }
            )

            warnings: list[str] = []
            cached_hits: list[str] = []

            if input_mode == "manual":
                all_manual = parse_manual_jobs(manual_jobs_text)[: prefs.max_jobs]
                jobs = []
                for j in all_manual:
                    if j.job_id in skip_ids:
                        cached_hits.append(j.job_id)
                    else:
                        jobs.append(j)
                await queue.put(
                    {
                        "type": "status",
                        "stage": "scraping_done",
                        "message": (
                            f"Loaded {len(all_manual)} pasted job(s)"
                            + (f" ({len(cached_hits)} reused from cache, {len(jobs)} new)." if cached_hits else ".")
                        ),
                    }
                )
            elif input_mode == "keywords":
                generated_url = build_linkedin_search_url(
                    keywords=search_keywords,
                    location=search_location,
                    time_filter=search_time_filter,
                    work_mode=search_work_mode,
                )
                jobs, warnings = await fetch_linkedin_jobs(
                    generated_url,
                    max_jobs=prefs.max_jobs,
                    on_progress=on_progress,
                    location_filter=search_location.strip(),
                    skip_job_ids=skip_ids,
                    cached_hits_out=cached_hits,
                )
            else:
                jobs, warnings = await fetch_linkedin_jobs(
                    linkedin_urls,
                    max_jobs=prefs.max_jobs,
                    on_progress=on_progress,
                    location_filter=location_filter.strip(),
                    skip_job_ids=skip_ids,
                    cached_hits_out=cached_hits,
                )

            if cached_hits:
                await queue.put({"type": "cache_hits", "job_ids": cached_hits})

            if jobs:
                results, summary = await analyze_jobs(
                    cv_text=cv_text,
                    jobs=jobs,
                    prefs=prefs,
                    on_progress=on_progress,
                )
            else:
                results = []
                summary = AnalysisSummary(
                    total_scraped=len(cached_hits),
                    total_analyzed=0,
                    elapsed_seconds=0.0,
                )

            await queue.put(
                {
                    "type": "done",
                    "cv_hash": cv_hash,
                    "language": prefs.language,
                    "warnings": warnings,
                    "cached_job_ids": cached_hits,
                    "summary": summary.model_dump(),
                    "results": [r.model_dump() for r in results],
                }
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            await queue.put({"type": "error", "message": str(exc)})
        finally:
            await queue.put(None)

    async def event_generator():
        task = asyncio.create_task(run_pipeline())
        try:
            while True:
                try:
                    item = await asyncio.wait_for(queue.get(), timeout=0.5)
                except asyncio.TimeoutError:
                    if await request.is_disconnected():
                        break
                    continue
                if item is None:
                    break
                yield _sse_event(item)
        finally:
            if not task.done():
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
            _release_ip_slot(client_ip)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/export/excel")
async def export_excel(payload: ExportPayload) -> Response:
    if not payload.results:
        raise HTTPException(status_code=400, detail="No results to export.")

    try:
        excel_bytes = await asyncio.to_thread(
            build_excel_bytes,
            payload.results,
            payload.summary,
            payload.language,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to build Excel file: {exc}")

    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    filename = f"job_affinity_results_{stamp}.xlsx"
    return Response(
        content=excel_bytes,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )

