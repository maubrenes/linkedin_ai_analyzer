from __future__ import annotations

import io
import json
from unittest.mock import AsyncMock

import pytest
from docx import Document
from fastapi.testclient import TestClient
from openpyxl import load_workbook

from core.ai_router import (
    MultiAIRouter,
    _extract_json_object,
    parse_evaluation_payload,
    reset_cooldowns,
)
from core.analyzer import analyze_jobs, build_evaluation_prompt, compute_final_result
from core.cv_parser import extract_cv_text
from core.exporter import build_excel_bytes
from core.linkedin_scraper import (
    _parse_job_detail,
    _parse_search_cards,
    build_linkedin_search_url,
    expand_search_queries,
    extract_job_id_from_url,
    matches_location_filter,
    parse_linkedin_search_url,
    parse_manual_jobs,
)
from core.models import JobEvaluation, JobPosting, UserPreferences
from fastapi_app.main import app


SAMPLE_CV = (
    "Alex Rivera\n"
    "Senior Data Analyst & Program Manager\n"
    "Skills: SQL, Python, Power BI, Excel, Stakeholder Management, Agile, Six Sigma.\n"
    "Experience: Led analytics initiatives reducing operational defects by 28% across 4 teams.\n"
)


def _sample_eval(**overrides) -> JobEvaluation:
    base = {
        "candidate_fit_summary": "Strong match in SQL, BI analytics, and program delivery.",
        "location": "San Jose, Costa Rica (Remote)",
        "work_mode": "Remote",
        "cv_language": "English",
        "salary": "$4,500 - $5,500",
        "strengths": ["SQL & Python proficiency", "BI dashboards", "Process improvement"],
        "gaps_or_dealbreakers": ["Tableau instead of Power BI (transferable)"],
        "has_dealbreaker": False,
        "score_skills": 86,
        "score_requirements": 82,
        "score_seniority": 84,
        "score_evidence": 80,
        "recommendation": "Apply with Tailored CV",
        "cv_action_note": "Highlight SQL automation and executive dashboarding at top of summary.",
        "ats_keywords": ["SQL", "Python", "BI", "KPIs", "Stakeholder Management"],
    }
    base.update(overrides)
    return JobEvaluation.model_validate(base)


def test_cv_parser_txt_and_docx():
    txt = extract_cv_text("resume.txt", SAMPLE_CV.encode("utf-8"))
    assert "Senior Data Analyst" in txt

    doc = Document()
    doc.add_paragraph(SAMPLE_CV)
    buf = io.BytesIO()
    doc.save(buf)
    docx_txt = extract_cv_text("resume.docx", buf.getvalue())
    assert "reducing operational defects by 28%" in docx_txt

    with pytest.raises(ValueError, match="Unsupported CV file format"):
        extract_cv_text("resume.png", b"binary")


def test_linkedin_url_and_html_parsing():
    url = (
        "https://www.linkedin.com/jobs/search-results/?currentJobId=4482143449"
        "&keywords=Data%20Analyst&geoId=101739942&f_C=19664%2C10512405"
        "&originToLandingJobPostings=4482143449%2C4481795914"
    )
    params, seeds = parse_linkedin_search_url(url)
    assert params["keywords"] == "Data Analyst"
    assert params["geoId"] == "101739942"
    assert params["f_C"] == "19664,10512405"
    assert seeds == ["4482143449", "4481795914"]

    assert extract_job_id_from_url("https://www.linkedin.com/jobs/view/data-analyst-4490553309/") == "4490553309"

    cards_html = """
    <ul>
      <li>
        <div data-entity-urn="urn:li:jobPosting:1234567890">
          <a class="base-card__full-link" href="https://www.linkedin.com/jobs/view/1234567890"></a>
          <h3 class="base-search-card__title">Business Analyst</h3>
          <h4 class="base-search-card__subtitle">Acme Corp</h4>
          <span class="job-search-card__location">Remote</span>
        </div>
      </li>
    </ul>
    """
    cards = _parse_search_cards(cards_html)
    assert len(cards) == 1
    assert cards[0]["job_id"] == "1234567890"
    assert cards[0]["title"] == "Business Analyst"

    detail_html = """
    <h2 class="top-card-layout__title">Business Analyst</h2>
    <a class="topcard__org-name-link">Acme Corp</a>
    <span class="topcard__flavor--bullet">Remote, US</span>
    <div class="show-more-less-html__markup">
      <p>We need a Business Analyst with strong SQL, Python, and dashboarding skills.</p>
      <ul><li>Build KPI reports</li><li>Partner with leadership</li></ul>
    </div>
    """
    job = _parse_job_detail("1234567890", detail_html)
    assert job is not None
    assert job.company == "Acme Corp"
    assert "Build KPI reports" in job.description


def test_manual_jobs_parsing():
    raw = """
Title: Data Analyst
Company: Nova Labs
Location: Remote
URL: https://www.linkedin.com/jobs/view/99887766/

Seeking a Data Analyst with SQL, Python, Power BI, and stakeholder communication skills for remote analytics team.
---
Title: Program Manager
Company: Orbit Inc

Lead cross-functional initiatives, KPI tracking, and operational excellence across regional teams.
"""
    jobs = parse_manual_jobs(raw)
    assert len(jobs) == 2
    assert jobs[0].job_id == "99887766"
    assert jobs[1].title == "Program Manager"
    assert jobs[1].company == "Orbit Inc"


def test_json_extraction_from_fenced_and_reasoning_outputs():
    raw = '<think>Let me analyze this carefully...</think>\n```json\n{"score_skills": 88, "work_mode": "híbrido", "recommendation": "Aplicar con Master CV"}\n```'
    parsed = _extract_json_object(raw)
    ev = parse_evaluation_payload(parsed)
    assert ev.score_skills == 88
    assert ev.work_mode == "Hybrid"
    assert ev.recommendation == "Apply with Master CV"


def test_scoring_guardrails_and_location_bonus():
    job = JobPosting(
        job_id="101",
        title="Data Analyst",
        company="Acme",
        location_raw="Remote",
        url="https://www.linkedin.com/jobs/view/101/",
        description="Long enough description " * 10,
    )
    prefs = UserPreferences(
        language="es",
        preferred_location="Remote",
        location_bonus=5,
    )
    ev = _sample_eval()
    # Base weighted: 86*0.4 + 82*0.3 + 84*0.2 + 80*0.1 = 34.4 + 24.6 + 16.8 + 8.0 = 83.8 -> 84 + 5 bonus = 89
    analyzed = compute_final_result(job, ev, "Groq (Free)", "llama-3.3-70b-versatile", prefs)
    assert analyzed.affinity_score == 89
    assert analyzed.location_bonus_applied == 5
    assert analyzed.recommendation_label == "Aplicar con CV personalizado"
    assert analyzed.work_mode == "Remoto"

    # Dealbreaker caps at <= 45 and forces Discard without location bonus
    ev_bad = _sample_eval(has_dealbreaker=True, score_skills=90, score_requirements=90)
    analyzed_bad = compute_final_result(job, ev_bad, "Groq (Free)", "llama-3.3-70b-versatile", prefs)
    assert analyzed_bad.affinity_score <= 45
    assert analyzed_bad.location_bonus_applied == 0
    assert analyzed_bad.recommendation_code == "Discard"


def test_excel_export_creates_two_valid_sheets():
    job = JobPosting(
        job_id="555",
        title="Program Manager",
        company="Global Co",
        url="https://www.linkedin.com/jobs/view/555/",
        description="Description text " * 20,
    )
    prefs = UserPreferences(language="en")
    analyzed = compute_final_result(job, _sample_eval(), "Google Gemini", "gemini-4-hydrogen", prefs)

    from core.models import AnalysisSummary

    summary = AnalysisSummary(
        total_scraped=1,
        total_analyzed=1,
        apply_tailored=1,
        avg_affinity=float(analyzed.affinity_score),
        elapsed_seconds=1.2,
        providers_used={"Google Gemini (gemini-4-hydrogen)": 1},
    )
    xlsx_bytes = build_excel_bytes([analyzed], summary, language="en")
    wb = load_workbook(io.BytesIO(xlsx_bytes))
    assert wb.sheetnames == ["Job Analysis", "Summary"]
    ws = wb["Job Analysis"]
    assert ws["C2"].value == "Program Manager"
    assert ws["E1"].value == "Observations"
    assert "Highlight SQL automation" in ws["E2"].value
    assert ws["Q2"].hyperlink.target == "https://www.linkedin.com/jobs/view/555/"

    # Spanish workbook uses Observaciones header
    xlsx_es = build_excel_bytes([analyzed], summary, language="es")
    wb_es = load_workbook(io.BytesIO(xlsx_es))
    assert wb_es["Análisis Vacantes"]["E1"].value == "Observaciones"


def test_fastapi_sse_stream_and_excel_download(monkeypatch):
    reset_cooldowns()
    fake_router = AsyncMock(spec=MultiAIRouter)
    fake_router.evaluate_job.return_value = (
        _sample_eval(),
        "Groq (Free)",
        "llama-3.3-70b-versatile",
    )

    import core.analyzer as analyzer_mod

    original_analyze = analyzer_mod.analyze_jobs

    async def patched_analyze(cv_text, jobs, prefs, on_progress=None, router=None):
        return await original_analyze(
            cv_text=cv_text,
            jobs=jobs,
            prefs=prefs,
            on_progress=on_progress,
            router=fake_router,
        )

    monkeypatch.setattr("fastapi_app.main.analyze_jobs", patched_analyze)

    client = TestClient(app)
    assert client.get("/").status_code == 200
    assert client.get("/api/health").json() == {"status": "ok"}
    status_resp = client.get("/api/status").json()
    assert "ai_ready" in status_resp
    assert "strict_filters" in status_resp

    manual_job = (
        "Title: Senior Data Analyst\n"
        "Company: TestCorp\n"
        "Location: Remote\n\n"
        "We are looking for a Senior Data Analyst skilled in SQL, Python, Power BI, and KPI reporting "
        "to partner with cross-functional business stakeholders."
    )

    resp = client.post(
        "/api/analyze/stream",
        files={"cv_file": ("alex_cv.txt", SAMPLE_CV.encode("utf-8"), "text/plain")},
        data={
            "input_mode": "manual",
            "manual_jobs_text": manual_job,
            "language": "en",
            "max_jobs": "5",
        },
    )
    assert resp.status_code == 200
    events = [
        json.loads(line[5:].strip())
        for line in resp.text.splitlines()
        if line.startswith("data:")
    ]
    done_events = [e for e in events if e.get("type") == "done"]
    assert len(done_events) == 1
    done_payload = done_events[0]
    assert done_payload["summary"]["total_analyzed"] == 1
    assert done_payload["results"][0]["observations"]

    # Stateless POST /api/export/excel (survives server restarts / reloads)
    excel_resp = client.post(
        "/api/export/excel",
        json={
            "results": done_payload["results"],
            "summary": done_payload["summary"],
            "language": done_payload["language"],
        },
    )
    assert excel_resp.status_code == 200
    assert "spreadsheetml" in excel_resp.headers["content-type"]
    wb = load_workbook(io.BytesIO(excel_resp.content))
    assert wb["Job Analysis"]["C2"].value == "Senior Data Analyst"
    assert wb["Job Analysis"]["E1"].value == "Observations"
    assert wb["Job Analysis"]["E2"].value


def test_multi_ai_router_failover_and_cooldown(monkeypatch):
    import asyncio
    import httpx
    from core.config import ProviderSpec

    reset_cooldowns()
    spec_a = ProviderSpec(
        name="gemini",
        display_name="Google Gemini",
        kind="gemini",
        api_key_env="GEMINI_API_KEY",
        models_env="GEMINI_MODELS",
        default_models=("gemini-fail",),
    )
    spec_b = ProviderSpec(
        name="groq",
        display_name="Groq (Free)",
        kind="openai_compat",
        api_key_env="GROQ_API_KEY",
        models_env="GROQ_MODELS",
        base_url="https://api.groq.com/openai/v1/chat/completions",
        default_models=("llama-3.3-70b-versatile",),
    )

    monkeypatch.setattr(
        "core.ai_router.get_active_providers",
        lambda: [(spec_a, "fake-a", ["gemini-fail"]), (spec_b, "fake-b", ["llama-3.3-70b-versatile"])],
    )

    calls: list[str] = []

    async def failing_gemini(api_key, model, prompt):
        calls.append(f"gemini:{model}")
        raise RuntimeError("429 RESOURCE_EXHAUSTED quota exceeded")

    async def ok_openai(spec, api_key, model, prompt, http_client):
        calls.append(f"{spec.name}:{model}")
        return _sample_eval()

    monkeypatch.setattr("core.ai_router._call_gemini", failing_gemini)
    monkeypatch.setattr("core.ai_router._call_openai_compat", ok_openai)

    async def _run():
        router = MultiAIRouter(routing_mode="priority")
        async with httpx.AsyncClient() as client:
            ev1, prov1, mod1 = await router.evaluate_job("prompt 1", client)
            ev2, prov2, mod2 = await router.evaluate_job("prompt 2", client)
            return (ev1, prov1, mod1), (ev2, prov2, mod2)

    (ev1, prov1, mod1), (ev2, prov2, mod2) = asyncio.run(_run())
    assert prov1 == "Groq (Free)"
    assert prov2 == "Groq (Free)"
    # First call tried gemini -> failed (429) -> fell over to groq;
    # Second call skipped gemini completely because it was placed on cooldown!
    assert calls == [
        "gemini:gemini-fail",
        "groq:llama-3.3-70b-versatile",
        "groq:llama-3.3-70b-versatile",
    ]


def test_linkedin_multi_geoid_and_location_filter():
    # 1. Comma-separated geoIds must be split so LinkedIn guest API does not fall back to US
    params = {"keywords": "Program Manager", "geoId": "101739942,102108194"}
    queries = expand_search_queries(params)
    assert len(queries) == 2
    assert queries[0]["geoId"] == "101739942"
    assert queries[1]["geoId"] == "102108194"

    # 2. Dummy keywords=jobs with f_C should be removed
    company_params = {"keywords": "jobs", "geoId": "101739942", "f_C": "19664,10512405"}
    company_queries = expand_search_queries(company_params)
    assert len(company_queries) == 1
    assert "keywords" not in company_queries[0]
    assert company_queries[0]["f_C"] == "19664,10512405"

    # 3. Explicit location_filter overrides geoId and filters out US locations
    override_queries = expand_search_queries(params, location_filter="Costa Rica")
    assert override_queries == [{"keywords": "Program Manager", "location": "Costa Rica"}]
    assert matches_location_filter("San José, Costa Rica", "Costa Rica") is True
    assert matches_location_filter("Ulloa District, Heredia, Costa Rica", "Costa Rica") is True
    assert matches_location_filter("Seattle, WA", "Costa Rica") is False


def test_career_stepback_keeps_high_affinity_with_optional_recommendation():
    job = JobPosting(
        job_id="777",
        title="Customer Service Representative",
        company="SupportCo",
        location_raw="San Jose, Costa Rica",
        url="https://www.linkedin.com/jobs/view/777/",
        description="Answer basic customer tickets and phone calls. " * 10,
    )
    ev_stepback = _sample_eval(
        is_career_stepback=True,
        score_skills=92,
        score_requirements=90,
        score_seniority=45,
        score_evidence=85,
        recommendation="Apply with Tailored CV",  # Even if model forgot to switch rec, guardrail enforces it
        cv_action_note="You exceed all requirements, but this frontline CS role is below your recent Program Manager trajectory; keep only as an optional backup.",
    )

    analyzed_en = compute_final_result(
        job, ev_stepback, "Groq (Free)", "llama-3.3-70b-versatile", UserPreferences(language="en")
    )
    # 92*0.4 + 90*0.3 + 45*0.2 + 85*0.1 = 36.8 + 27.0 + 9.0 + 8.5 = 81.3 -> 81%
    assert analyzed_en.affinity_score == 81
    assert analyzed_en.is_career_stepback is True
    assert analyzed_en.recommendation_code == "Optional (Below Experience)"
    assert analyzed_en.recommendation_label == "Optional (Below Experience)"

    analyzed_es = compute_final_result(
        job, ev_stepback, "Groq (Free)", "llama-3.3-70b-versatile", UserPreferences(language="es")
    )
    assert analyzed_es.recommendation_label == "Opcional (Debajo de experiencia)"

    # Verify JSON normalizer maps Spanish/English step-back phrasings cleanly
    ev_norm = parse_evaluation_payload({"recommendation": "Opcional (Debajo de experiencia)", "is_career_stepback": True})
    assert ev_norm.recommendation == "Optional (Below Experience)"
    assert ev_norm.is_career_stepback is True


def test_work_mode_bonuses_and_dealbreaker_presets():
    job = JobPosting(
        job_id="888",
        title="Data Analyst",
        company="CloudCo",
        location_raw="Heredia, Costa Rica",
        url="https://www.linkedin.com/jobs/view/888/",
        description="Bachelor's degree or equivalent professional experience required. " * 6,
    )
    prefs = UserPreferences(
        language="en",
        preferred_location="Heredia",
        location_bonus=5,
        remote_bonus=8,
        hybrid_bonus=5,
        dealbreaker_presets=["strict_bachelors", "no_onsite"],
        custom_notes="Prefer analytics roles",
    )

    # Base weighted: 80*0.4 + 80*0.3 + 80*0.2 + 80*0.1 = 80
    ev_remote = _sample_eval(
        work_mode="Remote",
        location="Heredia, Costa Rica",
        score_skills=80,
        score_requirements=80,
        score_seniority=80,
        score_evidence=80,
    )
    res_remote = compute_final_result(job, ev_remote, "Groq (Free)", "llama-3.3-70b-versatile", prefs)
    assert res_remote.location_bonus_applied == 5
    assert res_remote.work_mode_bonus_applied == 8
    assert res_remote.affinity_score == 93

    ev_hybrid = _sample_eval(
        work_mode="Hybrid",
        location="San Jose, Costa Rica",
        score_skills=80,
        score_requirements=80,
        score_seniority=80,
        score_evidence=80,
    )
    job_sj = job.model_copy(update={"location_raw": "San Jose, Costa Rica"})
    res_hybrid = compute_final_result(job_sj, ev_hybrid, "Groq (Free)", "llama-3.3-70b-versatile", prefs)
    assert res_hybrid.location_bonus_applied == 0
    assert res_hybrid.work_mode_bonus_applied == 5
    assert res_hybrid.affinity_score == 85

    ev_onsite = _sample_eval(
        work_mode="On-site",
        location="San Jose, Costa Rica",
        score_skills=80,
        score_requirements=80,
        score_seniority=80,
        score_evidence=80,
    )
    res_onsite = compute_final_result(job_sj, ev_onsite, "Groq (Free)", "llama-3.3-70b-versatile", prefs)
    assert res_onsite.work_mode_bonus_applied == 0
    assert res_onsite.affinity_score == 80

    # Prompt must include selected presets AND equivalent-experience degree exception
    prompt = build_evaluation_prompt(SAMPLE_CV, job, prefs)
    assert "or equivalent professional experience" in prompt
    assert "Strict Bachelor's degree check" in prompt
    assert "100% On-site" in prompt
    assert "Prefer analytics roles" in prompt

    # FastAPI /api/status exposes presets
    client = TestClient(app)
    status = client.get("/api/status").json()
    preset_ids = [p["id"] for p in status["strict_filters"]]
    assert "exclude_entry_level" in preset_ids
    assert "strict_bachelors" in preset_ids
    assert "no_onsite" in preset_ids


def test_build_linkedin_search_url_from_keywords():
    url = build_linkedin_search_url(
        keywords="Program Manager",
        location="Costa Rica",
        time_filter="r604800",
        work_mode="2,3",
    )
    params, _ = parse_linkedin_search_url(url)
    assert params["keywords"] == "Program Manager"
    assert params["location"] == "Costa Rica"
    assert params["f_TPR"] == "r604800"
    assert params["f_WT"] == "2,3"

    with pytest.raises(ValueError, match="enter job title or keywords"):
        build_linkedin_search_url("")


def test_parse_linkedin_url_preserves_start_offset():
    url = "https://www.linkedin.com/jobs/search/?keywords=Program+Manager&location=Costa+Rica&start=50"
    params, _ = parse_linkedin_search_url(url)
    assert params["start"] == "50"
    assert params["location"] == "Costa Rica"


def test_saved_cv_and_cached_job_skip_in_stream(monkeypatch):
    reset_cooldowns()
    fake_router = AsyncMock(spec=MultiAIRouter)
    fake_router.evaluate_job.return_value = (
        _sample_eval(),
        "Groq (Free)",
        "llama-3.3-70b-versatile",
    )

    import core.analyzer as analyzer_mod

    original_analyze = analyzer_mod.analyze_jobs

    async def patched_analyze(cv_text, jobs, prefs, on_progress=None, router=None):
        return await original_analyze(
            cv_text=cv_text,
            jobs=jobs,
            prefs=prefs,
            on_progress=on_progress,
            router=fake_router,
        )

    monkeypatch.setattr("fastapi_app.main.analyze_jobs", patched_analyze)

    client = TestClient(app)
    two_jobs = (
        "Title: Cached Data Analyst\n"
        "Company: Alpha\n"
        "URL: https://www.linkedin.com/jobs/view/11112222/\n\n"
        "Data Analyst role using SQL, Python, Power BI, and KPI dashboards for analytics team.\n"
        "---\n"
        "Title: New Program Manager\n"
        "Company: Beta\n"
        "URL: https://www.linkedin.com/jobs/view/33334444/\n\n"
        "Program Manager role leading cross-functional operational improvements and executive reporting."
    )

    resp = client.post(
        "/api/analyze/stream",
        data={
            "cv_text_cached": SAMPLE_CV,
            "cv_filename": "saved_resume.pdf",
            "cached_job_ids": json.dumps(["11112222"]),
            "input_mode": "manual",
            "manual_jobs_text": two_jobs,
            "language": "en",
            "max_jobs": "10",
        },
    )
    assert resp.status_code == 200
    events = [
        json.loads(line[5:].strip())
        for line in resp.text.splitlines()
        if line.startswith("data:")
    ]
    cv_ev = [e for e in events if e.get("type") == "cv_parsed"]
    cache_ev = [e for e in events if e.get("type") == "cache_hits"]
    done_ev = [e for e in events if e.get("type") == "done"]

    assert len(cv_ev) == 1
    assert cv_ev[0]["filename"] == "saved_resume.pdf"
    assert len(cv_ev[0]["cv_hash"]) == 16
    assert cache_ev[0]["job_ids"] == ["11112222"]
    assert done_ev[0]["cached_job_ids"] == ["11112222"]
    # Only the 1 non-cached job should have been evaluated
    assert len(done_ev[0]["results"]) == 1
    assert done_ev[0]["results"][0]["job_id"] == "33334444"
    assert fake_router.evaluate_job.await_count == 1


def test_public_rate_limiter_enforces_hourly_and_releases_slots(monkeypatch):
    from fastapi_app.main import reset_rate_limits

    reset_rate_limits()
    monkeypatch.setattr("fastapi_app.main.get_rate_limit_runs_per_hour", lambda: 1)
    monkeypatch.setattr("fastapi_app.main.get_rate_limit_concurrent_per_ip", lambda: 1)

    fake_router = AsyncMock(spec=MultiAIRouter)
    fake_router.evaluate_job.return_value = (
        _sample_eval(),
        "Groq (Free)",
        "llama-3.3-70b-versatile",
    )

    import core.analyzer as analyzer_mod

    original_analyze = analyzer_mod.analyze_jobs

    async def patched_analyze(cv_text, jobs, prefs, on_progress=None, router=None):
        return await original_analyze(
            cv_text=cv_text,
            jobs=jobs,
            prefs=prefs,
            on_progress=on_progress,
            router=fake_router,
        )

    monkeypatch.setattr("fastapi_app.main.analyze_jobs", patched_analyze)
    client = TestClient(app)

    payload = {
        "cv_text_cached": SAMPLE_CV,
        "cv_filename": "cv.txt",
        "input_mode": "manual",
        "manual_jobs_text": "Title: Analyst\nCompany: Co\n\n" + ("SQL and Python reporting " * 10),
    }

    r1 = client.post("/api/analyze/stream", data=payload, headers={"x-forwarded-for": "203.0.113.9"})
    assert r1.status_code == 200

    # Second run from same IP within the hour hits 429
    r2 = client.post("/api/analyze/stream", data=payload, headers={"x-forwarded-for": "203.0.113.9"})
    assert r2.status_code == 429
    assert "hourly limit" in r2.json()["detail"].lower()

    # Different IP is unaffected
    r3 = client.post("/api/analyze/stream", data=payload, headers={"x-forwarded-for": "203.0.113.10"})
    assert r3.status_code == 200
    reset_rate_limits()


def test_excel_export_150_jobs_with_illegal_xml_chars():
    from core.models import AnalysisSummary

    jobs = []
    for i in range(150):
        posting = JobPosting(
            job_id=str(10000 + i),
            title=f"Program Manager \x0b#{i}",
            company=f"Company\x00 {i}",
            location_raw="Heredia, Costa Rica",
            url=f"https://www.linkedin.com/jobs/view/{10000 + i}/",
            description="Long job description " * 50,
        )
        ev = _sample_eval(observations=f"Strong fit\x0c for role {i}")
        jobs.append(
            compute_final_result(
                posting, ev, "Groq (Free)", "llama-3.3-70b-versatile", UserPreferences(language="en")
            )
        )

    summary = AnalysisSummary(
        total_scraped=150,
        total_analyzed=150,
        apply_tailored=150,
        avg_affinity=84.0,
        elapsed_seconds=45.0,
    )
    client = TestClient(app)
    resp = client.post(
        "/api/export/excel",
        json={
            "results": [j.model_dump() for j in jobs],
            "summary": summary.model_dump(),
            "language": "en",
        },
    )
    assert resp.status_code == 200
    wb = load_workbook(io.BytesIO(resp.content))
    assert wb["Job Analysis"].max_row == 151
    assert wb["Job Analysis"]["C2"].value == "Program Manager #0"











