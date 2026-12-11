from __future__ import annotations

import asyncio
import time
from typing import Awaitable, Callable

import httpx

from core.ai_router import MultiAIRouter
from core.config import get_ai_max_concurrency
from core.models import (
    AnalysisSummary,
    AnalyzedJob,
    JobEvaluation,
    JobPosting,
    SubScores,
    UserPreferences,
)

ProgressCallback = Callable[[dict], Awaitable[None]] | None

RECOMMENDATION_LABELS = {
    "en": {
        "Apply with Tailored CV": "Apply with Tailored CV",
        "Apply with Master CV": "Apply with Master CV",
        "Optional (Below Experience)": "Optional (Below Experience)",
        "Discard": "Discard",
    },
    "es": {
        "Apply with Tailored CV": "Aplicar con CV personalizado",
        "Apply with Master CV": "Aplicar con Master CV",
        "Optional (Below Experience)": "Opcional (Debajo de experiencia)",
        "Discard": "Descartar",
    },
}

WORK_MODE_LABELS = {
    "en": {
        "Remote": "Remote",
        "Hybrid": "Hybrid",
        "On-site": "On-site",
        "Not specified": "Not specified",
    },
    "es": {
        "Remote": "Remoto",
        "Hybrid": "Híbrido",
        "On-site": "Presencial",
        "Not specified": "No especificada",
    },
}

DEALBREAKER_PRESETS: dict[str, dict[str, str]] = {
    "exclude_entry_level": {
        "label_en": "Exclude internships & entry-level / graduate programs",
        "label_es": "Excluir pasantías y programas Junior / Graduate / Entry-level",
        "prompt_rule": (
            "Entry-level filter: Mark has_dealbreaker = true for internships (Intern / Practicante) "
            "or Junior / Graduate / Young Professional programs aimed at students or recent graduates."
        ),
    },
    "strict_bachelors": {
        "label_en": "Strict Bachelor's degree required (ignores 'or equivalent experience')",
        "label_es": "Bachillerato universitario obligatorio estricto (NO descarta si dice 'o experiencia equivalente')",
        "prompt_rule": (
            "Strict Bachelor's degree check: Mark has_dealbreaker = true ONLY if the candidate's CV "
            "does NOT show a completed Bachelor's (or higher) degree AND the job states a Bachelor's "
            "degree is strictly mandatory WITHOUT accepting equivalent work experience. "
            "IMPORTANT: If the job says 'Bachelor's degree or equivalent professional experience', "
            "'or equivalent combination of education and experience', 'o experiencia equivalente', "
            "or similar, it is NOT a dealbreaker when the candidate has relevant work experience."
        ),
    },
    "no_onsite": {
        "label_en": "No 100% On-site roles (Remote or Hybrid only)",
        "label_es": "Sin puestos 100% presenciales (solo Remoto o Híbrido)",
        "prompt_rule": (
            "Work mode constraint: Mark has_dealbreaker = true if the role is strictly 100% On-site / "
            "in-office with no Remote or Hybrid option."
        ),
    },
    "no_relocation": {
        "label_en": "No relocation required",
        "label_es": "Sin requerimiento de reubicación",
        "prompt_rule": (
            "Relocation constraint: Mark has_dealbreaker = true if the role requires relocating "
            "to a different country or city outside the candidate's current location."
        ),
    },
    "no_third_language": {
        "label_en": "Only languages listed in my CV (exclude extra required languages)",
        "label_es": "Solo idiomas de mi CV (descartar si exige un idioma adicional obligatorio)",
        "prompt_rule": (
            "Language constraint: Mark has_dealbreaker = true if the job requires fluency in a "
            "language that is NOT listed in the candidate's CV."
        ),
    },
    "no_security_clearance": {
        "label_en": "No government security clearance / restricted citizenship",
        "label_es": "Sin requerimiento de clearance gubernamental / ciudadanía restringida",
        "prompt_rule": (
            "Clearance/citizenship constraint: Mark has_dealbreaker = true if the role mandates "
            "active government security clearance or specific citizenship/work authorization "
            "the candidate does not show in their CV."
        ),
    },
    "no_night_or_weekend_shifts": {
        "label_en": "No night shifts / rotating 24/7 / mandatory weekends",
        "label_es": "Sin turnos nocturnos / rotativos 24/7 / fines de semana obligatorios",
        "prompt_rule": (
            "Schedule constraint: Mark has_dealbreaker = true if the job explicitly requires "
            "night/graveyard shifts, rotating 24/7 schedules, or mandatory weekend shifts."
        ),
    },
    "no_commission_only": {
        "label_en": "No commission-only / unpaid roles",
        "label_es": "Sin puestos 100% comisión o no remunerados",
        "prompt_rule": (
            "Compensation constraint: Mark has_dealbreaker = true if the role is unpaid or "
            "100% commission-only without a base salary."
        ),
    },
}


def get_dealbreaker_presets_metadata() -> list[dict[str, str]]:
    return [
        {
            "id": key,
            "label_en": val["label_en"],
            "label_es": val["label_es"],
        }
        for key, val in DEALBREAKER_PRESETS.items()
    ]


def build_evaluation_prompt(
    cv_text: str,
    job: JobPosting,
    prefs: UserPreferences,
) -> str:
    """
    Builds a generalized, profile-agnostic ATS evaluation prompt grounded
    strictly in the user's uploaded CV and optional UI preferences.
    """
    output_lang = "Spanish (Español)" if prefs.language == "es" else "English"

    exclude_entry = prefs.exclude_entry_level or ("exclude_entry_level" in prefs.dealbreaker_presets)

    entry_level_rule = (
        "3. Entry-level filter (USER ENABLED): Mark has_dealbreaker = true for internships "
        "(Intern / Practicante) or Junior / Graduate / Young Professional programs aimed at "
        "students or recent graduates."
        if exclude_entry
        else "3. Seniority alignment: Evaluate seniority strictly against the candidate's actual "
        "career level shown in the CV. Do not automatically reject internships/junior roles if the "
        "candidate is early-career, and do not reject mid-level roles solely for mild overqualification "
        "if the role is clearly aligned."
    )

    preset_rules = [
        f"- {DEALBREAKER_PRESETS[pid]['prompt_rule']}"
        for pid in prefs.dealbreaker_presets
        if pid in DEALBREAKER_PRESETS and pid != "exclude_entry_level"
    ]
    user_constraints_parts: list[str] = []
    if preset_rules:
        user_constraints_parts.append(
            "USER-SELECTED DEALBREAKERS (apply strictly):\n" + "\n".join(preset_rules)
        )
    if prefs.custom_notes.strip():
        user_constraints_parts.append(
            "ADDITIONAL USER PREFERENCES / NOTES:\n" + prefs.custom_notes.strip()
        )
    custom_notes_block = (
        "\n" + "\n\n".join(user_constraints_parts) + "\n"
        if user_constraints_parts
        else ""
    )

    # Keep prompt concise and within free-tier context windows
    cv_excerpt = cv_text[:14000]
    desc_excerpt = job.description[:10000]

    return f"""You are a senior technical recruiter and ATS auditor. Your job is to protect the candidate's time by being objective, realistic, and evidence-based—never inflate scores.

Write all free-text fields (candidate_fit_summary, location, salary, strengths, gaps_or_dealbreakers, cv_action_note, observations) in {output_lang}.
HOWEVER, keep the enum fields strictly in English exact values:
- work_mode: "Remote", "Hybrid", "On-site", or "Not specified"
- recommendation: "Apply with Tailored CV", "Apply with Master CV", "Optional (Below Experience)", or "Discard"

FOLLOW THESE 3 STEPS IN ORDER:

STEP 1 — AUDIT THE CANDIDATE CV:
Read the uploaded CV carefully. Identify real skills, tools, certifications, education, domains, recent seniority trajectory (especially the last 3–5 years), and measurable achievements. Never assume or invent experience that is not explicitly written in the CV.

STEP 2 — COMPARE THE JOB AGAINST THE CV:
1. Domain & niche mismatch: Mark has_dealbreaker = true ONLY if the job demands specialized technical, medical, legal, engineering, or regulated domain expertise completely absent from the candidate's background, OR a mandatory license/degree/language/location requirement the candidate clearly lacks.
2. Transferable vs. exclusive tools:
   - Treat directly equivalent tools within the same category as minor gaps, NOT dealbreakers (e.g., Power BI <-> Tableau/Looker; Jira <-> Asana/Monday; AWS <-> GCP/Azure basics).
   - Penalize score_skills and score_requirements strongly if the role requires deep production mastery of a closed ecosystem or core stack absent from the CV (e.g., SAP administration, embedded C++, clinical trials, etc.).
{entry_level_rule}
4. Career progression & overqualification (CRITICAL):
   - Compare the role's actual scope, autonomy, and level against the candidate's **recent** career level (most recent roles, leadership/analytical/project scope, and total years of experience).
   - Set `is_career_stepback = true` if the candidate clearly fulfills the job requirements, BUT the position represents a **step back** into a basic, frontline, or routine operational role the candidate has already outgrown (for example: an experienced manager/specialist/analyst matching a basic Customer Service Rep, Call Center Agent, frontline support, or routine clerical role simply because they did it earlier in their career).
   - When `is_career_stepback = true`: do NOT mark `has_dealbreaker = true` and do NOT artificially crush `score_skills` or `score_requirements` (their affinity can still be high because they can easily do the job). Instead, reflect the seniority mismatch in `score_seniority`, choose `recommendation = "Optional (Below Experience)"`, and explain clearly in `cv_action_note` why it is below their current experience while noting they could still apply as a backup.
   - Do NOT mark `is_career_stepback = true` for a lateral move OR for an Associate/mid-level role in a **new specialized track** the candidate is actively developing/pivoting into (e.g., transitioning into Data Analytics or a track mentioned in user preferences).
5. Education, degrees & "or equivalent experience" nuance (CRITICAL):
   - Always check whether a degree requirement is **strict** vs. **flexible**.
   - If the job mentions a Bachelor's/Master's degree **AND** includes equivalent-experience language (e.g., *"or equivalent professional experience"*, *"or equivalent combination of education and work experience"*, *"BS/BA or X+ years of relevant experience"*, *"título universitario o experiencia equivalente"*), then a missing degree is **NOT** a mandatory requirement or dealbreaker when the candidate has solid relevant experience—do NOT mark `has_dealbreaker = true` and do NOT heavily penalize `score_requirements` for it.
   - Only flag a missing degree as a serious gap (or dealbreaker if strictly required with no equivalent-experience alternative) when the posting explicitly requires the completed degree with no experience substitute.
{custom_notes_block}
STEP 3 — SUB-SCORES & RECOMMENDATION:
Assign 4 exact integer scores from 0 to 100 (use fine-grained numbers like 74, 83, 61—avoid rounding everything to multiples of 5):
- score_skills: match on core skills and transferable tools.
- score_requirements: fulfillment of mandatory qualifications and domain requirements.
- score_seniority: match on career level, scope, and years of experience (penalize when heavily under-leveled or over-leveled).
- score_evidence: verifiable achievements and metrics in the CV relevant to this role.

Criteria for recommendation:
- "Discard": if has_dealbreaker is true OR overall alignment is weak (< 70).
- "Optional (Below Experience)": if has_dealbreaker is false, overall alignment is solid (>= 70), AND `is_career_stepback = true` (the candidate is overqualified / role is a clear step back in career level, though they could still apply if they want a safety-net option).
- "Apply with Master CV": if overall alignment is solid (>= 70), `is_career_stepback = false`, and the candidate's current CV already fits the role well, or for 70-79 roles where heavy tailoring isn't needed.
- "Apply with Tailored CV": ONLY if overall alignment is high (>= 80), `is_career_stepback = false`, AND tailoring the summary/skills/keywords toward a specific angle of this job meaningfully increases interview odds.

Criteria for `observations` (1-2 clear, high-signal sentences shown directly in the main results table):
- Always explain concisely WHY the affinity score is high or low (key strengths vs. main gap/dealbreaker).
- If recommendation is "Apply with Tailored CV": explicitly state WHAT to tailor in the CV (e.g., which headline/summary angle, skills, or achievements to highlight).
- If recommendation is "Optional (Below Experience)": explicitly state WHY the role is below the candidate's current career level / a step-back (while noting they easily qualify if they want it as a backup).

--- CANDIDATE CV ---
{cv_excerpt}

--- JOB POSTING ---
Title: {job.title}
Company: {job.company}
Header / Location hint: {job.location_raw or "Not provided"}
Description:
{desc_excerpt}
"""


def compute_final_result(
    job: JobPosting,
    evaluation: JobEvaluation,
    provider_used: str,
    model_used: str,
    prefs: UserPreferences,
) -> AnalyzedJob:
    """Applies deterministic weighted scoring, optional location bonus, and guardrails."""
    affinity = round(
        evaluation.score_skills * 0.40
        + evaluation.score_requirements * 0.30
        + evaluation.score_seniority * 0.20
        + evaluation.score_evidence * 0.10
    )

    loc_bonus_applied = 0
    mode_bonus_applied = 0
    if evaluation.has_dealbreaker:
        affinity = min(affinity, 45)
    else:
        if prefs.preferred_location.strip() and prefs.location_bonus > 0:
            targets = [
                t.strip().lower()
                for t in prefs.preferred_location.split(",")
                if t.strip()
            ]
            haystack = f"{evaluation.location} {evaluation.work_mode} {job.location_raw}".lower()
            if any(target in haystack for target in targets):
                loc_bonus_applied = min(prefs.location_bonus, 100 - affinity)
                affinity = min(100, affinity + prefs.location_bonus)

        mode_bonus = 0
        if evaluation.work_mode == "Remote" and prefs.remote_bonus > 0:
            mode_bonus = prefs.remote_bonus
        elif evaluation.work_mode == "Hybrid" and prefs.hybrid_bonus > 0:
            mode_bonus = prefs.hybrid_bonus

        if mode_bonus > 0:
            mode_bonus_applied = min(mode_bonus, 100 - affinity)
            affinity = min(100, affinity + mode_bonus)

    is_stepback = bool(evaluation.is_career_stepback) or (
        evaluation.recommendation == "Optional (Below Experience)"
    )

    rec_code = evaluation.recommendation
    if evaluation.has_dealbreaker or affinity < 70:
        rec_code = "Discard"
    elif is_stepback:
        rec_code = "Optional (Below Experience)"
    elif affinity < 80 and rec_code == "Apply with Tailored CV":
        rec_code = "Apply with Master CV"

    lang = prefs.language
    rec_label = RECOMMENDATION_LABELS[lang][rec_code]
    work_mode_label = WORK_MODE_LABELS[lang].get(evaluation.work_mode, evaluation.work_mode)

    observations = (evaluation.observations or "").strip()
    if not observations:
        parts: list[str] = []
        if evaluation.candidate_fit_summary:
            parts.append(evaluation.candidate_fit_summary.rstrip(".") + ".")
        if rec_code == "Optional (Below Experience)":
            prefix = (
                "Debajo de tu nivel actual (opcional como respaldo): "
                if lang == "es"
                else "Below current experience level (optional backup): "
            )
            parts.append(prefix + evaluation.cv_action_note)
        elif rec_code == "Apply with Tailored CV":
            prefix = "Ajustar CV: " if lang == "es" else "Tailor CV: "
            parts.append(prefix + evaluation.cv_action_note)
        elif evaluation.cv_action_note:
            parts.append(evaluation.cv_action_note)
        observations = " ".join(p.strip() for p in parts if p.strip())

    return AnalyzedJob(
        job_id=job.job_id,
        title=job.title,
        company=job.company,
        url=job.url,
        affinity_score=affinity,
        location_bonus_applied=loc_bonus_applied,
        work_mode_bonus_applied=mode_bonus_applied,
        recommendation_code=rec_code,
        recommendation_label=rec_label,
        has_dealbreaker=evaluation.has_dealbreaker,
        is_career_stepback=is_stepback,
        subscores=SubScores(
            skills=evaluation.score_skills,
            requirements=evaluation.score_requirements,
            seniority=evaluation.score_seniority,
            evidence=evaluation.score_evidence,
        ),
        provider_used=provider_used,
        model_used=model_used,
        location=evaluation.location,
        work_mode=work_mode_label,
        cv_language=evaluation.cv_language,
        salary=evaluation.salary,
        candidate_fit_summary=evaluation.candidate_fit_summary,
        cv_action_note=evaluation.cv_action_note,
        observations=observations,
        strengths=evaluation.strengths,
        gaps_or_dealbreakers=evaluation.gaps_or_dealbreakers,
        ats_keywords=evaluation.ats_keywords,
        description=job.description,
    )


async def analyze_jobs(
    cv_text: str,
    jobs: list[JobPosting],
    prefs: UserPreferences,
    on_progress: ProgressCallback = None,
    router: MultiAIRouter | None = None,
) -> tuple[list[AnalyzedJob], AnalysisSummary]:
    """Evaluates all collected jobs concurrently across configured free AI providers."""
    started = time.perf_counter()
    ai_router = router or MultiAIRouter(routing_mode=prefs.routing_mode)

    valid_jobs: list[JobPosting] = []
    skipped_short = 0
    for job in jobs:
        if len(job.description.strip()) < 80:
            skipped_short += 1
        else:
            valid_jobs.append(job)

    total_valid = len(valid_jobs)
    if on_progress:
        await on_progress(
            {
                "type": "status",
                "stage": "analyzing",
                "message": f"Evaluating {total_valid} job(s) against your CV...",
                "total": total_valid,
            }
        )

    concurrency = get_ai_max_concurrency()
    sem = asyncio.Semaphore(concurrency)
    results: list[AnalyzedJob] = []
    failed = 0
    completed = 0
    lock = asyncio.Lock()

    async with httpx.AsyncClient(timeout=httpx.Timeout(45.0)) as http_client:

        async def process_one(job: JobPosting) -> None:
            nonlocal failed, completed
            async with sem:
                prompt = build_evaluation_prompt(cv_text, job, prefs)
                try:
                    evaluation, provider_name, model_name = await ai_router.evaluate_job(
                        prompt, http_client
                    )
                    analyzed = compute_final_result(
                        job, evaluation, provider_name, model_name, prefs
                    )
                    async with lock:
                        results.append(analyzed)
                        completed += 1
                        cur_completed = completed

                    if on_progress:
                        await on_progress(
                            {
                                "type": "job_result",
                                "completed": cur_completed,
                                "total": total_valid,
                                "job": analyzed.model_dump(),
                            }
                        )
                except Exception as exc:
                    async with lock:
                        failed += 1
                        completed += 1
                        cur_completed = completed

                    if on_progress:
                        await on_progress(
                            {
                                "type": "job_error",
                                "completed": cur_completed,
                                "total": total_valid,
                                "title": job.title,
                                "company": job.company,
                                "error": str(exc)[:220],
                            }
                        )

        await asyncio.gather(*(process_one(job) for job in valid_jobs))

    results.sort(key=lambda r: r.affinity_score, reverse=True)
    elapsed = round(time.perf_counter() - started, 2)

    providers_used: dict[str, int] = {}
    for r in results:
        key = f"{r.provider_used} ({r.model_used})"
        providers_used[key] = providers_used.get(key, 0) + 1

    summary = AnalysisSummary(
        total_scraped=len(jobs),
        total_analyzed=len(results),
        skipped_short=skipped_short,
        failed=failed,
        apply_tailored=sum(1 for r in results if r.recommendation_code == "Apply with Tailored CV"),
        apply_master=sum(1 for r in results if r.recommendation_code == "Apply with Master CV"),
        optional_below_exp=sum(
            1 for r in results if r.recommendation_code == "Optional (Below Experience)"
        ),
        discard=sum(1 for r in results if r.recommendation_code == "Discard"),
        avg_affinity=round(sum(r.affinity_score for r in results) / len(results), 1)
        if results
        else 0.0,
        elapsed_seconds=elapsed,
        providers_used=providers_used,
    )
    return results, summary
