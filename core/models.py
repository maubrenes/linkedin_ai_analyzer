from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field


class JobPosting(BaseModel):
    job_id: str
    title: str
    company: str
    location_raw: str = ""
    url: str = ""
    description: str = ""
    source: Literal["linkedin_search", "linkedin_url", "manual"] = "linkedin_search"


class UserPreferences(BaseModel):
    language: Literal["en", "es"] = "en"
    preferred_location: str = ""
    location_bonus: int = Field(default=5, ge=0, le=15)
    remote_bonus: int = Field(default=0, ge=0, le=15)
    hybrid_bonus: int = Field(default=0, ge=0, le=15)
    exclude_entry_level: bool = False
    dealbreaker_presets: list[str] = Field(default_factory=list)
    custom_notes: str = ""
    routing_mode: Literal["round_robin", "priority"] = "round_robin"
    max_jobs: int = Field(default=25, ge=1, le=200)


RecommendationCode = Literal[
    "Apply with Tailored CV",
    "Apply with Master CV",
    "Optional (Below Experience)",
    "Discard",
]


class JobEvaluation(BaseModel):
    """Structured evaluation returned by any AI provider."""

    candidate_fit_summary: str = Field(
        description="One-line summary of what the candidate's CV brings to this specific role."
    )
    location: str = Field(
        description="City, state/province, and/or country mentioned in the job header or description. Use 'Not specified' (or 'No especificada' in Spanish) if absent."
    )
    work_mode: Literal["Remote", "Hybrid", "On-site", "Not specified"] = Field(
        description="Must be exactly one of: 'Remote', 'Hybrid', 'On-site', 'Not specified'."
    )
    cv_language: str = Field(
        description="Language the application/CV should be submitted in (e.g., 'English', 'Spanish', 'French')."
    )
    salary: str = Field(
        description="Salary range if explicitly stated in the job post, otherwise 'Not specified' (or 'No especificado' in Spanish)."
    )
    strengths: list[str] = Field(
        description="Top 3 concrete, evidence-backed alignments between the candidate's CV and this role."
    )
    gaps_or_dealbreakers: list[str] = Field(
        description="Missing requirements, tool/domain gaps, or ATS screening risks."
    )
    has_dealbreaker: bool = Field(
        description="True ONLY if there is a mandatory disqualifying requirement the candidate clearly lacks."
    )
    is_career_stepback: bool = Field(
        default=False,
        description="True if the candidate easily meets the requirements, BUT the role is clearly below their current seniority/career trajectory (e.g. a basic frontline/support/junior operational role they outgrew years ago), making it a career step-back even though they could still apply as a backup. False for lateral moves or intentional pivots into a new/growing specialty.",
    )
    score_skills: int = Field(
        ge=0,
        le=100,
        description="0-100 exact integer (avoid rounding everything to multiples of 5): match on core skills and transferable tools.",
    )
    score_requirements: int = Field(
        ge=0,
        le=100,
        description="0-100 exact integer: fulfillment of mandatory qualifications and domain requirements.",
    )
    score_seniority: int = Field(
        ge=0,
        le=100,
        description="0-100 exact integer: match on seniority level, scope, and years of experience.",
    )
    score_evidence: int = Field(
        ge=0,
        le=100,
        description="0-100 exact integer: concrete achievements, metrics, and proven impact in the CV relevant to this role.",
    )
    recommendation: RecommendationCode = Field(
        description="Must be exactly one of: 'Apply with Tailored CV', 'Apply with Master CV', 'Optional (Below Experience)', 'Discard'."
    )
    cv_action_note: str = Field(
        description="Specific advice: what to emphasize if tailoring, why the Master CV is already sufficient, why it is a career step-back (optional backup), or why to skip."
    )
    observations: str = Field(
        default="",
        description="Clear, concise 1-2 sentence synthesis for the main table: explain WHY the affinity is high or low, what specifically to tailor in the CV if 'Apply with Tailored CV', or why it is a career step-back if 'Optional (Below Experience)'.",
    )
    ats_keywords: list[str] = Field(
        description="5 to 8 critical ATS keywords extracted from the job description."
    )


class SubScores(BaseModel):
    skills: int
    requirements: int
    seniority: int
    evidence: int


class AnalyzedJob(BaseModel):
    job_id: str
    title: str
    company: str
    url: str
    affinity_score: int
    location_bonus_applied: int = 0
    work_mode_bonus_applied: int = 0
    recommendation_code: RecommendationCode
    recommendation_label: str
    has_dealbreaker: bool
    is_career_stepback: bool = False
    subscores: SubScores
    provider_used: str
    model_used: str
    location: str
    work_mode: str
    cv_language: str
    salary: str
    candidate_fit_summary: str
    cv_action_note: str
    observations: str = ""
    strengths: list[str]
    gaps_or_dealbreakers: list[str]
    ats_keywords: list[str]
    description: str = ""


class AnalysisSummary(BaseModel):
    total_scraped: int
    total_analyzed: int
    skipped_short: int = 0
    failed: int = 0
    apply_tailored: int = 0
    apply_master: int = 0
    optional_below_exp: int = 0
    discard: int = 0
    avg_affinity: float = 0.0
    elapsed_seconds: float = 0.0
    providers_used: dict[str, int] = Field(default_factory=dict)
