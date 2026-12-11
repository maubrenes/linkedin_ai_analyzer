from __future__ import annotations

import io
from datetime import datetime

from openpyxl import Workbook
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side

from core.models import AnalysisSummary, AnalyzedJob


def _clean_excel_val(val):
    if isinstance(val, str):
        return ILLEGAL_CHARACTERS_RE.sub("", val)
    return val

HEADERS = {
    "en": [
        ("Affinity %", 13),
        ("Recommendation", 26),
        ("Job Title", 32),
        ("Company", 22),
        ("Observations", 52),
        ("Location", 22),
        ("Work Mode", 14),
        ("CV Language", 13),
        ("Salary", 18),
        ("Strict Filter Hit", 15),
        ("Breakdown (S/R/Sn/E)", 20),
        ("Fit Summary", 36),
        ("Action / CV Advice", 42),
        ("Strengths", 42),
        ("Gaps or Risks", 42),
        ("ATS Keywords", 34),
        ("Job Link", 16),
        ("Job ID", 15),
    ],
    "es": [
        ("Afinidad %", 13),
        ("Recomendación", 28),
        ("Título", 32),
        ("Empresa", 22),
        ("Observaciones", 52),
        ("Ubicación", 22),
        ("Modalidad", 14),
        ("Idioma CV", 13),
        ("Salario", 18),
        ("Filtro Estricto", 15),
        ("Desglose (S/R/N/M)", 20),
        ("Resumen Calce", 36),
        ("Justificación / Acción CV", 42),
        ("Fortalezas", 42),
        ("Brechas o Riesgos", 42),
        ("Keywords ATS", 34),
        ("Enlace Vacante", 16),
        ("Job ID", 15),
    ],
}


def _row_values(job: AnalyzedJob, language: str) -> list:
    yes_str, no_str = ("Sí", "No") if language == "es" else ("Yes", "No")
    breakdown = (
        f"{job.subscores.skills}/{job.subscores.requirements}/"
        f"{job.subscores.seniority}/{job.subscores.evidence}"
    )
    obs = job.observations or f"{job.candidate_fit_summary} {job.cv_action_note}".strip()
    return [
        job.affinity_score,
        job.recommendation_label,
        job.title,
        job.company,
        obs,
        job.location,
        job.work_mode,
        job.cv_language,
        job.salary,
        yes_str if job.has_dealbreaker else no_str,
        breakdown,
        job.candidate_fit_summary,
        job.cv_action_note,
        " | ".join(job.strengths),
        " | ".join(job.gaps_or_dealbreakers),
        ", ".join(job.ats_keywords),
        job.url,
        job.job_id,
    ]


def build_excel_bytes(
    results: list[AnalyzedJob],
    summary: AnalysisSummary,
    language: str = "en",
) -> bytes:
    """Generates a styled Excel (.xlsx) workbook in memory."""
    wb = Workbook()
    ws = wb.active
    ws.title = "Análisis Vacantes" if language == "es" else "Job Analysis"

    columns = HEADERS.get(language, HEADERS["en"])
    header_fill = PatternFill(start_color="1E3A5F", end_color="1E3A5F", fill_type="solid")
    header_font = Font(name="Calibri", size=11, color="FFFFFF", bold=True)
    thin_border = Border(
        bottom=Side(style="thin", color="E2E8F0"),
        right=Side(style="thin", color="F1F5F9"),
    )

    green_fill = PatternFill(start_color="DCFCE7", end_color="DCFCE7", fill_type="solid")
    green_font = Font(name="Calibri", bold=True, color="166534")
    amber_fill = PatternFill(start_color="FEF9C3", end_color="FEF9C3", fill_type="solid")
    amber_font = Font(name="Calibri", bold=True, color="854D0E")
    blue_fill = PatternFill(start_color="DBEAFE", end_color="DBEAFE", fill_type="solid")
    blue_font = Font(name="Calibri", bold=True, color="1E40AF")
    red_fill = PatternFill(start_color="FEE2E2", end_color="FEE2E2", fill_type="solid")
    red_font = Font(name="Calibri", bold=True, color="991B1B")

    ws.row_dimensions[1].height = 26
    for col_idx, (name, width) in enumerate(columns, start=1):
        cell = ws.cell(row=1, column=col_idx, value=name)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        ws.column_dimensions[cell.column_letter].width = width

    ws.freeze_panes = "A2"

    open_label = "Abrir vacante" if language == "es" else "Open job"
    for row_idx, job in enumerate(results, start=2):
        values = _row_values(job, language)
        for col_idx, raw_val in enumerate(values, start=1):
            val = _clean_excel_val(raw_val)
            cell = ws.cell(row=row_idx, column=col_idx, value=val)
            cell.font = Font(name="Calibri", size=10)
            cell.alignment = Alignment(vertical="top", wrap_text=True)
            cell.border = thin_border

            if col_idx == 1:
                cell.alignment = Alignment(horizontal="center", vertical="top")
                cell.number_format = '0"%"'
                if job.affinity_score >= 80:
                    cell.fill, cell.font = green_fill, green_font
                elif job.affinity_score >= 70:
                    cell.fill, cell.font = amber_fill, amber_font
                else:
                    cell.fill, cell.font = red_fill, red_font
            elif col_idx == 2:
                cell.alignment = Alignment(horizontal="center", vertical="top", wrap_text=True)
                if job.recommendation_code == "Apply with Tailored CV":
                    cell.fill, cell.font = green_fill, green_font
                elif job.recommendation_code == "Apply with Master CV":
                    cell.fill, cell.font = amber_fill, amber_font
                elif job.recommendation_code == "Optional (Below Experience)":
                    cell.fill, cell.font = blue_fill, blue_font
                else:
                    cell.fill, cell.font = red_fill, red_font
            elif col_idx == 17 and val:
                cell.value = open_label
                cell.hyperlink = val
                cell.font = Font(name="Calibri", size=10, color="0563C1", underline="single")
                cell.alignment = Alignment(horizontal="center", vertical="top")
            elif col_idx in (6, 7, 8, 10, 11):
                cell.alignment = Alignment(horizontal="center", vertical="top", wrap_text=True)

    ws.auto_filter.ref = ws.dimensions

    # Second sheet: Summary KPIs
    ws_sum = wb.create_sheet(title="Resumen" if language == "es" else "Summary")
    ws_sum.column_dimensions["A"].width = 34
    ws_sum.column_dimensions["B"].width = 24

    title_cell = ws_sum["A1"]
    title_cell.value = (
        "Resumen de Análisis de Vacantes" if language == "es" else "Job Affinity Analysis Summary"
    )
    title_cell.font = Font(name="Calibri", size=14, bold=True, color="1E3A5F")

    kpi_rows = (
        [
            ("Fecha de generación", datetime.now().strftime("%Y-%m-%d %H:%M")),
            ("Vacantes recolectadas", summary.total_scraped),
            ("Vacantes analizadas", summary.total_analyzed),
            ("Aplicar con CV personalizado", summary.apply_tailored),
            ("Aplicar con Master CV", summary.apply_master),
            ("Opcional (Debajo de experiencia)", summary.optional_below_exp),
            ("Descartar", summary.discard),
            ("Afinidad promedio (%)", summary.avg_affinity),
            ("Tiempo total (segundos)", summary.elapsed_seconds),
        ]
        if language == "es"
        else [
            ("Generated at", datetime.now().strftime("%Y-%m-%d %H:%M")),
            ("Total jobs collected", summary.total_scraped),
            ("Total jobs analyzed", summary.total_analyzed),
            ("Apply with Tailored CV", summary.apply_tailored),
            ("Apply with Master CV", summary.apply_master),
            ("Optional (Below Experience)", summary.optional_below_exp),
            ("Discard", summary.discard),
            ("Average affinity (%)", summary.avg_affinity),
            ("Elapsed time (seconds)", summary.elapsed_seconds),
        ]
    )

    for idx, (label, val) in enumerate(kpi_rows, start=3):
        c_label = ws_sum.cell(row=idx, column=1, value=label)
        c_val = ws_sum.cell(row=idx, column=2, value=val)
        c_label.font = Font(name="Calibri", size=10, bold=True)
        c_val.font = Font(name="Calibri", size=10)

    buffer = io.BytesIO()
    wb.save(buffer)
    return buffer.getvalue()

