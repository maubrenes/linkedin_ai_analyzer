from __future__ import annotations

import io
import re
from docx import Document
from pypdf import PdfReader


SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}


def _normalize_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _extract_pdf(data: bytes) -> str:
    reader = PdfReader(io.BytesIO(data))
    pages: list[str] = []
    for page in reader.pages:
        page_text = page.extract_text() or ""
        if page_text.strip():
            pages.append(page_text)
    return "\n\n".join(pages)


def _extract_docx(data: bytes) -> str:
    doc = Document(io.BytesIO(data))
    chunks: list[str] = []

    for para in doc.paragraphs:
        if para.text.strip():
            chunks.append(para.text.strip())

    # Many modern CVs use tables for layout; extract unique cell lines cleanly.
    seen_cells: set[str] = set()
    for table in doc.tables:
        for row in table.rows:
            row_parts: list[str] = []
            for cell in row.cells:
                cell_text = " ".join(cell.text.split()).strip()
                if cell_text and cell_text not in seen_cells:
                    seen_cells.add(cell_text)
                    row_parts.append(cell_text)
            if row_parts:
                chunks.append(" | ".join(row_parts))

    return "\n".join(chunks)


def _extract_plain(data: bytes) -> str:
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="ignore")


def extract_cv_text(filename: str, data: bytes) -> str:
    """Extracts and cleans text from an uploaded PDF, DOCX, or TXT resume."""
    lower = (filename or "").lower()
    ext = "." + lower.rsplit(".", 1)[-1] if "." in lower else ""

    if ext == ".pdf":
        raw = _extract_pdf(data)
    elif ext == ".docx":
        raw = _extract_docx(data)
    elif ext in (".txt", ".md", ""):
        raw = _extract_plain(data)
    else:
        raise ValueError(
            f"Unsupported CV file format '{ext}'. Please upload a PDF, DOCX, or TXT file."
        )

    cleaned = _normalize_text(raw)
    if len(cleaned) < 80:
        raise ValueError(
            "Could not extract enough text from the CV (found fewer than 80 characters). "
            "If it is a scanned image PDF, please upload a text-based PDF, DOCX, or TXT."
        )
    return cleaned
