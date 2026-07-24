"""Local document ingestion for Recall."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

from config import DOCS_DIR, SUPPORTED_EXTENSIONS


def stable_doc_id(path: Path, root: Path = DOCS_DIR) -> str:
    relative = path.resolve().relative_to(root.resolve()).as_posix().lower()
    base = re.sub(r"[^a-z0-9]+", "-", relative).strip("-")
    digest = hashlib.sha1(relative.encode("utf-8")).hexdigest()[:8]
    return f"{base[:80]}-{digest}"


def _read_pptx(path: Path) -> str:
    from pptx import Presentation

    presentation = Presentation(path)
    blocks: list[str] = []
    for number, slide in enumerate(presentation.slides, 1):
        slide_text = [
            shape.text.strip()
            for shape in slide.shapes
            if hasattr(shape, "text") and shape.text.strip()
        ]
        try:
            notes = slide.notes_slide.notes_text_frame.text.strip()
            if notes:
                slide_text.append(f"Notes: {notes}")
        except (AttributeError, ValueError):
            pass
        if slide_text:
            blocks.append(f"[Slide {number}]\n" + "\n".join(slide_text))
    return "\n\n".join(blocks)


def _read_docx(path: Path) -> str:
    from docx import Document

    document = Document(path)
    blocks = [paragraph.text.strip() for paragraph in document.paragraphs if paragraph.text.strip()]
    for table in document.tables:
        for row in table.rows:
            values = [cell.text.strip() for cell in row.cells]
            if any(values):
                blocks.append(" | ".join(values))
    return "\n".join(blocks)


def _read_pdf(path: Path) -> str:
    from pdfminer.high_level import extract_text

    return extract_text(str(path))


def read_document(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".pptx":
        return _read_pptx(path)
    if suffix == ".docx":
        return _read_docx(path)
    if suffix == ".pdf":
        return _read_pdf(path)
    if suffix in {".md", ".txt"}:
        return path.read_text(encoding="utf-8", errors="replace")
    raise ValueError(f"Unsupported document type: {path.suffix}")


def ingest_documents(root: Path = DOCS_DIR) -> dict[str, dict[str, str]]:
    documents: dict[str, dict[str, str]] = {}
    if not root.exists():
        return documents
    paths = sorted(
        path
        for path in root.rglob("*")
        if path.is_file()
        and path.suffix.lower() in SUPPORTED_EXTENSIONS
        and "_generated" not in path.parts
    )
    for path in paths:
        text = read_document(path).strip()
        if not text:
            continue
        doc_id = stable_doc_id(path, root)
        documents[doc_id] = {
            "name": path.name,
            "relative_path": path.relative_to(root).as_posix(),
            "text": text,
        }
    return documents

