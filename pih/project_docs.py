"""Human-readable projections of the frozen graph snapshot."""

from __future__ import annotations

import json
import re
from pathlib import Path

from config import (
    GAP_REGISTER_PATH,
    GENERATED_DIR,
    REQUIRED_PROJECT_FIELDS,
    VERIFIED_PATH,
)


def _slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")[:60] or "project"


def _name(item: dict, field: str) -> str:
    if field == "outcomes":
        return item.get("text", "")
    return item.get("name_raw") or item.get("name_normalized") or ""


def project_gaps(project: dict) -> list[str]:
    gaps = []
    for field in REQUIRED_PROJECT_FIELDS:
        if not project.get(field):
            gaps.append(field)
    return gaps


def _summary(project: dict, extractions: dict) -> str:
    for doc_id in project.get("evidenced_by", []):
        summary = (extractions.get(doc_id) or {}).get("doc_summary")
        if summary:
            return summary
    return "[gap: no material on executive summary]"


def render_project(project: dict, texts: dict, extractions: dict) -> str:
    lines = [
        f"# {project.get('name') or project['project_id']}",
        "",
        f"- **Project ID:** {project['project_id']}",
        f"- **Client:** {project.get('client') or '[gap: no material on client]'}",
        f"- **Industry:** {project.get('industry') or '[gap: no material on industry]'}",
        f"- **Dates:** {', '.join(project.get('date_hints', [])) or '[gap: no material on dates]'}",
        "",
        "## Executive summary",
        "",
        _summary(project, extractions),
    ]
    labels = {
        "people": "People",
        "techniques": "Techniques",
        "technologies": "Technologies",
        "outcomes": "Outcomes",
    }
    for field, heading in labels.items():
        lines.extend(["", f"## {heading}", ""])
        items = project.get(field, [])
        if not items:
            lines.append(f"- [gap: no material on {field}]")
            continue
        for item in items:
            label = _name(item, field)
            role = f" — {item.get('role')}" if item.get("role") else ""
            evidence = "; ".join(item.get("evidence", []))
            lines.append(f"- **{label}**{role}")
            if evidence:
                lines.append(f"  - Evidence: {evidence}")

    source_names = [
        texts.get(doc_id, {}).get("name", doc_id)
        for doc_id in project.get("evidenced_by", [])
    ]
    lines.extend(["", "## Evidenced by", ""])
    lines.extend([f"- {name}" for name in source_names] or ["- [gap: no source documents]"])
    lines.extend(["", "## Known gaps", ""])
    lines.extend([f"- Missing {gap}" for gap in project_gaps(project)] or ["- None identified"])
    return "\n".join(lines) + "\n"


def build_people_index(projects: list[dict], texts: dict) -> str:
    people: dict[str, list[str]] = {}
    for project in projects:
        for person in project.get("people", []):
            name = _name(person, "people")
            sources = ", ".join(texts.get(doc, {}).get("name", doc) for doc in person.get("sources", []))
            people.setdefault(name, []).append(
                f"- {project.get('name')} — {person.get('role', 'unknown')} — sources: {sources or 'unknown'}"
            )
    lines = ["# People index", ""]
    for person in sorted(people):
        lines.extend([f"## {person}", "", *people[person], ""])
    if not people:
        lines.append("_No people found._")
    return "\n".join(lines).rstrip() + "\n"


def build_gap_register(projects: list[dict], who_lookup=None) -> list[dict]:
    rows = []
    for project in projects:
        missing = project_gaps(project)
        if not missing:
            continue
        contact = who_lookup(project["project_id"]) if who_lookup else {"name": "unknown", "why": "No contact indexed"}
        for field in missing:
            rows.append(
                {
                    "project_id": project["project_id"],
                    "project": project.get("name") or project["project_id"],
                    "missing": field,
                    "who_to_ask": contact.get("name", "unknown"),
                    "why": contact.get("why", "No contact indexed"),
                }
            )
    return rows


def write_projections(
    projects: list[dict],
    texts: dict,
    extractions: dict,
    gaps: list[dict],
    output_dir: Path = GENERATED_DIR,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for old in output_dir.glob("PROJECT_*.md"):
        old.unlink()
    for project in projects:
        path = output_dir / f"PROJECT_{project['project_id']}_{_slug(project.get('name') or '')}.md"
        path.write_text(render_project(project, texts, extractions), encoding="utf-8")
    (output_dir / "PEOPLE_INDEX.md").write_text(build_people_index(projects, texts), encoding="utf-8")
    GAP_REGISTER_PATH.write_text(json.dumps(gaps, indent=2, ensure_ascii=False), encoding="utf-8")
    gap_lines = ["# Gap register", ""]
    gap_lines.extend(
        f"- **{row['project']}** — missing {row['missing']} — ask {row['who_to_ask']} ({row['why']})"
        for row in gaps
    )
    if not gaps:
        gap_lines.append("_No gaps found._")
    (output_dir / "GAP_REGISTER.md").write_text("\n".join(gap_lines) + "\n", encoding="utf-8")
    if not VERIFIED_PATH.exists():
        VERIFIED_PATH.write_text("[]\n", encoding="utf-8")
    verified = json.loads(VERIFIED_PATH.read_text(encoding="utf-8"))
    verified_lines = ["# Verified knowledge", ""]
    for item in verified:
        verified_lines.extend(
            [
                f"## {item.get('project_id')} — {item.get('field')}",
                "",
                item.get("answer_text", ""),
                "",
                f"- Verified by: {item.get('source_person', 'unknown')}",
                f"- Verified at: {item.get('verified_at', 'unknown')}",
                f"- Question: {item.get('question', '')}",
                "",
            ]
        )
    if not verified:
        verified_lines.append("_No captured answers yet._")
    (output_dir / "VERIFIED_KNOWLEDGE.md").write_text(
        "\n".join(verified_lines).rstrip() + "\n",
        encoding="utf-8",
    )

