"""Grounded query and capture engine shared by the app and test runner."""

from __future__ import annotations

import json
import os
import re
import tempfile
import threading
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import networkx as nx

from config import (
    ANSWER_MODEL,
    CHUNKS_PATH,
    GAP_REGISTER_PATH,
    GENERATED_DIR,
    GRAPH_NODES_PATH,
    GRAPH_PATH,
    REQUIRED_PROJECT_FIELDS,
    TEXTS_PATH,
    VERIFIED_PATH,
)
from pih_resolve import name_similarity, norm

from .embed import cosine_search, load_index
from .graph import entity_id, load_graph, project_edges, project_ids, save_graph

_CAPTURE_LOCK = threading.RLock()
_GOOD_CONFIDENCE = {"medium", "high"}


def _read_json(path: Path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default
    except (json.JSONDecodeError, OSError):
        return default


def _atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        os.replace(temp_name, path)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)


@lru_cache(maxsize=1)
def get_graph() -> nx.MultiDiGraph:
    return load_graph(GRAPH_PATH)


@lru_cache(maxsize=1)
def _texts() -> dict:
    return _read_json(TEXTS_PATH, {})


def refresh() -> None:
    get_graph.cache_clear()
    _texts.cache_clear()


def _doc_name(doc_id: str) -> str:
    return _texts().get(doc_id, {}).get("name", doc_id)


def _source_rows(source_ids: list[str], evidence: list[str] | None = None) -> list[dict]:
    snippets = evidence or []
    return [
        {
            "doc": _doc_name(doc_id),
            "evidence": snippets[min(index, len(snippets) - 1)] if snippets else "",
        }
        for index, doc_id in enumerate(dict.fromkeys(source_ids))
    ]


def _edge_is_grounded(data: dict) -> bool:
    return bool(data.get("verified")) or data.get("confidence") in _GOOD_CONFIDENCE


def _question_field(question: str) -> str:
    q = norm(question)
    rules = (
        (("lead", "who led", "leader"), "people"),
        (("sign", "signed"), "people"),
        (("deliver", "team", "who worked"), "people"),
        (("technique", "method", "approach"), "techniques"),
        (("technology", "technologies", "platform", "tool", "stack"), "technologies"),
        (("outcome", "result", "impact", "metric", "benefit"), "outcomes"),
        (("client", "customer"), "client"),
        (("industry", "sector"), "industry"),
        (("date", "when", "year"), "date_hints"),
    )
    for terms, field in rules:
        if any(term in q for term in terms):
            return field
    return "narrative"


def _label_score(question: str, label: str) -> float:
    q = norm(question)
    candidate = norm(label)
    if not candidate:
        return 0.0
    if candidate in q:
        return 1.0
    q_tokens = q.split()
    size = max(1, len(candidate.split()))
    windows = [" ".join(q_tokens[i : i + size]) for i in range(max(1, len(q_tokens) - size + 1))]
    return max((name_similarity(candidate, window) for window in windows), default=0.0)


def _fuzzy_links(question: str) -> list[str]:
    graph = get_graph()
    scored = []
    for node, data in graph.nodes(data=True):
        if data.get("type") not in {
            "project",
            "person",
            "client",
            "industry",
            "technique",
            "technology",
        }:
            continue
        score = _label_score(question, str(data.get("label", "")))
        if score >= 0.82:
            scored.append((score, node))
    scored.sort(reverse=True)
    if scored:
        best = scored[0][0]
        return [node for score, node in scored if score >= max(0.82, best - 0.06)][:5]

    # A short project nickname ("Atlas") is common in natural questions. Use it
    # only when it is a distinctive token in the graph, preserving strict linking.
    stop_words = {
        "analytics", "modernization", "project", "platform", "forecasting",
        "technology", "client", "industry", "data",
    }
    question_tokens = set(norm(question).split()) - stop_words
    token_nodes: dict[str, set[str]] = {}
    for node, data in graph.nodes(data=True):
        if data.get("type") not in {"project", "client", "person", "technology", "technique"}:
            continue
        for token in set(norm(str(data.get("label", ""))).split()) - stop_words:
            if len(token) >= 5:
                token_nodes.setdefault(token, set()).add(node)
    matches = set()
    for token in question_tokens:
        owners = token_nodes.get(token, set())
        if 0 < len(owners) <= 2:
            matches.update(owners)
    return list(matches)[:5]


def _llm_link(question: str) -> list[str]:
    if not os.getenv("OPENAI_API_KEY"):
        return []
    graph = get_graph()
    candidates = [
        {"id": node, "name": data.get("label"), "type": data.get("type")}
        for node, data in graph.nodes(data=True)
        if data.get("type") in {"project", "person", "technology", "technique"}
    ][:200]
    if not candidates:
        return []
    from openai import OpenAI

    client = OpenAI()
    response = client.chat.completions.create(
        model=ANSWER_MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "Map the question to one supplied entity. Return only its id, "
                    "or exactly none. Never invent an id."
                ),
            },
            {
                "role": "user",
                "content": json.dumps({"question": question, "candidates": candidates}, ensure_ascii=False),
            },
        ],
    )
    linked = response.choices[0].message.content.strip()
    return [linked] if linked in graph else []


def _linked_nodes(question: str) -> list[str]:
    return _fuzzy_links(question) or _llm_link(question)


def _linked_projects(linked: list[str]) -> set[str]:
    graph = get_graph()
    projects: set[str] = set()
    for node in linked:
        if graph.nodes[node].get("type") == "project":
            projects.add(node)
        for predecessor in graph.predecessors(node):
            if graph.nodes[predecessor].get("type") == "project":
                projects.add(predecessor)
    return projects


def _verified_answer(question: str, linked_projects: set[str]) -> dict | None:
    q = norm(question)
    candidates = []
    for item in _read_json(VERIFIED_PATH, []):
        same_project = not linked_projects or item.get("project_id") in linked_projects
        asked = norm(item.get("question", ""))
        if same_project and (q == asked or (asked and name_similarity(q, asked) >= 0.90)):
            candidates.append(item)
    if not candidates:
        return None
    latest = candidates[-1]
    return {
        "answer": latest.get("answer_text", ""),
        "sources": [
            {
                "doc": f"Verified by {latest.get('source_person', 'unknown')}",
                "evidence": latest.get("question", ""),
            }
        ],
        "grounded": True,
        "gap": None,
    }


def _relationship_answer(question: str, linked: list[str], projects: set[str]) -> dict | None:
    graph = get_graph()
    field = _question_field(question)
    q = norm(question)
    edge_types: set[str] | None = None
    if field == "people":
        if "sign" in q:
            edge_types = {"signed_by"}
        elif "deliver" in q or "team" in q or "worked" in q:
            edge_types = {"delivered_by"}
        else:
            edge_types = {"led_by"}
    elif field == "techniques":
        edge_types = {"used_technique"}
    elif field == "technologies":
        edge_types = {"used_tech"}
    elif field == "outcomes":
        edge_types = {"achieved"}
    elif field == "client":
        edge_types = {"for_client"}
    elif field == "industry":
        edge_types = {"in_industry"}

    # "Which projects used X?" starts from the linked technique/technology node.
    if ("which project" in q or "what project" in q) and linked:
        matches = []
        sources = []
        for target in linked:
            for source, _, data in graph.in_edges(target, data=True):
                if graph.nodes[source].get("type") != "project" or not _edge_is_grounded(data):
                    continue
                matches.append(graph.nodes[source].get("label", source))
                sources.extend(_source_rows(data.get("sources", []), data.get("evidence", [])))
        if matches:
            technology = graph.nodes[linked[0]].get("label", "that capability")
            return {
                "answer": f"Projects using {technology}: " + ", ".join(sorted(set(matches))) + ".",
                "sources": sources,
                "grounded": True,
                "gap": None,
            }

    if not projects or edge_types is None:
        return None
    facts = []
    sources = []
    for project_id in projects:
        for _, target, data in project_edges(graph, project_id, edge_types):
            if not _edge_is_grounded(data):
                continue
            facts.append((graph.nodes[project_id].get("label", project_id), graph.nodes[target].get("label", target)))
            sources.extend(_source_rows(data.get("sources", []), data.get("evidence", [])))
    if not facts:
        return None
    grouped: dict[str, list[str]] = {}
    for project, value in facts:
        grouped.setdefault(project, []).append(value)
    answer_text = " ".join(
        f"{project}: {', '.join(dict.fromkeys(values))}."
        for project, values in grouped.items()
    )
    return {"answer": answer_text, "sources": sources, "grounded": True, "gap": None}


def _narrative_answer(question: str, projects: set[str]) -> dict | None:
    try:
        chunks = cosine_search(question, project_ids=projects or None)
    except (RuntimeError, ImportError):
        return None
    if not chunks:
        return None
    if not os.getenv("OPENAI_API_KEY"):
        return None
    from openai import OpenAI

    context = "\n\n".join(
        f"[SOURCE: {chunk['doc_name']}]\n{chunk['text']}" for chunk in chunks
    )
    client = OpenAI()
    response = client.chat.completions.create(
        model=ANSWER_MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "Answer ONLY from the provided context blocks, each of which has a source. "
                    "If the context does not contain the answer, reply exactly with INSUFFICIENT "
                    "and nothing else. Never use outside knowledge. Cite the source of each claim."
                ),
            },
            {"role": "user", "content": f"Question: {question}\n\n{context}"},
        ],
    )
    text = response.choices[0].message.content.strip()
    if text == "INSUFFICIENT":
        return None
    return {
        "answer": text,
        "sources": [
            {"doc": chunk["doc_name"], "evidence": chunk["text"][:240]}
            for chunk in chunks
        ],
        "grounded": True,
        "gap": None,
    }


def who_to_ask(project_id: str) -> dict:
    graph = get_graph()
    if project_id not in graph:
        return {"name": "unknown", "why": "Project is not in the frozen graph"}
    for edge_type, reason in (
        ("led_by", "Project lead"),
        ("delivered_by", "Delivery team member"),
    ):
        for _, person, data in project_edges(graph, project_id, {edge_type}):
            if _edge_is_grounded(data):
                return {"name": graph.nodes[person].get("label", "unknown"), "why": reason}
    source_nodes = [
        target for _, target, _ in project_edges(graph, project_id, {"evidenced_by"})
    ]
    for source_node in source_nodes:
        for person, _, data in graph.in_edges(source_node, data=True):
            if data.get("type") == "authored" and _edge_is_grounded(data):
                return {
                    "name": graph.nodes[person].get("label", "unknown"),
                    "why": f"Associated with source {_doc_name(graph.nodes[source_node].get('doc_id', ''))}",
                }
    return {"name": "unknown", "why": "No lead, delivery member, or source author is indexed"}


def _gap(question: str, projects: set[str]) -> dict:
    graph = get_graph()
    project_id = next(iter(projects), "")
    project_name = graph.nodes[project_id].get("label", project_id) if project_id else "Unknown project"
    contact = who_to_ask(project_id) if project_id else {"name": "unknown", "why": "No project could be linked"}
    return {
        "answer": f"No material found — ask {contact['name']}",
        "sources": [],
        "grounded": False,
        "gap": {
            "project": project_id or project_name,
            "project_name": project_name,
            "missing": _question_field(question),
            "who_to_ask": contact["name"],
            "why": contact["why"],
        },
    }


def answer(question: str) -> dict:
    question = question.strip()
    if not question:
        return _gap(question, set())
    linked = _linked_nodes(question)
    projects = _linked_projects(linked)
    return (
        _verified_answer(question, projects)
        or _relationship_answer(question, linked, projects)
        or _narrative_answer(question, projects)
        or _gap(question, projects)
    )


def _rewrite_verified_markdown(records: list[dict]) -> None:
    path = GENERATED_DIR / "VERIFIED_KNOWLEDGE.md"
    lines = ["# Verified knowledge", ""]
    for item in records:
        lines.extend(
            [
                f"## {item['project_id']} — {item['field']}",
                "",
                item["answer_text"],
                "",
                f"- Verified by: {item['source_person']}",
                f"- Verified at: {item['verified_at']}",
                f"- Question: {item['question']}",
                "",
            ]
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def _capture_target(field: str, answer_text: str) -> tuple[str, str]:
    normalized = field.lower().strip()
    mappings = {
        "people": ("person", "verified_person"),
        "person": ("person", "verified_person"),
        "technique": ("technique", "used_technique"),
        "techniques": ("technique", "used_technique"),
        "technology": ("technology", "used_tech"),
        "technologies": ("technology", "used_tech"),
        "outcome": ("outcome", "achieved"),
        "outcomes": ("outcome", "achieved"),
        "client": ("client", "for_client"),
        "industry": ("industry", "in_industry"),
    }
    return mappings.get(normalized, ("verified_fact", f"verified_{normalized or 'fact'}"))


def capture(
    question: str,
    project_id: str,
    field: str,
    answer_text: str,
    source_person: str,
) -> None:
    if not all(value.strip() for value in (question, project_id, field, answer_text, source_person)):
        raise ValueError("question, project_id, field, answer_text, and source_person are required")
    with _CAPTURE_LOCK:
        graph = load_graph(GRAPH_PATH)
        if project_id not in graph or graph.nodes[project_id].get("type") != "project":
            raise ValueError(f"Unknown project_id: {project_id}")
        now = datetime.now(timezone.utc).isoformat()
        record = {
            "question": question.strip(),
            "project_id": project_id,
            "field": field.strip(),
            "answer_text": answer_text.strip(),
            "source_person": source_person.strip(),
            "verified_at": now,
        }
        records = _read_json(VERIFIED_PATH, [])
        records.append(record)
        _atomic_json(VERIFIED_PATH, records)
        _rewrite_verified_markdown(records)

        kind, edge_type = _capture_target(field, answer_text)
        target = entity_id(kind, answer_text)
        graph.add_node(target, type=kind, label=answer_text.strip())
        graph.add_edge(
            project_id,
            target,
            key=f"{edge_type}:{target}:verified",
            type=edge_type,
            sources=[f"verified:{source_person.strip()}"],
            evidence=[answer_text.strip()],
            confidence="high",
            verified=True,
            verified_by=source_person.strip(),
            verified_at=now,
        )
        save_graph(graph, GRAPH_PATH)
        refresh()


def gap_report() -> list[dict]:
    graph = get_graph()
    edge_for_field = {
        "client": {"for_client"},
        "industry": {"in_industry"},
        "people": {"led_by", "delivered_by", "signed_by", "verified_person"},
        "techniques": {"used_technique"},
        "technologies": {"used_tech"},
        "outcomes": {"achieved"},
    }
    rows = []
    for project_id in project_ids(graph):
        contact = who_to_ask(project_id)
        present = {
            data.get("type")
            for _, _, data in graph.out_edges(project_id, data=True)
            if _edge_is_grounded(data)
        }
        for field in REQUIRED_PROJECT_FIELDS:
            if not (present & edge_for_field[field]):
                rows.append(
                    {
                        "project_id": project_id,
                        "project": graph.nodes[project_id].get("label", project_id),
                        "missing": field,
                        "who_to_ask": contact["name"],
                        "why": contact["why"],
                    }
                )
    return rows


def _project_facts(project_id: str) -> dict[str, list[str]]:
    graph = get_graph()
    facts: dict[str, list[str]] = {}
    for _, target, data in graph.out_edges(project_id, data=True):
        if not _edge_is_grounded(data):
            continue
        facts.setdefault(data.get("type", "related"), []).append(
            graph.nodes[target].get("label", target)
        )
    return facts


def one_pager(project_id: str) -> str:
    graph = get_graph()
    if project_id not in graph:
        raise ValueError(f"Unknown project_id: {project_id}")
    project = graph.nodes[project_id]
    facts = _project_facts(project_id)

    def values(edge_type: str, gap: str) -> str:
        found = list(dict.fromkeys(facts.get(edge_type, [])))
        return ", ".join(found) if found else f"[gap: no material on {gap}]"

    source_docs = values("evidenced_by", "source documents")
    lines = [
        f"# {project.get('label', project_id)}",
        "",
        f"**One-line:** {values('achieved', 'one-line project description')}",
        "",
        f"_Generated on {datetime.now().date().isoformat()}_",
        "",
        "## Executive summary",
        "",
        (
            f"Work for {values('for_client', 'client')} in "
            f"{values('in_industry', 'industry')}. "
            f"Documented outcomes: {values('achieved', 'outcomes')}."
        ),
        "",
        "## The challenge",
        "",
        "[gap: no material on challenge]",
        "",
        "## Our solution",
        "",
        f"- Delivered by: {values('delivered_by', 'delivery team')}",
        f"- Led by: {values('led_by', 'project lead')}",
        f"- Techniques: {values('used_technique', 'techniques')}",
        "",
        "## Key features",
        "",
        f"- Technologies: {values('used_tech', 'technologies')}",
        f"- Outcomes: {values('achieved', 'outcomes')}",
        "",
        "## Sources",
        "",
        source_docs,
    ]
    return "\n".join(lines) + "\n"


def sales_search(
    industry: str | None = None,
    tech: str | None = None,
    technique: str | None = None,
) -> list[dict]:
    graph = get_graph()
    filters = {
        "in_industry": industry,
        "used_tech": tech,
        "used_technique": technique,
    }
    results = []
    for project_id in project_ids(graph):
        outgoing = list(graph.out_edges(project_id, data=True))
        matched = True
        for edge_type, wanted in filters.items():
            if not wanted:
                continue
            labels = [
                graph.nodes[target].get("label", "")
                for _, target, data in outgoing
                if data.get("type") == edge_type and _edge_is_grounded(data)
            ]
            if not any(_label_score(wanted, label) >= 0.82 for label in labels):
                matched = False
                break
        if not matched:
            continue
        outcomes = sum(
            1 for _, _, data in outgoing if data.get("type") == "achieved" and _edge_is_grounded(data)
        )
        dates = graph.nodes[project_id].get("date_hints", [])
        recency = max(dates, default="")
        results.append(
            {
                "project_id": project_id,
                "project": graph.nodes[project_id].get("label", project_id),
                "client": graph.nodes[project_id].get("client"),
                "industry": graph.nodes[project_id].get("industry"),
                "outcomes": outcomes,
                "latest_date": recency,
            }
        )
    return sorted(results, key=lambda row: (row["outcomes"], row["latest_date"]), reverse=True)
