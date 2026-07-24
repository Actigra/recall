"""Build, serialize, load, and traverse the Recall knowledge graph."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import networkx as nx
from networkx.readwrite import json_graph

from config import GRAPH_PATH
from pih_resolve import norm

ROLE_EDGE = {
    "lead": "led_by",
    "deal_signer": "signed_by",
    "delivery_team": "delivered_by",
    "other": "delivered_by",
    "unknown": "delivered_by",
}


def entity_id(kind: str, value: str) -> str:
    return f"{kind}:{norm(value).replace(' ', '_') or 'unknown'}"


def _edge_attributes(item: dict, sources: Iterable[str] | None = None) -> dict:
    return {
        "sources": sorted(set(item.get("sources", sources or []))),
        "evidence": list(item.get("evidence", [])),
        "confidence": item.get("confidence", "medium"),
        "verified": bool(item.get("verified", False)),
        **{
            key: item[key]
            for key in ("verified_by", "verified_at")
            if item.get(key) is not None
        },
    }


def build_graph(project_nodes: list[dict], texts: dict[str, dict] | None = None) -> nx.MultiDiGraph:
    graph = nx.MultiDiGraph()
    texts = texts or {}
    for project in project_nodes:
        pid = project["project_id"]
        graph.add_node(pid, type="project", label=project.get("name") or pid, **project)

        for scalar, kind, edge_type in (
            ("client", "client", "for_client"),
            ("industry", "industry", "in_industry"),
        ):
            value = project.get(scalar)
            if value:
                target = entity_id(kind, value)
                graph.add_node(target, type=kind, label=value)
                graph.add_edge(
                    pid,
                    target,
                    key=f"{edge_type}:{target}",
                    type=edge_type,
                    sources=list(project.get("evidenced_by", [])),
                    evidence=[],
                    confidence="high",
                    verified=False,
                )

        for person in project.get("people", []):
            name = person.get("name_raw") or person.get("name_normalized") or "Unknown"
            target = entity_id("person", name)
            graph.add_node(target, type="person", label=name)
            edge_type = ROLE_EDGE.get(person.get("role", "unknown"), "delivered_by")
            graph.add_edge(pid, target, key=f"{edge_type}:{target}", type=edge_type, **_edge_attributes(person))

        for field, kind, edge_type in (
            ("techniques", "technique", "used_technique"),
            ("technologies", "technology", "used_tech"),
            ("outcomes", "outcome", "achieved"),
        ):
            for item in project.get(field, []):
                value = (
                    item.get("text")
                    if field == "outcomes"
                    else item.get("name_raw") or item.get("name_normalized")
                )
                if not value:
                    continue
                target = entity_id(kind, value)
                graph.add_node(target, type=kind, label=value, metric=item.get("metric"))
                graph.add_edge(pid, target, key=f"{edge_type}:{target}", type=edge_type, **_edge_attributes(item))

        for doc_id in project.get("evidenced_by", []):
            target = entity_id("source_doc", doc_id)
            doc_info = texts.get(doc_id, {})
            graph.add_node(
                target,
                type="source_doc",
                label=doc_info.get("name", doc_id),
                doc_id=doc_id,
            )
            graph.add_edge(
                pid,
                target,
                key=f"evidenced_by:{target}",
                type="evidenced_by",
                sources=[doc_id],
                evidence=[],
                confidence="high",
                verified=False,
            )
    return graph


def save_graph(graph: nx.MultiDiGraph, path: Path = GRAPH_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json_graph.node_link_data(graph, edges="edges")
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def load_graph(path: Path = GRAPH_PATH) -> nx.MultiDiGraph:
    if not path.exists():
        return nx.MultiDiGraph()
    data = json.loads(path.read_text(encoding="utf-8"))
    return json_graph.node_link_graph(data, edges="edges", directed=True, multigraph=True)


def project_ids(graph: nx.MultiDiGraph) -> list[str]:
    return [node for node, data in graph.nodes(data=True) if data.get("type") == "project"]


def project_subgraph(graph: nx.MultiDiGraph, project_id: str) -> nx.MultiDiGraph:
    if project_id not in graph:
        return nx.MultiDiGraph()
    neighbors = set(graph.successors(project_id)) | set(graph.predecessors(project_id))
    return graph.subgraph({project_id, *neighbors}).copy()


def project_edges(
    graph: nx.MultiDiGraph,
    project_id: str,
    edge_types: set[str] | None = None,
) -> list[tuple[str, str, dict]]:
    if project_id not in graph:
        return []
    rows = []
    for source, target, data in graph.out_edges(project_id, data=True):
        if edge_types is None or data.get("type") in edge_types:
            rows.append((source, target, data))
    return rows
