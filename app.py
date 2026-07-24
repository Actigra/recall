"""Streamlit interface for Recall."""

from __future__ import annotations

from pathlib import Path

import networkx as nx
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from config import GRAPH_PATH, ROOT
from pih.engine import (
    answer,
    capture,
    gap_report,
    get_graph,
    one_pager,
    refresh,
    sales_search,
)
from pih.graph import project_ids, project_subgraph
from pih.testrun import run_train

st.set_page_config(page_title="Recall · Project Intelligence Hub", page_icon="◆", layout="wide")


@st.cache_resource
def load_snapshot():
    """Load only local frozen artifacts. No API client is created here."""
    return get_graph()


def _project_options(graph: nx.MultiDiGraph) -> dict[str, str]:
    return {
        graph.nodes[project_id].get("label", project_id): project_id
        for project_id in project_ids(graph)
    }


def _source_block(sources: list[dict]) -> None:
    if not sources:
        return
    with st.expander(f"Sources · {len(sources)}", expanded=True):
        for source in sources:
            st.markdown(f"**{source['doc']}**")
            if source.get("evidence"):
                st.caption(source["evidence"])


def ask_section(graph: nx.MultiDiGraph) -> None:
    st.header("Ask the project memory")
    st.caption("Grounded answers only. If Recall cannot prove it, it opens a gap.")
    with st.form("ask_form"):
        question = st.text_input(
            "What do you want to know?",
            value=st.session_state.get("last_question", ""),
            placeholder="Who led the Atlas modernization project?",
        )
        submitted = st.form_submit_button("Search Recall", type="primary", width="stretch")
    if submitted and question.strip():
        st.session_state.last_question = question.strip()
        with st.spinner("Traversing the frozen project snapshot…"):
            st.session_state.last_result = answer(question)

    result = st.session_state.get("last_result")
    if not result:
        st.info("Try a project, person, technique, technology, or outcome question.")
        return

    if result["grounded"]:
        st.success("Grounded answer")
        st.markdown(result["answer"])
        _source_block(result["sources"])
        return

    gap = result["gap"]
    st.warning("Knowledge gap")
    col1, col2, col3 = st.columns(3)
    col1.metric("Project", gap.get("project_name") or gap["project"])
    col2.metric("Missing", gap["missing"])
    col3.metric("Who to ask", gap["who_to_ask"])
    st.caption(gap["why"])

    project_id = gap.get("project", "")
    valid_project = project_id in graph
    with st.form("capture_form"):
        returned_answer = st.text_area(
            "Paste the confirmed answer",
            placeholder="The answer returned by the project expert…",
        )
        source_person = st.text_input(
            "Verified by",
            value="" if gap["who_to_ask"] == "unknown" else gap["who_to_ask"],
        )
        save = st.form_submit_button(
            "Save verified answer",
            type="primary",
            disabled=not valid_project,
            width="stretch",
        )
    if not valid_project:
        st.info("Capture needs a linked project. Mention a project name in the question and retry.")
    elif save:
        if not returned_answer.strip() or not source_person.strip():
            st.error("A confirmed answer and verifier are required.")
        else:
            capture(
                st.session_state["last_question"],
                project_id,
                gap["missing"],
                returned_answer,
                source_person,
            )
            refresh()
            load_snapshot.clear()
            st.session_state.last_result = answer(st.session_state["last_question"])
            st.success("Saved. Recall re-asked the question and now knows this answer.")
            st.rerun()


def _filtered_graph(
    graph: nx.MultiDiGraph,
    client: str | None,
    industry: str | None,
    technology: str | None,
    selected_project: str | None,
) -> nx.MultiDiGraph:
    candidates = []
    for project_id in project_ids(graph):
        data = graph.nodes[project_id]
        if client and data.get("client") != client:
            continue
        if industry and data.get("industry") != industry:
            continue
        if technology:
            technologies = [
                graph.nodes[target].get("label")
                for _, target, edge in graph.out_edges(project_id, data=True)
                if edge.get("type") == "used_tech"
            ]
            if technology not in technologies:
                continue
        candidates.append(project_id)
    if selected_project:
        candidates = [selected_project] if selected_project in candidates else []
    nodes = set(candidates)
    for project_id in candidates:
        nodes.update(graph.successors(project_id))
        nodes.update(graph.predecessors(project_id))
    return graph.subgraph(nodes).copy()


def _render_pyvis(graph: nx.MultiDiGraph) -> None:
    if graph.number_of_nodes() == 0:
        st.info("No graph nodes match these filters.")
        return
    from pyvis.network import Network

    colors = {
        "project": "#6D5EF7",
        "person": "#14B8A6",
        "client": "#F59E0B",
        "industry": "#EC4899",
        "technique": "#38BDF8",
        "technology": "#8B5CF6",
        "outcome": "#22C55E",
        "source_doc": "#94A3B8",
        "verified_fact": "#F97316",
    }
    network = Network(height="620px", width="100%", bgcolor="#0B1020", font_color="#F8FAFC", directed=True, cdn_resources="in_line")
    for node, data in graph.nodes(data=True):
        kind = data.get("type", "unknown")
        network.add_node(
            node,
            label=str(data.get("label", node)),
            title=f"{kind}: {data.get('label', node)}",
            color=colors.get(kind, "#CBD5E1"),
            shape="dot" if kind != "project" else "diamond",
            size=28 if kind == "project" else 16,
        )
    for source, target, data in graph.edges(data=True):
        network.add_edge(source, target, title=data.get("type", "related"), label=data.get("type", ""))
    network.set_options(
        """{"physics":{"solver":"forceAtlas2Based","forceAtlas2Based":{"gravitationalConstant":-55}},
        "interaction":{"hover":true,"navigationButtons":true},"edges":{"smooth":{"type":"dynamic"}}}"""
    )
    components.html(network.generate_html(), height=650, scrolling=False)


def graph_section(graph: nx.MultiDiGraph) -> None:
    st.header("Knowledge graph")
    st.caption(f"{graph.number_of_nodes()} nodes · {graph.number_of_edges()} provenance-carrying relationships")
    projects = _project_options(graph)
    clients = sorted({data.get("client") for _, data in graph.nodes(data=True) if data.get("type") == "project" and data.get("client")})
    industries = sorted({data.get("industry") for _, data in graph.nodes(data=True) if data.get("type") == "project" and data.get("industry")})
    technologies = sorted({data.get("label") for _, data in graph.nodes(data=True) if data.get("type") == "technology"})
    col1, col2, col3, col4 = st.columns(4)
    client = col1.selectbox("Client", ["All", *clients])
    industry = col2.selectbox("Industry", ["All", *industries])
    technology = col3.selectbox("Technology", ["All", *technologies])
    project_name = col4.selectbox("Project", ["All", *projects])
    selected = projects.get(project_name)
    filtered = _filtered_graph(
        graph,
        None if client == "All" else client,
        None if industry == "All" else industry,
        None if technology == "All" else technology,
        selected,
    )
    _render_pyvis(filtered)
    if selected:
        profile = graph.nodes[selected]
        st.subheader(profile.get("label", selected))
        left, right = st.columns(2)
        left.markdown(f"**Client:** {profile.get('client') or 'Unknown'}")
        left.markdown(f"**Industry:** {profile.get('industry') or 'Unknown'}")
        right.markdown(f"**Dates:** {', '.join(profile.get('date_hints', [])) or 'Unknown'}")
        right.markdown(f"**Sources:** {len(profile.get('evidenced_by', []))}")


def one_pager_section(graph: nx.MultiDiGraph) -> None:
    st.header("Project one-pager")
    projects = _project_options(graph)
    if not projects:
        st.info("Build the graph snapshot first.")
        return
    name = st.selectbox("Project", list(projects), key="one_pager_project")
    markdown_text = one_pager(projects[name])
    st.markdown(markdown_text)
    st.download_button(
        "Download Markdown",
        markdown_text,
        file_name=f"{projects[name]}_one_pager.md",
        mime="text/markdown",
        width="stretch",
    )


def gaps_section() -> None:
    st.header("Gap report")
    rows = gap_report()
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    else:
        st.success("No required-field gaps found.")


def sales_section() -> None:
    st.header("Sales search")
    st.caption("Find relevant proof points across industries and capabilities.")
    col1, col2, col3 = st.columns(3)
    industry = col1.text_input("Industry")
    technique = col2.text_input("Technique")
    tech = col3.text_input("Technology")
    rows = sales_search(industry or None, tech or None, technique or None)
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    else:
        st.info("No projects match the current filters.")


def eval_section() -> None:
    st.header("Evaluation")
    candidates = list((ROOT / "data").glob("train*.csv"))
    if not candidates:
        st.info("Add a train CSV under data/ to enable the accuracy run.")
        return
    selected = st.selectbox("Train set", candidates, format_func=lambda path: path.name)
    if st.button("Run train set", type="primary"):
        with st.spinner("Running grounded answers…"):
            correct, total = run_train(selected)
        st.metric("Accuracy", f"{correct}/{total}")


graph = load_snapshot()
with st.sidebar:
    st.markdown("## ◆ Recall")
    st.caption("Project Intelligence Hub")
    section = st.radio(
        "Workspace",
        ("Ask", "Knowledge graph", "One-pager", "Gap report", "Sales search", "Eval"),
        label_visibility="collapsed",
    )
    st.divider()
    if GRAPH_PATH.exists():
        st.success("Frozen snapshot loaded")
    else:
        st.warning("Snapshot not built")

{
    "Ask": lambda: ask_section(graph),
    "Knowledge graph": lambda: graph_section(graph),
    "One-pager": lambda: one_pager_section(graph),
    "Gap report": gaps_section,
    "Sales search": sales_section,
    "Eval": eval_section,
}[section]()
