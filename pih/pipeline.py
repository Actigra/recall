"""Offline Recall pipeline.

Run with ``python -m pih.pipeline <ingest|extract|resolve|graph|project|index|all>``.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from config import (
    ARTIFACTS_DIR,
    CHUNKS_PATH,
    DOCS_DIR,
    EMBEDDINGS_PATH,
    EXTRACTIONS_PATH,
    GRAPH_NODES_PATH,
    TEXTS_PATH,
    ensure_directories,
    require_api_key,
)
from pih_extract import (
    RESPONSE_FORMAT,
    SYSTEM_PROMPT,
    EXTRACT_MODEL,
    build_user_message,
    parse_results,
    submit_batch,
    write_batch_file,
)
from pih_resolve import adjudicate, resolve

from .embed import build_chunks, build_index, save_index
from .graph import build_graph, save_graph
from .ingest import ingest_documents
from .project_docs import build_gap_register, write_projections


def _read_json(path: Path, default):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def _write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def run_ingest() -> dict:
    texts = ingest_documents(DOCS_DIR)
    _write_json(TEXTS_PATH, texts)
    print(f"Ingested {len(texts)} documents -> {TEXTS_PATH}")
    return texts


def _sync_extract(documents: list[tuple[str, dict]]) -> dict:
    require_api_key()
    from openai import OpenAI

    client = OpenAI()
    results = {}
    for doc_id, document in documents:
        response = client.chat.completions.create(
            model=EXTRACT_MODEL,
            reasoning_effort="low",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": build_user_message(document["text"], document["name"]),
                },
            ],
            response_format=RESPONSE_FORMAT,
        )
        results[doc_id] = json.loads(response.choices[0].message.content)
        print(f"Extracted {document['name']}")
    return results


def _batch_extract(documents: list[tuple[str, dict]]) -> dict:
    require_api_key()
    from openai import OpenAI

    batch_path = ARTIFACTS_DIR / "extract_batch.jsonl"
    output_path = ARTIFACTS_DIR / "extract_batch_results.jsonl"
    write_batch_file(
        ((doc_id, doc["text"], doc["name"]) for doc_id, doc in documents),
        str(batch_path),
    )
    batch_id = submit_batch(str(batch_path))
    client = OpenAI()
    while True:
        batch = client.batches.retrieve(batch_id)
        print(f"Batch {batch_id}: {batch.status}")
        if batch.status == "completed":
            content = client.files.content(batch.output_file_id)
            output_path.write_bytes(content.read())
            return parse_results(str(output_path))
        if batch.status in {"failed", "expired", "cancelled"}:
            raise RuntimeError(f"Extraction batch ended with status {batch.status}")
        time.sleep(30)


def run_extract(sync: bool = False) -> dict:
    texts = _read_json(TEXTS_PATH, {})
    if not texts:
        texts = run_ingest()
    cached = _read_json(EXTRACTIONS_PATH, {})
    pending = [(doc_id, doc) for doc_id, doc in texts.items() if doc_id not in cached]
    if not pending:
        print("All documents already have cached extractions.")
        return cached
    fresh = _sync_extract(pending) if sync else _batch_extract(pending)
    cached.update(fresh)
    _write_json(EXTRACTIONS_PATH, cached)
    print(f"Stored {len(cached)} extractions -> {EXTRACTIONS_PATH}")
    return cached


def run_resolve() -> list[dict]:
    extractions = _read_json(EXTRACTIONS_PATH, {})
    if not extractions:
        raise RuntimeError("No extractions found. Run the extract step first.")
    projects = resolve(extractions, adjudicator=adjudicate)
    _write_json(GRAPH_NODES_PATH, projects)
    print(f"Resolved {len(projects)} projects -> {GRAPH_NODES_PATH}")
    return projects


def run_graph() -> None:
    projects = _read_json(GRAPH_NODES_PATH, [])
    texts = _read_json(TEXTS_PATH, {})
    graph = build_graph(projects, texts)
    save_graph(graph)
    print(f"Built graph with {graph.number_of_nodes()} nodes and {graph.number_of_edges()} edges")


def run_project() -> None:
    projects = _read_json(GRAPH_NODES_PATH, [])
    texts = _read_json(TEXTS_PATH, {})
    extractions = _read_json(EXTRACTIONS_PATH, {})
    from .engine import who_to_ask

    gaps = build_gap_register(projects, who_lookup=who_to_ask)
    write_projections(projects, texts, extractions, gaps)
    print(f"Wrote {len(projects)} project profiles and {len(gaps)} gap rows")


def run_index() -> None:
    texts = _read_json(TEXTS_PATH, {})
    projects = _read_json(GRAPH_NODES_PATH, [])
    chunks = build_chunks(texts, projects)
    vectors = build_index(chunks)
    save_index(chunks, vectors, EMBEDDINGS_PATH, CHUNKS_PATH)
    print(f"Indexed {len(chunks)} narrative chunks")


def run_all(sync: bool = False) -> None:
    run_ingest()
    run_extract(sync=sync)
    run_resolve()
    run_graph()
    run_project()
    run_index()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build the frozen Recall snapshot.")
    parser.add_argument("command", choices=("ingest", "extract", "resolve", "graph", "project", "index", "all"))
    parser.add_argument("--sync", action="store_true", help="Use synchronous extraction instead of Batch API.")
    args = parser.parse_args(argv)
    ensure_directories()
    actions = {
        "ingest": run_ingest,
        "extract": lambda: run_extract(sync=args.sync),
        "resolve": run_resolve,
        "graph": run_graph,
        "project": run_project,
        "index": run_index,
        "all": lambda: run_all(sync=args.sync),
    }
    actions[args.command]()


if __name__ == "__main__":
    main()
