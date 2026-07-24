"""Narrative chunking, OpenAI embeddings, and in-memory cosine search."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from config import (
    CHUNKS_PATH,
    EMBEDDINGS_PATH,
    EMBED_MODEL,
    SIM_ABSTAIN_THRESHOLD,
    TOP_K,
    require_api_key,
)


def chunk_text(text: str, target_words: int = 800, overlap_words: int = 100) -> list[str]:
    words = text.split()
    if not words:
        return []
    chunks = []
    step = max(1, target_words - overlap_words)
    for start in range(0, len(words), step):
        chunk = " ".join(words[start : start + target_words]).strip()
        if chunk:
            chunks.append(chunk)
        if start + target_words >= len(words):
            break
    return chunks


def build_chunks(texts: dict[str, dict], projects: list[dict]) -> list[dict]:
    project_by_doc: dict[str, list[str]] = {}
    for project in projects:
        for doc_id in project.get("evidenced_by", []):
            project_by_doc.setdefault(doc_id, []).append(project["project_id"])
    rows = []
    for doc_id, document in texts.items():
        project_ids = project_by_doc.get(doc_id) or [None]
        for number, text in enumerate(chunk_text(document.get("text", ""))):
            for project_id in project_ids:
                rows.append(
                    {
                        "chunk_id": f"{doc_id}:{number}:{project_id or 'unlinked'}",
                        "doc_id": doc_id,
                        "doc_name": document.get("name", doc_id),
                        "project_id": project_id,
                        "text": text,
                    }
                )
    return rows


def _embed_texts(texts: list[str]) -> np.ndarray:
    require_api_key()
    from openai import OpenAI

    client = OpenAI()
    vectors: list[list[float]] = []
    for start in range(0, len(texts), 100):
        response = client.embeddings.create(model=EMBED_MODEL, input=texts[start : start + 100])
        vectors.extend(item.embedding for item in response.data)
    return np.asarray(vectors, dtype=np.float32)


def build_index(chunks: list[dict]) -> np.ndarray:
    if not chunks:
        return np.empty((0, 0), dtype=np.float32)
    return _embed_texts([chunk["text"] for chunk in chunks])


def save_index(
    chunks: list[dict],
    vectors: np.ndarray,
    embeddings_path: Path = EMBEDDINGS_PATH,
    chunks_path: Path = CHUNKS_PATH,
) -> None:
    embeddings_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(embeddings_path, vectors=vectors)
    chunks_path.write_text(json.dumps(chunks, indent=2, ensure_ascii=False), encoding="utf-8")


def load_index(
    embeddings_path: Path = EMBEDDINGS_PATH,
    chunks_path: Path = CHUNKS_PATH,
) -> tuple[np.ndarray, list[dict]]:
    if not embeddings_path.exists() or not chunks_path.exists():
        return np.empty((0, 0), dtype=np.float32), []
    with np.load(embeddings_path) as data:
        vectors = np.asarray(data["vectors"], dtype=np.float32)
    chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
    return vectors, chunks


def cosine_search(
    question: str,
    project_ids: set[str] | None = None,
    top_k: int = TOP_K,
    threshold: float = SIM_ABSTAIN_THRESHOLD,
) -> list[dict]:
    vectors, chunks = load_index()
    if not chunks or vectors.size == 0:
        return []
    eligible = [
        index
        for index, chunk in enumerate(chunks)
        if not project_ids or chunk.get("project_id") in project_ids
    ]
    if not eligible:
        return []
    query = _embed_texts([question])[0]
    matrix = vectors[eligible]
    denominator = np.linalg.norm(matrix, axis=1) * max(np.linalg.norm(query), 1e-12)
    scores = (matrix @ query) / np.maximum(denominator, 1e-12)
    ranked = sorted(zip(eligible, scores), key=lambda pair: float(pair[1]), reverse=True)
    return [
        {**chunks[index], "score": float(score)}
        for index, score in ranked[:top_k]
        if float(score) >= threshold
    ]

