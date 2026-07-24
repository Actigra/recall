"""Configuration for Recall.

Model names can be overridden with environment variables after confirming that the
account has access. Importing this module never creates an API client.
"""

from __future__ import annotations

import os
from pathlib import Path

from pih_extract import EXTRACT_MODEL
from pih_resolve import (
    ADJUDICATE_MODEL,
    CLIENT_MUST_MATCH,
    DATE_WINDOW_MONTHS,
    MIN_SOURCES_FOR_LOW,
    NAME_ADJUDICATE_MIN,
    NAME_AUTO_MERGE,
    NAME_AUTO_MERGE_NOCLIENT,
)

ROOT = Path(__file__).resolve().parent
DOCS_DIR = ROOT / "data" / "docs"
GENERATED_DIR = DOCS_DIR / "_generated"
ARTIFACTS_DIR = ROOT / "artifacts"

TEXTS_PATH = ARTIFACTS_DIR / "texts.json"
EXTRACTIONS_PATH = ARTIFACTS_DIR / "extractions.json"
GRAPH_NODES_PATH = ARTIFACTS_DIR / "graph_nodes.json"
GRAPH_PATH = ARTIFACTS_DIR / "graph.json"
EMBEDDINGS_PATH = ARTIFACTS_DIR / "embeddings.npz"
CHUNKS_PATH = ARTIFACTS_DIR / "chunks.json"
VERIFIED_PATH = ARTIFACTS_DIR / "verified_knowledge.json"
GAP_REGISTER_PATH = ARTIFACTS_DIR / "gap_register.json"

ANSWER_MODEL = os.getenv("RECALL_ANSWER_MODEL", "gpt-5.6")
EMBED_MODEL = os.getenv("RECALL_EMBED_MODEL", "text-embedding-3-small")
TOP_K = int(os.getenv("RECALL_TOP_K", "6"))
SIM_ABSTAIN_THRESHOLD = float(os.getenv("RECALL_SIM_THRESHOLD", "0.35"))

SUPPORTED_EXTENSIONS = {".pptx", ".docx", ".md", ".pdf", ".txt"}
REQUIRED_PROJECT_FIELDS = (
    "client",
    "industry",
    "people",
    "techniques",
    "technologies",
    "outcomes",
)


def ensure_directories() -> None:
    for directory in (DOCS_DIR, GENERATED_DIR, ARTIFACTS_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def require_api_key() -> str:
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        raise RuntimeError(
            "OPENAI_API_KEY is required for this operation. "
            "Set it in the environment; never place it in source code."
        )
    return key
