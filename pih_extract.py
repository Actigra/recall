"""
PIH — Step 1: per-document extraction (OpenAI, strict Structured Outputs, Batch API).

What this does:
  For each of the ~900 documents, produce ONE strict-JSON record listing the
  project(s) the document describes, plus the people / techniques / technologies /
  outcomes it explicitly supports — each with a short verbatim evidence snippet and
  a confidence level. Those doc-level records feed Step 2 (pih_resolve.py), which
  merges them into canonical project nodes.

Why Batch + Chat Completions:
  The pass is offline and pre-computed, so the Batch API's 50% discount applies with
  no downside. Chat Completions is the most reliable path for batched structured
  outputs. (If you prefer the Responses API, the only change is response_format ->
  text.format; the schema is identical.)

Budget note:
  ~900 docs is a few dollars even on a mid-tier model, so this is tuned for extraction
  QUALITY, not for the cheapest model — cleaner output means fewer bad merges later.

Confirm the exact model ID on the platform before running.
"""

import json

# Mid-tier workhorse for the high-volume pass. Confirm the exact string in your account.
EXTRACT_MODEL = "gpt-5.4"

# ---------------------------------------------------------------------------
# STRICT JSON SCHEMA  (additionalProperties:false everywhere, all keys required,
# "optional" fields expressed as nullable types e.g. ["string", "null"])
# ---------------------------------------------------------------------------

_PERSON = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "name_raw": {"type": "string"},
        "name_normalized": {"type": "string"},
        "role": {"type": "string", "enum": ["lead", "deal_signer", "delivery_team", "other", "unknown"]},
        "evidence_snippet": {"type": "string"},
        "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
    },
    "required": ["name_raw", "name_normalized", "role", "evidence_snippet", "confidence"],
}

_FACT = {  # techniques and technologies share this shape
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "name_raw": {"type": "string"},
        "name_normalized": {"type": "string"},
        "evidence_snippet": {"type": "string"},
        "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
    },
    "required": ["name_raw", "name_normalized", "evidence_snippet", "confidence"],
}

_OUTCOME = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "text": {"type": "string"},
        "metric": {"type": ["string", "null"]},          # e.g. "6 months -> 6 weeks", or null
        "evidence_snippet": {"type": "string"},
        "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
    },
    "required": ["text", "metric", "evidence_snippet", "confidence"],
}

_PROJECT = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "name_raw": {"type": "string"},                  # project name exactly as written
        "name_normalized": {"type": "string"},           # lowercase, no legal suffixes/punctuation
        "client_raw": {"type": ["string", "null"]},
        "client_normalized": {"type": ["string", "null"]},
        "industry": {"type": ["string", "null"]},
        "one_line": {"type": "string"},                  # one-phrase description of the engagement
        "date_hint": {"type": ["string", "null"]},       # ISO "YYYY" / "YYYY-MM" / "YYYY-MM-DD" or null
        "people": {"type": "array", "items": _PERSON},
        "techniques": {"type": "array", "items": _FACT},
        "technologies": {"type": "array", "items": _FACT},
        "outcomes": {"type": "array", "items": _OUTCOME},
        "confidence": {"type": "string", "enum": ["high", "medium", "low"]},  # is this a real, distinct project?
    },
    "required": [
        "name_raw", "name_normalized", "client_raw", "client_normalized", "industry",
        "one_line", "date_hint", "people", "techniques", "technologies", "outcomes", "confidence",
    ],
}

EXTRACTION_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "doc_type": {
            "type": "string",
            "enum": ["proposal", "sow", "deck", "case_study", "retrospective",
                     "email", "report", "other"],
        },
        "doc_summary": {"type": "string"},
        "projects": {"type": "array", "items": _PROJECT},  # 0, 1, or several
    },
    "required": ["doc_type", "doc_summary", "projects"],
}

RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {"name": "pih_document_extraction", "strict": True, "schema": EXTRACTION_SCHEMA},
}

# ---------------------------------------------------------------------------
# PROMPTS
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You extract structured facts from a consulting firm's project documents to build a knowledge graph. You are an evidence engine, not a summarizer.

Hard rules:
- Extract ONLY what the text explicitly supports. Never infer, guess, or fill from world knowledge.
- If a field is not stated, use null (scalars) or an empty array (lists). An empty answer is correct when the text is silent.
- For every person, technique, technology, and outcome, copy a SHORT verbatim quote (<= 25 words) into evidence_snippet, taken from the document.
- A document may describe zero, one, or several distinct projects. Do not merge two projects into one, and do not split one project into two.
- The client is the customer the work was delivered FOR. Do not treat vendors, tools, or third parties mentioned in passing as the client.

Normalization (critical — the merge step keys on these):
- name_normalized: lowercase; remove punctuation and legal suffixes (inc, llc, ltd, corp); collapse whitespace; keep meaningful acronyms (e.g. "ncl"). Do NOT expand acronyms or invent a canonical name.
- client_normalized: same rules as name_normalized.
- date_hint: the engagement's date if stated, as "YYYY", "YYYY-MM", or "YYYY-MM-DD"; else null. Do not approximate.

Confidence (per item and per project):
- high: stated plainly and unambiguously.
- medium: stated but partial, indirect, or slightly ambiguous.
- low: only weakly implied. Prefer low over guessing; the downstream system treats low items cautiously.

Return only data conforming to the schema."""

def build_user_message(doc_text: str, doc_name: str, max_chars: int = 48000) -> str:
    """One document -> the user turn. Long docs are truncated; for very long files
    prefer a map step (extract per section, then concatenate projects) over blind cut."""
    clipped = doc_text[:max_chars]
    truncated = " [truncated]" if len(doc_text) > max_chars else ""
    return f"FILE NAME: {doc_name}{truncated}\n\nDOCUMENT TEXT:\n{clipped}"

# ---------------------------------------------------------------------------
# BATCH JSONL  (one request per document; url = /v1/chat/completions)
# ---------------------------------------------------------------------------

def build_batch_line(doc_id: str, doc_text: str, doc_name: str) -> dict:
    return {
        "custom_id": doc_id,  # keep this = your stable file identifier; Step 2 uses it as the source id
        "method": "POST",
        "url": "/v1/chat/completions",
        "body": {
            "model": EXTRACT_MODEL,
            "reasoning_effort": "low",  # extraction is not a reasoning task; keep it cheap and fast
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_user_message(doc_text, doc_name)},
            ],
            "response_format": RESPONSE_FORMAT,
        },
    }

def write_batch_file(docs, path: str = "extract_batch.jsonl") -> str:
    """docs: iterable of (doc_id, doc_text, doc_name). Writes the JSONL you upload to the Batch API."""
    with open(path, "w", encoding="utf-8") as f:
        for doc_id, doc_text, doc_name in docs:
            f.write(json.dumps(build_batch_line(doc_id, doc_text, doc_name), ensure_ascii=False) + "\n")
    return path

# ---------------------------------------------------------------------------
# SUBMIT + COLLECT  (pattern; verify SDK method names against your installed openai version)
# ---------------------------------------------------------------------------

def submit_batch(jsonl_path: str):
    from openai import OpenAI
    client = OpenAI()  # reads OPENAI_API_KEY from the environment
    upload = client.files.create(file=open(jsonl_path, "rb"), purpose="batch")
    batch = client.batches.create(
        input_file_id=upload.id,
        endpoint="/v1/chat/completions",
        completion_window="24h",
    )
    return batch.id  # poll client.batches.retrieve(batch.id) until status == "completed"

def parse_results(results_jsonl_path: str) -> dict:
    """Read the Batch output file -> {doc_id: extraction_dict}. Skips any failed rows."""
    out = {}
    with open(results_jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            resp = row.get("response") or {}
            if resp.get("status_code") != 200:
                continue
            content = resp["body"]["choices"][0]["message"]["content"]
            out[row["custom_id"]] = json.loads(content)
    return out

if __name__ == "__main__":
    # Smoke test: schema serializes and a batch line is well-formed.
    demo = [("doc_0001", "Blend partnered with NCL to build an ML platform on Snowflake...", "ncl_case_study.docx")]
    print(write_batch_file(demo, "/tmp/demo_batch.jsonl"))
    print(json.dumps(build_batch_line(*demo[0]), indent=2)[:400])
