"""
PIH — Step 2: strict-merge entity resolution.

Turns the ~900 doc-level extractions (from pih_extract.py) into canonical Project
nodes with provenance-carrying edges. Tuned for the SAFE bet: it would rather leave
two duplicates unmerged than fuse two different engagements into one. Duplicates are
visibly harmless; a wrong merge fabricates a project and corrupts answers.

Merge policy, in one sentence:
  Merge two project mentions only when the normalized client matches exactly, the
  names are highly similar (or one is an alias/substring of the other), and the dates
  are compatible. Anything in the gray zone goes to an LLM adjudicator that must say
  "same project, high confidence" before we merge.
"""

import json
import re
from difflib import SequenceMatcher

# ---------------------------------------------------------------------------
# CONFIDENCE / MERGE THRESHOLDS  (the strict bet lives here)
# ---------------------------------------------------------------------------

CLIENT_MUST_MATCH        = True   # never merge across different (normalized) clients
NAME_AUTO_MERGE          = 0.90   # >= this name similarity (same client) -> auto-merge
NAME_ADJUDICATE_MIN      = 0.62   # [MIN, AUTO) -> ask the LLM adjudicator; < MIN -> keep separate
NAME_AUTO_MERGE_NOCLIENT = 0.95   # both clients null -> require near-identical names to merge at all
DATE_WINDOW_MONTHS       = 12     # date_hints must be within this window (missing date = compatible)
MIN_SOURCES_FOR_LOW      = 2      # a project seen only in low-confidence, single-doc form is dropped
ADJUDICATE_MODEL         = "gpt-5.6"  # small, high-quality model for the few ambiguous pairs

# ---------------------------------------------------------------------------
# Normalization + similarity  (stdlib only — no rapidfuzz dependency)
# ---------------------------------------------------------------------------

_LEGAL = re.compile(r"\b(inc|llc|ltd|corp|co|company|gmbh|plc|sa)\b\.?", re.I)

def norm(s):
    if not s:
        return ""
    s = s.lower()
    s = _LEGAL.sub(" ", s)
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()

def _tokens(s):
    return set(norm(s).split())

def name_similarity(a, b):
    """Blend of token-set overlap (word reordering) and sequence ratio (typos/abbrev)."""
    na, nb = norm(a), norm(b)
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0
    if na in nb or nb in na:          # alias / substring, e.g. "ncl" in "ncl snowflake platform"
        return max(0.90, SequenceMatcher(None, na, nb).ratio())
    ta, tb = _tokens(a), _tokens(b)
    jacc = len(ta & tb) / len(ta | tb) if (ta | tb) else 0.0
    seq = SequenceMatcher(None, na, nb).ratio()
    return max(jacc, seq)

def _year_month(date_hint):
    if not date_hint:
        return None
    m = re.match(r"(\d{4})(?:-(\d{2}))?", str(date_hint))
    if not m:
        return None
    y = int(m.group(1)); mo = int(m.group(2)) if m.group(2) else 6
    return y * 12 + mo

def dates_compatible(a, b):
    ya, yb = _year_month(a), _year_month(b)
    if ya is None or yb is None:      # missing date never blocks a merge
        return True
    return abs(ya - yb) <= DATE_WINDOW_MONTHS

# ---------------------------------------------------------------------------
# Flatten doc extractions -> project mentions
# ---------------------------------------------------------------------------

def flatten_mentions(extractions_by_doc):
    """extractions_by_doc: {doc_id: extraction_dict}. Returns list of mention records."""
    mentions = []
    for doc_id, ex in extractions_by_doc.items():
        for p in ex.get("projects", []):
            mentions.append({**p, "_source": doc_id, "_doc_type": ex.get("doc_type", "other")})
    return mentions

# ---------------------------------------------------------------------------
# LLM adjudicator for the gray zone  (few calls; keep synchronous)
# ---------------------------------------------------------------------------

_ADJ_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "properties": {
        "same_project": {"type": "boolean"},
        "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
        "reason": {"type": "string"},
    },
    "required": ["same_project", "confidence", "reason"],
}

def adjudicate(a, b, _client=None):
    """Ask whether two mentions are the same engagement. Merge only on high-confidence yes."""
    from openai import OpenAI
    client = _client or OpenAI()
    def brief(m):
        return {k: m.get(k) for k in ("name_raw", "client_raw", "industry", "one_line", "date_hint")}
    resp = client.chat.completions.create(
        model=ADJUDICATE_MODEL,
        reasoning_effort="medium",
        messages=[
            {"role": "system", "content":
             "Decide if two records describe the SAME single client engagement. "
             "Different phases or workstreams of one program = same project. "
             "Different clients, or unrelated scopes = different. When unsure, say not the same."},
            {"role": "user", "content": json.dumps({"A": brief(a), "B": brief(b)}, ensure_ascii=False)},
        ],
        response_format={"type": "json_schema",
                         "json_schema": {"name": "adjudication", "strict": True, "schema": _ADJ_SCHEMA}},
    )
    return json.loads(resp.choices[0].message.content)

def _should_merge(mention, cluster_rep, adjudicator):
    if CLIENT_MUST_MATCH and norm(mention.get("client_normalized") or mention.get("client_raw")) \
            != norm(cluster_rep.get("client_normalized") or cluster_rep.get("client_raw")):
        return False
    both_no_client = not norm(mention.get("client_raw")) and not norm(cluster_rep.get("client_raw"))
    sim = name_similarity(mention.get("name_raw"), cluster_rep.get("name_raw"))
    if not dates_compatible(mention.get("date_hint"), cluster_rep.get("date_hint")):
        return False
    auto = NAME_AUTO_MERGE_NOCLIENT if both_no_client else NAME_AUTO_MERGE
    if sim >= auto:
        return True
    if not both_no_client and sim >= NAME_ADJUDICATE_MIN and adjudicator is not None:
        verdict = adjudicator(mention, cluster_rep)
        return bool(verdict.get("same_project")) and verdict.get("confidence") == "high"
    return False

# ---------------------------------------------------------------------------
# Cluster -> canonical project node with edges + provenance
# ---------------------------------------------------------------------------

def _merge_facts(items_lists, key_fields=("name_normalized",)):
    """Dedup people/techniques/etc across a cluster; keep best confidence + all sources/evidence."""
    order = {"low": 0, "medium": 1, "high": 2}
    merged = {}
    for src_id, items in items_lists:
        for it in items:
            key = tuple(norm(it.get(k, "")) for k in key_fields) + (it.get("role", ""),)
            if key not in merged:
                merged[key] = {**it, "sources": [src_id], "evidence": [it.get("evidence_snippet", "")]}
            else:
                m = merged[key]
                m["sources"].append(src_id)
                if it.get("evidence_snippet"):
                    m["evidence"].append(it["evidence_snippet"])
                if order[it.get("confidence", "low")] > order[m.get("confidence", "low")]:
                    m["confidence"] = it["confidence"]
    for m in merged.values():
        m.pop("evidence_snippet", None)
        m["verified"] = False            # capture loop flips this to True with verified_by / verified_at
    return list(merged.values())

def build_project_node(cluster, pid):
    reps = sorted(cluster, key=lambda m: len(m.get("name_raw", "")), reverse=True)
    sources = sorted({m["_source"] for m in cluster})
    return {
        "project_id": pid,
        "name": reps[0].get("name_raw"),
        "aliases": sorted({m.get("name_raw") for m in cluster if m.get("name_raw")}),
        "client": next((m.get("client_raw") for m in cluster if m.get("client_raw")), None),
        "industry": next((m.get("industry") for m in cluster if m.get("industry")), None),
        "date_hints": sorted({m.get("date_hint") for m in cluster if m.get("date_hint")}),
        "evidenced_by": sources,                       # which of the 900 docs back this project
        "people":       _merge_facts([(m["_source"], m.get("people", []))       for m in cluster], ("name_normalized",)),
        "techniques":   _merge_facts([(m["_source"], m.get("techniques", []))   for m in cluster]),
        "technologies": _merge_facts([(m["_source"], m.get("technologies", [])) for m in cluster]),
        "outcomes":     _merge_facts([(m["_source"], m.get("outcomes", []))     for m in cluster], ("text",)),
    }

# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def resolve(extractions_by_doc, adjudicator=adjudicate):
    mentions = flatten_mentions(extractions_by_doc)

    # Drop weakly-supported single-source mentions (honesty: don't create a project on a whisper).
    kept = [m for m in mentions
            if not (m.get("confidence") == "low" and
                    sum(1 for x in mentions if name_similarity(x.get("name_raw"), m.get("name_raw")) >= NAME_AUTO_MERGE)
                    < MIN_SOURCES_FOR_LOW)]

    # Bucket by client so we never compare across clients, then greedy-cluster within a bucket.
    buckets = {}
    for m in kept:
        buckets.setdefault(norm(m.get("client_normalized") or m.get("client_raw")) or "__noclient__", []).append(m)

    clusters = []
    for _, group in buckets.items():
        local = []
        for m in group:
            placed = False
            for cl in local:
                if _should_merge(m, cl[0], adjudicator):
                    cl.append(m); placed = True; break
            if not placed:
                local.append([m])
        clusters.extend(local)

    return [build_project_node(cl, f"proj_{i:04d}") for i, cl in enumerate(clusters)]

if __name__ == "__main__":
    # Offline self-test (no API key; adjudicator disabled so only auto-merges fire).
    # Two docs, SAME client, one name an alias/substring of the other -> collapse to ONE node,
    # merging people/tech and recording both source docs.
    # (Note the strict trade-off: if the two docs had spelled the client differently, e.g.
    #  "NCL" vs "Norwegian Cruise Line", they would stay as two nodes — the accepted safe
    #  duplicate, resolvable later by adding a client alias rather than by loosening the merge.)
    demo = {
        "doc_0001": {"doc_type": "case_study", "doc_summary": "", "projects": [{
            "name_raw": "NCL Snowflake ML Platform", "name_normalized": "ncl snowflake ml platform",
            "client_raw": "Norwegian Cruise Line", "client_normalized": "norwegian cruise line",
            "industry": "travel", "one_line": "ML platform on Snowflake", "date_hint": "2026-05",
            "people": [{"name_raw": "J. Smith", "name_normalized": "j smith", "role": "lead",
                        "evidence_snippet": "led by J. Smith", "confidence": "high"}],
            "techniques": [], "technologies": [{"name_raw": "Snowflake", "name_normalized": "snowflake",
                        "evidence_snippet": "built on Snowflake", "confidence": "high"}],
            "outcomes": [], "confidence": "high"}]},
        "doc_0002": {"doc_type": "sow", "doc_summary": "", "projects": [{
            "name_raw": "NCL Snowflake ML Platform (Phase 2)", "name_normalized": "ncl snowflake ml platform phase 2",
            "client_raw": "Norwegian Cruise Line", "client_normalized": "norwegian cruise line",
            "industry": None, "one_line": "second phase of the ML platform", "date_hint": "2026-06",
            "people": [{"name_raw": "Jane Smith", "name_normalized": "jane smith", "role": "lead",
                        "evidence_snippet": "Jane Smith continued as lead", "confidence": "high"}],
            "techniques": [{"name_raw": "MLOps", "name_normalized": "mlops",
                        "evidence_snippet": "MLOps pipeline", "confidence": "medium"}],
            "technologies": [], "outcomes": [], "confidence": "high"}]},
    }
    nodes = resolve(demo, adjudicator=None)
    print(json.dumps(nodes, indent=2))
    print("\nproject count:", len(nodes), "(expected 1)")
