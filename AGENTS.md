# Build spec: Project Intelligence Hub ("Recall")

You are building a tool that answers questions about a consulting firm's past
projects from ~900 provided documents, flags gaps and captures answers so they
persist, and generates a project one-pager. It has two parts: an **offline
processing pipeline** that builds a knowledge graph, and a **Streamlit app** that
searches over it, shows the graph, and runs the capture loop.

This is a hackathon foundation, not production. Favor a working end-to-end path
over completeness. Read every rule in section 1 before writing code.

---

## 1. Ground rules (do not violate)

- **Two modules already exist and are correct. Use them as-is; do NOT rewrite them:**
  - `pih_extract.py` — per-document extraction. Public API: `EXTRACTION_SCHEMA`,
    `RESPONSE_FORMAT`, `SYSTEM_PROMPT`, `build_user_message`, `build_batch_line`,
    `write_batch_file`, `submit_batch`, `parse_results`, `EXTRACT_MODEL`.
  - `pih_resolve.py` — strict-merge entity resolution. Public API: `resolve`,
    `build_project_node`, `adjudicate`, `norm`, `name_similarity`, and the threshold
    constants (`CLIENT_MUST_MATCH`, `NAME_AUTO_MERGE`, `NAME_ADJUDICATE_MIN`,
    `DATE_WINDOW_MONTHS`, `MIN_SOURCES_FOR_LOW`, `ADJUDICATE_MODEL`).
  - Import from them. If you think one needs a change, add a wrapper instead.
- **Architecture is already decided — do not re-litigate:**
  - Strict merge (prefer leaving duplicates over wrong merges).
  - Dual representation: an in-memory/serialized **graph object** for programmatic
    queries, PLUS **markdown projections written into the docs folder** so a
    document-reading assistant picks them up. Both are required.
  - Everything is **pre-computed offline** except the **capture write**, which must
    take effect immediately at runtime.
- **Stack:** Python 3.11, `openai`, `networkx`, `pyvis`, `streamlit`, `pandas`,
  `numpy`, `python-pptx`, `python-docx`, `markdown`, `pdfminer.six`. Standard-library
  `difflib` is already used by the resolver. **Do NOT add** Neo4j, any hosted vector
  DB, or LangChain.
- **Local only.** Read source docs from `./data/docs/`. No live SharePoint/S3.
- **Secrets from env.** Read `OPENAI_API_KEY` from the environment. Never hardcode a
  key. Never call the API at Streamlit import time — do it lazily and cache.
- **Reproducibility.** All build outputs go to `./artifacts/` and are treated as a
  frozen snapshot the app and the test runner load. The app must not re-run
  extraction.
- **Confirm model IDs** in `config.py` against the account before running (see §8).

---

## 2. Repository layout (create exactly this)

```
recall/
  pih_extract.py           # PROVIDED — do not modify
  pih_resolve.py           # PROVIDED — do not modify
  config.py                # paths, model ids, thresholds (re-export from pih_resolve)
  pih/
    __init__.py
    ingest.py              # read pptx/docx/md/pdf/txt -> plain text
    pipeline.py            # CLI: ingest -> extract -> resolve -> graph -> project -> index
    graph.py               # build/load the networkx graph; traversal helpers
    project_docs.py        # write folder projections (profiles, people index, etc.)
    embed.py               # chunk + embed narrative text; cosine search (in-memory)
    engine.py              # answer(), who_to_ask(), capture(), one_pager()
    testrun.py             # CLI: run test set -> answers CSV/JSON; train-set accuracy
  app.py                   # Streamlit entrypoint (multi-section)
  data/
    docs/                  # the ~900 source files go here (you create the folder)
      _generated/          # projections written back here (created by the pipeline)
  artifacts/               # frozen build outputs (created by the pipeline)
  requirements.txt
  README.md                # how to run
  AGENTS.md                # this spec
```

---

## 3. Data contracts

- **Doc-level extraction**: exactly `pih_extract.EXTRACTION_SCHEMA`. Do not change it.
- **Resolved project node**: exactly what `pih_resolve.build_project_node` returns —
  `project_id, name, aliases[], client, industry, date_hints[], evidenced_by[]`
  (source doc ids), and edge lists `people[]`, `techniques[]`, `technologies[]`,
  `outcomes[]`, where every edge item carries `sources[]`, `evidence[]`, `confidence`,
  and `verified` (bool). **`verified` is the field the capture loop flips to true.**
- **Artifacts written by the pipeline** (`./artifacts/`):
  - `extractions.json` — `{doc_id: extraction_dict}`
  - `graph_nodes.json` — list of resolved project nodes
  - `graph.json` — serialized networkx graph (node-link JSON)
  - `embeddings.npz` — chunk vectors + a sidecar `chunks.json` mapping chunk id ->
    `{doc_id, project_id, text}`
  - `verified_knowledge.json` — starts as `[]`; grows at runtime via capture
  - `gap_register.json` — projects with missing required edges + who-to-ask
- **Projections written into `./data/docs/_generated/`** (human-readable so a
  document assistant reads them; the app also reads the JSON mirrors in artifacts):
  - `PROJECT_<id>_<slug>.md` — one per project: name, client, industry, dates,
    executive summary, people (with roles), techniques, technologies, outcomes,
    `Evidenced by:` (source file names), and a `## Known gaps` section listing any
    missing required field.
  - `PEOPLE_INDEX.md` — person -> projects and roles -> source docs (the who-to-ask
    index).
  - `VERIFIED_KNOWLEDGE.md` — captured answers, appended; mirror of the JSON.
  - `GAP_REGISTER.md` — mirror of the gap register.

---

## 4. Offline pipeline (`pih/pipeline.py`, a CLI)

Provide subcommands, runnable individually and as `all`:

```
python -m pih.pipeline ingest      # data/docs/** -> artifacts/texts.json {doc_id: {name, text}}
python -m pih.pipeline extract      # -> artifacts/extractions.json  (Batch API by default)
python -m pih.pipeline resolve      # pih_resolve.resolve -> artifacts/graph_nodes.json
python -m pih.pipeline graph        # -> artifacts/graph.json
python -m pih.pipeline project      # -> data/docs/_generated/*.md + artifacts json mirrors
python -m pih.pipeline index        # -> artifacts/embeddings.npz + chunks.json
python -m pih.pipeline all
```

Details:
- **ingest**: dispatch by extension. pptx via `python-pptx` (concatenate slide text +
  notes), docx via `python-docx`, md/txt read directly, pdf via `pdfminer.six`.
  Use a stable `doc_id` (e.g. slugified relative path) as the `custom_id`.
- **extract**: default path builds the Batch JSONL with
  `pih_extract.write_batch_file`, submits with `submit_batch`, polls, and collects
  with `parse_results`. Also implement a `--sync` fallback that loops
  `client.chat.completions.create(... response_format=pih_extract.RESPONSE_FORMAT)`
  for small runs or if batch is slow — same schema either way. Cache results; never
  re-extract a doc already in `extractions.json`.
- **resolve**: pass `extractions.json` to `pih_resolve.resolve`. It calls the LLM
  adjudicator only for gray-zone pairs; wire the adjudicator through so those calls
  work, but keep them rare.
- **graph**: build a `networkx.MultiDiGraph`. Node types: `project`, `person`,
  `client`, `industry`, `technique`, `technology`, `outcome`, `source_doc`. Edge types
  match the schema (`led_by`/`signed_by`/`delivered_by` from person role, `for_client`,
  `in_industry`, `used_technique`, `used_tech`, `achieved`, `evidenced_by`,
  `authored`). Copy `sources`, `evidence`, `confidence`, `verified` onto each edge.
- **project**: render the markdown projections and JSON mirrors from the nodes.
- **index**: chunk each source doc's text (~800 tokens, overlap ~100), attach the
  `project_id` it belongs to (from `evidenced_by`), embed with the configured
  embeddings model, save vectors + `chunks.json`.

---

## 5. Query engine (`pih/engine.py`) — used by both the app and the test runner

Implement these functions:

```python
def answer(question: str) -> dict:
    # returns:
    # { "answer": str,
    #   "sources": [ {"doc": str, "evidence": str} ],   # empty if gap
    #   "grounded": bool,
    #   "gap": None | {"project": str, "missing": str, "who_to_ask": str, "why": str} }
```
Behavior:
1. **Check verified knowledge first**, then the graph, then vector-scoped chunks.
2. **Entity-link** the question to project/person/tech nodes (fuzzy match on
   normalized names via `pih_resolve.norm` / `name_similarity`; fall back to a small
   LLM link call only if fuzzy fails).
3. **Relationship question** (who led, which projects used X, cross-project) ->
   answer by graph traversal; sources are the involved edges' `sources`.
4. **Narrative question** -> retrieve top chunks scoped to the linked project(s),
   answer with the ANSWER model, and cite the chunks' doc names.
5. **Honesty / abstain (non-negotiable):** only assert something that resolves to an
   edge with confident provenance, or to chunks above the similarity threshold. If
   neither exists, DO NOT guess — return `grounded=False` and populate `gap`.

```python
def who_to_ask(project_id: str) -> dict:
    # from the graph: prefer led_by -> else delivered_by -> else authored on the
    # project's source docs. Return {"name": str, "why": str} or a clear "unknown".

def capture(question: str, project_id: str, field: str, answer_text: str, source_person: str) -> None:
    # Append to artifacts/verified_knowledge.json AND VERIFIED_KNOWLEDGE.md,
    # add/flip the corresponding edge in the graph with verified=True,
    # verified_by=source_person, verified_at=now. Must be visible to the very next
    # answer() call (reload or update in place).

def one_pager(project_id: str) -> str:
    # Traverse the project's subgraph + its chunks; generate a case-study one-pager:
    # title + one-line, "generated on" date, executive summary, the challenge,
    # our solution (incl. who delivered), key features. For any section the graph
    # can't support, output an explicit "[gap: no material on X]" line — never invent.
    # Return markdown.
```

Also provide `gap_report()` (scan nodes for missing required edges -> list with
who-to-ask) and `sales_search(industry=None, tech=None, technique=None)` (multi-hop
filter over the graph, ranked by outcome presence then recency).

---

## 6. Streamlit app (`app.py`)

Load the frozen artifacts once with `@st.cache_resource`. Use `st.session_state` for
UI state. Sections (sidebar radio or tabs):

- **Ask** — text input -> `engine.answer`. Show the answer with its cited source doc
  names. If `gap` is set, render a gap card: the missing field, the `who_to_ask`
  name and why, a text box for the returned answer, and a "Save answer" button that
  calls `engine.capture(...)`. After saving, immediately re-run `answer` on the same
  question and show that it is now known and cited as verified. (This is the one
  interaction that must be genuinely live.)
- **Knowledge graph** — render the graph with `pyvis` (network HTML embedded via
  `streamlit.components.v1.html`). Provide filters (client, industry, technology).
  Clicking / selecting a project shows its subgraph and its profile.
- **One-pager** — pick a project -> `engine.one_pager` -> render markdown + a download
  button; uncovered sections show their gap markers.
- **Gap report** — `engine.gap_report()` as a table with who-to-ask.
- **Sales search** — inputs for industry + technique/tech -> ranked matching projects.
- **Eval** — button to run the train set (if present) and show correct/total.

Do not use browser storage. Do not call the API at import; only inside handlers,
cached where possible.

---

## 7. Test-set runner (`pih/testrun.py`, a CLI)

```
python -m pih.testrun --test test_questions.csv --out answers.csv        # default CSV
python -m pih.testrun --test test_questions.json --out answers.json      # JSON alt
python -m pih.testrun --train train_qa.csv                               # prints accuracy
```
- For each question call `engine.answer`. Write one row per question: `question`,
  `answer`, `source` (doc name(s) or blank), `is_gap` (bool). For a gap, the answer
  cell is the well-formed `"No material found — ask <name>"` — this counts as a valid
  answer, not a blank.
- Train mode: compare against provided answers with a lenient match (normalized
  substring / token overlap) and print `correct/total`.

---

## 8. Config (`config.py`)

- Paths for `data/docs`, `data/docs/_generated`, `artifacts`.
- Model ids (CONFIRM against the account before running):
  `EXTRACT_MODEL` (re-use `pih_extract.EXTRACT_MODEL`, mid-tier, e.g. `gpt-5.4`),
  `ADJUDICATE_MODEL` (re-use `pih_resolve.ADJUDICATE_MODEL`, e.g. `gpt-5.6`),
  `ANSWER_MODEL` (quality tier for grounded answering, e.g. `gpt-5.6`),
  `EMBED_MODEL` (an OpenAI embeddings model, e.g. `text-embedding-3-small` — confirm).
- Retrieval knobs: `TOP_K` (e.g. 6), `SIM_ABSTAIN_THRESHOLD` (e.g. 0.35 — below this,
  abstain into a gap). Re-export the resolver's merge thresholds so they live in one
  place.

---

## 9. Definition of done (acceptance criteria — verify each)

1. `pip install -r requirements.txt` then `python -m pih.pipeline all` runs
   end-to-end on a handful of sample docs in `data/docs/` and produces every artifact
   in §3 plus the projections in `data/docs/_generated/`.
2. `streamlit run app.py` launches without network calls at startup.
3. Ask an answerable question -> a correct answer with at least one cited source doc.
4. Ask an unanswerable question -> `grounded=False`, a gap card naming a plausible
   who-to-ask.
5. Use the capture box -> re-ask the same question -> it is now answered and cited as
   verified, and `VERIFIED_KNOWLEDGE.md` / `verified_knowledge.json` contain the entry.
6. The graph section renders an interactive pyvis graph and can filter/select a
   project.
7. One-pager generates for a project and shows an explicit gap marker for at least one
   unsupported section (don't fabricate).
8. `python -m pih.testrun --test <file>` writes a CSV with `question, answer, source,
   is_gap`, and train mode prints an accuracy tally.
9. No hardcoded API key; `OPENAI_API_KEY` read from env.

---

## 10. Do NOT

- Do not modify `pih_extract.py` or `pih_resolve.py`.
- Do not add Neo4j, a hosted vector DB, or LangChain.
- Do not fabricate answers or one-pager content — abstain and flag gaps instead.
- Do not call the API at Streamlit import time or block the UI on the full corpus.
- Do not commit secrets. Do not connect to any live external system.
- Do not loosen the strict-merge thresholds to make numbers look better.

---

## 11. Build order

1. Skeleton + `config.py` + `requirements.txt` + `README.md`.
2. `ingest.py` and the `pipeline ingest` step on 3–5 sample docs.
3. Wire `extract` (start with `--sync` on the samples), then `resolve`, then `graph`.
4. `project_docs.py` + `project` step; eyeball a generated profile.
5. `embed.py` + `index`; then `engine.answer` (relationship path first, then narrative
   + abstain).
6. `who_to_ask`, `capture`, `one_pager`, `gap_report`, `sales_search`.
7. `app.py` section by section (Ask first, then Graph, then the rest).
8. `testrun.py`; run against the provided test set and produce the CSV.
9. Walk the §9 checklist and fix gaps.

---

## 12. Key prompts to use (so the LLM parts behave)

- **Grounded answering (ANSWER_MODEL):** system = "Answer ONLY from the provided
  context blocks, each of which has a source. If the context does not contain the
  answer, reply exactly with `INSUFFICIENT` and nothing else. Never use outside
  knowledge. Cite the source of each claim." Pass the retrieved chunks/edges as
  context; if the model returns `INSUFFICIENT`, convert to a gap.
- **Entity linking (only if fuzzy fails):** ask the model to map the question to one
  of a supplied list of project/person names, or return `none`.
- **One-pager:** system = "Write a short case-study one-pager strictly from the
  supplied project facts. For any requested section not covered by the facts, output
  `[gap: no material on <section>]`. Do not invent clients, names, metrics, or
  outcomes."
- **Adjudicator:** already implemented in `pih_resolve.adjudicate` — do not
  reimplement.
