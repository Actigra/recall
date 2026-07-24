# Recall — Project Intelligence Hub

Recall turns a local folder of consulting project documents into a frozen,
provenance-aware knowledge graph. It answers grounded questions, identifies who can
close a gap, captures verified answers immediately, and produces project one-pagers.

The supplied `pih_extract.py` and `pih_resolve.py` files are used unchanged.

## Prerequisites

- Python 3.11
- An OpenAI API key for extraction, embeddings, narrative answers, and rare
  entity-resolution adjudication
- Confirm that your account can use the configured model IDs before running:
  `gpt-5.4`, `gpt-5.6`, and `text-embedding-3-small`

Override answer and embedding models if needed:

```powershell
$env:RECALL_ANSWER_MODEL = "your-confirmed-answer-model"
$env:RECALL_EMBED_MODEL = "your-confirmed-embedding-model"
```

## Install

```powershell
cd recall
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Set the secret in the environment. Do not place it in a file committed to Git:

```powershell
$env:OPENAI_API_KEY = "..."
```

## Build the frozen snapshot

Put `.pptx`, `.docx`, `.md`, `.pdf`, or `.txt` files under `data/docs/`, then run:

```powershell
python -m pih.pipeline all
```

Batch extraction is the default. For a handful of documents:

```powershell
python -m pih.pipeline all --sync
```

Each stage is independently runnable:

```powershell
python -m pih.pipeline ingest
python -m pih.pipeline extract
python -m pih.pipeline resolve
python -m pih.pipeline graph
python -m pih.pipeline project
python -m pih.pipeline index
```

The app never re-runs extraction. It loads `artifacts/` as a frozen snapshot.

## Run the app

```powershell
streamlit run app.py
```

The app has Ask, Knowledge graph, One-pager, Gap report, Sales search, and Eval
sections. API calls occur only after an explicit user action that needs an embedding
or model response. Importing or launching the app only reads local artifacts.

## Evaluate

```powershell
python -m pih.testrun --test test_questions.csv --out answers.csv
python -m pih.testrun --test test_questions.json --out answers.json
python -m pih.testrun --train data/train_qa.csv
```

CSV output contains `question,answer,source,is_gap`. A gap is written as a useful
`No material found — ask <name>` answer, not a blank.

## Artifact contract

The pipeline writes:

- `artifacts/texts.json`
- `artifacts/extractions.json`
- `artifacts/graph_nodes.json`
- `artifacts/graph.json`
- `artifacts/embeddings.npz`
- `artifacts/chunks.json`
- `artifacts/verified_knowledge.json`
- `artifacts/gap_register.json`

Human-readable mirrors are written to `data/docs/_generated/`, including project
profiles, the people index, verified knowledge, and the gap register.

## Grounding and capture

Recall checks verified knowledge first, then graph relationships, then narrative
chunks above the configured cosine threshold. It abstains when none supports the
claim. Captured answers are written to both verified-knowledge mirrors and added to
the graph with `verified=True`, `verified_by`, and `verified_at`; the cache is
invalidated so the next answer sees the update.

