# Document Question Answering

Allow users to ask questions about their uploaded documents. Add
documents (paste text or upload `.txt`), then ask questions: a pure
Python TF-IDF retriever splits documents into passages, ranks them
by cosine similarity to your question, and shows the most relevant
passages with relevance scores. No model downloads needed.

## Web app

```bash
cd document-question-answering
pip install -r requirements.txt
python app.py
```

Then open http://127.0.0.1:5000 in your browser. The web app covers
everything the CLI does: add documents, ask questions (across all
documents or scoped to one), view and delete documents. Set the
`PORT` environment variable to run on a different port.

## Setup

```bash
cd document-question-answering
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Requirements

- Python 3.12+
- Flask (for the web app only; see `requirements.txt`)

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

The tests in `tests/` cover the service layer in `docqa.py`:
chunking, TF-IDF retrieval ranking, no-match handling, validation
errors, adding, asking (scoped and unscoped), deleting, stats and
corrupted data files.

## Architecture

- `docqa.py` — the service layer: sentence chunking, TF-IDF
  vectors, cosine-similarity retrieval and document storage (typed
  functions, `DocQAError` on bad input). The `cmd_*` functions at
  the bottom are thin command-line wrappers around it.
- `app.py` — the Flask web UI: thin routes that validate HTTP input
  and call the service. No retrieval rules live in the routes.
- `templates/` + `static/` — the web pages and the shared design
  system (same layout, colors and components as the other projects).
- `documents.json` — the data file (created on first use).

## Command line

```bash
cd document-question-answering
python3 docqa.py --help
```

## Commands

### Add a document

```bash
python3 docqa.py add "Biology notes" --file notes.txt
python3 docqa.py add "Biology notes" --text "Photosynthesis is the process by which green plants make food."
```

### List documents

```bash
python3 docqa.py list
```

### Ask a question

```bash
python3 docqa.py ask "How do plants capture sunlight?"
python3 docqa.py ask "What forms clouds?" --doc 2
python3 docqa.py ask "What is photosynthesis?" --top 5
```

### Delete a document

```bash
python3 docqa.py delete 1
```

## Data

Documents are saved in `documents.json` in this folder, each with its
title, text, word count, chunk count and creation date.
