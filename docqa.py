#!/usr/bin/env python3
"""Document Question Answering — ask questions about uploaded documents.

Architecture
------------
This module is the **service layer**: pure functions that own the
data and the rules (TF-IDF keyword retrieval over document chunks,
pure Python — no model downloads). They raise :class:`DocQAError`
on bad input instead of printing or exiting, so the command-line
app and the Flask web app (``app.py``) can both use them.

The ``cmd_*`` functions at the bottom are thin command-line wrappers.
``app.py`` does the same for HTTP requests.

Documents are stored in ``documents.json`` next to this file.
Standard library only.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from datetime import date

DATA_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "documents.json")

STOPWORDS = frozenset("""
a an the and or but if then else when while of at by for with about into
through after over between out against during without before under around
among is am are was were be been being have has had do does did will would
shall should can could may might must i you he she it we they this that
these those there here what which who whom whose how why where when as in
on to from up down so than too very just also not no yes per via etc
isn't aren't wasn't weren't don't doesn't didn't can't couldn't won't
""".split())

WORD_RE = re.compile(r"[a-z][a-z\-']*")
SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


class DocQAError(ValueError):
    """Raised when a Q&A operation is invalid (bad input, missing doc)."""


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

def load_documents() -> list[dict]:
    """Load all saved documents; empty list when missing or corrupted."""
    if not os.path.exists(DATA_FILE):
        return []
    try:
        with open(DATA_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError):
        print(f"Warning: {DATA_FILE} is corrupted; starting with an "
              "empty list.", file=sys.stderr)
        return []
    return data if isinstance(data, list) else []


def save_documents(docs: list[dict]) -> None:
    """Persist ``docs`` to :data:`DATA_FILE` as indented JSON."""
    with open(DATA_FILE, "w", encoding="utf-8") as f:
        json.dump(docs, f, indent=2, ensure_ascii=False)


def next_id(docs: list[dict]) -> int:
    """Return the next free document id."""
    return max((d["id"] for d in docs), default=0) + 1


def find_document(docs: list[dict], doc_id: int) -> dict | None:
    """Return the document with ``doc_id``, or ``None``."""
    for doc in docs:
        if doc["id"] == doc_id:
            return doc
    return None


# ---------------------------------------------------------------------------
# Pure retrieval (no I/O)
# ---------------------------------------------------------------------------

def require_text(text: str, what: str = "Text") -> str:
    """Strip ``text``; raise :class:`DocQAError` when blank."""
    text = (text or "").strip()
    if not text:
        raise DocQAError(f"{what} is required.")
    return text


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens with stopwords removed."""
    return [w for w in WORD_RE.findall(text.lower()) if w not in STOPWORDS]


def split_chunks(text: str, max_words: int = 60) -> list[str]:
    """Split ``text`` into sentence-based chunks of at most ``max_words``."""
    sentences = [s.strip() for s in SENTENCE_RE.split(" ".join(text.split()))
                 if s.strip()]
    chunks: list[str] = []
    current: list[str] = []
    current_words = 0
    for sent in sentences:
        n = len(sent.split())
        if current and current_words + n > max_words:
            chunks.append(" ".join(current))
            current, current_words = [], 0
        current.append(sent)
        current_words += n
    if current:
        chunks.append(" ".join(current))
    return chunks


def _idf(doc_tokens: list[list[str]]) -> dict[str, float]:
    """Inverse document frequency for each term across chunks."""
    n = len(doc_tokens)
    df: dict[str, int] = {}
    for tokens in doc_tokens:
        for term in set(tokens):
            df[term] = df.get(term, 0) + 1
    return {t: math.log((n + 1) / (c + 1)) + 1.0 for t, c in df.items()}


def _tfidf_vector(tokens: list[str], idf: dict[str, float]) -> dict[str, float]:
    """TF-IDF vector for one chunk (term -> weight)."""
    counts: dict[str, int] = {}
    for t in tokens:
        counts[t] = counts.get(t, 0) + 1
    total = len(tokens) or 1
    return {t: (c / total) * idf.get(t, 1.0) for t, c in counts.items()}


def _cosine(a: dict[str, float], b: dict[str, float]) -> float:
    """Cosine similarity between two sparse vectors."""
    dot = sum(a[t] * b[t] for t in a.keys() & b.keys())
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return dot / (na * nb) if na and nb else 0.0


def answer_question(question: str, documents: list[dict],
                    top_n: int = 3) -> dict:
    """Answer ``question`` from ``documents`` via TF-IDF retrieval.

    Returns ``{"question", "answers": [{"text", "score", "document",
    "document_id"}], "best_score"}``. ``answers`` is empty when no
    chunk shares a content word with the question. Raises
    :class:`DocQAError` on a blank question, an empty document list
    or a bad ``top_n``.
    """
    question = require_text(question, "Question")
    if not documents:
        raise DocQAError("No documents to search — add a document first.")
    if top_n < 1:
        raise DocQAError("Number of answers must be at least 1.")
    chunks: list[tuple[str, str, int]] = []  # (text, doc title, doc id)
    for doc in documents:
        for chunk in split_chunks(doc["text"]):
            chunks.append((chunk, doc["title"], doc["id"]))
    if not chunks:
        raise DocQAError("Documents contain no searchable text.")
    chunk_tokens = [tokenize(c[0]) for c in chunks]
    idf = _idf(chunk_tokens)
    q_vec = _tfidf_vector(tokenize(question), idf)
    if not q_vec:
        raise DocQAError("The question has no searchable keywords — "
                         "try more specific words.")
    scored = []
    for (text, title, doc_id), tokens in zip(chunks, chunk_tokens):
        score = _cosine(q_vec, _tfidf_vector(tokens, idf))
        if score > 0:
            scored.append({"text": text, "score": round(score, 3),
                           "document": title, "document_id": doc_id})
    scored.sort(key=lambda a: a["score"], reverse=True)
    answers = scored[:top_n]
    return {"question": question, "answers": answers,
            "best_score": answers[0]["score"] if answers else 0.0}


# ---------------------------------------------------------------------------
# Service operations (documents)
# ---------------------------------------------------------------------------

def add_document(title: str, text: str) -> dict:
    """Save a document; return it. Raises on blank title/text."""
    title = require_text(title, "Title")
    text = require_text(text, "Document text")
    docs = load_documents()
    doc = {"id": next_id(docs), "title": title, "text": text,
           "chunks": len(split_chunks(text)),
           "words": len(text.split()),
           "created": date.today().isoformat()}
    docs.append(doc)
    save_documents(docs)
    return doc


def list_documents() -> list[dict]:
    """Return all saved documents, newest first."""
    return sorted(load_documents(), key=lambda d: d["id"], reverse=True)


def get_document(doc_id: int) -> dict:
    """Return one document; raises :class:`DocQAError` when missing."""
    doc = find_document(load_documents(), doc_id)
    if doc is None:
        raise DocQAError(f"No document with id {doc_id}.")
    return doc


def delete_document(doc_id: int) -> dict:
    """Delete a document and return it; raises when missing."""
    docs = load_documents()
    doc = find_document(docs, doc_id)
    if doc is None:
        raise DocQAError(f"No document with id {doc_id}.")
    docs.remove(doc)
    save_documents(docs)
    return doc


def ask(question: str, doc_id: int | None = None,
        top_n: int = 3) -> dict:
    """Answer ``question`` from one document or all documents."""
    docs = load_documents()
    if doc_id is not None:
        doc = find_document(docs, doc_id)
        if doc is None:
            raise DocQAError(f"No document with id {doc_id}.")
        docs = [doc]
    return answer_question(question, docs, top_n)


def document_stats() -> dict[str, int]:
    """Return ``{"documents", "words", "chunks"}`` counts."""
    docs = load_documents()
    return {"documents": len(docs),
            "words": sum(d["words"] for d in docs),
            "chunks": sum(d["chunks"] for d in docs)}


# ---------------------------------------------------------------------------
# Command-line wrappers
# ---------------------------------------------------------------------------

def _read_text(args: argparse.Namespace) -> str:
    return args.file.read() if args.file else args.text


def cmd_add(args: argparse.Namespace) -> int:
    """Add a document from the CLI."""
    try:
        doc = add_document(args.title, _read_text(args))
    except DocQAError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(f"Saved document [{doc['id']}] {doc['title']!r}: "
          f"{doc['words']} words, {doc['chunks']} chunks.")
    return 0


def cmd_list(args: argparse.Namespace) -> int:
    """List saved documents from the CLI."""
    docs = list_documents()
    if not docs:
        print("No documents saved yet.")
        return 0
    for d in docs:
        print(f"[{d['id']}] {d['title']} — {d['words']} words, "
              f"{d['chunks']} chunks, {d['created']}")
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    """Ask a question from the CLI."""
    try:
        result = ask(args.question, args.doc, args.top)
    except DocQAError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    if not result["answers"]:
        print("No relevant passage found. Try different keywords, or "
              "add more documents.")
        return 0
    for i, a in enumerate(result["answers"], 1):
        print(f"{i}. [{a['document']}] (score {a['score']})")
        print(f"   {a['text']}")
    return 0


def cmd_delete(args: argparse.Namespace) -> int:
    """Delete a saved document from the CLI."""
    try:
        doc = delete_document(args.id)
    except DocQAError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(f"Deleted document [{doc['id']}] {doc['title']!r}.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line argument parser."""
    parser = argparse.ArgumentParser(
        prog="docqa.py",
        description="Document Question Answering — ask questions about "
                    "your uploaded documents (TF-IDF retrieval).")
    sub = parser.add_subparsers(dest="command", required=True)

    p_add = sub.add_parser("add", help="Add a document.")
    p_add.add_argument("title", help="Document title.")
    group = p_add.add_mutually_exclusive_group(required=True)
    group.add_argument("--text", help="Document text.")
    group.add_argument("--file", type=argparse.FileType("r"),
                       help="Read document text from a file.")
    p_add.set_defaults(func=cmd_add)

    p_list = sub.add_parser("list", help="List saved documents.")
    p_list.set_defaults(func=cmd_list)

    p_ask = sub.add_parser("ask", help="Ask a question.")
    p_ask.add_argument("question", help="The question to ask.")
    p_ask.add_argument("--doc", type=int, default=None,
                       help="Only search this document id.")
    p_ask.add_argument("--top", type=int, default=3,
                       help="Max answers (default: 3).")
    p_ask.set_defaults(func=cmd_ask)

    p_del = sub.add_parser("delete", help="Delete a saved document.")
    p_del.add_argument("id", type=int, help="Document id.")
    p_del.set_defaults(func=cmd_delete)

    return parser


def main(argv: list[str] | None = None) -> int:
    """Entry point for the command-line app."""
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
