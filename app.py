#!/usr/bin/env python3
"""Document Question Answering — web UI (Flask).

Thin routes only: each handler parses and validates its HTTP input,
calls one service function from :mod:`docqa`, then renders a page or
redirects. All rules (chunking, TF-IDF retrieval, storage) live in
``docqa.py``; nothing about documents is decided here.

Run it with:

    pip install -r requirements.txt
    python app.py

Then open http://127.0.0.1:5000 in your browser.
The command-line app still works: python3 docqa.py --help
"""

from __future__ import annotations

import os
import sys

from flask import Flask, flash, redirect, render_template, request, url_for

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import docqa

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "dev-only-key")

APP_NAME = "Document Question Answering"
APP_TAGLINE = "Ask questions about your uploaded documents"


@app.context_processor
def inject_globals() -> dict:
    """Make the app name and tagline available to every template."""
    return {"app_name": APP_NAME, "app_tagline": APP_TAGLINE}


@app.route("/")
def index() -> str:
    """Dashboard: stats, ask form, add-document form, documents."""
    docs = docqa.list_documents()
    stats = docqa.document_stats()
    return render_template("index.html", docs=docs, stats=stats,
                           result=None)


@app.route("/ask", methods=["POST"])
def ask() -> str:
    """Answer a question from the documents and show the passages."""
    try:
        doc_id = request.form.get("doc_id", "")
        result = docqa.ask(request.form.get("question", ""),
                           int(doc_id) if doc_id.strip() else None)
    except (docqa.DocQAError, ValueError) as exc:
        flash(str(exc), "error")
        return redirect(url_for("index"))
    docs = docqa.list_documents()
    stats = docqa.document_stats()
    return render_template("index.html", docs=docs, stats=stats,
                           result=result)


@app.route("/add", methods=["POST"])
def add() -> str:
    """Add a document from pasted text or an uploaded .txt file."""
    try:
        text = request.form.get("text", "")
        uploaded = request.files.get("file")
        if uploaded and uploaded.filename:
            text = uploaded.read().decode("utf-8", errors="replace")
        doc = docqa.add_document(request.form.get("title", ""), text)
    except docqa.DocQAError as exc:
        flash(str(exc), "error")
        return redirect(url_for("index"))
    flash(f"Saved document [{doc['id']}] {doc['title']!r}: "
          f"{doc['words']} words, {doc['chunks']} chunks.", "success")
    return redirect(url_for("index"))


@app.route("/view/<int:doc_id>")
def view(doc_id: int) -> str:
    """Show one document's full text."""
    try:
        doc = docqa.get_document(doc_id)
    except docqa.DocQAError as exc:
        flash(str(exc), "error")
        return redirect(url_for("index"))
    return render_template("view.html", doc=doc)


@app.route("/delete/<int:doc_id>", methods=["POST"])
def delete(doc_id: int) -> str:
    """Delete a document, then go back to the list."""
    try:
        doc = docqa.delete_document(doc_id)
    except docqa.DocQAError as exc:
        flash(str(exc), "error")
        return redirect(url_for("index"))
    flash(f"Deleted document [{doc['id']}] {doc['title']!r}.", "success")
    return redirect(url_for("index"))


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="127.0.0.1", port=port)
