"""Unit tests for the Document QA service layer (docqa.py).

Run from the project folder with:

    pip install -r requirements-dev.txt
    pytest
"""

from __future__ import annotations

import pytest

import docqa

TEXT_A = (
    "Photosynthesis is the process by which green plants make food. "
    "Plants use sunlight, water and carbon dioxide to produce glucose. "
    "Chlorophyll is the green pigment that captures sunlight."
)
TEXT_B = (
    "The water cycle describes how water moves around the Earth. "
    "Evaporation turns liquid water into vapour. "
    "Condensation forms clouds from water vapour."
)


@pytest.fixture(autouse=True)
def isolated_data_file(tmp_path, monkeypatch):
    """Point the service at a fresh temporary data file per test."""
    monkeypatch.setattr(docqa, "DATA_FILE", str(tmp_path / "documents.json"))


def test_split_chunks_respects_limit():
    """Long text is split into bounded chunks."""
    chunks = docqa.split_chunks(TEXT_A + " " + TEXT_B, max_words=15)
    assert len(chunks) >= 2
    assert all(len(c.split()) <= 20 for c in chunks)


def test_answer_finds_right_document():
    """A photosynthesis question ranks the photosynthesis doc first."""
    docs = [{"id": 1, "title": "Biology", "text": TEXT_A},
            {"id": 2, "title": "Geography", "text": TEXT_B}]
    result = docqa.answer_question("How do plants capture sunlight?",
                                   docs)
    assert result["answers"]
    assert result["answers"][0]["document"] == "Biology"
    assert result["best_score"] > 0


def test_answer_no_match_returns_empty():
    """An unrelated question returns no answers, not a crash."""
    docs = [{"id": 1, "title": "Biology", "text": TEXT_A}]
    result = docqa.answer_question("quantum entanglement black holes",
                                   docs)
    assert result["answers"] == []
    assert result["best_score"] == 0.0


def test_answer_rejects_blank_question():
    """A blank question is refused."""
    with pytest.raises(docqa.DocQAError, match="Question is required"):
        docqa.answer_question("   ", [{"id": 1, "title": "A", "text": TEXT_A}])


def test_answer_rejects_no_documents():
    """Asking with no documents is refused."""
    with pytest.raises(docqa.DocQAError, match="No documents"):
        docqa.answer_question("What is this?", [])


def test_add_and_get_document():
    """Adding stores chunk and word counts."""
    doc = docqa.add_document("Biology", TEXT_A)
    assert doc["id"] == 1
    assert doc["words"] == len(TEXT_A.split())
    assert docqa.get_document(1)["title"] == "Biology"


def test_add_rejects_blank_text():
    """Blank document text is refused."""
    with pytest.raises(docqa.DocQAError, match="Document text is required"):
        docqa.add_document("Title", "  ")


def test_ask_scoped_to_one_document():
    """--doc scoping searches only that document."""
    docqa.add_document("Biology", TEXT_A)
    docqa.add_document("Geography", TEXT_B)
    result = docqa.ask("water vapour clouds", doc_id=2)
    assert result["answers"]
    assert all(a["document_id"] == 2 for a in result["answers"])


def test_ask_missing_document():
    """Asking a missing document id raises a clear error."""
    with pytest.raises(docqa.DocQAError, match="No document with id 9"):
        docqa.ask("anything", doc_id=9)


def test_delete_document():
    """Deleting removes the document."""
    docqa.add_document("Biology", TEXT_A)
    deleted = docqa.delete_document(1)
    assert deleted["title"] == "Biology"
    assert docqa.list_documents() == []


def test_document_stats():
    """Stats count documents, words and chunks."""
    docqa.add_document("Biology", TEXT_A)
    stats = docqa.document_stats()
    assert stats["documents"] == 1
    assert stats["words"] == len(TEXT_A.split())
    assert stats["chunks"] >= 1


def test_corrupt_data_file_falls_back_empty():
    """A corrupted documents.json loads as an empty list."""
    with open(docqa.DATA_FILE, "w", encoding="utf-8") as f:
        f.write("broken")
    assert docqa.load_documents() == []
