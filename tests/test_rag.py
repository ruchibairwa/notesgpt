
import numpy as np

from rag import split, load_chunks, calculate_maintenance_cost, Index


# 1. Chunking tests

def test_split_returns_multiple_chunks():
    text = " ".join(["software"] * 300)
    assert len(split(text)) > 1


def test_split_preserves_short_text():
    text = "software maintenance testing"
    assert split(text)[0] == text


def test_split_empty_text():
    assert split("") == []


def test_split_uses_overlap():
    text = " ".join([f"word{i}" for i in range(200)])
    chunks = split(text)
    assert chunks[0].split()[-30:] == chunks[1].split()[:30]


# 2. Document loading test

def test_load_chunks_from_txt(tmp_path):
    file = tmp_path / "notes.txt"
    file.write_text(
        "Software maintenance is important.",
        encoding="utf-8"
    )

    chunks = load_chunks(tmp_path)

    assert len(chunks) == 1
    assert chunks[0]["file"] == "notes.txt"
    assert chunks[0]["page"] == 1
    assert "maintenance" in chunks[0]["text"]


# 3. Maintenance cost tests

def test_maintenance_cost_calculation():
    result = calculate_maintenance_cost(
        "What is the maintenance cost for Rs 4000000 at 10 percent?"
    )
    assert "₹400,000" in result


def test_maintenance_cost_without_numbers():
    assert calculate_maintenance_cost(
        "What is maintenance cost?"
    ) is None


# 4. Search integration test

def test_search_returns_relevant_chunk():
    index = Index.__new__(Index)

    index.chunks = [
        {
            "file": "notes.txt",
            "page": 1,
            "text": "Software maintenance means modifying software after delivery."
        },
        {
            "file": "notes.txt",
            "page": 2,
            "text": "Database normalization reduces data redundancy."
        }
    ]

    class FakeModel:
        def encode(self, texts, normalize_embeddings=True):
            return np.array([[1.0, 0.0]])

    index.model = FakeModel()

    index.vectors = np.array([
        [1.0, 0.0],
        [0.0, 1.0]
    ])

    results = index.search("What is software maintenance?")

    assert len(results) == 2
    assert results[0]["page"] == 1
    assert "software maintenance" in results[0]["text"].lower()
def test_load_chunks_empty_folder(tmp_path):
    import pytest

    with pytest.raises(SystemExit, match="No text found"):
        load_chunks(tmp_path)
def test_answer_includes_source_citation(monkeypatch):
    import sys
    from types import SimpleNamespace
    from rag import answer

    fake_ollama = SimpleNamespace(
        chat=lambda **kwargs: {
            "message": {"content": "Software maintenance modifies software after delivery."}
        }
    )

    monkeypatch.setitem(sys.modules, "ollama", fake_ollama)

    found = [{
        "file": "notes.txt",
        "page": 1,
        "text": "Software maintenance modifies software after delivery."
    }]

    result = answer("What is software maintenance?", found)

    assert "Sources:" in result
    assert "notes.txt p.1" in result
