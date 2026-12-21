import pytest

from pca.ingest.chunker import chunk_rules, chunk_text
from pca.models import Rule


def test_short_text_is_one_chunk():
    assert chunk_text("a short rule", 180, 40) == ["a short rule"]


def test_empty_text_yields_no_chunks():
    assert chunk_text("   ", 180, 40) == []


def test_long_text_splits_with_overlap():
    words = [f"w{i}" for i in range(250)]
    chunks = chunk_text(" ".join(words), chunk_words=100, overlap=20)
    assert len(chunks) > 1
    first = chunks[0].split()
    second = chunks[1].split()
    assert len(first) == 100
    assert first[-20:] == second[:20]


def test_invalid_overlap_rejected():
    with pytest.raises(ValueError):
        chunk_text("some text", chunk_words=10, overlap=10)


def test_chunk_ids_are_unique_and_carry_metadata():
    rules = [
        Rule("R1", "GDPR", "Article 5", "Principles", " ".join(["x"] * 500), []),
        Rule("R2", "GDPR", "Article 6", "Lawfulness", "short text", []),
    ]
    chunks = chunk_rules(rules, chunk_words=100, overlap=20)
    ids = [c.chunk_id for c in chunks]
    assert len(ids) == len(set(ids))
    assert all(c.article for c in chunks)
    assert chunks[-1].rule_id == "R2"
