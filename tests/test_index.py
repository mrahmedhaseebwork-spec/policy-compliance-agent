from pca.config import settings
from pca.ingest.chunker import chunk_rules
from pca.ingest.loader import load_rules
from pca.retrieval.index import HybridIndex


def build() -> HybridIndex:
    rules = load_rules(settings.rules_path)
    chunks = chunk_rules(rules, settings.chunk_words, settings.chunk_overlap)
    return HybridIndex.build(chunks, use_dense=False)


def test_corpus_loads():
    rules = load_rules(settings.rules_path)
    assert len(rules) >= 15
    assert all(r.article for r in rules)


def test_retention_query_finds_storage_limitation():
    index = build()
    results = index.search("how long may we keep customer records", top_k=5)
    assert any(r.chunk.rule_id == "GDPR-ART5-1E" for r in results)


def test_breach_query_finds_72_hour_rule():
    index = build()
    results = index.search("we must report a data breach to the regulator", top_k=5)
    assert any(r.chunk.rule_id == "GDPR-ART33" for r in results)


def test_ranks_are_sequential():
    index = build()
    results = index.search("encryption of personal data", top_k=5)
    assert [r.rank for r in results] == list(range(1, len(results) + 1))


def test_roundtrip_save_and_load(tmp_path):
    index = build()
    index.save(tmp_path)
    reloaded = HybridIndex.load(tmp_path)
    assert len(reloaded.chunks) == len(index.chunks)
    assert reloaded.search("consent must be freely given", top_k=3)
