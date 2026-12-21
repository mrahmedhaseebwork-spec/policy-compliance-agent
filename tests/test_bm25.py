from pca.retrieval.bm25 import BM25, tokenize


def test_tokenizer_drops_stopwords_and_punctuation():
    assert tokenize("The data, is encrypted!") == ["data", "encrypted"]


def test_exact_match_ranks_first():
    docs = [
        "personal data must be encrypted at rest and in transit",
        "employees should attend an annual fire safety briefing",
        "invoices are approved by the finance manager",
    ]
    bm25 = BM25(docs)
    results = bm25.search("encryption of personal data encrypted", top_k=3)
    assert results
    assert results[0][0] == 0


def test_no_match_returns_empty():
    bm25 = BM25(["alpha beta gamma"])
    assert bm25.search("zzzz qqqq") == []


def test_empty_query_returns_empty():
    bm25 = BM25(["alpha beta gamma"])
    assert bm25.search("the a an") == []
