"""A small, dependency-free BM25 (Okapi) implementation."""
from __future__ import annotations

import math
import re
from collections import Counter

_TOKEN_RE = re.compile(r"[a-z0-9]+")

_STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "is", "are", "be", "for",
    "on", "that", "this", "it", "as", "with", "by", "we", "our", "can", "do",
}


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS]


_PLURAL_SUFFIXES = (("ies", 3, "y"), ("es", 2, ""), ("s", 1, ""))
_VERB_SUFFIXES = ("ingly", "edly", "ing", "ion", "ed", "est", "er")
_MIN_STEM = 4


def stem(word: str) -> str:
    """Light suffix stripping.

    Regulatory text and the questions people ask about it are the same words in
    different inflections: a policy owner asks how long data may be kept, the
    regulation says it must not be kept "longer than is necessary". Without this
    the two share no tokens at all and BM25 cannot see the match.

    Deliberately conservative - plurals, common verb endings and the "-ion"
    nominalisation, never below a four character stem, so domain terms such as
    "data" and "consent" are left alone.

    The "-ion" rule earns its place: a policy says data is "encrypted", the
    regulation says "encryption". Without it those are two unrelated tokens and
    the encryption article is not retrieved for a policy about encryption, which
    is how POL-008 was being escalated for a missing citation.
    """
    for suffix, cut, replacement in _PLURAL_SUFFIXES:
        if word.endswith(suffix) and len(word) - cut >= _MIN_STEM:
            word = word[:-cut] + replacement
            break
    for suffix in _VERB_SUFFIXES:
        if word.endswith(suffix) and len(word) - len(suffix) >= _MIN_STEM:
            word = word[: -len(suffix)]
            break
    return word


def analyze(text: str) -> list[str]:
    """Full analysis chain used for indexing and querying: tokenize, then stem."""
    return [stem(t) for t in tokenize(text)]


class BM25:
    def __init__(self, documents: list[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.tokens = [analyze(d) for d in documents]
        self.vocabulary = {term for doc in self.tokens for term in doc}
        self.n_docs = len(self.tokens)
        self.doc_len = [len(t) for t in self.tokens]
        self.avgdl = (sum(self.doc_len) / self.n_docs) if self.n_docs else 0.0
        self.tf = [Counter(t) for t in self.tokens]
        df: Counter[str] = Counter()
        for counter in self.tf:
            for term in counter:
                df[term] += 1
        self.idf = {
            term: math.log(1.0 + (self.n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def score(self, query_tokens: list[str], doc_index: int) -> float:
        tf = self.tf[doc_index]
        dl = self.doc_len[doc_index]
        avgdl = self.avgdl or 1.0
        total = 0.0
        for term in query_tokens:
            freq = tf.get(term, 0)
            if freq == 0:
                continue
            idf = self.idf.get(term, 0.0)
            denom = freq + self.k1 * (1.0 - self.b + self.b * dl / avgdl)
            total += idf * (freq * (self.k1 + 1.0)) / denom
        return total

    def _strip_negation_for_retrieval(self, tokens: list[str]) -> list[str]:
        """Query-side only: map a negated term onto the term it negates.

        A policy that says data is "unencrypted" is talking about the same
        article as one that says "encrypted" - Article 32 is the relevant
        clause either way, so for RETRIEVAL the prefix is noise.

        It is emphatically not noise for the verdict, which is why this lives
        here and not in stem() or analyze(). Those stay negation-preserving and
        are the only thing any other caller sees; nothing on the decider path
        can reach this method. Collapsing "unencrypted" onto "encrypted" where
        a verdict is decided would invert the answer.

        Stripping is conditioned on the index vocabulary rather than on length,
        because a blind prefix rule mangles ordinary words: "unique" -> "ique",
        "unless" -> "less", "universal" -> "iversal". A prefix is only removed
        when the result is a term the corpus actually uses and the original is
        not.
        """
        out: list[str] = []
        for token in tokens:
            if (
                token.startswith("un")
                and token not in self.vocabulary
                and token[2:] in self.vocabulary
            ):
                out.append(token[2:])
            else:
                out.append(token)
        return out

    def search(self, query: str, top_k: int = 5) -> list[tuple[int, float]]:
        q = self._strip_negation_for_retrieval(analyze(query))
        if not q or self.n_docs == 0:
            return []
        scored = [(i, self.score(q, i)) for i in range(self.n_docs)]
        scored = [pair for pair in scored if pair[1] > 0.0]
        scored.sort(key=lambda pair: (-pair[1], pair[0]))
        return scored[:top_k]
