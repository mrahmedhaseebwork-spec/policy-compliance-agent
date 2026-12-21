"""retrieve -> decide -> verify -> log."""
from __future__ import annotations

from typing import Callable

from pca.agent import heuristic
from pca.agent.guardrails import apply as apply_guardrails
from pca.agent.schema import Decision
from pca.retrieval.index import HybridIndex

TOP_K = 8


def _raw_retrieval_score(index: HybridIndex, query: str) -> float:
    """Raw BM25 score, deliberately not the RRF score.

    docs/architecture.md records why: with a single ranker, RRF collapses to
    1/(60+rank) and carries no magnitude, so a confidence threshold built on it
    would be measuring rank position and nothing else.
    """
    hits = index.bm25.search(query, top_k=1)
    return float(hits[0][1]) if hits else 0.0


def review(
    policy_id: str,
    policy_text: str,
    index: HybridIndex,
    decider: Callable[..., Decision] | None = None,
    use_llm: bool = False,
) -> Decision:
    retrieved = index.search(policy_text, top_k=TOP_K)
    retrieved_rule_ids = list(dict.fromkeys(r.chunk.rule_id for r in retrieved))

    if decider is not None:
        decision = decider(policy_id, policy_text, retrieved_rule_ids)
    elif use_llm:
        from pca.agent import llm

        decision = llm.decide(policy_id, policy_text, retrieved)
    else:
        decision = heuristic.decide(policy_id, policy_text, retrieved_rule_ids)

    decision.retrieved_rule_ids = retrieved_rule_ids
    return apply_guardrails(
        decision, retrieval_score=_raw_retrieval_score(index, policy_text)
    )
