"""Optional LLM decider over any OpenAI-compatible endpoint.

Uses urllib so the project keeps a two-package dependency list. Never imported
by the tests: if no key is configured the agent runs the heuristic decider.
"""
from __future__ import annotations

import json
import re
import urllib.error
import urllib.request

from pca.agent.schema import Decision, Verdict
from pca.config import settings

SYSTEM_PROMPT = """You are a compliance reviewer. You are given a company policy and \
numbered extracts from a regulation. Decide whether the policy is compliant, \
non_compliant, or needs_review.

Rules you must follow:
- Cite only rule_ids that appear in the extracts provided. Never invent one.
- If the extracts do not settle the question, answer needs_review.
- Reply with JSON only, no prose, in this exact shape:
  {"verdict": "...", "cited_rule_ids": ["..."], "rationale": "...", "confidence": 0.0}
"""


def _extract_json(raw: str) -> dict:
    match = re.search(r"\{.*\}", raw, re.S)
    if not match:
        raise ValueError("No JSON object in model output")
    return json.loads(match.group(0))


def decide(policy_id: str, policy_text: str, retrieved) -> Decision:
    if not (settings.llm_api_key and settings.llm_base_url and settings.llm_model):
        raise RuntimeError("LLM is not configured; set LLM_API_KEY, LLM_BASE_URL, LLM_MODEL")

    extracts = "\n\n".join(
        f"[{i}] rule_id={r.chunk.rule_id} | {r.chunk.citation()}\n{r.chunk.text}"
        for i, r in enumerate(retrieved, start=1)
    )
    body = json.dumps({
        "model": settings.llm_model,
        "temperature": 0,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"POLICY:\n{policy_text}\n\nEXTRACTS:\n{extracts}"},
        ],
    }).encode("utf-8")

    request = urllib.request.Request(
        settings.llm_base_url.rstrip("/") + "/chat/completions",
        data=body,
        headers={
            "Authorization": f"Bearer {settings.llm_api_key}",
            "Content-Type": "application/json",
        },
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        payload = json.loads(response.read().decode("utf-8"))

    content = payload["choices"][0]["message"]["content"]
    parsed = _extract_json(content)

    return Decision(
        policy_id=policy_id,
        verdict=Verdict.parse(parsed.get("verdict", "needs_review")),
        cited_rule_ids=list(parsed.get("cited_rule_ids", [])),
        rationale=str(parsed.get("rationale", "")).strip(),
        confidence=float(parsed.get("confidence", 0.0)),
        retrieved_rule_ids=[r.chunk.rule_id for r in retrieved],
        decider="llm",
        model=settings.llm_model,
    )
