# Policy Compliance Agent

Checks internal company policies against a regulatory rule corpus (GDPR),
returns a compliant / non-compliant / needs-review decision with the specific
clause cited, and records every decision in an audit log.

**Status:** Parts 1-3 complete — rule corpus and hybrid retrieval, agent loop
with guardrails and audit log, and a held-out evaluation harness.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/build_index.py
python scripts/search.py "how long can we keep customer data"
python scripts/review_policy.py --all
python scripts/audit_report.py
python scripts/run_eval.py
pytest -q
```

Dense retrieval is optional. Without it the system runs on BM25 alone, which
keeps the install small and the demo reproducible on any machine.

## Measured results

Held-out evaluation, 36 cases, heuristic decider, no LLM:

| metric | first run | current | 
|---|---|---|
| verdict accuracy | 19.4% | **22.2%** |
| citation accuracy | 12.5% | **12.5%** |
| escalation rate | 91.7% | **88.9%** |
| false negatives (bad policy passed as compliant) | 0 | **0** |
| false positives (good policy failed) | 0 | **0** |

Reproduce with `python scripts/run_eval.py`. Each run writes a timestamped
JSON report to `eval/results/`.

Both columns are reported because the difference between them was a change made
after seeing a held-out failure. See "A change made after seeing the eval"
below. The honest baseline for this system is the 19.4% column.

### Read these numbers carefully

**19.4% is the honest number. The 12/12 from `review_policy.py --all` is not.**

The Part 2 fixture corpus (`data/policies/company_policies.jsonl`) and the
regex patterns in `src/pca/agent/heuristic.py` were written against each other.
Scoring 12/12 on them measures nothing except that the patterns match the text
they were written for. It is a smoke test, and the script says so when it runs.

The held-out set (`data/policies/heldout_eval.jsonl`) was written separately,
phrases the same obligations differently, and includes deliberately ambiguous
and out-of-scope cases. A test asserts the two sets share no text. The drop
from 100% to 19.4% is the measurement working, not the system regressing.

Of the 29 held-out failures, 32 of 36 cases matched no pattern at all — the
decider is a keyword baseline and the held-out wording moves outside its
vocabulary. That is the gap the LLM decider in `src/pca/agent/llm.py` exists to
close, and 19.4% is the bar it has to clear.

### The failure direction matters more than the rate

Zero false negatives and zero false positives. Every single failure was an
escalation to `needs_review`, not a wrong confident answer. For a compliance
tool that is the right direction to fail in: the system says "I don't know,
ask a human" rather than clearing a non-compliant policy. The 91.7% escalation
rate is the cost of that, and it is the number to drive down — without letting
false negatives rise.

## What the guardrails caught: the POL-008 incident

During Part 2, POL-008 ("All personal and payment data is encrypted in transit
using TLS 1.3 and encrypted at rest using AES-256") came back `needs_review`
instead of `compliant`, flagged `fabricated_citation`.

The decider was right — it identified Article 32. Retrieval was wrong: the
policy said *encrypted*, which stemmed to `encrypt`, while Article 32 says
*encryption*, which stemmed to `encryption`. The only tokens they shared were
"data" and "personal", which appear in nearly every article, so the encryption
article was not retrieved for a policy entirely about encryption.

The guardrail refused to let a confident verdict stand on a clause that was
never retrieved, dropped the citation, and escalated. **The system caught its
own retrieval bug and declined to answer rather than answering unverifiably.**
That is the single most important behaviour in this repo: a compliance answer
whose citation cannot be traced to retrieved context is worse than no answer.

The underlying cause was fixed by adding the `-ion` nominalisation to the
stemmer in `src/pca/retrieval/bm25.py`.

## A change made after seeing the eval

This is disclosed rather than buried, because it is the kind of change that
quietly invalidates a benchmark.

The first held-out run scored 19.4%. One failure, EV-035, was different in kind
from the other 28: the decider fired correctly and identified Articles 5(1)(e)
and 32, but retrieval never returned Article 32, so the guardrail dropped the
citation and escalated. The cause was the same class of morphology gap as the
POL-008 incident, one step further on - the policy says *unencrypted*, which
stems to `unencrypt`, and Article 32 says *encryption*, which stems to
`encrypt`.

It was fixed, and the score moved to 22.2%. **That is one case, found on the
held-out set, flipped by a change made in response to seeing it fail.** By the
strict rule it is fitting to the eval, and 22.2% is not a clean out-of-sample
number any more. The 19.4% column is the one to quote.

Two things were done to keep the change defensible:

1. **It lives on the retrieval path only.** `stem()` and `analyze()` are
   unchanged and still negation-preserving; the mapping is a private method on
   `BM25` applied to query tokens inside `search()`. Nothing on the decider
   path can reach it. Collapsing *unencrypted* onto *encrypted* where a verdict
   is decided would invert the answer, which is a far worse bug than the one
   being fixed.
2. **It is conditioned on the index vocabulary, not on length.** A prefix is
   removed only when the remainder is a term the corpus actually uses and the
   original is not. A blind rule mangles ordinary words - *unique* to *ique*,
   *unless* to *less*, *universal* to *iversal* - and those are left untouched.

The other 28 failures were left alone. 32 of 36 cases matched no pattern at
all, and rewriting the regexes to catch their wording would be fitting to the
eval with nothing principled underneath it.

## Known limitations

- **The decider is a keyword baseline.** It matches fixed phrasings and has no
  understanding of negation, hedging or implication. The held-out numbers above
  are the measurement of exactly this.
- **Negation is handled for retrieval only, and crudely.** See the section
  below. Beyond the `un-` prefix the system has no model of negation, hedging
  or implication anywhere.
- **RRF scores carry no magnitude with a single ranker.** See
  `docs/architecture.md`. Confidence thresholds use raw BM25 scores instead.
- **17 GDPR articles, not the full regulation.** The corpus is a representative
  slice for demonstrating retrieval and citation, not legal coverage.

This is a portfolio project. It is not legal advice and is not fit for real
compliance decisions.
