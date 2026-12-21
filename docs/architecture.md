# Architecture notes

## Why hybrid retrieval

Regulatory text is full of exact terms ("72 hours", "Article 33", "pseudonymisation")
where lexical matching beats embeddings, and full of paraphrase ("how long can we
keep data" vs "storage limitation") where the reverse is true. BM25 and dense
vectors are fused with Reciprocal Rank Fusion (k=60), which needs no score
normalisation between the two very different scales.

Dense retrieval is optional by design: the repo must clone-and-run on any machine
without a 400MB model download, and every eval number must be reproducible by a
reviewer in under five minutes.

## Reading the score column

The score printed by `scripts/search.py` is the Reciprocal Rank Fusion score, not
a relevance score. RRF sums `1 / (k + rank)` across the rankings it fuses, so with
only BM25 feeding it the score collapses to `1 / (60 + rank)` and every query
returns the same ladder - 0.0164, 0.0161, 0.0159 - regardless of how strong the
match actually is. The ordering is meaningful; the magnitude is not, and the gap
between rank 1 and rank 2 says nothing about confidence.

This is expected for a single-ranker configuration rather than a defect. The
column becomes informative once a second ranking is fused in: with dense
retrieval enabled, a chunk ranked highly by both BM25 and embeddings scores
visibly above one ranked highly by only one of them. Any confidence threshold -
for example the escalate-to-human rule in Part 2 - must therefore be calibrated
against BM25 scores directly, or against RRF scores taken only from a
hybrid run.

## Why chunk per rule

A compliance decision must cite a specific clause. Chunks therefore never cross a
rule boundary, so every retrieved passage carries an exact article reference.
Long rules split at 180 words with 40 words of overlap, so an obligation spanning
a boundary still appears whole in at least one chunk.

## Coming in later parts

- The agent loop: retrieve, decide, cite, escalate.
- Guardrails: citation verification, low-confidence escalation to human review.
- Audit log: every decision persisted with inputs, retrieved clauses and model.
- Evaluation: ~60 labelled policy cases, scored before and after each change.
