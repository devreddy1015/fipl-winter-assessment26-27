---
candidate_name: "Rahul Dev Reddy"
github_repo: "https://github.com/devreddy1015/fipl-winter-assessment26-27"
llm_models: ["none"]          # provider, model and purpose, e.g. ["OpenAI gpt-x (solutions)"]. Use ["none"] if no LLM is used.
embedding_model: "none"       # e.g. "bge-small-en". Use "none" if none is used.
retrieval: "TF-IDF cosine (whole ticket + per sentence) + exact error-code boost, top 8, cite up to 3 tickets + 2 note lines above thresholds"  # one line, e.g. "BM25 + vector search, top 5"
storage: ["JSON files"]       # e.g. ["LanceDB"] or ["JSON files"]
extensions_built: []          # optional extras built, from: mcp, graphrag, smarter_retrieval, better_testing, safety, cost_speed
avg_cost_usd_per_ticket: 0.0  # must equal the value in metrics.json
p95_latency_seconds: 0.001    # 95% of tickets complete within this many seconds
---

# Report

## 1. Summary

This Python CLI tool classifies support tickets, finds relevant past tickets and module notes, and returns answers with citations.

I’m proud that it works without LLMs, external APIs or paid services, while keeping developer-only information private.

## 2. Architecture

The flow searches for evidence before applying the decision rules and generating a role-filtered result.

```mermaid
flowchart TD
    A[New ticket] --> B[Extract error codes]
    B --> C[Search past tickets and module notes]
    C --> D[Classify module]
    D --> E[Apply R1, R2 and R4 rules]
    E --> F[Generate answer, citations and confidence]
    F --> G[Save JSON result]
    G --> H[View command applies R5 role filtering]
```

T-20011 walkthrough:

- The ticket reports an empty PDF, missing cash-book payments and error code FIN-PRINT-620.
- That error code matches past ticket T-10032 at relevance 1.0; another sentence matches a Finance note.
- The tool classifies it as Finance and marks it for developer support.
- The client sees the safe summary and the “Show cancelled” step.
- Only the assigned developer sees the internal fix: rebuild report-font-cache and restart cashbook-renderer.

I chose this flow over a simple keyword-only search because it checks separate ticket details, uses past fixes and notes as evidence, and applies privacy rules before showing the result.

## 3. How it decides

- R1 – Scope: Detects requests outside product support, such as training, pricing and new features.
- R2 – Clarity: Flags tickets with missing details or fewer than five meaningful words.
- R4 – Developer needed: Uses past developer fixes, error codes and system-fault clues to decide whether to escalate.
- R5 – Privacy: Shows developer-only fixes only to the assigned developer; ticket text cannot change the user's role.

## 4. Finding the right sources

- The knowledge base contains 60 past tickets and 82 module-note chunks.
- TF-IDF cosine similarity searches the whole ticket and each sentence; an exact error-code match adds 0.45 to relevance.
- The tool checks the top 8 results and can cite up to 3 past tickets and 2 note lines when they pass the thresholds.

## 5. Techniques and why
| Technique | Simpler option | Why I chose it | Evidence |
|---|---|---|---|
| TF-IDF cosine similarity | Exact keyword matching | Finds related wording without an external model. | T-20004 matched T-10053 at 1.0. |
| Error-code boost | Treat all words equally | An exact error code is a strong signal. | T-20011 matched T-10032 at 1.0. |
| Rule-based checks | One general classifier | Keeps scope, clarity, routing and privacy decisions predictable. | Held-out technical-routing F1: 0.90. |

## 6. Results
| Metric | Value on practice_tickets |
|---|---|
| solvability_accuracy | 1.0 |
| clarity_f1 | 1.0 |
| technical_routing_f1 | 1.0 |
| citation_hit_rate | 1.0 |
| avg_cost_usd_per_ticket | 0.0 |

Required assessment metrics and leave-one-out results are shown separately.

| Metric | Required assessment | Held-out leave-one-out |
|---|---|---|
| Solvability accuracy | 1.00 | 0.9667 |
| Clarity F1 | 1.00 | 0.8837 |
| Technical routing F1 | 1.00 | 0.90 |
| Citation hit rate | 1.00 | — |
| Average cost per ticket | $0.00 | — |
| P95 latency | 0.001 s (0.99 ms) | — |

The project has 20 passing unit tests. A separate batch run processed 2,000 tickets in 1.4 seconds.

- T-20019: Cited an unrelated ticket due to shared words like “store” and “receipt”; raise the answer threshold.
- T-20007: Missed a useful inventory note because the wording differed; improve synonym handling.
- T-20020: Included a weak HR note as a citation even though it said no answer was available; raise the note-citation threshold.

## 7. Limitations and next steps

- TF-IDF depends on word overlap and can miss meaning when users phrase things differently.
- Some unclear tickets are still classified as clear, and developer routing is not always correct.
- The knowledge base is small; better synonyms, semantic search and more test cases could improve results.
