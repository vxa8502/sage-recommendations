---
title: Sage
emoji: 🦉
colorFrom: blue
colorTo: yellow
sdk: docker
app_port: 7860
---
<!-- HF Spaces metadata above; hidden on HF, visible on GitHub -->

[![CI](https://github.com/vxa8502/sage-recommendations/actions/workflows/ci.yml/badge.svg)](https://github.com/vxa8502/sage-recommendations/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![Demo](https://img.shields.io/badge/demo-Live-green)](https://vxa8502-sage.hf.space)

# Sage

A recommendation system that refuses to hallucinate. Sage grounds product explanations in retrieved customer-review evidence and declines to overclaim when evidence is weak.

```json
{
  "query": "budget bluetooth headphones",
  "recommendations": [{
    "explanation": "Reviewers say \"For $18 Bluetooth headphones there is no better pair\" [review_141313]...",
    "confidence": {"is_grounded": true},
    "citations_verified": true
  }]
}
```

**Try it:** [vxa8502-sage.hf.space](https://vxa8502-sage.hf.space)

---

## Evaluation Results

Formal evaluation over 423,165 Qdrant points (Amazon Electronics reviews), 227 ESCI-graded retrieval queries, and 120 frozen explanation cases.

| Metric | Value | Notes |
|--------|-------|-------|
| NDCG@10 | 0.134 | 227 ESCI queries; global IDCG; 668 holdout queries score 0.143 |
| Hit@10 | 0.308 | — |
| Recall@10 | 0.209 | — |
| Claim-level HHEM | 0.954 avg · 99.1% pass | Primary faithfulness instrument; threshold 0.5; 120/120 cases |
| Verbatim quotes | 96.0% | 405/422 quotes found word for word in the review evidence |
| RAGAS faithfulness | 0.759 ± 0.364 | n=120; secondary diagnostic; earlier generation run |
| Cache-hit P99 latency (server) | 53 ms semantic · 46 ms exact | HF Space, n=100 per phase |
| Full-pipeline P99 latency (server) | 4,352 ms | Misses < 500 ms target ✗; cache miss with explanation; p50 2,801 ms; same run |
| Refusal rate | 11.7% | Low-evidence queries; by design; same 120 cases |

**Faithfulness:** HHEM is the primary instrument — it runs on every query at serving time (same 0.5 threshold as the runtime gate), covers all 120 cases, and is deterministic. Quotes count as verbatim only if they match one review word for word, ignoring case and punctuation; an ellipsis or a bracketed insertion may mark an edit. In a hand review of the flagged quotes from a separate 240-explanation run, the misses were silent typo fixes ("batttery" quoted as "battery") and small word changes, and none changed what the reviewer said. RAGAS is secondary and diagnostic: the 0.759 canonical score reflects retrieval noise (queries where the top chunk describes a competing product), not generation fabrication.

**Retrieval:** On 668 separate holdout queries (the set used for configuration selection), the deployed configuration scores NDCG@10 0.143 (95% CI 0.124–0.162) under the same formula, consistent with the 0.134 headline. That run used the current index, rebuilt in December. An earlier holdout figure of 0.193 used a since-corrected NDCG normalization that inflates scores, so it is not comparable. Retrieval quality is still the main open item: the system ties a content-kNN baseline built from the same embeddings (0.134), so hybrid dense+sparse (BM25) retrieval and a stronger embedder are the v2 work.

**Semantic cache:** Measured against ESCI relevance labels (4,779 queries, `scripts/cache_false_hits.py`), the original 0.92 similarity threshold cut the top-3 relevant-hit rate from 16.7% to 14.1% (p < 0.001), so the threshold is now 0.96, where the measured change is +0.2 pp with no detectable loss (smallest detectable drop 2.3 pp). The cache key is also scoped by `k`, `explain`, and `min_rating`. The HHEM pass rate above does not cover explanations served from a semantic hit, since those were written for the neighboring query.

---

## Architecture

```
User Query: "wireless earbuds for running"
                    │
                    ▼
┌─────────────────────────────────────────────────────────────┐
│                      SAGE API (FastAPI)                     │
├─────────────────────────────────────────────────────────────┤
│  1. EMBED         │  E5-small (384-dim)                    │
│  2. CACHE CHECK   │  Exact + semantic cache                │
│  3. RETRIEVE      │  Qdrant vector search                  │
│  4. AGGREGATE     │  Chunk → Product                       │
│  5. EXPLAIN       │  Claude Sonnet + evidence              │
│  6. VERIFY        │  Quote / citation / HHEM checks        │
└─────────────────────────────────────────────────────────────┘
                    │
                    ▼
┌─────────────────────────────────────────────────────────────┐
│  Response:                                                  │
│  - Product ID + score                                       │
│  - Explanation with [citations]                             │
│  - Confidence metadata                                      │
│  - Verification results                                     │
└─────────────────────────────────────────────────────────────┘
```

**Stack:** E5-small-v2 embeddings · Qdrant Cloud (HNSW) · Claude Sonnet (`claude-sonnet-4-6`) · in-memory two-layer cache (L1 exact-match, L2 semantic similarity) · FastAPI · Prometheus metrics

**Data flow:** Amazon Electronics reviews → filtering and chunking → embeddings in Qdrant → evidence-grounded explanations.

---

## Limitations

| Constraint | Behavior |
|------------|----------|
| Insufficient evidence | Refuses to explain |
| Low relevance | Refuses to explain |
| Single category (Electronics) | Architecture supports broader coverage; corpus is narrower |
| No image features | Text-only retrieval |
| English only | Embedding setup is English-first |
| Cache dependency | Uncached full-pipeline latency (p99 4,352 ms) does not meet the < 500 ms SLO |

---

## Quick Start

```bash
git clone https://github.com/vxa8502/sage-recommendations && cd sage-recommendations
cp .env.example .env   # Add QDRANT_URL, QDRANT_API_KEY, and ANTHROPIC_API_KEY
```

**Hosted Qdrant:** Create a Qdrant Cloud cluster first and copy its endpoint + API key into `.env`.

**Run the demo locally:**
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,pipeline,api,anthropic]"
python scripts/pipeline.py           # embed and index reviews into Qdrant
python scripts/qdrant_status.py      # check the collection and corpus anchor
python -m sage.api.run --port 8000
```

**Checks:** `make ci` runs lint, type checks and tests. `make help` lists the other targets.

---

## Evaluation

```bash
python scripts/evaluation.py --baselines          # NDCG / Hit / Recall / MRR vs baselines
python scripts/faithfulness.py --samples all      # claim-level HHEM over the frozen cases
python scripts/faithfulness.py --ragas            # RAGAS faithfulness (secondary)
python scripts/evaluate_boundary_behavior.py      # refusal / clarification guardrail benchmark
python scripts/load_test.py --requests 100 --save # latency against a running API
python scripts/cache_false_hits.py <out_dir>      # semantic-cache relevance loss by threshold
```

These scripts read frozen inputs from `data/` (the ESCI-graded retrieval queries, the 120 explanation cases, and the corpus anchor), which are not included in the repo.

---

## API Reference

### POST /recommend

```bash
curl -X POST https://vxa8502-sage.hf.space/recommend \
  -H "Content-Type: application/json" \
  -d '{"query": "wireless earbuds for running", "k": 3, "explain": true}'
```

Returns products with grounded explanations, confidence metadata, and verified citations.

### POST /recommend/stream

Server-sent events for token-by-token explanation streaming.

### GET /health, /metrics, /cache/stats

Health check, Prometheus metrics, and cache statistics.

---

## Project Structure

```
sage/
├── adapters/       # External integrations (Qdrant, LLM, HHEM verification)
├── api/            # FastAPI routes, middleware, Prometheus metrics
├── config/         # Settings, logging, thresholds
├── core/           # Domain models, aggregation, verification, chunking
├── services/       # Business logic (retrieval, explanation, evaluation, cache)
scripts/
├── pipeline.py                       # Data ingestion and embedding
├── evaluation.py                     # Retrieval evaluation (NDCG, Hit, Recall, MRR)
├── faithfulness.py                   # HHEM + RAGAS explanation verification
├── evaluate_boundary_behavior.py     # Refusal/clarification guardrail benchmark
├── load_test.py                      # Latency and cache behavior measurement
```

---

## License

Academic/portfolio use only. Uses Amazon Reviews 2023 dataset.
