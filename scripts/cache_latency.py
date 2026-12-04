"""Full-pipeline latency next to cache-hit latency on a running API.

The L2 threshold is read from the target's /cache/stats. Three sequential
phases against an empty cache:
  miss     -- N distinct bank queries, no two within the L2 threshold of each other
  exact    -- the same N queries again (L1 hits)
  semantic -- each query's nearest bank neighbor (>= threshold), expected L2 hits;
              served products are compared to the neighbor's own retrieval

Timeouts (408/504) are reported, not dropped: they censor the miss-phase tail.

Usage: python scripts/cache_latency.py <false_hit_out_dir> <url> [n]
"""

import json
import random
import sys
import time
from pathlib import Path

import httpx
import numpy as np

from sage.utils import normalize_vectors
from scripts.load_test import _build_payload, _build_sample, _summarize_values

OUT = Path(sys.argv[1])
URL = sys.argv[2].rstrip("/")
N = int(sys.argv[3]) if len(sys.argv) > 3 else 100

client = httpx.Client(timeout=30.0)
stats_before = client.get(f"{URL}/cache/stats").json()
THRESHOLD = stats_before["similarity_threshold"]

queries = json.loads((OUT / "queries.json").read_text())
top = json.loads((OUT / "retrieval_k3.json").read_text())
emb = normalize_vectors(np.load(OUT / "query_embeddings.npy")).astype(np.float32)
sims = emb @ emb.T
np.fill_diagonal(sims, -1.0)

# Greedy pick: non-empty retrieval, pairwise sim below threshold, and a bank
# neighbor at/above threshold (so the semantic phase has a partner query).
random.seed(0)
order = [i for i in range(len(queries)) if top[i]]
random.shuffle(order)
picked: list[int] = []
partner: dict[int, int] = {}
for i in order:
    if len(picked) == N:
        break
    if picked and sims[i, picked].max() >= THRESHOLD:
        continue
    cands = [
        j
        for j in np.argsort(-sims[i])[:20]
        if sims[i, j] >= THRESHOLD
        and top[j]
        and j not in partner.values()
        and j not in picked
        and (not picked or sims[j, picked].max() <= sims[j, i])
    ]
    if not cands:
        continue
    picked.append(i)
    partner[i] = int(cands[0])
print(f"picked {len(picked)} queries at threshold {THRESHOLD}")


def send(phase, idx, query):
    t0 = time.perf_counter()
    try:
        resp = client.post(f"{URL}/recommend", json=_build_payload(query, True))
    except httpx.HTTPError as exc:
        return {
            "phase": phase,
            "query": query,
            "status": "exception",
            "error": str(exc),
        }
    sample = _build_sample(
        phase=phase,
        request_index=idx,
        query=query,
        explain=True,
        resp=resp,
        client_ms=(time.perf_counter() - t0) * 1000,
    )
    if resp.status_code == 200:
        sample["product_ids"] = [
            r["product_id"] for r in resp.json().get("recommendations", [])
        ]
    return sample


samples = []
for phase, ids in [
    ("miss", picked),
    ("exact", picked),
    ("semantic", [partner[i] for i in picked]),
]:
    for n, i in enumerate(ids, 1):
        s = send(phase, n, queries[i])
        s["bank_index"] = i
        samples.append(s)
        print(
            phase, n, s["status"], s.get("cache_result"), s.get("server_ms"), flush=True
        )

for s in samples:
    if s["phase"] == "semantic" and s.get("cache_result") == "semantic":
        s["own_retrieval_top3"] = top[s["bank_index"]]
        s["served_matches_own_retrieval"] = set(s.get("product_ids", [])) == set(
            top[s["bank_index"]]
        )

summary = {
    "url": URL,
    "n": len(picked),
    "threshold": THRESHOLD,
    "cache_stats_before": stats_before,
    "cache_stats_after": client.get(f"{URL}/cache/stats").json(),
    "phases": {},
}
for phase in ["miss", "exact", "semantic"]:
    ph = [s for s in samples if s["phase"] == phase]
    by_cache: dict[str, int] = {}
    by_status: dict[str, int] = {}
    for s in ph:
        by_cache[s.get("cache_result", "unknown")] = (
            by_cache.get(s.get("cache_result", "unknown"), 0) + 1
        )
        by_status[str(s["status"])] = by_status.get(str(s["status"]), 0) + 1
    expected = {"miss": "miss", "exact": "exact", "semantic": "semantic"}[phase]
    ok = [s for s in ph if s["status"] == 200 and s.get("cache_result") == expected]
    summary["phases"][phase] = {
        "status_counts": by_status,
        "cache_results": by_cache,
        "n_expected_and_200": len(ok),
        "server_ms": _summarize_values(
            [s["server_ms"] for s in ok if s.get("server_ms") is not None]
        ),
        "client_ms": _summarize_values(
            [s["client_ms"] for s in ok if s.get("client_ms") is not None]
        ),
    }
sem = [s for s in samples if "served_matches_own_retrieval" in s]
summary["phases"]["semantic"]["served_differs_from_own_retrieval"] = (
    f"{sum(not s['served_matches_own_retrieval'] for s in sem)}/{len(sem)}"
)

(OUT / "latency_samples.json").write_text(json.dumps(samples, indent=1))
(OUT / "latency_summary.json").write_text(json.dumps(summary, indent=1))
print(json.dumps(summary["phases"], indent=1))
