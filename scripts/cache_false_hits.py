"""Measure the semantic cache's false-hit rate against retrieval and relevance labels.

For every query in the bank, assume all other (cacheable) queries are already
cached. The L2 layer would serve the nearest cached neighbor if its cosine
similarity >= threshold. Each threshold is scored two ways:

  agreement -- does the served top-k differ from the incoming query's own
               retrieval (what the uncached pipeline would have returned)?
  relevance -- against the incoming query's ESCI labels, is the served top-k
               less likely to contain a relevant product than its own top-k?
               Paired comparison: McNemar exact test, 95% CI on the
               difference, and the smallest drop detectable at 80% power.

Product-level scoring can't see that a cached explanation was written for the
other query's wording, so real harm is at least what this reports.

No LLM calls: retrieval only (embedder + Qdrant), mirroring /recommend defaults.

Usage: python scripts/cache_false_hits.py <out_dir>
"""

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from sage.adapters.embeddings import get_embedder
from sage.adapters.vector_store import get_client
from sage.api.routes._models import DEFAULT_MIN_RATING
from sage.config import CACHE_SIMILARITY_THRESHOLD
from sage.core import AggregationMethod
from sage.services.query_policy import evaluate_query_policy
from sage.services.retrieval import get_candidates
from sage.utils import normalize_text, normalize_vectors, sanitize_query

OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)
K = 3
THRESHOLDS = sorted(
    {0.85, 0.88, 0.90, 0.92, 0.94, 0.96, 0.98, CACHE_SIMILARITY_THRESHOLD}
)
Z_95, Z_POWER_80 = 1.96, 0.84

seen: set[str] = set()
queries: list[str] = []
labels: list[dict[str, float]] = []
for line in open("data/query_bank/query_bank.jsonl"):
    r = json.loads(line)
    if not r.get("active", True):
        continue
    q = sanitize_query(r["text"])
    key = normalize_text(q)
    if key in seen or evaluate_query_policy(q).terminal:
        continue
    seen.add(key)
    queries.append(q)
    labels.append(r.get("relevant_items") or {})
print(f"{len(queries)} distinct non-policy queries")

embedder = get_embedder()
client = get_client()
emb = embedder.embed_queries(queries)


def _retrieve(i: int) -> list[str]:
    prods = get_candidates(
        query=queries[i],
        k=K,
        min_rating=DEFAULT_MIN_RATING,
        aggregation=AggregationMethod.MAX,
        client=client,
        embedder=embedder,
        query_embedding=emb[i],
    )
    return [p.product_id for p in prods]


def retrieve(i: int) -> list[str]:
    for attempt in range(4):
        try:
            return _retrieve(i)
        except Exception:
            time.sleep(2**attempt)
    return _retrieve(i)


retr_path = OUT / "retrieval_k3.json"
if retr_path.exists():
    top = json.loads(retr_path.read_text())
else:
    t0 = time.time()
    with ThreadPoolExecutor(4) as pool:
        top = list(pool.map(retrieve, range(len(queries))))
    print(f"retrieved in {time.time() - t0:.1f}s")
    retr_path.write_text(json.dumps(top))

# Agreement labels only mean something if retrieval is deterministic.
recheck_ids = list(range(0, len(queries), len(queries) // 50))
stable = sum(retrieve(i) == top[i] for i in recheck_ids)
print(f"retrieval determinism: {stable}/{len(recheck_ids)} identical on re-run")

# Only non-empty results get cached by the route.
cacheable = np.array([bool(t) for t in top])
normed = normalize_vectors(emb).astype(np.float32)
sims = normed @ normed.T
np.fill_diagonal(sims, -1.0)
sims[:, ~cacheable] = -1.0
nn = sims.argmax(axis=1)
nn_sim = sims[np.arange(len(queries)), nn]

same_set = np.array([set(top[i]) == set(top[j]) for i, j in enumerate(nn)])
same_top1 = np.array(
    [bool(top[i]) and bool(top[j]) and top[i][0] == top[j][0] for i, j in enumerate(nn)]
)
any_overlap = np.array([bool(set(top[i]) & set(top[j])) for i, j in enumerate(nn)])
has_labels = np.array([bool(lab) for lab in labels])
own_rel = np.array([any(p in labels[i] for p in top[i]) for i in range(len(queries))])
served_rel = np.array([any(p in labels[i] for p in top[j]) for i, j in enumerate(nn)])


def relevance_row(mask: np.ndarray) -> dict:
    n = int(mask.sum())
    own, served = own_rel[mask], served_rel[mask]
    lost = int((own & ~served).sum())
    gained = int((~own & served).sum())
    p_lost, p_gained = lost / n, gained / n
    diff = p_gained - p_lost
    se = np.sqrt((p_lost + p_gained - diff**2) / n)
    return {
        "n_labeled_hits": n,
        "own_top3_relevant_rate": round(float(own.mean()), 4),
        "served_top3_relevant_rate": round(float(served.mean()), 4),
        "lost_relevant": lost,
        "gained_relevant": gained,
        "diff_served_minus_own": round(diff, 4),
        "diff_ci95": [round(diff - Z_95 * se, 4), round(diff + Z_95 * se, 4)],
        "mcnemar_exact_p": float(binomtest(lost, lost + gained, 0.5).pvalue)
        if lost + gained
        else None,
        "min_detectable_drop_80pct_power": round(
            (Z_95 + Z_POWER_80) * float(np.sqrt((p_lost + p_gained) / n)), 4
        ),
    }


summary = {
    "n_incoming": int(cacheable.sum()),
    "k": K,
    "min_rating": DEFAULT_MIN_RATING,
    "configured_threshold": CACHE_SIMILARITY_THRESHOLD,
    "determinism": f"{stable}/{len(recheck_ids)}",
    "thresholds": [],
}
for t in THRESHOLDS:
    hit = cacheable & (nn_sim >= t)
    n = int(hit.sum())
    row = {
        "threshold": t,
        "hits": n,
        "hit_rate": round(n / int(cacheable.sum()), 4),
        "served_set_differs": round(float((~same_set[hit]).mean()), 4),
        "served_top1_differs": round(float((~same_top1[hit]).mean()), 4),
        "served_no_overlap": round(float((~any_overlap[hit]).mean()), 4),
        "relevance": relevance_row(hit & has_labels),
    }
    summary["thresholds"].append(row)
    print(json.dumps(row))

pairs = [
    {
        "incoming": queries[i],
        "served": queries[nn[i]],
        "sim": round(float(nn_sim[i]), 4),
        "incoming_top3": top[i],
        "served_top3": top[nn[i]],
        "same_set": bool(same_set[i]),
        "own_relevant": bool(own_rel[i]),
        "served_relevant": bool(served_rel[i]),
    }
    for i in np.where(cacheable & (nn_sim >= min(THRESHOLDS)))[0]
]
(OUT / "pairs.json").write_text(json.dumps(pairs, indent=1))
(OUT / "summary.json").write_text(json.dumps(summary, indent=1))
(OUT / "queries.json").write_text(json.dumps(queries))
np.save(OUT / "query_embeddings.npy", emb)
