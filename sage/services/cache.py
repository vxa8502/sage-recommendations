"""
Semantic query cache with exact-match (L1) and embedding-similarity (L2) layers.

Provides sub-millisecond cache hits for repeated queries and ~50ms hits for
semantically equivalent queries, avoiding redundant retrieval + LLM calls.

Architecture (cache sits BETWEEN user and vector DB):

    User Query
        │
        ▼
    ┌─────────────────┐
    │  L1: Exact Match │ ─── hit ──▶ Return cached response (<1ms)
    │  (query string)  │
    └────────┬────────┘
             │ miss
             ▼
    ┌─────────────────┐
    │ L2: Semantic    │ ─── hit ──▶ Return cached response (~50ms)
    │ (embedding sim) │
    └────────┬────────┘
             │ miss
             ▼
    ┌─────────────────┐
    │ Vector DB Query │
    │   (Qdrant)      │
    └────────┬────────┘
             │
             ▼
    ┌─────────────────┐
    │ LLM Explanation │
    │   (OpenAI)      │
    └────────┬────────┘
             │
             ▼
    Store in cache ──▶ Return response

TTL Policy (unified at 1 hour):
    We use a single 3600s TTL rather than separate L1/L2 TTLs because:
    1. Product reviews don't change frequently (static corpus)
    2. LLM explanations are deterministic given same evidence
    3. Simpler cache invalidation (one knob to tune)
    4. In production, we'd tie TTL to data refresh cadence

Similarity Threshold (0.96):
    Measured by scripts/cache_false_hits.py (4,779 bank queries, each served
    its nearest other query, scored against ESCI relevance labels):
    - 0.92: served results lose relevant top-3 hits vs. the query's own
      retrieval (16.7% -> 14.1%, McNemar p < 0.001)
    - 0.96: no detectable loss
    e5-small-v2 similarities are compressed (median random pair ~0.77), so
    thresholds that look strict still match queries with different intent,
    e.g. "logitech g303" ≈ "logitech g933".
    The threshold is configurable via CACHE_SIMILARITY_THRESHOLD env var.

Scope:
    Entries carry a scope (the request parameters that change the result).
    L2 only matches entries in the same scope, so a k=3 request never
    receives a cached k=10 response for the same query text.
"""

import copy
import threading
import time
from dataclasses import dataclass

import numpy as np

from sage.utils import normalize_text, normalize_vectors
from sage.config import (
    CACHE_MAX_ENTRIES,
    CACHE_SIMILARITY_THRESHOLD,
    CACHE_TTL_SECONDS,
    get_logger,
)

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Cache entry
# ---------------------------------------------------------------------------


@dataclass
class _CacheEntry:
    """Single cached result with metadata for eviction."""

    key: str
    embedding: np.ndarray
    result: dict
    created_at: float
    last_accessed: float
    hit_count: int = 0
    scope: str = ""


# ---------------------------------------------------------------------------
# Cache stats
# ---------------------------------------------------------------------------


@dataclass
class CacheStats:
    """Snapshot of cache performance metrics."""

    size: int = 0
    max_entries: int = 0
    exact_hits: int = 0
    semantic_hits: int = 0
    misses: int = 0
    evictions: int = 0
    ttl_seconds: float = 0.0
    similarity_threshold: float = 0.0
    avg_semantic_similarity: float = 0.0

    @property
    def total_lookups(self) -> int:
        return self.exact_hits + self.semantic_hits + self.misses

    @property
    def hit_rate(self) -> float:
        total = self.total_lookups
        if total == 0:
            return 0.0
        return (self.exact_hits + self.semantic_hits) / total


# ---------------------------------------------------------------------------
# Semantic cache
# ---------------------------------------------------------------------------


class SemanticCache:
    """Thread-safe in-memory cache with exact-match and semantic-similarity layers.

    Args:
        similarity_threshold: Minimum cosine similarity for a semantic cache hit (0.0-1.0).
        max_entries: Maximum cached entries before LRU eviction.
        ttl_seconds: Time-to-live in seconds. Entries older than this are evicted on access.
    """

    def __init__(
        self,
        similarity_threshold: float = CACHE_SIMILARITY_THRESHOLD,
        max_entries: int = CACHE_MAX_ENTRIES,
        ttl_seconds: float = CACHE_TTL_SECONDS,
    ):
        if max_entries < 1:
            raise ValueError(f"max_entries must be >= 1, got {max_entries}")
        self._threshold = similarity_threshold
        self._max_entries = max_entries
        self._ttl = ttl_seconds
        self._lock = threading.Lock()

        # L1: normalized query string -> _CacheEntry
        self._exact: dict[str, _CacheEntry] = {}
        # L2: ordered list for sequential scan (small n, fast enough)
        self._entries: list[_CacheEntry] = []

        # Counters
        self._exact_hits = 0
        self._semantic_hits = 0
        self._misses = 0
        self._evictions = 0
        self._semantic_similarity_sum = 0.0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get(
        self,
        query: str,
        query_embedding: np.ndarray | None = None,
        scope: str = "",
    ) -> tuple[dict | None, str]:
        """Look up a cached result.

        Args:
            query: The user query.
            query_embedding: Pre-computed embedding for semantic matching.
                If None, only exact match is attempted.
            scope: Semantic matches are restricted to entries with this scope.

        Returns:
            Tuple of (cached_result, hit_type) where hit_type is "exact",
            "semantic", or "miss".
        """
        key = normalize_text(query)
        now = time.monotonic()

        with self._lock:
            self._evict_expired(now)

            # L1: exact match
            entry = self._exact.get(key)
            if entry is not None:
                entry.last_accessed = now
                entry.hit_count += 1
                self._exact_hits += 1
                logger.info(
                    "Cache L1 HIT (exact): query=%r, hits=%d",
                    query[:50],
                    entry.hit_count,
                )
                return copy.deepcopy(entry.result), "exact"

            # L2: semantic similarity
            if query_embedding is not None and self._entries:
                best_entry, best_sim = self._find_semantic_match(query_embedding, scope)
                if best_entry is not None and best_sim >= self._threshold:
                    best_entry.last_accessed = now
                    best_entry.hit_count += 1
                    self._semantic_hits += 1
                    self._semantic_similarity_sum += best_sim
                    logger.info(
                        "Cache L2 HIT (semantic): query=%r, matched=%r, sim=%.3f",
                        query[:50],
                        best_entry.key[:50],
                        best_sim,
                    )
                    return copy.deepcopy(best_entry.result), "semantic"

            self._misses += 1
            logger.info(
                "Cache MISS: query=%r, cache_size=%d", query[:50], len(self._entries)
            )
            return None, "miss"

    def put(
        self,
        query: str,
        query_embedding: np.ndarray,
        result: dict,
        scope: str = "",
    ) -> None:
        """Store a result in the cache.

        Args:
            query: The user query.
            query_embedding: The query embedding vector.
            result: The serializable result to cache.
            scope: Scope the entry is matched within for semantic lookups.
        """
        key = normalize_text(query)
        now = time.monotonic()

        with self._lock:
            self._evict_expired(now)
            # Update existing entry if exact match exists
            if key in self._exact:
                existing = self._exact[key]
                existing.result = copy.deepcopy(result)
                existing.embedding = query_embedding
                existing.last_accessed = now
                existing.scope = scope
                return

            # Evict if at capacity (LRU)
            while len(self._entries) >= self._max_entries:
                self._evict_lru()

            entry = _CacheEntry(
                key=key,
                embedding=query_embedding,
                result=copy.deepcopy(result),
                created_at=now,
                last_accessed=now,
                scope=scope,
            )
            self._exact[key] = entry
            self._entries.append(entry)
            logger.info(
                "Cache PUT: query=%r, cache_size=%d/%d",
                query[:50],
                len(self._entries),
                self._max_entries,
            )

    def stats(self) -> CacheStats:
        """Return a snapshot of cache statistics."""
        with self._lock:
            avg_sim = (
                self._semantic_similarity_sum / self._semantic_hits
                if self._semantic_hits > 0
                else 0.0
            )
            return CacheStats(
                size=len(self._entries),
                max_entries=self._max_entries,
                exact_hits=self._exact_hits,
                semantic_hits=self._semantic_hits,
                misses=self._misses,
                evictions=self._evictions,
                ttl_seconds=self._ttl,
                similarity_threshold=self._threshold,
                avg_semantic_similarity=avg_sim,
            )

    def clear(self) -> None:
        """Remove all cached entries. Counters are preserved."""
        with self._lock:
            self._exact.clear()
            self._entries.clear()
            logger.info("Cache cleared")

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _find_semantic_match(
        self,
        query_embedding: np.ndarray,
        scope: str,
    ) -> tuple[_CacheEntry | None, float]:
        """Find the best semantic match among cached entries in the same scope.

        Must be called while holding self._lock.
        """
        candidates = [e for e in self._entries if e.scope == scope]
        if not candidates:
            return None, 0.0
        cached_embeddings = np.array([e.embedding for e in candidates])
        query_norm = normalize_vectors(query_embedding)
        cached_normed = normalize_vectors(cached_embeddings)
        similarities = cached_normed @ query_norm
        best_idx = int(np.argmax(similarities))
        return candidates[best_idx], float(similarities[best_idx])

    def _remove_entry(self, entry: _CacheEntry) -> None:
        """Remove an entry from both indexes. Must be called while holding self._lock.

        Note: Uses O(n) list.remove() which is acceptable for max_entries <= 1000.
        For larger caches, consider a heap or ordered dict structure.
        """
        self._exact.pop(entry.key, None)
        self._entries.remove(entry)
        self._evictions += 1

    def _evict_expired(self, now: float) -> None:
        """Remove entries older than TTL. Must be called while holding self._lock."""
        cutoff = now - self._ttl
        expired = [e for e in self._entries if e.created_at < cutoff]
        for entry in expired:
            self._remove_entry(entry)

    def _evict_lru(self) -> None:
        """Remove the least-recently-used entry. Must be called while holding self._lock."""
        if not self._entries:
            return
        self._remove_entry(min(self._entries, key=lambda e: e.last_accessed))
