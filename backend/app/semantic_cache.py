"""Redis semantic cache with cosine-similarity lookup, TTL, corpus versioning, and telemetry."""

from __future__ import annotations

import json
import logging
import time
import uuid
from dataclasses import dataclass
from typing import Any

import redis

from app.config import Settings
from app.embeddings import cosine_similarity
from app.models import CacheMetrics

logger = logging.getLogger(__name__)

CACHE_PREFIX = "citeguard:semcache:item:"
STATS_KEY = "citeguard:semcache:stats"
CORPUS_VER_KEY = "citeguard:corpus_version"


@dataclass
class CacheLookupResult:
    hit: bool
    similarity: float = 0.0
    matched_query: str | None = None
    response_payload: dict[str, Any] | None = None


class SemanticCache:
    """Stores query embeddings + grounded responses in Redis (with in-memory fallback)."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.threshold = settings.cache_similarity_threshold
        self.ttl = settings.cache_ttl_seconds
        self.backend_label = "memory"
        self._redis: redis.Redis | None = self._connect_redis()

        # Fallback storage when Redis is disabled/unreachable
        self._mem_entries: dict[str, tuple[float, dict[str, Any]]] = {}
        self._mem_corpus_version: int = 1
        self._mem_stats: dict[str, float] = {
            "hits": 0,
            "misses": 0,
            "hit_latency_sum": 0.0,
            "miss_latency_sum": 0.0,
            "total_latency_saved_ms": 0.0,
            "total_tokens_saved": 0,
            "total_cost_saved_usd": 0.0,
        }

    def _connect_redis(self) -> redis.Redis | None:
        url = (self.settings.redis_url or "").strip()
        if not url or url.lower() in {"memory", ":memory:"}:
            return None
        try:
            client = redis.Redis.from_url(url, decode_responses=True, socket_connect_timeout=3)
            client.ping()
            self.backend_label = "redis"
            return client
        except Exception as exc:
            logger.warning("Redis at %s unreachable (%s); using in-memory semantic cache.", url, exc)
            return None

    def get_corpus_version(self) -> int:
        if self._redis is not None:
            try:
                val = self._redis.get(CORPUS_VER_KEY)
                if val is None:
                    self._redis.set(CORPUS_VER_KEY, 1)
                    return 1
                return int(val)
            except Exception:
                pass
        return self._mem_corpus_version

    def invalidate_corpus(self) -> int:
        """Bump corpus version and flush stale cached answers after doc upload/delete."""
        if self._redis is not None:
            try:
                new_ver = int(self._redis.incr(CORPUS_VER_KEY))
                keys = list(self._redis.scan_iter(f"{CACHE_PREFIX}*"))
                if keys:
                    self._redis.delete(*keys)
                return new_ver
            except Exception:
                pass
        self._mem_corpus_version += 1
        self._mem_entries.clear()
        return self._mem_corpus_version

    def clear_entries(self) -> None:
        if self._redis is not None:
            try:
                keys = list(self._redis.scan_iter(f"{CACHE_PREFIX}*"))
                if keys:
                    self._redis.delete(*keys)
                return
            except Exception:
                pass
        self._mem_entries.clear()

    def _iter_entries(self) -> list[dict[str, Any]]:
        now = time.time()
        if self._redis is not None:
            try:
                entries: list[dict[str, Any]] = []
                for key in self._redis.scan_iter(f"{CACHE_PREFIX}*"):
                    raw = self._redis.get(key)
                    if raw:
                        entries.append(json.loads(raw))
                return entries
            except Exception:
                pass

        alive: list[dict[str, Any]] = []
        expired_keys: list[str] = []
        for key, (expires_at, data) in self._mem_entries.items():
            if expires_at <= now:
                expired_keys.append(key)
            else:
                alive.append(data)
        for key in expired_keys:
            self._mem_entries.pop(key, None)
        return alive

    def lookup(
        self,
        query: str,
        query_embedding: list[float],
        subject_filter: str | None = None,
        doc_ids: list[str] | None = None,
        retrieval_mode: str = "hybrid",
    ) -> CacheLookupResult:
        if not self.settings.cache_enabled:
            return CacheLookupResult(hit=False)

        corpus_ver = self.get_corpus_version()
        norm_subject = (subject_filter or "all").lower()
        norm_docs = sorted(doc_ids or [])
        norm_query = " ".join(query.lower().strip().split())

        best_sim = 0.0
        best_entry: dict[str, Any] | None = None

        for entry in self._iter_entries():
            if entry.get("corpus_version") != corpus_ver:
                continue
            if entry.get("subject_filter") != norm_subject:
                continue
            if entry.get("doc_ids") != norm_docs:
                continue
            if entry.get("retrieval_mode") != retrieval_mode:
                continue

            if entry.get("normalized_query") == norm_query:
                return CacheLookupResult(
                    hit=True,
                    similarity=1.0,
                    matched_query=entry["query"],
                    response_payload=entry["response"],
                )

            sim = cosine_similarity(query_embedding, entry["embedding"])
            if sim > best_sim:
                best_sim = sim
                best_entry = entry

        if best_entry is not None and best_sim >= self.threshold:
            return CacheLookupResult(
                hit=True,
                similarity=round(best_sim, 4),
                matched_query=best_entry["query"],
                response_payload=best_entry["response"],
            )

        return CacheLookupResult(hit=False, similarity=round(best_sim, 4))

    def store(
        self,
        query: str,
        query_embedding: list[float],
        response_payload: dict[str, Any],
        subject_filter: str | None = None,
        doc_ids: list[str] | None = None,
        retrieval_mode: str = "hybrid",
    ) -> None:
        if not self.settings.cache_enabled:
            return

        key = f"{CACHE_PREFIX}{uuid.uuid4().hex[:16]}"
        record = {
            "query": query,
            "normalized_query": " ".join(query.lower().strip().split()),
            "embedding": query_embedding,
            "response": response_payload,
            "corpus_version": self.get_corpus_version(),
            "subject_filter": (subject_filter or "all").lower(),
            "doc_ids": sorted(doc_ids or []),
            "retrieval_mode": retrieval_mode,
            "created_at": time.time(),
        }
        if self._redis is not None:
            try:
                self._redis.setex(key, self.ttl, json.dumps(record))
                return
            except Exception:
                pass
        self._mem_entries[key] = (time.time() + self.ttl, record)

    def record_hit(
        self,
        latency_ms: float,
        latency_saved_ms: float,
        tokens_saved: int,
        cost_saved_usd: float,
    ) -> None:
        if self._redis is not None:
            try:
                pipe = self._redis.pipeline()
                pipe.hincrby(STATS_KEY, "hits", 1)
                pipe.hincrbyfloat(STATS_KEY, "hit_latency_sum", latency_ms)
                pipe.hincrbyfloat(STATS_KEY, "total_latency_saved_ms", latency_saved_ms)
                pipe.hincrby(STATS_KEY, "total_tokens_saved", tokens_saved)
                pipe.hincrbyfloat(STATS_KEY, "total_cost_saved_usd", cost_saved_usd)
                pipe.execute()
                return
            except Exception:
                pass
        self._mem_stats["hits"] += 1
        self._mem_stats["hit_latency_sum"] += latency_ms
        self._mem_stats["total_latency_saved_ms"] += latency_saved_ms
        self._mem_stats["total_tokens_saved"] += tokens_saved
        self._mem_stats["total_cost_saved_usd"] += cost_saved_usd

    def record_miss(self, latency_ms: float) -> None:
        if self._redis is not None:
            try:
                pipe = self._redis.pipeline()
                pipe.hincrby(STATS_KEY, "misses", 1)
                pipe.hincrbyfloat(STATS_KEY, "miss_latency_sum", latency_ms)
                pipe.execute()
                return
            except Exception:
                pass
        self._mem_stats["misses"] += 1
        self._mem_stats["miss_latency_sum"] += latency_ms

    def get_metrics(self) -> CacheMetrics:
        raw: dict[str, Any] = self._mem_stats
        if self._redis is not None:
            try:
                fetched = self._redis.hgetall(STATS_KEY)
                raw = {k: float(v) for k, v in fetched.items()} if fetched else {}
            except Exception:
                pass

        hits = int(raw.get("hits", 0))
        misses = int(raw.get("misses", 0))
        total = hits + misses
        hit_rate = round((hits / total) * 100.0, 1) if total > 0 else 0.0
        avg_hit = round(float(raw.get("hit_latency_sum", 0.0)) / hits, 2) if hits > 0 else 0.0
        avg_miss = round(float(raw.get("miss_latency_sum", 0.0)) / misses, 2) if misses > 0 else 0.0

        return CacheMetrics(
            hits=hits,
            misses=misses,
            hit_rate_pct=hit_rate,
            cached_entries=len(self._iter_entries()),
            similarity_threshold=self.threshold,
            avg_hit_latency_ms=avg_hit,
            avg_miss_latency_ms=avg_miss,
            total_latency_saved_ms=round(float(raw.get("total_latency_saved_ms", 0.0)), 1),
            total_tokens_saved=int(raw.get("total_tokens_saved", 0)),
            total_cost_saved_usd=round(float(raw.get("total_cost_saved_usd", 0.0)), 6),
            backend=self.backend_label,
        )
