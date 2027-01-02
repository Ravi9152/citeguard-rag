"""Pluggable embedding provider supporting OpenAI, Gemini, FastEmbed, and deterministic local vectors."""

from __future__ import annotations

import hashlib
import math
from typing import Sequence

import httpx
import numpy as np

from app.config import Settings
from app.pdf_processor import tokenize_academic

# Lightweight CS synonym groups so local dense embeddings capture academic paraphrases
# even without an external embedding API key.
CONCEPT_CLUSTERS: dict[str, tuple[str, ...]] = {
    "deadlock": ("deadlock", "stuck", "circular", "hold", "wait", "coffman", "starvation", "hang"),
    "prevention": ("prevent", "prevention", "avoid", "avoidance", "banker", "safe", "eliminate", "stop"),
    "scheduling": ("schedule", "scheduling", "cpu", "round", "robin", "sjf", "fcfs", "preempt", "turnaround", "quantum"),
    "paging": ("page", "paging", "virtual", "memory", "tlb", "frame", "fault", "thrash", "mmu"),
    "cache_evict": ("lru", "fifo", "evict", "eviction", "replace", "replacement", "belady", "cache"),
    "sync": ("mutex", "semaphore", "lock", "critical", "section", "race", "monitor", "synchroniz"),
    "norm": ("normal", "normalization", "1nf", "2nf", "3nf", "bcnf", "redundancy", "anomaly", "dependenc"),
    "acid": ("acid", "atomicity", "consistency", "isolation", "durability", "transaction", "rollback", "commit"),
    "index": ("index", "indexing", "bplus", "bplus_tree", "btree", "leaf", "pointer", "range", "scan", "lookup"),
    "dbms_word": ("database", "databases", "dbms", "db", "sql", "relational", "prefer", "better"),
    "serial": ("serializ", "conflict", "schedule", "2pl", "locking", "mvcc", "dirty", "phantom"),
    "complexity": ("complexity", "big", "notation", "time", "space", "amortiz", "log", "linear", "quadratic"),
    "dp": ("dynamic", "programming", "dp", "memoiz", "tabulat", "subproblem", "knapsack", "lcs", "lis"),
    "graph": ("graph", "bfs", "dfs", "dijkstra", "shortest", "path", "topological", "cycle", "mst", "kruskal"),
    "sysdesign": ("load", "balancer", "sharding", "replica", "consistent", "hashing", "rate", "limit", "cap", "theorem"),
    "http": ("rest", "http", "idempotent", "stateless", "tcp", "udp", "handshake", "dns", "tls", "websocket"),
}


def _hash_bucket(token: str, dim: int, salt: str = "") -> tuple[int, float]:
    digest = hashlib.blake2b(f"{salt}:{token}".encode("utf-8"), digest_size=8).digest()
    val = int.from_bytes(digest, "little")
    idx = val % dim
    sign = 1.0 if ((val >> 32) & 1) == 0 else -1.0
    return idx, sign


class LocalSemanticEmbedder:
    """Fast 384-dim L2-normalized dense embedder using signed hashing + n-grams + CS concept anchors."""

    dim: int = 384

    def embed_one(self, text: str) -> list[float]:
        vec = np.zeros(self.dim, dtype=np.float32)
        tokens = tokenize_academic(text, remove_stopwords=True, stem=True)
        if not tokens:
            return vec.tolist()

        # Unigrams (strong weight)
        freq: dict[str, int] = {}
        for t in tokens:
            freq[t] = freq.get(t, 0) + 1

        for tok, count in freq.items():
            tf = 1.0 + math.log(count)
            idx, sign = _hash_bucket(tok, self.dim, "uni")
            vec[idx] += sign * (1.8 * tf)

            # Character 3-grams & 4-grams for typo/morphology tolerance
            padded = f"<{tok}>"
            if len(padded) >= 5:
                for i in range(len(padded) - 3):
                    gram = padded[i : i + 4]
                    gidx, gsign = _hash_bucket(gram, self.dim, "cg4")
                    vec[gidx] += gsign * (0.28 * tf)

        # Bigrams for multi-word CS phrases
        for i in range(len(tokens) - 1):
            bg = f"{tokens[i]}_{tokens[i + 1]}"
            idx, sign = _hash_bucket(bg, self.dim, "bi")
            vec[idx] += sign * 1.15

        # Academic concept anchor projections (boosts paraphrase recall in zero-key mode)
        token_set = set(tokens)
        for concept, keywords in CONCEPT_CLUSTERS.items():
            hits = sum(1 for kw in keywords if any(t.startswith(kw) or kw in t for t in token_set))
            if hits > 0:
                weight = min(2.4 + 0.55 * hits, 4.2)
                for slot in range(3):
                    cidx, csign = _hash_bucket(f"{concept}_{slot}", self.dim, "concept")
                    vec[cidx] += csign * weight

        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec /= norm
        return vec.tolist()

    def embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        return [self.embed_one(t) for t in texts]


class EmbeddingService:
    """Unified async embedding service with automatic fallback to LocalSemanticEmbedder."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.provider = settings.resolved_embedding_provider
        self._local = LocalSemanticEmbedder()
        self._fastembed_model = None

        if self.provider == "openai":
            self.dim = 1536
        elif self.provider == "gemini":
            self.dim = 768
        elif self.provider == "fastembed":
            try:
                from fastembed import TextEmbedding  # type: ignore

                self._fastembed_model = TextEmbedding(model_name="BAAI/bge-small-en-v1.5")
                self.dim = 384
            except Exception:
                self.provider = "local"
                self.dim = self._local.dim
        else:
            self.provider = "local"
            self.dim = self._local.dim

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        if self.provider == "openai" and self.settings.openai_api_key:
            return await self._embed_openai(texts)
        if self.provider == "gemini" and self.settings.gemini_api_key:
            return await self._embed_gemini(texts)
        if self.provider == "fastembed" and self._fastembed_model is not None:
            return [vec.tolist() for vec in self._fastembed_model.embed(texts)]
        return self._local.embed_batch(texts)

    async def embed_query(self, text: str) -> list[float]:
        res = await self.embed_texts([text])
        return res[0]

    async def _embed_openai(self, texts: list[str]) -> list[list[float]]:
        base_url = (self.settings.openai_base_url or "https://api.openai.com/v1").rstrip("/")
        async with httpx.AsyncClient(timeout=45.0) as client:
            resp = await client.post(
                f"{base_url}/embeddings",
                headers={"Authorization": f"Bearer {self.settings.openai_api_key}"},
                json={"model": self.settings.openai_embedding_model, "input": texts},
            )
            resp.raise_for_status()
            data = resp.json()["data"]
            data.sort(key=lambda x: x["index"])
            vectors = [item["embedding"] for item in data]
            if vectors and vectors[0]:
                self.dim = len(vectors[0])
            return vectors

    async def _embed_gemini(self, texts: list[str]) -> list[list[float]]:
        model = self.settings.gemini_embedding_model
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:batchEmbedContents"
        requests_payload = [
            {"model": f"models/{model}", "content": {"parts": [{"text": t}]}}
            for t in texts
        ]
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(
                url,
                params={"key": self.settings.gemini_api_key},
                json={"requests": requests_payload},
            )
            resp.raise_for_status()
            return [item["values"] for item in resp.json()["embeddings"]]


def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    a = np.asarray(vec_a, dtype=np.float32)
    b = np.asarray(vec_b, dtype=np.float32)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 1e-12:
        return 0.0
    return float(np.dot(a, b) / denom)
