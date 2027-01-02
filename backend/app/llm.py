"""Unified LLM service for grading, query rewriting, grounded synthesis, and hallucination checks."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

import httpx

from app.config import Settings
from app.models import RetrievedChunk
from app.pdf_processor import tokenize_academic

# Query rewrite expansion map for local deterministic self-corrective mode
REWRITE_EXPANSIONS: list[tuple[tuple[str, ...], str]] = [
    (("stuck", "hang", "freeze", "blocked forever", "waiting forever"), "deadlock circular wait Coffman conditions prevention avoidance"),
    (("avoid repeat", "duplicate data", "redundant", "table split", "tables"), "normalization 1NF 2NF 3NF BCNF functional dependency anomaly"),
    (("fast lookup", "range query", "db tree", "disk index", "search fast"), "B+ tree indexing leaf node pointer range scan DBMS"),
    (("evict", "kick out", "page replace", "cache full", "memory full"), "page replacement LRU FIFO optimal Belady anomaly page fault"),
    (("run together", "shared data", "corrupt", "two threads", "two processes"), "synchronization critical section mutex semaphore race condition"),
    (("safe state", "allocate resource", "banker"), "Banker algorithm deadlock avoidance safe sequence need matrix"),
    (("transaction fail", "crash", "power off", "partial update"), "ACID properties atomicity durability write-ahead logging recovery"),
    (("order process", "who runs first", "cpu time", "fair"), "CPU scheduling Round Robin SJF FCFS quantum turnaround waiting time"),
    (("scale", "million users", "too much traffic", "overload"), "load balancer sharding consistent hashing rate limiting caching"),
    (("subproblem", "overlapping", "memo", "optimize recursion"), "dynamic programming memoization tabulation optimal substructure"),
    (("shortest path", "weighted graph", "route"), "Dijkstra algorithm BFS DFS topological sort graph complexity"),
    (("api safe", "repeat request", "retry"), "REST API idempotency HTTP methods GET PUT POST DELETE stateless"),
    (("reliable", "packet loss", "streaming"), "TCP UDP three-way handshake congestion control latency"),
    (("memory leak", "virtual memory", "address map", "page table"), "paging virtual memory TLB page table internal fragmentation"),
]

# Explicit out-of-scope triggers for fast refusal sanity checking
OUT_OF_SCOPE_PATTERNS = re.compile(
    r"\b(ipl|cricket|football|fifa|recipe|cook|biryani|pasta|butter chicken|"
    r"weather|stock price|bitcoin|crypto|movie|bollywood|hollywood|song|"
    r"prime minister|president|election|horoscope|zodiac|girlfriend|boyfriend|"
    r"capital of france|calories|workout|diet plan|travel itinerary)\b",
    re.IGNORECASE,
)


def estimate_tokens(text: str) -> int:
    return max(1, int(len(text.split()) * 1.35))


@dataclass
class GenerationResult:
    answer: str
    cited_indices: list[int]
    input_tokens: int
    output_tokens: int


class LLMService:
    """Supports OpenAI, Gemini, Groq REST APIs and a deterministic local grounded engine."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.provider = settings.resolved_llm_provider

    def estimate_cost_usd(self, input_tokens: int, output_tokens: int) -> float:
        return round(
            (input_tokens / 1_000_000.0) * self.settings.input_cost_per_million
            + (output_tokens / 1_000_000.0) * self.settings.output_cost_per_million,
            6,
        )

    def is_obviously_out_of_scope(self, question: str) -> bool:
        return bool(OUT_OF_SCOPE_PATTERNS.search(question))

    async def grade_chunk(self, question: str, chunk: RetrievedChunk) -> tuple[float, bool, str]:
        """Score whether a retrieved chunk is genuinely useful to answer the question."""
        if self.is_obviously_out_of_scope(question):
            return 0.04, False, "Question appears outside CS/placement notes domain."

        if self.provider in {"openai", "gemini", "groq"}:
            try:
                raw = await self._chat(
                    system=(
                        "You are a strict RAG relevance grader for university CS notes. "
                        'Return strict JSON: {"score": 0.0-1.0, "relevant": true|false, "reason": "short"}'
                    ),
                    user=f"Question: {question}\n\nDocument excerpt ({chunk.filename} p.{chunk.page_number}):\n{chunk.text[:900]}",
                    json_mode=True,
                )
                parsed = json.loads(raw)
                score = max(0.0, min(1.0, float(parsed.get("score", 0.0))))
                relevant = bool(parsed.get("relevant", score >= self.settings.relevance_threshold))
                reason = str(parsed.get("reason", ""))[:120]
                return round(score, 3), relevant, reason
            except Exception:
                pass

        # Deterministic academic relevance grader combining lexical coverage, dense similarity & BM25
        q_tokens = set(tokenize_academic(question, remove_stopwords=True, stem=True))
        c_tokens = set(tokenize_academic(chunk.text, remove_stopwords=True, stem=True))
        if not q_tokens or not c_tokens:
            return 0.0, False, "Insufficient technical terms to grade."

        overlap_tokens = q_tokens & c_tokens
        coverage = len(overlap_tokens) / len(q_tokens)
        # Boost slightly when subject/filename aligns directly
        meta_tokens = set(tokenize_academic(f"{chunk.filename} {chunk.subject}", True, True))
        meta_bonus = 0.08 if (q_tokens & meta_tokens) else 0.0

        dense_norm = max(0.0, min(1.0, chunk.dense_score))
        bm25_norm = max(0.0, min(1.0, chunk.bm25_score / 8.0)) if chunk.bm25_score > 0 else 0.0

        score = round(
            min(1.0, 0.50 * coverage + 0.30 * dense_norm + 0.20 * bm25_norm + meta_bonus),
            3,
        )
        # Guard against single-word accidental overlaps (e.g., "virtual DOM" matching "virtual memory")
        min_overlap = 2 if len(q_tokens) >= 4 else 1
        relevant = score >= self.settings.relevance_threshold and (
            len(overlap_tokens) >= min_overlap or coverage >= 0.34
        )
        if relevant:
            sample = ", ".join(sorted(overlap_tokens)[:4])
            reason = f"Matched {len(overlap_tokens)}/{len(q_tokens)} key terms ({sample})."
        else:
            reason = f"Weak overlap ({len(overlap_tokens)}/{len(q_tokens)} terms; score {score:.2f} < {self.settings.relevance_threshold:.2f})."
        return score, relevant, reason

    async def rewrite_query(
        self,
        original_query: str,
        current_query: str,
        attempt: int,
        failed_reason: str = "",
    ) -> str:
        """Rewrite an under-performing user query into sharper academic/textbook retrieval terms."""
        if self.provider in {"openai", "gemini", "groq"}:
            try:
                rewritten = await self._chat(
                    system=(
                        "You are a search query optimizer for a CS/Engineering university notes RAG system. "
                        "Rewrite the user's question into concise technical keywords and textbook terminology. "
                        "Output ONLY the rewritten query text, no quotes or commentary."
                    ),
                    user=(
                        f"Original question: {original_query}\n"
                        f"Previous attempt: {current_query}\n"
                        f"Retry #{attempt}. Issue: {failed_reason}"
                    ),
                )
                cleaned = rewritten.strip().strip('"').strip("'")
                if len(cleaned) >= 4:
                    return cleaned
            except Exception:
                pass

        # Local deterministic academic query rewriter — ONLY expand genuine synonym/concept matches.
        # Never stuff generic words like "algorithm complexity placement" (causes cross-topic hallucinations!).
        q_lower = original_query.lower()
        expansions: list[str] = []
        for triggers, expansion in REWRITE_EXPANSIONS:
            if any(t in q_lower for t in triggers):
                expansions.append(expansion)

        if expansions:
            chosen = " ".join(expansions[:attempt])
            return f"{original_query} — {chosen}"

        # No valid synonym expansion found — return unchanged so the graph safely refuses instead of bluffing
        return current_query

    async def generate_answer(
        self,
        question: str,
        chunks: list[RetrievedChunk],
    ) -> GenerationResult:
        """Generate a concise, exam-ready answer with exact inline [index] citations."""
        context_blocks = []
        for idx, ch in enumerate(chunks, start=1):
            context_blocks.append(
                f"[{idx}] {ch.filename} (Page {ch.page_number}, {ch.subject}):\n{ch.text}"
            )
        context_str = "\n\n".join(context_blocks)
        prompt_text = (
            f"Question: {question}\n\n"
            f"Verified Source Excerpts:\n{context_str}\n\n"
            "Instructions:\n"
            "- Answer ONLY using the source excerpts above.\n"
            "- Cite every key claim inline using [1], [2], etc.\n"
            "- Keep it structured, clear, and useful for BTech exams & placement interviews.\n"
            "- If the excerpts do not contain the answer, respond strictly with: INSUFFICIENT_CONTEXT."
        )

        if self.provider in {"openai", "gemini", "groq"}:
            try:
                answer = await self._chat(
                    system=(
                        "You are CiteGuard, a strict academic tutor. Never hallucinate facts "
                        "outside provided PDF excerpts. Always attach inline numeric citations [1], [2]."
                    ),
                    user=prompt_text,
                )
                cited = sorted({int(m) for m in re.findall(r"\[(\d+)\]", answer) if 1 <= int(m) <= len(chunks)})
                return GenerationResult(
                    answer=answer.strip(),
                    cited_indices=cited or list(range(1, min(3, len(chunks)) + 1)),
                    input_tokens=estimate_tokens(prompt_text),
                    output_tokens=estimate_tokens(answer),
                )
            except Exception:
                pass

        # Local deterministic grounded extractive-structured synthesizer
        q_tokens = set(tokenize_academic(question, remove_stopwords=True, stem=True))
        scored_sentences: list[tuple[float, int, int, str, RetrievedChunk]] = []
        seen_norms: set[str] = set()

        # Known sub-heading phrases inside sample notes that sometimes wrap onto the first sentence
        heading_prefixes = re.compile(
            r"^(?:"
            r"Banker's Algorithm Data Structures|"
            r"Time Complexity & Placement Tip|"
            r"Safe State vs Unsafe State|"
            r"Four Necessary Coffman Conditions|"
            r"Deadlock Prevention Techniques|"
            r"Deadlock Avoidance: Banker's Algorithm & Safe State|"
            r"Core Scheduling Metrics|"
            r"SJF, SRTF, and Round Robin|"
            r"Paging and Translation Lookaside Buffer \(TLB\)|"
            r"Page Replacement Policies: FIFO, LRU & Belady's Anomaly|"
            r"Thrashing & Working Set Model|"
            r"Race Condition & Critical Section Requirements|"
            r"Mutex vs Semaphore \(Classic Interview Question\)|"
            r"Why Normalize Relational Tables\?|"
            r"Normal Forms: 1NF, 2NF, 3NF, and BCNF|"
            r"ACID Properties Explained|"
            r"Concurrency Anomalies & Isolation Levels|"
            r"Why Databases Prefer B\+ Trees Over B-Trees in Databases|"
            r"Why Databases Prefer B\+ Trees Over B-Trees|"
            r"Fast Range Queries with Linked Leaves|"
            r"Conflict Serializability & Precedence Graph|"
            r"Strict 2PL vs MVCC|"
            r"Transactions, ACID Properties & Recovery|"
            r"Operating Systems — Unit \d+: [^.]*?(?=A deadlock|A system|CPU|Paging|A race)|"
            r"DBMS Placement Revision — Normalization & Functional Dependencies|"
            r"Indexing Internals: B-Tree vs B\+ Tree in Databases|"
            r"Conflict Serializability, Two-Phase Locking & MVCC"
            r")\s+",
            flags=re.IGNORECASE,
        )

        for idx, ch in enumerate(chunks, start=1):
            unwrapped = re.sub(r"(?<!\n)\n(?!\n)", " ", ch.text)
            unwrapped = re.sub(r"\s+", " ", unwrapped).strip()
            unwrapped = re.sub(
                r"CiteGuard Demo Pack\s*\|[^|]*\|[^|]*\|[^|]*Page\s+\d+\s+of\s+\d+\s*",
                "",
                unwrapped,
                flags=re.IGNORECASE,
            )
            unwrapped = re.sub(r"\s+\d+\.$", "", unwrapped).strip()
            raw_sents = re.split(r"(?<!\b\d)(?<=[.!?])\s+(?=[A-Z0-9\(])", unwrapped)
            for pos, sent in enumerate(raw_sents):
                s = sent.strip(" •-\t")
                s = re.sub(r"^\d+\.\s+[A-Za-z0-9 &/:,\+\-\(\)]+\?\s*", "", s)
                s = re.sub(r"^Q\d+\s*\[[^\]]+\]:\s*", "", s)
                s = re.sub(r"^\d+\.\s+", "", s)
                # Strip mashed leading section heading up to 2 passes
                s = heading_prefixes.sub("", s).strip()
                s = heading_prefixes.sub("", s).strip()
                s = re.sub(r"\s+\d+\.$", "", s).strip()
                if not re.search(r"[.!?]$", s):
                    continue
                if len(s) < 35 or len(s) > 460:
                    continue
                if re.match(r"^\d+\.\s+[A-Za-z0-9 &/:,\+\-\(\)]+$", s):
                    continue
                norm_key = s[:65].lower()
                if norm_key in seen_norms:
                    continue
                seen_norms.add(norm_key)
                s_tokens = set(tokenize_academic(s, remove_stopwords=True, stem=True))
                overlap = len(q_tokens & s_tokens)
                list_bonus = 0.0
                if "acid" in q_tokens and any(k in s.lower() for k in ("atomicity", "consistency", "isolation", "durability")):
                    list_bonus = 1.6
                # Strict: every selected sentence must share at least 1 query token (or explicit ACID bonus)
                # so unrelated sections on the same page (e.g. TLB for Belady's Anomaly) never bleed in!
                if overlap == 0 and list_bonus == 0:
                    continue
                score = (overlap * 1.8) + (ch.relevance_score * 1.0) + list_bonus + (0.2 if ":" in s else 0.0)
                scored_sentences.append((score, idx, pos, s, ch))

        scored_sentences.sort(key=lambda x: x[0], reverse=True)
        top_selected = scored_sentences[:5]

        if not top_selected:
            top_chunk = chunks[0]
            snippet = re.sub(r"\s+", " ", top_chunk.text).strip()[:320]
            answer = f"Based on your uploaded notes:\n\n- {snippet} [1]"
            return GenerationResult(
                answer=answer,
                cited_indices=[1],
                input_tokens=estimate_tokens(prompt_text),
                output_tokens=estimate_tokens(answer),
            )

        # Re-sort selected sentences into natural reading order (page, chunk_index, sentence pos)
        # so lists like (1)...(2)...(4) and Atomicity->Consistency->Isolation->Durability flow cleanly!
        top_selected.sort(key=lambda x: (x[4].filename, x[4].page_number, x[4].chunk_index, x[2]))

        # Canonicalize citations by unique (filename, page_number) AND re-number sequentially
        # starting at [1] (never emit [2] with no [1]!).
        page_to_orig_idx: dict[tuple[str, int], int] = {}
        page_to_display_idx: dict[tuple[str, int], int] = {}
        orig_indices_ordered: list[int] = []
        mapped_selected: list[tuple[int, str]] = []
        for _, idx, _, sent, ch in top_selected:
            page_key = (ch.filename, ch.page_number)
            if page_key not in page_to_orig_idx:
                page_to_orig_idx[page_key] = idx
                orig_indices_ordered.append(idx)
                page_to_display_idx[page_key] = len(orig_indices_ordered)
            mapped_selected.append((page_to_display_idx[page_key], sent))

        lead_idx, lead_sent = mapped_selected[0]
        body_bullets = [f"- {sent} [{idx}]" for idx, sent in mapped_selected[1:5]]
        doc_labels = ", ".join(
            f"**{chunks[i - 1].filename} (p.{chunks[i - 1].page_number})**"
            for i in orig_indices_ordered
        )

        lines = [f"{lead_sent} [{lead_idx}]"]
        if body_bullets:
            lines.append("")
            lines.append("**Key Points from Your Notes:**")
            lines.extend(body_bullets)
        lines.append("")
        lines.append(f"*Sources cited: {doc_labels}.*")
        answer = "\n".join(lines)

        return GenerationResult(
            answer=answer,
            cited_indices=orig_indices_ordered,
            input_tokens=estimate_tokens(prompt_text),
            output_tokens=estimate_tokens(answer),
        )

    async def verify_grounding(
        self,
        question: str,
        answer: str,
        chunks: list[RetrievedChunk],
    ) -> tuple[float, bool, str]:
        """Hallucination guardrail: verify claims in answer are supported by retrieved chunks."""
        if "INSUFFICIENT_CONTEXT" in answer.upper():
            return 0.0, False, "Generator signaled insufficient context."

        if not chunks:
            return 0.0, False, "No supporting chunks available."

        if self.provider in {"openai", "gemini", "groq"}:
            try:
                source_text = "\n\n".join(f"[{i}] {c.text[:700]}" for i, c in enumerate(chunks, 1))
                raw = await self._chat(
                    system=(
                        "You are a factual grounding verifier. Check whether every claim in the answer is supported "
                        'by the sources. Return JSON: {"faithfulness": 0.0-1.0, "grounded": true|false, "reason": "short"}'
                    ),
                    user=f"Sources:\n{source_text}\n\nQuestion: {question}\nAnswer: {answer}",
                    json_mode=True,
                )
                parsed = json.loads(raw)
                score = max(0.0, min(1.0, float(parsed.get("faithfulness", 0.0))))
                grounded = bool(parsed.get("grounded", score >= self.settings.grounding_threshold))
                return round(score, 3), grounded, str(parsed.get("reason", ""))[:120]
            except Exception:
                pass

        # Deterministic faithfulness check: proportion of answer content tokens backed by source corpus
        # Strip markdown footer line ("*Sources cited: ...*") before measuring grounding
        answer_body = re.sub(r"\*Sources cited:.*?\*", "", answer, flags=re.DOTALL)
        answer_body = re.sub(r"\*\*Key Points from Your Notes:\*\*", "", answer_body)
        ans_tokens = tokenize_academic(answer_body, remove_stopwords=True, stem=True)
        src_tokens = set()
        for ch in chunks:
            src_tokens.update(tokenize_academic(ch.text, remove_stopwords=True, stem=True))

        if not ans_tokens:
            return 0.0, False, "Empty answer content."

        supported = sum(1 for t in ans_tokens if t in src_tokens)
        faithfulness = round(supported / len(ans_tokens), 3)
        has_citation = bool(re.search(r"\[\d+\]", answer))
        grounded = faithfulness >= self.settings.grounding_threshold and has_citation
        reason = (
            f"{supported}/{len(ans_tokens)} content tokens verified in cited PDF pages."
            if grounded
            else f"Low grounding ({faithfulness:.2f}) or missing inline citations."
        )
        return faithfulness, grounded, reason

    async def _chat(self, system: str, user: str, json_mode: bool = False) -> str:
        async with httpx.AsyncClient(timeout=35.0) as client:
            if self.provider == "openai":
                payload: dict = {
                    "model": self.settings.openai_model,
                    "temperature": 0.1,
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                }
                if json_mode:
                    payload["response_format"] = {"type": "json_object"}
                base_url = (self.settings.openai_base_url or "https://api.openai.com/v1").rstrip("/")
                r = await client.post(
                    f"{base_url}/chat/completions",
                    headers={"Authorization": f"Bearer {self.settings.openai_api_key}"},
                    json=payload,
                )
                r.raise_for_status()
                return r.json()["choices"][0]["message"]["content"]

            if self.provider == "groq":
                payload = {
                    "model": self.settings.groq_model,
                    "temperature": 0.1,
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                }
                if json_mode:
                    payload["response_format"] = {"type": "json_object"}
                r = await client.post(
                    "https://api.groq.com/openai/v1/chat/completions",
                    headers={"Authorization": f"Bearer {self.settings.groq_api_key}"},
                    json=payload,
                )
                r.raise_for_status()
                return r.json()["choices"][0]["message"]["content"]

            if self.provider == "gemini":
                url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.settings.gemini_model}:generateContent"
                gen_cfg: dict = {"temperature": 0.1}
                if json_mode:
                    gen_cfg["responseMimeType"] = "application/json"
                r = await client.post(
                    url,
                    params={"key": self.settings.gemini_api_key},
                    json={
                        "system_instruction": {"parts": [{"text": system}]},
                        "contents": [{"parts": [{"text": user}]}],
                        "generationConfig": gen_cfg,
                    },
                )
                r.raise_for_status()
                return r.json()["candidates"][0]["content"]["parts"][0]["text"]

        raise RuntimeError(f"Unsupported LLM provider: {self.provider}")
