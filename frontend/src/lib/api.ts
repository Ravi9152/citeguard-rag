export type RetrievalMode = "hybrid" | "vector" | "bm25";
export type DocType = "notes" | "pyq" | "syllabus" | "other";

export interface DocumentInfo {
  doc_id: string;
  filename: string;
  subject: string;
  doc_type: DocType;
  page_count: number;
  chunk_count: number;
  file_size_bytes: number;
  uploaded_at: string;
  is_sample: boolean;
}

export interface RetrievedChunk {
  chunk_id: string;
  doc_id: string;
  filename: string;
  subject: string;
  doc_type: DocType;
  page_number: number;
  chunk_index: number;
  text: string;
  dense_score: number;
  bm25_score: number;
  rrf_score: number;
  dense_rank: number | null;
  bm25_rank: number | null;
  relevance_score: number;
  is_relevant: boolean;
  grader_reason: string;
}

export interface Citation {
  index: number;
  chunk_id: string;
  doc_id: string;
  filename: string;
  subject: string;
  page_number: number;
  excerpt: string;
  full_text: string;
  relevance_score: number;
  rrf_score: number;
  dense_score: number;
  bm25_score: number;
}

export interface TraceStep {
  node: string;
  label: string;
  status: "ok" | "hit" | "miss" | "rewrite" | "refused" | "skipped" | "error";
  duration_ms: number;
  summary: string;
  details: Record<string, unknown>;
}

export interface QueryResponse {
  query_id: string;
  question: string;
  final_query: string;
  answer: string;
  refused: boolean;
  refusal_reason?: string | null;
  citations: Citation[];
  retrieved_chunks: RetrievedChunk[];
  trace: TraceStep[];
  rewritten_queries: string[];
  retry_count: number;
  cache_hit: boolean;
  cache_similarity?: number | null;
  matched_cached_query?: string | null;
  grounding_score: number;
  retrieval_mode: RetrievalMode;
  latency_ms: number;
  baseline_latency_saved_ms: number;
  input_tokens: number;
  output_tokens: number;
  tokens_saved: number;
  estimated_cost_usd: number;
  cost_saved_usd: number;
  llm_provider: string;
  embedding_provider: string;
}

export interface CacheMetrics {
  hits: number;
  misses: number;
  hit_rate_pct: number;
  cached_entries: number;
  similarity_threshold: number;
  avg_hit_latency_ms: number;
  avg_miss_latency_ms: number;
  total_latency_saved_ms: number;
  total_tokens_saved: number;
  total_cost_saved_usd: number;
  backend: string;
}

export interface SystemMetrics {
  total_documents: number;
  total_pages: number;
  total_chunks: number;
  total_queries: number;
  refusal_count: number;
  refusal_rate_pct: number;
  rewrite_count: number;
  rewrite_rate_pct: number;
  avg_grounding_score: number;
  corpus_version: number;
  llm_provider: string;
  embedding_provider: string;
  vector_backend: string;
  cache: CacheMetrics;
}

export interface HealthResponse {
  status: string;
  service: string;
  version: string;
  llm_provider: string;
  embedding_provider: string;
  vector_backend: string;
  cache_backend: string;
  documents_indexed: number;
  chunks_indexed: number;
  demo_locked?: boolean;
}

export interface EvalConfigResult {
  name: string;
  retrieval_mode: string;
  self_correction: boolean;
  guardrail_enabled: boolean;
  metrics: {
    faithfulness: number;
    answer_relevancy: number;
    context_precision: number;
    context_recall: number;
    citation_accuracy: number;
    refusal_accuracy: number;
    false_refusal_rate: number;
    rewrite_trigger_rate: number;
    avg_latency_ms: number;
    p95_latency_ms: number;
  };
}

export interface EvalResultsPayload {
  available: boolean;
  message?: string;
  generated_at?: string;
  dataset_size?: number;
  in_scope_queries?: number;
  out_of_scope_queries?: number;
  methodology?: string;
  configurations?: EvalConfigResult[];
  semantic_cache_benchmark?: {
    paraphrase_pairs_tested: number;
    cache_hits: number;
    hit_rate_pct: number;
    avg_miss_latency_ms: number;
    avg_hit_latency_ms: number;
    latency_speedup_x: number;
    tokens_saved: number;
  };
}

export interface PageDetail {
  doc_id: string;
  filename: string;
  subject: string;
  page_number: number;
  page_count: number;
  full_text: string;
}

export function resolveApiBase(): string {
  const configured = process.env.NEXT_PUBLIC_API_URL?.replace(/\/$/, "");
  if (configured) return configured;
  if (typeof window !== "undefined") {
    return `${window.location.protocol}//${window.location.hostname}:8000`;
  }
  return "http://127.0.0.1:8000";
}

export const API_BASE = resolveApiBase();

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${resolveApiBase()}${path}`, init);
  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const body = await res.json();
      if (body?.detail) detail = body.detail;
    } catch {
      // ignore non-json error bodies
    }
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

export const api = {
  health: () => request<HealthResponse>("/health"),
  listDocuments: () => request<DocumentInfo[]>("/api/documents"),
  uploadDocument: (file: File, subject: string, docType: DocType) => {
    const form = new FormData();
    form.append("file", file);
    form.append("subject", subject);
    form.append("doc_type", docType);
    return request<DocumentInfo>("/api/documents/upload", {
      method: "POST",
      body: form,
    });
  },
  deleteDocument: (docId: string) =>
    request<{ deleted: string }>(`/api/documents/${docId}`, { method: "DELETE" }),
  getPageDetail: (docId: string, pageNumber: number) =>
    request<PageDetail>(`/api/documents/${docId}/page/${pageNumber}`),
  query: (payload: {
    question: string;
    subject_filter?: string | null;
    retrieval_mode: RetrievalMode;
    use_cache: boolean;
    use_self_correction: boolean;
  }) =>
    request<QueryResponse>("/api/query", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  metrics: () => request<SystemMetrics>("/api/metrics"),
  clearCache: () => request<{ cleared: boolean }>("/api/cache/clear", { method: "POST" }),
  evalResults: () => request<EvalResultsPayload>("/api/eval/results"),
  documentFileUrl: (docId: string) => `${resolveApiBase()}/api/documents/${docId}/file`,
};
