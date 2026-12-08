import logging
import asyncio
import json
import math
import httpx
from opentelemetry import trace

from src.config import settings
from src.database import tenant_transaction
from src.schemas import RetrievedChunk

logger = logging.getLogger(__name__)
tracer = trace.get_tracer(__name__)

# Persistent async HTTP client to avoid TCP handshake overhead on host.docker.internal
_http_client: httpx.AsyncClient | None = None


def get_http_client() -> httpx.AsyncClient:
    global _http_client
    if _http_client is None:
        _http_client = httpx.AsyncClient(
            limits=httpx.Limits(max_connections=20, max_keepalive_connections=10),
            timeout=httpx.Timeout(connect=0.2, read=5.0, write=1.0, pool=0.5),
        )
    return _http_client


HYBRID_RRF_SQL = """
WITH dense_candidates AS (
    SELECT
        id,
        ROW_NUMBER() OVER (ORDER BY embedding <=> $1::vector ASC) AS dense_rank
    FROM document_chunks
    WHERE tenant_id = $3
      AND access_level <= $4
    ORDER BY embedding <=> $1::vector ASC
    LIMIT 40
),
sparse_candidates AS (
    SELECT
        id,
        ROW_NUMBER() OVER (
            ORDER BY ts_rank_cd(content_tsv, websearch_to_tsquery('english', $2)) DESC
        ) AS sparse_rank
    FROM document_chunks
    WHERE tenant_id = $3
      AND access_level <= $4
      AND content_tsv @@ websearch_to_tsquery('english', $2)
    ORDER BY ts_rank_cd(content_tsv, websearch_to_tsquery('english', $2)) DESC
    LIMIT 40
),
fused AS (
    SELECT
        COALESCE(d.id, s.id) AS id,
        (
            COALESCE(1.0 / (60 + d.dense_rank), 0.0) +
            COALESCE(1.0 / (60 + s.sparse_rank), 0.0)
        ) AS rrf_score
    FROM dense_candidates d
    FULL OUTER JOIN sparse_candidates s ON d.id = s.id
)
SELECT
    c.id::text,
    c.tenant_id,
    c.source_doc_id,
    c.access_level,
    c.section_header,
    c.content,
    c.metadata,
    f.rrf_score
FROM fused f
JOIN document_chunks c ON c.id = f.id
WHERE c.tenant_id = $3
  AND c.access_level <= $4
ORDER BY f.rrf_score DESC
LIMIT $5;
"""


async def embed_texts(texts: list[str], model: str | None = None) -> list[list[float]]:
    """
    Calls Ollama's batch /api/embed endpoint on the M4 host via host.docker.internal.
    Returns L2-normalized vectors.
    """
    client = get_http_client()
    target_model = model or settings.embedding_model
    response = await client.post(
        f"{settings.ollama_base_url}/api/embed",
        json={
            "model": target_model,
            "input": texts,
            "keep_alive": settings.ollama_keep_alive,
        },
    )
    response.raise_for_status()
    return response.json()["embeddings"]


async def embed_query(text: str) -> list[float]:
    vectors = await embed_texts([text], model=settings.embedding_model)
    return vectors[0]


def _cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a)) or 1.0
    norm_b = math.sqrt(sum(b * b for b in vec_b)) or 1.0
    return dot / (norm_a * norm_b)


async def _rerank_via_ollama(
    query: str,
    chunks: list[RetrievedChunk],
    top_k: int,
) -> list[RetrievedChunk]:
    """
    Uses qllama/bge-reranker-v2-m3:q8_0 hosted on M4 Metal via Ollama's /api/embed
    batch endpoint, blending dense reranker similarity with hybrid RRF score.
    """
    batch_inputs = [query] + [
        f"{c.section_header or ''}\n{c.content}" for c in chunks
    ]
    embeddings = await embed_texts(batch_inputs, model=settings.rerank_model)
    query_vec = embeddings[0]
    doc_vecs = embeddings[1:]

    for chunk, doc_vec in zip(chunks, doc_vecs):
        sim = _cosine_similarity(query_vec, doc_vec)
        # Blend normalized RRF + reranker cosine similarity
        chunk.rerank_score = round((0.7 * sim) + (0.3 * (chunk.rrf_score * 30.0)), 4)

    ranked = sorted(chunks, key=lambda c: c.rerank_score or 0.0, reverse=True)
    return ranked[:top_k]


async def _rerank_via_mps_service(
    query: str,
    chunks: list[RetrievedChunk],
    top_k: int,
) -> list[RetrievedChunk]:
    """
    Optional true cross-encoder logit path if running BAAI/bge-reranker-v2-m3
    natively on macOS MPS (SentenceTransformers CrossEncoder) on port 8001.
    """
    client = get_http_client()
    resp = await client.post(
        settings.mps_reranker_url,
        json={
            "query": query,
            "passages": [c.content for c in chunks],
            "top_k": top_k,
        },
    )
    resp.raise_for_status()
    scores: list[float] = resp.json()["scores"]
    for chunk, score in zip(chunks, scores):
        chunk.rerank_score = round(float(score), 4)
    ranked = sorted(chunks, key=lambda c: c.rerank_score or 0.0, reverse=True)
    return ranked[:top_k]


async def hybrid_retrieve(
    tenant_id: str,
    user_role: int,
    query: str,
    top_k: int = 5,
    candidate_pool: int = 20,
    query_embedding: list[float] | None = None,
) -> tuple[list[RetrievedChunk], bool]:
    """
    Executes dual-enforced multi-tenant RRF hybrid search and applies
    a 300ms timeout-bounded reranker on M4 Metal with graceful RRF fallback.
    """
    with tracer.start_as_current_span("retrieval.hybrid_rrf") as span:
        span.set_attribute("tenant.id", tenant_id)
        span.set_attribute("user.role", int(user_role))
        span.set_attribute("embedding.model", settings.embedding_model)

        if query_embedding is None:
            query_embedding = await embed_query(query)

        async with tenant_transaction(tenant_id=tenant_id, user_role=user_role) as conn:
            rows = await conn.fetch(
                HYBRID_RRF_SQL,
                query_embedding,
                query,
                tenant_id,
                int(user_role),
                candidate_pool,
            )

        candidates = [
            RetrievedChunk(
                id=row["id"],
                tenant_id=row["tenant_id"],
                source_doc_id=row["source_doc_id"],
                access_level=row["access_level"],
                section_header=row["section_header"],
                content=row["content"],
                metadata=json.loads(row["metadata"])
                if isinstance(row["metadata"], str)
                else dict(row["metadata"]),
                rrf_score=float(row["rrf_score"]),
            )
            for row in rows
        ]
        span.set_attribute("retrieval.rrf_candidate_count", len(candidates))

        if not candidates:
            return [], False

        fallback_triggered = False
        rerank_fn = (
            _rerank_via_mps_service
            if settings.reranker_provider == "mps_reranker"
            else _rerank_via_ollama
        )

        try:
            with tracer.start_as_current_span("retrieval.rerank") as r_span:
                r_span.set_attribute("rerank.model", settings.rerank_model)
                reranked = await asyncio.wait_for(
                    rerank_fn(query, candidates, top_k),
                    timeout=settings.rerank_timeout_ms / 1000.0,
                )
                reranked = [c for c in reranked if (c.rerank_score or 0.0) >= 0.1]
            return reranked, fallback_triggered
        except (TimeoutError, httpx.HTTPError) as exc:
            fallback_triggered = True
            logger.warning(
                "rerank fallback provider=%s timeout_ms=%s %s: %r",
                settings.reranker_provider,
                settings.rerank_timeout_ms,
                type(exc).__name__,
                exc,
            )
            span.set_attribute("retrieval.reranker_timeout_fallback", True)
            span.set_attribute("retrieval.reranker_fallback_reason", type(exc).__name__)
            return candidates[:top_k], fallback_triggered