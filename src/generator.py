import httpx
from opentelemetry import trace

from src.config import settings
from src.retrieval import RetrievedChunk, get_http_client
from src.telemetry import record_llm_metrics

tracer = trace.get_tracer(__name__)

SYSTEM_PROMPT = (
    "You are a strict enterprise RAG assistant. Answer the user's question using ONLY "
    "the provided Context blocks. Cite every claim inline using the exact bracketed document ID "
    "from the Context header (for example, [acme_sec_audit_q4] — never write literal '[source_doc_id]'). "
    "If the Context does not contain the answer, state: 'Insufficient authorized context.'"
)


async def generate_grounded_answer(
    *,
    query: str,
    chunks: list[RetrievedChunk],
    model: str,
    tenant_id: str,
) -> str:
    if not chunks:
        return "No authorized documents found matching your query."

    context_block = "\n\n".join(
        f"[{c.source_doc_id}] ({c.section_header or 'General'}):\n{c.content}"
        for c in chunks
    )

    with record_llm_metrics(
        tracer=tracer,
        span_name="llm.ollama_generate",
        model=model,
        tenant_id=tenant_id,
    ) as span:
        span.set_attribute("llm.context_chunks", len(chunks))

        client = get_http_client()
        resp = await client.post(
            f"{settings.ollama_base_url}/api/chat",
            json={
                "model": model,
                "stream": False,
                "think": False,
                "options": {"temperature": 0.1},
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": f"Context:\n{context_block}\n\nQuestion: {query}",
                    },
                ],
            },
            timeout=httpx.Timeout(connect=2.0, read=180.0, write=10.0, pool=2.0),
        )
        resp.raise_for_status()
        data = resp.json()

        answer = data.get("message", {}).get("content", "").strip()
        span.set_attribute("llm.token_count.prompt", int(data.get("prompt_eval_count", 0)))
        span.set_attribute("llm.token_count.completion", int(data.get("eval_count", 0)))
        return answer or "Insufficient authorized context."
