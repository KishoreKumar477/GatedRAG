import hashlib
import json
import tempfile
import time
from pathlib import Path
from typing import Any

from docling.chunking import HybridChunker
from docling.document_converter import DocumentConverter
from opentelemetry import trace

from src.database import tenant_transaction
from src.retrieval import embed_texts

tracer = trace.get_tracer(__name__)

_converter: DocumentConverter | None = None
_chunker: HybridChunker | None = None


def _get_docling_pipeline() -> tuple[DocumentConverter, HybridChunker]:
    global _converter, _chunker
    if _converter is None:
        _converter = DocumentConverter()
    if _chunker is None:
        _chunker = HybridChunker(max_tokens=512, merge_peers=True)
    return _converter, _chunker


def _parse_and_chunk_sync(file_path: str) -> list[dict[str, Any]]:
    converter, chunker = _get_docling_pipeline()
    result = converter.convert(source=file_path)
    doc = result.document

    parsed_chunks: list[dict[str, Any]] = []
    for idx, chunk in enumerate(chunker.chunk(dl_doc=doc)):
        contextualized_text = chunker.contextualize(chunk=chunk).strip()
        if not contextualized_text:
            continue

        headings = getattr(chunk.meta, "headings", None) or []
        section_header = " > ".join(headings) if headings else "General"

        page_numbers = sorted(
            {
                prov.page_no
                for item in getattr(chunk.meta, "doc_items", [])
                for prov in getattr(item, "prov", [])
                if hasattr(prov, "page_no")
            }
        )

        parsed_chunks.append(
            {
                "chunk_index": idx,
                "section_header": section_header[:250],
                "content": contextualized_text,
                "metadata": {
                    "pages": page_numbers,
                    "headings": headings,
                    "chunk_index": idx,
                },
            }
        )
    return parsed_chunks


async def ingest_document(
    *,
    tenant_id: str,
    source_doc_id: str,
    access_level: int,
    filename: str,
    file_bytes: bytes,
    user_role: int = 4,
    batch_size: int = 16,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    suffix = Path(filename).suffix or ".md"
    doc_sha256 = hashlib.sha256(file_bytes).hexdigest()

    with tracer.start_as_current_span("ingest.docling_parse") as parse_span:
        parse_span.set_attribute("tenant.id", tenant_id)
        parse_span.set_attribute("ingest.source_doc_id", source_doc_id)
        parse_span.set_attribute("ingest.filename", filename)

        with tempfile.NamedTemporaryFile(suffix=suffix, delete=True) as tmp:
            tmp.write(file_bytes)
            tmp.flush()
            chunks = _parse_and_chunk_sync(tmp.name)

        parse_span.set_attribute("ingest.chunk_count", len(chunks))

    if not chunks:
        return {
            "tenant_id": tenant_id,
            "source_doc_id": source_doc_id,
            "chunks_indexed": 0,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
        }

    all_embeddings: list[list[float]] = []
    with tracer.start_as_current_span("ingest.embed_batches") as emb_span:
        emb_span.set_attribute("ingest.total_chunks", len(chunks))
        for i in range(0, len(chunks), batch_size):
            batch_texts = [c["content"] for c in chunks[i : i + batch_size]]
            batch_vecs = await embed_texts(batch_texts)
            all_embeddings.extend(batch_vecs)

    with tracer.start_as_current_span("ingest.postgres_upsert"):
        async with tenant_transaction(tenant_id=tenant_id, user_role=user_role) as conn:
            await conn.execute(
                "DELETE FROM document_chunks WHERE tenant_id = $1 AND source_doc_id = $2",
                tenant_id,
                source_doc_id,
            )

            records = [
                (
                    tenant_id,
                    source_doc_id,
                    access_level,
                    chunk["section_header"],
                    chunk["content"],
                    json.dumps(
                        {
                            **chunk["metadata"],
                            "filename": filename,
                            "doc_sha256": doc_sha256,
                        }
                    ),
                    emb,
                )
                for chunk, emb in zip(chunks, all_embeddings)
            ]

            await conn.executemany(
                """
                INSERT INTO document_chunks (
                    tenant_id, source_doc_id, access_level,
                    section_header, content, metadata, embedding
                )
                VALUES ($1, $2, $3, $4, $5, $6::jsonb, $7)
                """,
                records,
            )

    return {
        "tenant_id": tenant_id,
        "source_doc_id": source_doc_id,
        "access_level": access_level,
        "chunks_indexed": len(chunks),
        "doc_sha256": doc_sha256,
        "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
    }
