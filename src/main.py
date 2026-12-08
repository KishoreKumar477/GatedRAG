import time
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

from src.agent_graph import resume_agent_workflow, run_agent_workflow
from src.auth import Principal, get_current_principal, mint_jwt, require_min_role
from src.config import settings
from src.database import close_db_pool, init_db_pool
from src.generator import generate_grounded_answer
from src.guardrails import redact_pii
from src.ingest import ingest_document
from src.retrieval import embed_query, hybrid_retrieve
from src.router import select_model_route
from src.semantic_cache import lookup_semantic_cache, store_semantic_cache
from src.telemetry import setup_telemetry


@asynccontextmanager
async def lifespan(app: FastAPI):
    await init_db_pool()
    yield
    await close_db_pool()


app = FastAPI(title="Enterprise Agentic RAG Gateway", version="0.5.0", lifespan=lifespan)
tracer = setup_telemetry(app)


class DevTokenRequest(BaseModel):
    sub: str = Field(..., min_length=1, max_length=128)
    tenant_id: str = Field(..., pattern=r"^[A-Za-z0-9_-]{1,64}$")
    user_role: int = Field(..., ge=1, le=4)


class QueryRequest(BaseModel):
    session_id: str = Field(default="default-session")
    query: str = Field(..., min_length=1)
    top_k: int = Field(default=5, ge=1, le=20)


class AgentRunRequest(BaseModel):
    session_id: str = Field(..., min_length=1, max_length=128)
    query: str = Field(..., min_length=1)


class AgentResumeRequest(BaseModel):
    session_id: str = Field(..., min_length=1, max_length=128)
    approved: bool
    reviewer_note: str = Field(default="")


@app.get("/health")
async def health():
    return {"status": "ok", "phase": 5}


@app.post("/v1/auth/dev-token")
async def dev_token_endpoint(req: DevTokenRequest):
    if not settings.enable_dev_auth or settings.app_env not in {"local", "development", "test"}:
        raise HTTPException(status_code=403, detail="Dev token minting is disabled in this environment.")
    token = mint_jwt(sub=req.sub, tenant_id=req.tenant_id, user_role=req.user_role)
    return {
        "access_token": token,
        "token_type": "bearer",
        "tenant_id": req.tenant_id,
        "user_role": req.user_role,
    }


@app.post("/v1/ingest")
async def ingest_endpoint(
    file: UploadFile = File(...),
    source_doc_id: str = Form(...),
    access_level: int = Form(1, ge=1, le=4),
    principal: Principal = Depends(require_min_role(2)),
):
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    return await ingest_document(
        tenant_id=principal.tenant_id,
        source_doc_id=source_doc_id,
        access_level=access_level,
        filename=file.filename or "upload.md",
        file_bytes=raw_bytes,
    )


@app.post("/v1/query")
async def query_endpoint(
    req: QueryRequest,
    principal: Principal = Depends(get_current_principal),
):
    t0 = time.perf_counter()

    sanitized_query, input_pii = redact_pii(req.query, stage="input")

    query_vec = await embed_query(sanitized_query)
    cached = await lookup_semantic_cache(
        tenant_id=principal.tenant_id,
        user_role=principal.user_role,
        query_embedding=query_vec,
    )
    if cached is not None:
        cached["session_id"] = req.session_id
        cached["telemetry"]["cache_hit"] = True
        cached["telemetry"]["total_latency_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        cached["telemetry"]["input_pii_redacted"] = input_pii
        return cached

    chunks, reranker_fallback = await hybrid_retrieve(
        tenant_id=principal.tenant_id,
        user_role=principal.user_role,
        query=sanitized_query,
        top_k=req.top_k,
        query_embedding=query_vec,
    )

    route = select_model_route(sanitized_query, len(chunks))

    answer = await generate_grounded_answer(
        query=sanitized_query,
        chunks=chunks,
        model=route["model"],
        tenant_id=principal.tenant_id,
    )

    safe_answer, output_pii = redact_pii(answer, stage="output")

    response_payload = {
        "session_id": req.session_id,
        "tenant_id": principal.tenant_id,
        "answer": safe_answer,
        "chunks": [c.model_dump(mode="json") for c in chunks],
        "reranker_fallback_triggered": reranker_fallback,
        "telemetry": {
            "total_latency_ms": round((time.perf_counter() - t0) * 1000, 2),
            "model": route["model"],
            "router_tier": route["tier"],
            "retrieved_count": len(chunks),
            "cache_hit": False,
            "input_pii_redacted": input_pii,
            "output_pii_redacted": output_pii,
        },
    }

    if chunks:
        await store_semantic_cache(
            tenant_id=principal.tenant_id,
            user_role=principal.user_role,
            query_embedding=query_vec,
            response_payload=response_payload,
        )

    return response_payload


@app.post("/v1/agent/run")
async def agent_run_endpoint(
    req: AgentRunRequest,
    principal: Principal = Depends(get_current_principal),
):
    return await run_agent_workflow(
        tenant_id=principal.tenant_id,
        user_role=principal.user_role,
        session_id=req.session_id,
        query=req.query,
    )


@app.post("/v1/agent/resume")
async def agent_resume_endpoint(
    req: AgentResumeRequest,
    principal: Principal = Depends(get_current_principal),
):
    try:
        return await resume_agent_workflow(
            tenant_id=principal.tenant_id,
            user_role=principal.user_role,
            session_id=req.session_id,
            approved=req.approved,
            reviewer_note=req.reviewer_note,
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
