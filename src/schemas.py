from enum import IntEnum
from typing import Any
from pydantic import BaseModel, Field


class UserRole(IntEnum):
    PUBLIC = 1
    EMPLOYEE = 2
    MANAGER = 3
    EXECUTIVE = 4


class QueryRequest(BaseModel):
    tenant_id: str = Field(..., min_length=2, max_length=64, pattern=r"^[a-zA-Z0-9_-]+$")
    user_role: UserRole = Field(..., description="Numeric RBAC clearance level (1-4)")
    session_id: str = Field(..., min_length=4, max_length=128)
    query: str = Field(..., min_length=1, max_length=4000)
    top_k: int = Field(default=5, ge=1, le=20)


class RetrievedChunk(BaseModel):
    id: str
    tenant_id: str
    source_doc_id: str
    access_level: int
    section_header: str | None
    content: str
    rrf_score: float
    rerank_score: float | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class QueryResponse(BaseModel):
    session_id: str
    tenant_id: str
    answer: str
    chunks: list[RetrievedChunk]
    reranker_fallback_triggered: bool = False
    telemetry: dict[str, Any] = Field(default_factory=dict)