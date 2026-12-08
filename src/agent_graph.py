import uuid
from typing import Annotated, Any, Literal, TypedDict

from langgraph.checkpoint.redis.aio import AsyncRedisSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from opentelemetry import trace

from src.config import settings
from src.generator import generate_grounded_answer
from src.guardrails import redact_pii
from src.retrieval import hybrid_retrieve
from src.router import select_model_route

tracer = trace.get_tracer(__name__)

MAX_AGENT_STEPS = 5
ACTION_KEYWORDS = {"escalate", "page", "create ticket", "notify on-call", "trigger sev"}


class AgentState(TypedDict):
    tenant_id: str
    user_role: int
    session_id: str
    query: str
    sanitized_query: str
    input_pii_redacted: list[str]
    output_pii_redacted: list[str]
    step_count: int
    next_worker: Literal["retrieval_worker", "action_worker", "finish"]
    retrieved_chunks: list[dict[str, Any]]
    reranker_fallback_triggered: bool
    proposed_action: dict[str, Any] | None
    approval_decision: dict[str, Any] | None
    final_answer: str
    audit_trail: Annotated[list[str], lambda a, b: a + b]


def _make_thread_id(tenant_id: str, user_role: int, session_id: str) -> str:
    return f"{tenant_id}:{user_role}:{session_id}"


async def supervisor_node(state: AgentState) -> dict[str, Any]:
    with tracer.start_as_current_span("agent.supervisor") as span:
        step = state.get("step_count", 0) + 1
        span.set_attribute("agent.step", step)
        span.set_attribute("tenant.id", state["tenant_id"])

        if step > MAX_AGENT_STEPS:
            span.set_attribute("agent.circuit_breaker", True)
            return {
                "step_count": step,
                "next_worker": "finish",
                "final_answer": f"Execution halted by circuit breaker (exceeded {MAX_AGENT_STEPS} steps).",
                "audit_trail": [f"step={step}: circuit_breaker_triggered"],
            }

        sanitized, input_pii = redact_pii(state["query"], stage="input")
        lower_q = sanitized.lower()

        if step == 1:
            return {
                "step_count": step,
                "sanitized_query": sanitized,
                "input_pii_redacted": input_pii,
                "next_worker": "retrieval_worker",
                "audit_trail": [f"step={step}: supervisor -> retrieval_worker"],
            }

        wants_action = any(kw in lower_q for kw in ACTION_KEYWORDS)
        if wants_action and state.get("approval_decision") is None:
            return {
                "step_count": step,
                "next_worker": "action_worker",
                "audit_trail": [f"step={step}: supervisor -> action_worker (HITL required)"],
            }

        return {
            "step_count": step,
            "next_worker": "finish",
            "audit_trail": [f"step={step}: supervisor -> finish"],
        }


async def retrieval_worker_node(state: AgentState) -> dict[str, Any]:
    with tracer.start_as_current_span("agent.retrieval_worker"):
        chunks, fallback = await hybrid_retrieve(
            tenant_id=state["tenant_id"],
            user_role=state["user_role"],
            query=state["sanitized_query"],
            top_k=5,
        )
        route = select_model_route(state["sanitized_query"], len(chunks))
        raw_answer = await generate_grounded_answer(
            query=state["sanitized_query"],
            chunks=chunks,
            model=route["model"],
            tenant_id=state["tenant_id"],
        )
        safe_answer, output_pii = redact_pii(raw_answer, stage="output")
        return {
            "retrieved_chunks": [c.model_dump(mode="json") for c in chunks],
            "reranker_fallback_triggered": fallback,
            "final_answer": safe_answer,
            "output_pii_redacted": output_pii,
            "audit_trail": [f"retrieval_worker: retrieved {len(chunks)} chunks via {route['model']}"],
        }


async def action_worker_node(state: AgentState) -> dict[str, Any]:
    with tracer.start_as_current_span("agent.action_worker") as span:
        if state["user_role"] < 3:
            denied_msg = (
                f"{state['final_answer']}\n\n"
                "[Action Denied] Role level >= 3 required to initiate incident escalation."
            )
            return {
                "approval_decision": {"approved": False, "reason": "insufficient_role"},
                "final_answer": denied_msg,
                "audit_trail": ["action_worker: denied (user_role < 3)"],
            }

        proposal = {
            "action_id": f"act-{uuid.uuid4().hex[:8]}",
            "action_type": "escalate_incident_oncall",
            "tenant_id": state["tenant_id"],
            "requested_by_role": state["user_role"],
            "summary": state["sanitized_query"],
            "evidence_citations": [c["source_doc_id"] for c in state.get("retrieved_chunks", [])],
        }

        decision = interrupt(proposal)
        approved = bool(decision.get("approved", False))
        reviewer_note = str(decision.get("reviewer_note", "")).strip()
        span.set_attribute("hitl.approved", approved)

        if approved:
            status_line = f"[HITL Approved] Executed {proposal['action_type']} ({proposal['action_id']})."
        else:
            status_line = f"[HITL Rejected] Cancelled {proposal['action_type']} ({proposal['action_id']})."

        if reviewer_note:
            status_line += f" Note: {reviewer_note}"

        return {
            "proposed_action": proposal,
            "approval_decision": {"approved": approved, "reviewer_note": reviewer_note},
            "final_answer": f"{state['final_answer']}\n\n{status_line}",
            "audit_trail": [f"action_worker: approved={approved}"],
        }


def _route_from_supervisor(state: AgentState) -> str:
    return state["next_worker"]


def _build_workflow() -> StateGraph:
    builder = StateGraph(AgentState)
    builder.add_node("supervisor", supervisor_node)
    builder.add_node("retrieval_worker", retrieval_worker_node)
    builder.add_node("action_worker", action_worker_node)

    builder.add_edge(START, "supervisor")
    builder.add_conditional_edges(
        "supervisor",
        _route_from_supervisor,
        {
            "retrieval_worker": "retrieval_worker",
            "action_worker": "action_worker",
            "finish": END,
        },
    )
    builder.add_edge("retrieval_worker", "supervisor")
    builder.add_edge("action_worker", "supervisor")
    return builder


async def run_agent_workflow(
    *,
    tenant_id: str,
    user_role: int,
    session_id: str,
    query: str,
) -> dict[str, Any]:
    thread_id = _make_thread_id(tenant_id, user_role, session_id)
    config = {"configurable": {"thread_id": thread_id}}

    async with AsyncRedisSaver.from_conn_string(settings.redis_url) as checkpointer:
        await checkpointer.asetup()
        graph = _build_workflow().compile(checkpointer=checkpointer)

        initial_state: AgentState = {
            "tenant_id": tenant_id,
            "user_role": user_role,
            "session_id": session_id,
            "query": query,
            "sanitized_query": "",
            "input_pii_redacted": [],
            "output_pii_redacted": [],
            "step_count": 0,
            "next_worker": "retrieval_worker",
            "retrieved_chunks": [],
            "reranker_fallback_triggered": False,
            "proposed_action": None,
            "approval_decision": None,
            "final_answer": "",
            "audit_trail": [],
        }

        result = await graph.ainvoke(initial_state, config=config)
        snapshot = await graph.aget_state(config)

        if snapshot.next:
            pending = snapshot.tasks[0].interrupts[0].value if snapshot.tasks and snapshot.tasks[0].interrupts else {}
            return {
                "status": "interrupted",
                "thread_id": thread_id,
                "session_id": session_id,
                "tenant_id": tenant_id,
                "interrupt_payload": pending,
                "audit_trail": result.get("audit_trail", []),
            }

        return {
            "status": "completed",
            "thread_id": thread_id,
            "session_id": session_id,
            "tenant_id": tenant_id,
            "answer": result.get("final_answer", ""),
            "chunks": result.get("retrieved_chunks", []),
            "input_pii_redacted": result.get("input_pii_redacted", []),
            "output_pii_redacted": result.get("output_pii_redacted", []),
            "audit_trail": result.get("audit_trail", []),
        }


async def resume_agent_workflow(
    *,
    tenant_id: str,
    user_role: int,
    session_id: str,
    approved: bool,
    reviewer_note: str = "",
) -> dict[str, Any]:
    thread_id = _make_thread_id(tenant_id, user_role, session_id)
    config = {"configurable": {"thread_id": thread_id}}

    async with AsyncRedisSaver.from_conn_string(settings.redis_url) as checkpointer:
        await checkpointer.asetup()
        graph = _build_workflow().compile(checkpointer=checkpointer)

        snapshot = await graph.aget_state(config)
        if not snapshot or not snapshot.next:
            raise ValueError("No pending HITL interrupt found for this tenant, role, and session.")

        result = await graph.ainvoke(
            Command(resume={"approved": approved, "reviewer_note": reviewer_note}),
            config=config,
        )

        return {
            "status": "completed",
            "thread_id": thread_id,
            "session_id": session_id,
            "tenant_id": tenant_id,
            "answer": result.get("final_answer", ""),
            "chunks": result.get("retrieved_chunks", []),
            "approval_decision": result.get("approval_decision"),
            "audit_trail": result.get("audit_trail", []),
        }
