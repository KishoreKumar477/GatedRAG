import asyncio
import uuid
import httpx

BASE = "http://localhost:8000"


async def _mint_token(client: httpx.AsyncClient, sub: str, tenant_id: str, user_role: int) -> str:
    resp = await client.post(
        f"{BASE}/v1/auth/dev-token",
        json={"sub": sub, "tenant_id": tenant_id, "user_role": user_role},
    )
    assert resp.status_code == 200, resp.text
    return resp.json()["access_token"]


async def verify_phase_4() -> None:
    async with httpx.AsyncClient(timeout=180.0) as client:
        tok_acme_r3 = await _mint_token(client, "lead@acme.com", "acme_corp", 3)
        tok_acme_r1 = await _mint_token(client, "viewer@acme.com", "acme_corp", 1)
        tok_other_r3 = await _mint_token(client, "lead@other.com", "other_tenant", 3)

        headers_r3 = {"Authorization": f"Bearer {tok_acme_r3}"}
        headers_r1 = {"Authorization": f"Bearer {tok_acme_r1}"}
        headers_other_r3 = {"Authorization": f"Bearer {tok_other_r3}"}

        # 1. Standard factual agent run (no HITL needed)
        r1 = await client.post(
            f"{BASE}/v1/agent/run",
            headers=headers_r3,
            json={
                "session_id": f"p4-qa-{uuid.uuid4().hex[:6]}",
                "query": "What is the SEV-2 target ack time?",
            },
        )
        assert r1.status_code == 200, r1.text
        d1 = r1.json()
        assert d1["status"] == "completed"
        assert "30 minutes" in d1["answer"] and "[acme_sec_audit_q4]" in d1["answer"]
        print("[PASS] 1. Agent Q&A completed with grounded citation")

        # 2. Role 1 action request is blocked by RBAC before HITL
        r2 = await client.post(
            f"{BASE}/v1/agent/run",
            headers=headers_r1,
            json={
                "session_id": f"p4-rbac-{uuid.uuid4().hex[:6]}",
                "query": "Please escalate the SEV-1 outage to on-call immediately.",
            },
        )
        assert r2.status_code == 200, r2.text
        d2 = r2.json()
        assert d2["status"] == "completed"
        assert "[Action Denied]" in d2["answer"]
        print("[PASS] 2. Role 1 action request blocked by RBAC")

        # 3. Role 3 action request triggers HITL interrupt & saves checkpoint in Redis
        hitl_sess = f"p4-hitl-{uuid.uuid4().hex[:6]}"
        r3 = await client.post(
            f"{BASE}/v1/agent/run",
            headers=headers_r3,
            json={
                "session_id": hitl_sess,
                "query": "Escalate SEV-2 latency degradation to on-call engineer.",
            },
        )
        assert r3.status_code == 200, r3.text
        d3 = r3.json()
        assert d3["status"] == "interrupted", d3
        assert d3["interrupt_payload"]["action_type"] == "escalate_incident_oncall"
        print(f"[PASS] 3. HITL interrupt persisted in Redis (action_id={d3['interrupt_payload']['action_id']})")

        # 4a. Cross-tenant resume hijacking blocked (404)
        hijack = await client.post(
            f"{BASE}/v1/agent/resume",
            headers=headers_other_r3,
            json={
                "session_id": hitl_sess,
                "approved": True,
                "reviewer_note": "Hijack attempt",
            },
        )
        assert hijack.status_code == 404, f"Expected 404 on cross-tenant resume, got {hijack.status_code}"

        # 4b. Same-tenant low-role (Role 1) resume attempt blocked (403/404)
        low = await client.post(
            f"{BASE}/v1/agent/resume",
            headers=headers_r1,
            json={
                "session_id": hitl_sess,
                "approved": True,
                "reviewer_note": "Low-role attempt",
            },
        )
        assert low.status_code in (403, 404), f"Role 1 resume got {low.status_code}: {low.text}"

        # 4c. Authorized operator resumes checkpoint with approval
        r4 = await client.post(
            f"{BASE}/v1/agent/resume",
            headers=headers_r3,
            json={
                "session_id": hitl_sess,
                "approved": True,
                "reviewer_note": "Approved by SRE lead",
            },
        )
        assert r4.status_code == 200, r4.text
        d4 = r4.json()
        assert d4["status"] == "completed"
        assert "[HITL Approved]" in d4["answer"] and "Approved by SRE lead" in d4["answer"]
        print("[PASS] 4. Cross-tenant & same-tenant low-role resume blocked; authorized HITL resume succeeded")


if __name__ == "__main__":
    asyncio.run(verify_phase_4())
