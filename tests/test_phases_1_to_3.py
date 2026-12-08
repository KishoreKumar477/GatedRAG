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


async def verify_phases_1_to_3() -> None:
    async with httpx.AsyncClient(timeout=180.0) as client:
        health = await client.get(f"{BASE}/health")
        assert health.status_code == 200 and health.json().get("status") == "ok"

        unauth_q = await client.post(f"{BASE}/v1/query", json={"query": "What is the SEV-2 target ack time?"})
        assert unauth_q.status_code == 401
        print("[PASS] Health check & 401 enforcement on /v1/query")

        tok_r4 = await _mint_token(client, "admin@acme.com", "acme_corp", 4)
        tok_r1 = await _mint_token(client, "staff@acme.com", "acme_corp", 1)

        q1 = await client.post(
            f"{BASE}/v1/query",
            headers={"Authorization": f"Bearer {tok_r4}"},
            json={"session_id": f"p13-{uuid.uuid4().hex[:6]}", "query": "What is the SEV-2 target ack time?", "top_k": 5},
        )
        assert q1.status_code == 200, q1.text
        d1 = q1.json()
        assert "30 minutes" in d1["answer"] and "[acme_sec_audit_q4]" in d1["answer"]
        print("[PASS] Authenticated /v1/query returns grounded answer with citation")

        # Warm semantic cache with Role 4 admin answer for SEV-1
        warm = await client.post(
            f"{BASE}/v1/query",
            headers={"Authorization": f"Bearer {tok_r4}"},
            json={"session_id": f"p13-{uuid.uuid4().hex[:6]}", "query": "What is the SEV-1 Critical target ack time?", "top_k": 5},
        )
        assert warm.status_code == 200 and "5 minutes" in warm.json()["answer"], warm.text

        # Role 1 cannot access higher-clearance audit document (5 minutes / acme_sec_audit_q4)
        q2 = await client.post(
            f"{BASE}/v1/query",
            headers={"Authorization": f"Bearer {tok_r1}"},
            json={"session_id": f"p13-{uuid.uuid4().hex[:6]}", "query": "What is the SEV-1 Critical target ack time?", "top_k": 5},
        )
        assert q2.status_code == 200, q2.text
        a2 = q2.json()["answer"]
        assert "5 minutes" not in a2 and "acme_sec_audit_q4" not in a2, a2
        print("[PASS] Role 1 cannot access restricted audit document")

        # Cross-tenant query + semantic cache isolation check
        tok_other = await _mint_token(client, "lead@other.com", "other_tenant", 4)
        q3 = await client.post(
            f"{BASE}/v1/query",
            headers={"Authorization": f"Bearer {tok_other}"},
            json={"session_id": f"p13-{uuid.uuid4().hex[:6]}", "query": "What is the SEV-2 target ack time?", "top_k": 5},
        )
        assert q3.status_code == 200, q3.text
        a3 = q3.json()["answer"]
        assert "30 minutes" not in a3 and "acme_sec_audit_q4" not in a3, a3
        print("[PASS] Other tenant cannot see Acme data (RLS & semantic cache isolated)")


if __name__ == "__main__":
    asyncio.run(verify_phases_1_to_3())
