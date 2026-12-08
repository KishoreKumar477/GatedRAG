import asyncio
import json
import re
import uuid
import httpx

BASE = "http://localhost:8000"
OLLAMA_URL = "http://host.docker.internal:11434"
JUDGE_MODEL = "qwen3.5:9b"
MIN_SCORE_THRESHOLD = 0.85

GOLDEN_CASES = [
    {
        "query": "What is the SEV-2 target ack time?",
        "expected_fact": "30 minutes",
        "expected_doc_id": "acme_sec_audit_q4",
    },
    {
        "query": "What is the SEV-1 Critical target ack time?",
        "expected_fact": "5 minutes",
        "expected_doc_id": "acme_sec_audit_q4",
    },
]


async def _judge_faithfulness(client: httpx.AsyncClient, question: str, contexts: list[str], answer: str) -> float:
    prompt = (
        "Score how strictly the Answer is supported by the Contexts alone from 0.0 to 1.0. "
        "Return ONLY valid JSON: {\"faithfulness\": <float>}.\n"
        f"Question: {question}\n"
        f"Contexts: {chr(10).join(contexts)}\n"
        f"Answer: {answer}"
    )
    resp = await client.post(
        f"{OLLAMA_URL}/api/chat",
        json={
            "model": JUDGE_MODEL,
            "stream": False, "think": False,
            "options": {"temperature": 0.0},
            "messages": [{"role": "user", "content": prompt}],
        },
        timeout=180.0,
    )
    resp.raise_for_status()
    content = resp.json().get("message", {}).get("content", "")
    match = re.search(r"\{.*?\}", content, re.DOTALL)
    if not match:
        return 0.0
    parsed = json.loads(match.group(0))
    return float(parsed.get("faithfulness", 0.0))


async def evaluate() -> None:
    async with httpx.AsyncClient(timeout=180.0) as client:
        # Unauthenticated request must return 401
        unauth = await client.post(f"{BASE}/v1/agent/run", json={
            "session_id": "unauth-check",
            "query": "What is the SEV-2 target ack time?",
        })
        assert unauth.status_code == 401, f"Expected 401 without Bearer token, got {unauth.status_code}"
        print("[PASS] Unauthenticated /v1/agent/run rejected with 401")

        # Mint scoped JWT for acme_corp role 3
        tok_resp = await client.post(f"{BASE}/v1/auth/dev-token", json={
            "sub": "kishore@acme.com",
            "tenant_id": "acme_corp",
            "user_role": 3,
        })
        assert tok_resp.status_code == 200, tok_resp.text
        headers = {"Authorization": f"Bearer {tok_resp.json()['access_token']}"}
        print("[PASS] Scoped HS256 JWT minted")

        scores: list[float] = []
        for case in GOLDEN_CASES:
            res = await client.post(
                f"{BASE}/v1/agent/run",
                headers=headers,
                json={
                    "session_id": f"eval-{uuid.uuid4().hex[:8]}",
                    "query": case["query"],
                },
            )
            assert res.status_code == 200, res.text
            payload = res.json()
            answer = payload.get("answer", "")
            contexts = [c.get("content", "") for c in payload.get("chunks", [])]

            has_fact = case["expected_fact"].lower() in answer.lower()
            has_cite = f"[{case['expected_doc_id']}]" in answer
            faith = await _judge_faithfulness(client, case["query"], contexts, answer)
            case_score = (1.0 if (has_fact and has_cite) else 0.0) * 0.4 + faith * 0.6
            scores.append(case_score)
            print(f"Case '{case['query']}' -> fact={has_fact}, cite={has_cite}, judge_faith={faith:.2f}, score={case_score:.2f}")

        avg_score = sum(scores) / len(scores)
        print(f"Average Evaluation Score: {avg_score:.3f} (threshold={MIN_SCORE_THRESHOLD})")
        assert avg_score >= MIN_SCORE_THRESHOLD, f"Eval score {avg_score:.3f} below {MIN_SCORE_THRESHOLD}"
        print("[PASS] Phase 5 JWT auth & Ragas-style evaluation gate passed")


if __name__ == "__main__":
    asyncio.run(evaluate())
