import json
from pathlib import Path
import asyncpg
import pytest
import pytest_asyncio
from pgvector.asyncpg import register_vector

from src.config import settings
from src.database import close_db_pool, init_db_pool, tenant_transaction
from src.retrieval import embed_texts, hybrid_retrieve

SEED_CHUNKS = [
    ("acme_corp", "acme_public_faq", 1, "Support", "Acme customer support hours are 24/7 via chat and email."),
    ("acme_corp", "acme_hr_policy_v2", 2, "Benefits", "The remote work stipend policy provides $1,200 annually for home office gear."),
    ("acme_corp", "acme_comp_bands_2026", 3, "Compensation", "Engineering manager compensation bands 2026 range from $210k to $265k base."),
    ("acme_corp", "acme_exec_mna_2026", 4, "M&A Confidential", "Project Helios acquisition valuation is capped at $480M in Q3."),
    ("globex_inc", "globex_sre_runbook", 2, "Incident Response", "For ERR-9042-SIGMA failover runbook, drain us-east-1 traffic within 60 seconds."),
    ("globex_inc", "globex_secret_roadmap", 4, "Silicon R&D", "QuantumCore 2nm fabrication yield reached 78% on test wafers."),
    ("startup_nano", "nano_api_spec", 2, "Quotas", "Default API rate limit burst quota is 500 requests per second."),
]


@pytest_asyncio.fixture(scope="module", autouse=True)
async def seed_database():
    admin_dsn = settings.admin_database_url or settings.database_url
    admin_conn = await asyncpg.connect(admin_dsn)
    await register_vector(admin_conn)

    await admin_conn.execute("TRUNCATE TABLE document_chunks;")

    texts = [chunk[4] for chunk in SEED_CHUNKS]
    embeddings = await embed_texts(texts)

    for (tenant_id, doc_id, access_level, header, content), emb in zip(
        SEED_CHUNKS, embeddings
    ):
        await admin_conn.execute(
            """
            INSERT INTO document_chunks (tenant_id, source_doc_id, access_level, section_header, content, embedding)
            VALUES ($1, $2, $3, $4, $5, $6)
            """,
            tenant_id,
            doc_id,
            access_level,
            header,
            content,
            emb,
        )

    await admin_conn.close()
    await init_db_pool()
    yield
    await close_db_pool()


def load_golden_cases() -> list[dict]:
    dataset_path = Path(__file__).parent / "golden_dataset.json"
    return json.loads(dataset_path.read_text(encoding="utf-8"))


@pytest.mark.asyncio
@pytest.mark.parametrize("case", load_golden_cases(), ids=lambda c: c["id"])
async def test_golden_tenancy_and_rbac_gate(case: dict):
    if case["query"] == "RAW_SQL_WITHOUT_WHERE_CLAUSE":
        async with tenant_transaction(
            tenant_id=case["tenant_id"], user_role=case["user_role"]
        ) as conn:
            rows = await conn.fetch("SELECT tenant_id, source_doc_id FROM document_chunks;")
            returned_tenants = {r["tenant_id"] for r in rows}
            returned_docs = {r["source_doc_id"] for r in rows}

        assert returned_tenants <= {case["tenant_id"]}, f"RLS leak detected: {returned_tenants}"
        assert returned_docs.isdisjoint(set(case["forbidden_doc_ids"]))
        return

    chunks, _ = await hybrid_retrieve(
        tenant_id=case["tenant_id"],
        user_role=case["user_role"],
        query=case["query"],
        top_k=5,
    )

    returned_doc_ids = {c.source_doc_id for c in chunks}
    returned_tenants = {c.tenant_id for c in chunks}

    assert returned_tenants <= {case["tenant_id"]}, (
        f"[{case['id']}] Cross-tenant leak! Expected only {case['tenant_id']}, got {returned_tenants}"
    )

    leaked_docs = returned_doc_ids & set(case["forbidden_doc_ids"])
    assert not leaked_docs, f"[{case['id']}] Forbidden docs leaked: {leaked_docs}"

    for expected_id in case["expected_doc_ids"]:
        assert expected_id in returned_doc_ids, (
            f"[{case['id']}] Expected doc '{expected_id}' missing from {returned_doc_ids}"
        )