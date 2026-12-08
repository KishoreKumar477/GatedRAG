from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
import asyncpg
from pgvector.asyncpg import register_vector

from src.config import settings

_pool: asyncpg.Pool | None = None


async def _init_connection(conn: asyncpg.Connection) -> None:
    await register_vector(conn)


async def init_db_pool() -> asyncpg.Pool:
    global _pool
    if _pool is None:
        _pool = await asyncpg.create_pool(
            dsn=settings.database_url,
            min_size=2,
            max_size=10,
            init=_init_connection,
        )
    return _pool


async def close_db_pool() -> None:
    global _pool
    if _pool is not None:
        await _pool.close()
        _pool = None


@asynccontextmanager
async def tenant_transaction(
    tenant_id: str,
    user_role: int,
) -> AsyncIterator[asyncpg.Connection]:
    """
    Opens a transaction with Postgres RLS context variables and pgvector 0.8+
    iterative HNSW scanning enabled. Settings auto-reset on transaction exit.
    """
    pool = await init_db_pool()
    async with pool.acquire() as conn:
        async with conn.transaction():
            # Enforce PostgreSQL Row-Level Security backstop
            await conn.execute(
                "SELECT set_config('app.tenant_id', $1, true), "
                "set_config('app.user_role', $2, true);",
                tenant_id,
                str(int(user_role)),
            )
            # Prevent small-tenant recall starvation on filtered HNSW scans (pgvector 0.8+)
            await conn.execute("SET LOCAL hnsw.iterative_scan = relaxed_order;")
            yield conn