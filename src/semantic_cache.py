import json
import struct
import time
import uuid
from typing import Any

import redis.asyncio as redis
from opentelemetry import trace
from redis.commands.search.field import NumericField, TagField, VectorField
from redis.commands.search.index_definition import IndexDefinition, IndexType
from redis.commands.search.query import Query

from src.config import settings

tracer = trace.get_tracer(__name__)

INDEX_NAME = "idx:semantic_cache"
KEY_PREFIX = "semcache:"
VECTOR_DIM = 768
HIT_THRESHOLD = 0.95
NEAR_MISS_THRESHOLD = 0.88
CACHE_TTL_SECONDS = 3600

_redis_client: redis.Redis | None = None
_index_ready = False


def get_redis() -> redis.Redis:
    global _redis_client
    if _redis_client is None:
        _redis_client = redis.from_url(settings.redis_url, decode_responses=False)
    return _redis_client


def _pack_vector(vec: list[float]) -> bytes:
    return struct.pack(f"<{len(vec)}f", *vec)


async def ensure_cache_index() -> None:
    global _index_ready
    if _index_ready:
        return
    r = get_redis()
    try:
        await r.ft(INDEX_NAME).info()
    except Exception:
        schema = (
            TagField("tenant_id"),
            NumericField("user_role"),
            VectorField(
                "embedding",
                "FLAT",
                {
                    "TYPE": "FLOAT32",
                    "DIM": VECTOR_DIM,
                    "DISTANCE_METRIC": "COSINE",
                },
            ),
        )
        definition = IndexDefinition(prefix=[KEY_PREFIX], index_type=IndexType.HASH)
        await r.ft(INDEX_NAME).create_index(fields=schema, definition=definition)
    _index_ready = True


async def lookup_semantic_cache(
    *,
    tenant_id: str,
    user_role: int,
    query_embedding: list[float],
) -> dict[str, Any] | None:
    """
    Searches Redis Stack vector cache strictly scoped to (tenant_id, user_role).
    Records exact hits (>= 0.95) and near-misses (0.88 - 0.95) in Phoenix traces.
    """
    with tracer.start_as_current_span("cache.semantic_lookup") as span:
        span.set_attribute("tenant.id", tenant_id)
        span.set_attribute("user.role", user_role)

        await ensure_cache_index()
        r = get_redis()

        safe_tenant = tenant_id.replace("-", "\\-")
        # Strict isolation: tenant must match AND cached role must be <= caller's role
        filter_expr = f"(@tenant_id:{{{safe_tenant}}} @user_role:[{user_role} {user_role}])=>[KNN 1 @embedding $vec AS vector_distance]"

        q = (
            Query(filter_expr)
            .return_fields("payload", "vector_distance")
            .sort_by("vector_distance")
            .dialect(2)
        )

        res = await r.ft(INDEX_NAME).search(
            q, query_params={"vec": _pack_vector(query_embedding)}
        )

        if not res.docs:
            span.set_attribute("cache.status", "miss")
            return None

        top_doc = res.docs[0]
        distance = float(top_doc.vector_distance)
        similarity = round(1.0 - distance, 4)
        span.set_attribute("cache.top_similarity", similarity)

        if similarity >= HIT_THRESHOLD:
            span.set_attribute("cache.status", "hit")
            payload_raw = top_doc.payload
            if isinstance(payload_raw, bytes):
                payload_raw = payload_raw.decode("utf-8")
            return json.loads(payload_raw)

        if similarity >= NEAR_MISS_THRESHOLD:
            span.set_attribute("cache.status", "near_miss")
            span.set_attribute("cache.near_miss_threshold", NEAR_MISS_THRESHOLD)
        else:
            span.set_attribute("cache.status", "miss")

        return None


async def store_semantic_cache(
    *,
    tenant_id: str,
    user_role: int,
    query_embedding: list[float],
    response_payload: dict[str, Any],
) -> None:
    with tracer.start_as_current_span("cache.semantic_store") as span:
        await ensure_cache_index()
        r = get_redis()
        key = f"{KEY_PREFIX}{tenant_id}:{user_role}:{uuid.uuid4().hex}"
        await r.hset(
            key,
            mapping={
                "tenant_id": tenant_id,
                "user_role": str(user_role),
                "embedding": _pack_vector(query_embedding),
                "payload": json.dumps(response_payload),
                "cached_at": str(int(time.time())),
            },
        )
        await r.expire(key, CACHE_TTL_SECONDS)
        span.set_attribute("cache.key", key)
