import os
from types import SimpleNamespace

import numpy as np
import pytest

from scache.cache.semantic_cache import SemanticCache
from scache.core.embedding import encoded
from scache.storage.redis_store import RedisStore


class FakeFT:
    def __init__(self, store_data: dict[str, dict[bytes, bytes]]) -> None:
        self.store_data = store_data
        self.index_created = False
        self.last_schema = None
        self.last_query = None
        self.last_params = None

    async def info(self):
        if not self.index_created:
            raise RuntimeError("Unknown Index name")
        return {"index_name": "idx:scache"}

    async def create_index(self, schema, definition=None):
        self.index_created = True
        self.last_schema = schema

    async def search(self, query, query_params=None):
        self.last_query = query
        self.last_params = query_params
        if not self.store_data:
            return SimpleNamespace(total=0, docs=[])

        query_vec = np.frombuffer(query_params["vec"], dtype=np.float32)
        best_doc = None
        best_dist = float("inf")

        for doc_id, fields in self.store_data.items():
            vec = np.frombuffer(fields[b"vector"], dtype=np.float32)
            # Cosine distance = 1 - dot(u, v) for unit-normalized vectors
            cos_sim = float(np.dot(query_vec, vec))
            cos_dist = 1.0 - cos_sim
            if cos_dist < best_dist:
                best_dist = cos_dist
                best_doc = SimpleNamespace(
                    id=doc_id,
                    prompt=fields[b"prompt"],
                    response=fields[b"response"],
                    created_at=fields[b"created_at"],
                    score=str(cos_dist),
                )

        return SimpleNamespace(total=1, docs=[best_doc]) if best_doc else SimpleNamespace(total=0, docs=[])


class FakeAsyncRedis:
    def __init__(self) -> None:
        self.hashes: dict[str, dict[bytes, bytes]] = {}
        self.expirations: dict[str, int] = {}
        self.expire_calls: list[tuple[str, int]] = []
        self.deleted: list[str] = []
        self._ft = FakeFT(self.hashes)

    def ft(self, index_name: str) -> FakeFT:
        return self._ft

    async def hset(self, key: str, mapping: dict[bytes, bytes]) -> int:
        self.hashes[key] = mapping
        return len(mapping)

    async def expire(self, key: str, seconds: int) -> bool:
        self.expirations[key] = seconds
        self.expire_calls.append((key, seconds))
        return True

    async def delete(self, key: str) -> int:
        self.deleted.append(key)
        self.hashes.pop(key, None)
        return 1


@pytest.mark.anyio
async def test_redis_store_init_add_search_and_ttl(monkeypatch):
    fake_redis = FakeAsyncRedis()
    monkeypatch.setattr("scache.storage.redis_store.redis.from_url", lambda *a, **kw: fake_redis)

    store = RedisStore(redis_url="redis://localhost:6379/0", index_name="idx:test")
    vec = encoded("What is the capital of France?")

    doc_id = await store.add(
        vec,
        prompt="What is the capital of France?",
        response="Paris.",
        tenant_id="tenant-a",
        ttl=120.0,
    )

    assert fake_redis._ft.index_created is True
    assert doc_id.startswith("scache:doc:tenant-a:")
    assert fake_redis.expirations[doc_id] == 120

    # Verify FLAT COSINE schema was created
    vector_field = next(f for f in fake_redis._ft.last_schema if getattr(f, "name", None) == "vector")
    assert "FLAT" in vector_field.redis_args()
    assert "COSINE" in vector_field.redis_args()

    result = await store.search(encoded("Which city is the capital of France?"), tenant_id="tenant-a")
    assert result is not None
    similarity, metadata = result
    assert similarity > 0.85
    assert metadata["prompt"] == "What is the capital of France?"
    assert metadata["response"] == "Paris."


@pytest.mark.anyio
async def test_redis_store_with_semantic_cache_and_guardrail(monkeypatch):
    fake_redis = FakeAsyncRedis()
    monkeypatch.setattr("scache.storage.redis_store.redis.from_url", lambda *a, **kw: fake_redis)

    store = RedisStore()
    cache = SemanticCache(threshold=0.85, store=store)

    await cache.aupdate("What is the capital of France?", "Paris.", tenant_id="t1")

    # Matching entity should hit
    hit = await cache.alookup("Which city is France's capital?", tenant_id="t1")
    assert hit is not None
    assert hit[0] == "Paris."

    # Swapped entity must be blocked by EntityGuardrail even if cosine similarity is high
    miss = await cache.alookup("What is the capital of Germany?", tenant_id="t1")
    assert miss is None


@pytest.mark.anyio
async def test_redis_store_sliding_ttl_touches_only_on_confirmed_hit(monkeypatch):
    fake_redis = FakeAsyncRedis()
    monkeypatch.setattr("scache.storage.redis_store.redis.from_url", lambda *a, **kw: fake_redis)

    store = RedisStore()
    cache = SemanticCache(threshold=0.85, ttl=120.0, store=store, sliding_ttl=True)

    await cache.aupdate("What is the capital of France?", "Paris.", tenant_id="t1")
    # 1 expire call from aupdate()
    assert len(fake_redis.expire_calls) == 1

    # Guardrail-rejected query must NOT call expire()
    assert await cache.alookup("What is the capital of Germany?", tenant_id="t1") is None
    assert len(fake_redis.expire_calls) == 1

    # Confirmed hit MUST refresh TTL via expire()
    hit = await cache.alookup("Which city is France's capital?", tenant_id="t1")
    assert hit is not None and hit[0] == "Paris."
    assert len(fake_redis.expire_calls) == 2
    assert fake_redis.expire_calls[-1][1] == 120


@pytest.mark.anyio
async def test_redis_store_live_integration():
    """
    Optional live Redis Stack integration test.
    Runs when SCACHE_TEST_REDIS_URL is set (e.g., via Docker / testcontainers).
    """
    redis_url = os.getenv("SCACHE_TEST_REDIS_URL")
    if not redis_url:
        pytest.skip("SCACHE_TEST_REDIS_URL not set; skipping live Redis integration test.")

    store = RedisStore(redis_url=redis_url, index_name="idx:scache_integration_test")
    await store.add(
        encoded("Explain vector search"),
        prompt="Explain vector search",
        response="Vector search finds nearest embeddings.",
        tenant_id="it-tenant",
        ttl=30.0,
    )
    res = await store.search(encoded("What is vector search?"), tenant_id="it-tenant")
    assert res is not None
    score, meta = res
    assert score > 0.75
    assert meta["response"] == "Vector search finds nearest embeddings."
