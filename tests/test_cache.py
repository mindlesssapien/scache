import asyncio
import time
import pytest

from scache.cache.semantic_cache import SemanticCache


def test_cache_miss_on_empty():
    """Empty cache should return None on lookup."""
    cache = SemanticCache()
    assert cache.lookup("Any question?") is None


def test_cache_exact_hit():
    """Exact prompt should return cached response with score ~1.0."""
    cache = SemanticCache(threshold=0.85)
    prompt = "What is the boiling point of water?"
    response = "100 degrees Celsius at standard atmospheric pressure."

    cache.update(prompt, response)
    result = cache.lookup(prompt)

    assert result is not None
    cached_text, score = result
    assert cached_text == response
    assert pytest.approx(score, abs=1e-3) == 1.0


def test_cache_paraphrase_hit():
    """Semantically equivalent prompt should hit the cache."""
    cache = SemanticCache(threshold=0.85)
    cache.update("What is the capital of France?", "Paris")

    result = cache.lookup("Which city serves as France's capital?")
    assert result is not None
    cached_text, score = result
    assert cached_text == "Paris"
    assert score >= 0.85


def test_cache_guardrail_swapped_entity():
    """Guardrail should reject queries with swapped proper nouns."""
    cache = SemanticCache(threshold=0.85)
    cache.update("What is the capital of France?", "Paris")

    # Swapped entity (France -> Germany) must be rejected
    result = cache.lookup("What is the capital of Germany?")
    assert result is None


def test_multi_tenant_isolation():
    """Entries in one tenant namespace must never leak into another tenant."""
    cache = SemanticCache()
    secret_prompt = "What is the secret API key?"
    secret_response = "sk-12345-secret"

    # Store under tenant 'acme'
    cache.update(secret_prompt, secret_response, tenant_id="acme")

    # Query as tenant 'acme' -> HIT
    acme_result = cache.lookup(secret_prompt, tenant_id="acme")
    assert acme_result is not None
    assert acme_result[0] == secret_response

    # Query as tenant 'globex' -> MISS
    globex_result = cache.lookup(secret_prompt, tenant_id="globex")
    assert globex_result is None

    # Query under default tenant -> MISS
    default_result = cache.lookup(secret_prompt, tenant_id="default")
    assert default_result is None


def test_threshold_override():
    """Custom threshold passed to lookup should override default threshold."""
    cache = SemanticCache(threshold=0.80)
    cache.update("How to reverse a string in Python?", "s[::-1]")

    # Paraphrase at default threshold (0.80) -> HIT
    assert cache.lookup("Python code to reverse string") is not None

    # Paraphrase with strict override (0.99) -> MISS
    assert cache.lookup("Python code to reverse string", threshold=0.99) is None


def test_ttl_expiration():
    """Entries should expire and return None after TTL seconds."""
    # 0.15s TTL
    cache = SemanticCache(ttl=0.15)
    cache.update("Temporary token", "token_xyz")

    # Immediate lookup -> HIT
    assert cache.lookup("Temporary token") is not None

    # Wait for expiration
    time.sleep(0.2)

    # Expired lookup -> MISS
    assert cache.lookup("Temporary token") is None


def test_async_alookup_and_aupdate():
    """Verify asynchronous alookup and aupdate methods."""
    async def _run():
        cache = SemanticCache(threshold=0.85)
        prompt = "Explain recursion simply"
        response = "A function that calls itself until a base condition is met."

        await cache.aupdate(prompt, response, tenant_id="async_test")
        res = await cache.alookup("Explain recursion simply", tenant_id="async_test")

        assert res is not None
        assert res[0] == response

    asyncio.run(_run())


def test_sliding_ttl_refreshes_on_hit():
    """With sliding_ttl=True, each confirmed hit extends the entry's lifetime."""
    cache = SemanticCache(ttl=0.25, sliding_ttl=True)
    cache.update("Explain sliding TTL", "Expiration resets on access.")

    time.sleep(0.15)
    # Hit at 0.15s -> resets last_accessed_at
    assert cache.lookup("Explain sliding TTL") is not None

    time.sleep(0.15)
    # Total elapsed is 0.30s > 0.25s, but only 0.15s since last hit -> still HIT
    assert cache.lookup("Explain sliding TTL") is not None

    time.sleep(0.30)
    # No hits for 0.30s > 0.25s -> expired
    assert cache.lookup("Explain sliding TTL") is None


def test_sliding_ttl_does_not_refresh_on_guardrail_reject():
    """A lookup rejected by EntityGuardrail must NOT refresh the cached entry's TTL."""
    cache = SemanticCache(ttl=0.25, sliding_ttl=True)
    cache.update("What is the capital of France?", "Paris")

    time.sleep(0.15)
    # Swapped entity is rejected by EntityGuardrail -> must not call touch()
    assert cache.lookup("What is the capital of Germany?") is None

    time.sleep(0.15)
    # Total elapsed 0.30s > 0.25s since creation -> should now be expired
    assert cache.lookup("What is the capital of France?") is None


def test_sliding_ttl_respects_max_ttl():
    """max_ttl caps total entry lifetime even if sliding hits keep refreshing it."""
    cache = SemanticCache(ttl=0.20, sliding_ttl=True, max_ttl=0.35)
    cache.update("Explain max TTL", "Caps sliding expiration.")

    time.sleep(0.12)
    assert cache.lookup("Explain max TTL") is not None

    time.sleep(0.12)
    # 0.24s > ttl (0.20s), < max_ttl (0.35s) -> still alive due to sliding hit
    assert cache.lookup("Explain max TTL") is not None

    time.sleep(0.15)
    # 0.39s > max_ttl (0.35s) -> expired despite recent hit
    assert cache.lookup("Explain max TTL") is None
