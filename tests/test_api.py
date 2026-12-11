import asyncio
from unittest.mock import AsyncMock

import httpx
import pytest
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient

from scache.api.main import app


@pytest.fixture
def client():
    return TestClient(app)


def test_health_endpoint(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_metrics_endpoint(client):
    response = client.get("/metrics")
    assert response.status_code == 200
    content = response.text
    assert "scache_requests_total" in content
    assert "scache_request_duration_seconds" in content
    assert "scache_tokens_saved_total" in content
    assert "scache_cost_saved_usd_total" in content


def test_chat_completions_cache_hit_flow(client):
    # Prime cache via testclient or internal cache
    from scache.api.routes import scache

    scache.update("What is semantic caching?", "It stores responses based on meaning.")

    payload = {
        "model": "gpt-4o-mini",
        "messages": [{"role": "user", "content": "What is semantic caching?"}],
        "stream": False,
    }
    resp = client.post("/v1/chat/completions", json=payload)
    assert resp.status_code == 200
    assert resp.headers.get("X-Cache") == "HIT"
    assert resp.json()["choices"][0]["message"]["content"] == "It stores responses based on meaning."

    # Check that metrics recorded the hit
    metrics_resp = client.get("/metrics")
    assert 'scache_requests_total{result="hit"' in metrics_resp.text


def test_single_turn_with_system_prompt_hits_cache(client):
    from scache.api.routes import scache

    scache.update("Explain semantic caching briefly.", "It caches by meaning.")

    payload = {
        "model": "gpt-4o-mini",
        "messages": [
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": "Explain semantic caching briefly."},
        ],
        "stream": False,
    }
    resp = client.post("/v1/chat/completions", json=payload)
    assert resp.status_code == 200
    assert resp.headers.get("X-Cache") == "HIT"


def test_multi_turn_bypasses_cache(client, monkeypatch):
    from scache.api import routes

    routes.scache.update("Tell me more about it.", "Cached unrelated response.")
    mock_forward = AsyncMock(
        return_value=JSONResponse(
            content={
                "id": "chatcmpl-upstream",
                "object": "chat.completion",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "$348 on Amazon."}}],
            }
        )
    )
    monkeypatch.setattr(routes, "forward_non_streaming", mock_forward)

    payload = {
        "model": "gpt-4o-mini",
        "messages": [
            {"role": "user", "content": "Check https://amazon.com/dp/B09XS7JWHH"},
            {"role": "assistant", "content": "That is the Sony WH-1000XM5 headphones."},
            {"role": "user", "content": "Tell me more about it."},
        ],
        "stream": False,
    }
    resp = client.post("/v1/chat/completions", json=payload)
    assert resp.status_code == 200
    assert resp.headers.get("X-Cache") == "BYPASS"
    assert resp.headers.get("X-Cache-Bypass-Reason") == "multi_turn"
    assert resp.json()["choices"][0]["message"]["content"] == "$348 on Amazon."
    mock_forward.assert_awaited_once()
    assert mock_forward.call_args.kwargs["SemanticCache"] is None


def test_tools_request_and_tool_history_bypass_cache(client, monkeypatch):
    from scache.api import routes

    routes.scache.update("Summarize Python", "Python is a programming language.")
    mock_forward = AsyncMock(
        return_value=JSONResponse(
            content={"choices": [{"index": 0, "message": {"role": "assistant", "content": "Tool result"}}]}
        )
    )
    monkeypatch.setattr(routes, "forward_non_streaming", mock_forward)

    # Case 1: top-level tools definition
    payload_with_tools = {
        "model": "gpt-4o-mini",
        "messages": [{"role": "user", "content": "Summarize Python"}],
        "tools": [{"type": "function", "function": {"name": "web_search", "parameters": {}}}],
        "stream": False,
    }
    resp = client.post("/v1/chat/completions", json=payload_with_tools)
    assert resp.status_code == 200
    assert resp.headers.get("X-Cache") == "BYPASS"
    assert resp.headers.get("X-Cache-Bypass-Reason") == "tools"

    # Case 2: assistant tool_calls with content=None and role='tool' message
    payload_with_tool_history = {
        "model": "gpt-4o-mini",
        "messages": [
            {"role": "user", "content": "Check this product"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "fetch", "arguments": "{}"}}],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "{\"title\": \"Headphones\"}"},
            {"role": "user", "content": "Summarize Python"},
        ],
        "stream": False,
    }
    resp2 = client.post("/v1/chat/completions", json=payload_with_tool_history)
    assert resp2.status_code == 200
    assert resp2.headers.get("X-Cache") == "BYPASS"
    assert resp2.headers.get("X-Cache-Bypass-Reason") == "tools"


def test_volatile_query_and_explicit_bypass_header(client, monkeypatch):
    from scache.api import routes

    routes.scache.update("What is the price of Sony WH-1000XM5?", "$399")
    mock_forward = AsyncMock(
        return_value=JSONResponse(
            content={"choices": [{"index": 0, "message": {"role": "assistant", "content": "$348"}}]}
        )
    )
    monkeypatch.setattr(routes, "forward_non_streaming", mock_forward)

    resp = client.post(
        "/v1/chat/completions",
        json={"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "What is the price of Sony WH-1000XM5?"}]},
    )
    assert resp.status_code == 200
    assert resp.headers.get("X-Cache") == "BYPASS"
    assert resp.headers.get("X-Cache-Bypass-Reason") == "volatile_query"

    routes.scache.update("Explain TCP handshake", "SYN, SYN-ACK, ACK")
    resp2 = client.post(
        "/v1/chat/completions",
        headers={"X-Cache-Bypass": "true"},
        json={"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "Explain TCP handshake"}]},
    )
    assert resp2.status_code == 200
    assert resp2.headers.get("X-Cache") == "BYPASS"
    assert resp2.headers.get("X-Cache-Bypass-Reason") == "explicit_bypass"


def test_cache_miss_then_hit_with_mocked_httpx(client, monkeypatch):
    from scache.api import streaming

    upstream_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal upstream_calls
        upstream_calls += 1
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-mock",
                "object": "chat.completion",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "Paris is the capital of France."}}],
            },
        )

    transport = httpx.MockTransport(handler)
    real_async_client = httpx.AsyncClient
    monkeypatch.setattr(
        streaming.httpx,
        "AsyncClient",
        lambda **kwargs: real_async_client(transport=transport, **{k: v for k, v in kwargs.items() if k != "transport"}),
    )

    headers = {"X-Tenant-ID": "mock-httpx-nonstream"}
    payload = {
        "model": "gpt-4o-mini",
        "messages": [{"role": "user", "content": "What is the capital city of France?"}],
        "stream": False,
    }

    r1 = client.post("/v1/chat/completions", json=payload, headers=headers)
    assert r1.status_code == 200
    assert r1.headers.get("X-Cache") == "MISS"
    assert r1.json()["choices"][0]["message"]["content"] == "Paris is the capital of France."

    r2 = client.post("/v1/chat/completions", json=payload, headers=headers)
    assert r2.status_code == 200
    assert r2.headers.get("X-Cache") == "HIT"
    assert r2.json()["choices"][0]["message"]["content"] == "Paris is the capital of France."
    assert upstream_calls == 1


def test_streaming_sse_miss_then_hit_with_mocked_httpx(client, monkeypatch):
    from scache.api import streaming

    upstream_calls = 0
    sse_body = (
        'data: {"choices":[{"delta":{"content":"Hello "}}]}\n\n'
        'data: {"choices":[{"delta":{"content":"world!"}}]}\n\n'
        "data: [DONE]\n\n"
    )

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal upstream_calls
        upstream_calls += 1
        return httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            content=sse_body.encode("utf-8"),
        )

    transport = httpx.MockTransport(handler)
    real_async_client = httpx.AsyncClient
    monkeypatch.setattr(
        streaming.httpx,
        "AsyncClient",
        lambda **kwargs: real_async_client(transport=transport, **{k: v for k, v in kwargs.items() if k != "transport"}),
    )

    headers = {"X-Tenant-ID": "mock-httpx-stream"}
    payload = {
        "model": "gpt-4o-mini",
        "messages": [{"role": "user", "content": "Say hello world in streaming mode"}],
        "stream": True,
    }

    with client.stream("POST", "/v1/chat/completions", json=payload, headers=headers) as r1:
        assert r1.status_code == 200
        assert r1.headers.get("X-Cache") == "MISS"
        body1 = "".join(r1.iter_text())
        assert "Hello " in body1
        assert "world!" in body1
        assert "data: [DONE]" in body1

    with client.stream("POST", "/v1/chat/completions", json=payload, headers=headers) as r2:
        assert r2.status_code == 200
        assert r2.headers.get("X-Cache") == "HIT"
        body2 = "".join(r2.iter_text())
        assert "Hello world!" in body2
        assert "data: [DONE]" in body2

    assert upstream_calls == 1


@pytest.mark.anyio
async def test_single_flight_coalescing_with_asyncio_gather(monkeypatch):
    from scache.api import routes
    from scache.core import lock as lock_mod

    class FakeLockRedis:
        def __init__(self):
            self._store: dict[str, str] = {}

        async def set(self, key: str, value: str, nx: bool = False, ex: int | None = None):
            if nx and key in self._store:
                return False
            self._store[key] = value
            return True

        async def get(self, key: str):
            return self._store.get(key)

        async def delete(self, key: str):
            self._store.pop(key, None)

    monkeypatch.setattr(lock_mod, "r", FakeLockRedis())

    upstream_calls = 0

    async def slow_upstream(request_payload, headers, prompt, elapsed_start, SemanticCache=None, tenant_id="default"):
        nonlocal upstream_calls
        upstream_calls += 1
        await asyncio.sleep(0.15)
        reply = "Coalesced single-flight answer."
        if prompt and SemanticCache:
            await SemanticCache.aupdate(prompt, reply, tenant_id=tenant_id)
        return JSONResponse(
            content={"choices": [{"index": 0, "message": {"role": "assistant", "content": reply}}]},
            headers={"X-Cache": "MISS"},
        )

    monkeypatch.setattr(routes, "forward_non_streaming", slow_upstream)

    payload = {
        "model": "gpt-4o-mini",
        "messages": [{"role": "user", "content": "Explain single-flight request coalescing."}],
        "stream": False,
    }
    headers = {"X-Tenant-ID": "coalesce-tenant"}

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as async_client:
        responses = await asyncio.gather(
            *[async_client.post("/v1/chat/completions", json=payload, headers=headers) for _ in range(5)]
        )

    assert all(r.status_code == 200 for r in responses)
    assert upstream_calls == 1
    cache_headers = [r.headers.get("X-Cache") for r in responses]
    assert cache_headers.count("MISS") == 1
    assert cache_headers.count("HIT") == 4
