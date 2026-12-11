from unittest.mock import AsyncMock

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
