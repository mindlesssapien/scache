import re
import time
import uuid

from fastapi import APIRouter, Header
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict

from scache.api.metrics import record_cache_hit, record_cache_miss
from scache.api.streaming import (
    UPSTREAM_API_KEY,
    forward_non_streaming,
    stream_cached_response,
    stream_upstream_and_cache,
)
from scache.cache.semantic_cache import SemanticCache
from scache.core.lock import (
    acquire_lock,
    generate_prompt_hash,
    release_lock,
    wait_for_cache,
)

router = APIRouter()
scache = SemanticCache()

_VOLATILE_QUERY_PATTERN = re.compile(
    r"\b("
    r"price|prices|pricing|cost|weather|forecast|temperature|"
    r"stock|stocks|share price|crypto|bitcoin|exchange rate|"
    r"news|headline|headlines|score|scores|"
    r"today|tonight|right now|currently|latest|live"
    r")\b",
    re.IGNORECASE,
)


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="allow")

    role: str
    content: str | list | None = None


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="allow") #allows extra fields from openAI sdk rather than showing 422 error

    model: str
    messages: list[ChatMessage]
    stream: bool = False
    temperature: float | None = None # the = None makes this truly optional parameter to fill otherwise it will be required and would later raise errors
    max_tokens: int | None = None

    def get_last_user_prompt(self) -> str | None:
        """
        Return the latest plain-text user message, or None if missing/non-text.
        """
        for message in reversed(self.messages):
            if message.role == "user":
                if isinstance(message.content, str):
                    stripped = message.content.strip()
                    return stripped or None
                return None
        return None

    def has_tools(self) -> bool:
        """
        Detect whether the request defines tools/functions or includes tool messages/calls.
        """
        extra = self.model_extra or {}
        if extra.get("tools") or extra.get("functions"):
            return True
        tool_choice = extra.get("tool_choice")
        if tool_choice and tool_choice != "none":
            return True
        function_call = extra.get("function_call")
        if function_call and function_call != "none":
            return True

        for msg in self.messages:
            if msg.role in ("tool", "function"):
                return True
            msg_extra = msg.model_extra or {}
            if msg_extra.get("tool_calls") or msg_extra.get("function_call"):
                return True
        return False

    def is_multi_turn(self) -> bool:
        """
        A request is single-turn only when there is exactly one non-system message
        and its role is 'user'. Any prior assistant/user/tool turns count as multi-turn.
        """
        non_system = [m for m in self.messages if m.role not in ("system", "developer")]
        return not (len(non_system) == 1 and non_system[0].role == "user")

    def get_cache_bypass_reason(self, explicit_bypass: bool = False) -> str | None:
        """
        Return a short reason string if the request must bypass the semantic cache,
        or None if it is safe to cache.
        """
        if explicit_bypass:
            return "explicit_bypass"
        if self.has_tools():
            return "tools"
        if self.is_multi_turn():
            return "multi_turn"
        prompt = self.get_last_user_prompt()
        if not prompt:
            return "empty_or_non_text_prompt"
        if _VOLATILE_QUERY_PATTERN.search(prompt):
            return "volatile_query"
        return None


def build_cache_response(content: str, model: str, score: float, elapsed_ms: float) -> JSONResponse:
    payload = {
            "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
            "object": "chat.completion", # fixed type required by openAI sdk
            "created": int(time.time()),
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": content,
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
            },
        }
    headers = {
            "X-Cache": "HIT",
            "X-Cache-Score": f"{score:.4f}",
            "X-Response-Time": f"{elapsed_ms:.2f}ms",
        }

    return JSONResponse(content=payload, headers=headers)


@router.post("/v1/chat/completions")
async def chat_completions(
    request: ChatCompletionRequest,
    x_tenant_id: str = Header(default="default", alias="X-Tenant-ID"),
    x_cache_threshold: float | None = Header(default=None, alias="X-Cache-Threshold"),
    x_cache_ttl: float | None = Header(default=None, alias="X-Cache-TTL"),
    x_cache_bypass: bool = Header(default=False, alias="X-Cache-Bypass"),
):
    start_time = time.perf_counter()
    headers = {}
    if UPSTREAM_API_KEY:
        headers["Authorization"] = f"Bearer {UPSTREAM_API_KEY}"

    bypass_reason = request.get_cache_bypass_reason(explicit_bypass=x_cache_bypass)
    if bypass_reason is not None:
        payload = request.model_dump(exclude_none=True)
        if request.stream:
            return StreamingResponse(
                stream_upstream_and_cache(
                    payload,
                    headers,
                    prompt="",
                    SemanticCache=None,
                    lock_info=None,
                    tenant_id=x_tenant_id,
                ),
                media_type="text/event-stream",
                headers={"X-Cache": "BYPASS", "X-Cache-Bypass-Reason": bypass_reason},
            )
        resp = await forward_non_streaming(
            payload, headers, prompt="", elapsed_start=start_time, SemanticCache=None, tenant_id=x_tenant_id
        )
        resp.headers["X-Cache"] = "BYPASS"
        resp.headers["X-Cache-Bypass-Reason"] = bypass_reason
        return resp

    prompt = request.get_last_user_prompt()

    cached = await scache.alookup(prompt, tenant_id=x_tenant_id, threshold=x_cache_threshold, ttl=x_cache_ttl)
    if cached is None:
        prompt_hash = generate_prompt_hash(prompt)
        acquired, lock_token = await acquire_lock(prompt_hash, tenant_id=x_tenant_id)

        if not acquired:
            # FOLLOWER: Wait for Leader to complete and populate the cache
            cached_result = await wait_for_cache(
                prompt, scache, tenant_id=x_tenant_id, threshold=x_cache_threshold
            )
            if cached_result is not None:
                response, score = cached_result
                duration = time.perf_counter() - start_time
                record_cache_hit(duration, tenant_id=x_tenant_id)
                elapsed_ms = duration * 1000
                if request.stream:
                    return StreamingResponse(
                        stream_cached_response(response, request.model),
                        media_type="text/event-stream",
                        headers={
                            "X-Cache": "HIT",
                            "X-Cache-Score": f"{score:.4f}",
                            "X-Response-Time": f"{elapsed_ms:.2f}ms",
                        },
                    )
                return build_cache_response(response, request.model, score, elapsed_ms)

        # LEADER (or fallback if wait timed out): query upstream
        payload = request.model_dump(exclude_none=True)
        record_cache_miss(time.perf_counter() - start_time, tenant_id=x_tenant_id)
        if request.stream:
            return StreamingResponse(
                stream_upstream_and_cache(
                    payload,
                    headers,
                    prompt,
                    SemanticCache=scache,
                    lock_info=(prompt_hash, lock_token) if acquired else None,
                    tenant_id=x_tenant_id,
                ),
                media_type="text/event-stream",
                headers={"X-Cache": "MISS"},
            )
        else:
            try:
                return await forward_non_streaming(
                    payload, headers, prompt, start_time, SemanticCache=scache, tenant_id=x_tenant_id
                )
            finally:
                if acquired:
                    await release_lock(prompt_hash, lock_token, tenant_id=x_tenant_id)
    response, score = cached
    duration = time.perf_counter() - start_time
    record_cache_hit(duration, tenant_id=x_tenant_id)
    elapsed_ms = duration * 1000
    if request.stream:
        return StreamingResponse(
                stream_cached_response(response, request.model),
                media_type="text/event-stream",
                headers={
                    "X-Cache": "HIT",
                    "X-Cache-Score": f"{score:.4f}",
                    "X-Response-Time": f"{elapsed_ms:.2f}ms"
                    }
                )
    return build_cache_response(response, request.model, score, elapsed_ms) 
    



