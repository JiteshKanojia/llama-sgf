"""OpenAI-compatible drop-in proxy for the SGF memory engine.

Point any OpenAI client (Open WebUI, SillyTavern, curl, the bundled CLI) at
``http://127.0.0.1:8090/v1/chat/completions`` and it will talk to ``llama.cpp``
through this proxy.  SGF owns the conversation memory; the client can keep
sending its own history, which is absorbed idempotently.

The proxy never calls ``/v1/embeddings`` on ``llama-server``: embeddings run on
the CPU through ``fastembed`` so a 4 GB GPU is only ever busy with causal
generation.

Reference: https://arxiv.org/abs/2612.17084
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any, Iterator

import requests
from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from starlette.concurrency import run_in_threadpool

from . import __version__
from .config import Settings
from .memory import SemanticGravityMemory, estimate_tokens

logger = logging.getLogger("sgf.server")

__all__ = ["app", "create_app"]

DEFAULT_MODEL_NAME = "sgf-local"


# ---------------------------------------------------------------------------
# request models
# ---------------------------------------------------------------------------
class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="allow")

    role: str = "user"
    content: Any = ""


class ChatCompletionRequest(BaseModel):
    """Loose OpenAI chat-completions request (unknown fields are forwarded)."""

    model_config = ConfigDict(extra="allow")

    model: str = DEFAULT_MODEL_NAME
    messages: list[ChatMessage] = Field(default_factory=list)
    stream: bool = False
    temperature: float | None = None
    top_p: float | None = None
    max_tokens: int | None = None
    tools: list[dict[str, Any]] | None = None
    tool_choice: Any = None


def _content_text(content: Any) -> str:
    """Flatten OpenAI message content (string or multimodal parts) to text."""

    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict):
                if isinstance(part.get("text"), str):
                    parts.append(part["text"])
        return "\n".join(part for part in parts if part)
    return str(content)


def _anchor_from(messages: list[ChatMessage]) -> str | None:
    for message in messages:
        if message.role == "system":
            text = _content_text(message.content).strip()
            if text:
                return text
    return None


def _uses_agent_tools(request: ChatCompletionRequest) -> bool:
    """True when the client drives an agent loop with tools/tool results."""

    if request.tools:
        return True
    for message in request.messages:
        if message.role in ("tool", "function"):
            return True
        extra = message.model_extra or {}
        if extra.get("tool_calls"):
            return True
    return False


def _message_tokens(message: dict[str, Any], chars_per_token: float) -> int:
    tokens = estimate_tokens(_content_text(message.get("content")), chars_per_token) + 4
    if message.get("tool_calls"):
        tokens += estimate_tokens(
            json.dumps(message["tool_calls"], ensure_ascii=False), chars_per_token
        )
    return tokens


def _clip_middle(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    if limit <= 32:
        return text[:limit]
    marker = "\n...[truncated by SGF]...\n"
    head = max(1, (limit - len(marker)) // 2)
    tail = max(1, limit - len(marker) - head)
    return f"{text[:head]}{marker}{text[-tail:]}"


def _agent_messages(
    request: ChatCompletionRequest, settings: Settings
) -> tuple[list[dict[str, Any]], int]:
    """Forward an agent's own tool-call chain, trimmed to the prompt budget.

    SGF's compressed zones intentionally drop tool traffic, which breaks agent
    loops.  When tools are in play we instead pass the client's message chain
    through (system message first, newest tool results kept) and still ingest
    the text turns into long-term memory.
    """

    chars_per_token = settings.chars_per_token
    raw = [message.model_dump(exclude_none=True) for message in request.messages]

    system_text = "\n\n".join(
        _content_text(message.get("content")).strip()
        for message in raw
        if message.get("role") == "system"
    ).strip()
    conversation = [m for m in raw if m.get("role") != "system"]

    tool_schema_tokens = (
        estimate_tokens(json.dumps(request.tools, ensure_ascii=False), chars_per_token)
        if request.tools
        else 0
    )
    budget = max(256, settings.max_context_tokens - tool_schema_tokens)
    if system_text and estimate_tokens(system_text, chars_per_token) > budget // 2:
        system_text = _clip_middle(
            system_text, int(budget * 0.5 * chars_per_token)
        )
    used = estimate_tokens(system_text, chars_per_token) + 4 if system_text else 0

    kept: list[dict[str, Any]] = []
    for message in reversed(conversation):
        cost = _message_tokens(message, chars_per_token)
        if kept and used + cost > budget:
            break
        kept.append(message)
        used += cost
    kept.reverse()

    # Never start the window with a tool result whose call was trimmed away.
    if kept and kept[0].get("role") in ("tool", "function"):
        first_index = len(conversation) - len(kept)
        for index in range(first_index - 1, -1, -1):
            if conversation[index].get("role") == "assistant":
                kept.insert(0, conversation[index])
                used += _message_tokens(conversation[index], chars_per_token)
                break

    # A single oversized tool result is clipped rather than dropped.
    for message in kept:
        if used < budget:
            break
        content = message.get("content")
        if isinstance(content, str) and content:
            allowed = max(
                256,
                budget
                - (used - estimate_tokens(content, chars_per_token)),
            )
            clipped = _clip_middle(content, int(allowed * chars_per_token))
            used += estimate_tokens(clipped, chars_per_token) - estimate_tokens(
                content, chars_per_token
            )
            message["content"] = clipped

    messages: list[dict[str, Any]] = []
    if system_text:
        messages.append({"role": "system", "content": system_text})
    messages.extend(kept)
    estimated = sum(_message_tokens(m, chars_per_token) for m in messages)
    return messages, estimated


def _trim_tools(
    tools: list[dict[str, Any]], settings: Settings
) -> list[dict[str, Any]]:
    """Keep the core coding tools when a client sends a huge tool catalog.

    Pi's full extension catalog is ~10K tokens of JSON, which crowds an 8-16K
    local context. Core tools are ordered first and the rest are added only
    while they fit the tool budget.
    """

    if not tools:
        return []
    core = {"read", "bash", "edit", "write"}
    cap = max(1024, int(settings.max_context_tokens * 0.25))
    ordered = sorted(
        tools,
        key=lambda tool: 0
        if str((tool.get("function") or {}).get("name", "")) in core
        else 1,
    )
    kept: list[dict[str, Any]] = []
    used = 0
    for tool in ordered:
        cost = estimate_tokens(
            json.dumps(tool, ensure_ascii=False), settings.chars_per_token
        )
        if kept and used + cost > cap:
            continue
        kept.append(tool)
        used += cost
        if used >= cap:
            break
    return kept


def _llama_payload(
    settings: Settings,
    request: ChatCompletionRequest,
    sgf_messages: list[dict[str, Any]],
    *,
    stream: bool,
) -> dict[str, Any]:
    payload = request.model_dump(exclude_none=True)
    payload["messages"] = sgf_messages
    payload["stream"] = stream
    payload["model"] = request.model or DEFAULT_MODEL_NAME
    for key, value in settings.llama_extra_payload.items():
        payload.setdefault(key, value)
    return payload


def _first_reply_text(data: dict[str, Any]) -> str:
    choices = data.get("choices") or []
    if not choices:
        return ""
    message = choices[0].get("message") or {}
    return _content_text(message.get("content"))


def _stream_llama(
    settings: Settings,
    payload: dict[str, Any],
    memory: SemanticGravityMemory,
) -> Iterator[bytes]:
    """Pass llama.cpp SSE frames through unchanged while collecting the reply."""

    reply_parts: list[str] = []
    try:
        with requests.post(
            settings.llama_server_url,
            json=payload,
            stream=True,
            timeout=(10.0, settings.request_timeout),
        ) as response:
            if response.status_code >= 400:
                body = response.text[:2000]
                logger.error("llama-server error %s: %s", response.status_code, body)
                error = {
                    "error": {
                        "message": f"llama-server returned {response.status_code}",
                        "type": "sgf_upstream_error",
                        "detail": body,
                    }
                }
                yield f"data: {json.dumps(error)}\n\n".encode("utf-8")
                return

            # Iterate raw bytes: decoding to str first lets str.splitlines()
            # treat U+2028/U+2029 as line breaks and corrupt JSON chunks.
            for raw_line in response.iter_lines():
                if isinstance(raw_line, bytes):
                    line = raw_line.decode("utf-8", "replace")
                    encoded = raw_line
                else:
                    line = raw_line
                    encoded = raw_line.encode("utf-8")
                if not line:
                    yield b"\n"
                    continue
                yield encoded + b"\n"
                if not line.startswith("data:"):
                    continue
                chunk = line[5:].strip()
                if not chunk or chunk == "[DONE]":
                    continue
                try:
                    event = json.loads(chunk)
                except json.JSONDecodeError:
                    continue
                for choice in event.get("choices") or []:
                    delta = choice.get("delta") or {}
                    piece = delta.get("content")
                    if isinstance(piece, str):
                        reply_parts.append(piece)
    except requests.RequestException as exc:
        logger.warning("llama-server stream failed: %s", exc)
        error = {
            "error": {"message": str(exc), "type": "sgf_upstream_unreachable"}
        }
        yield f"data: {json.dumps(error)}\n\n".encode("utf-8")
    finally:
        reply = "".join(reply_parts).strip()
        if reply:
            try:
                memory.ingest_turn("assistant", reply)
            except Exception:  # pragma: no cover - never break the stream
                logger.exception("failed to ingest streamed assistant reply")


def create_app(
    settings: Settings | None = None,
    memory: SemanticGravityMemory | None = None,
) -> FastAPI:
    """Build the proxy app (used by uvicorn and by tests)."""

    config = settings or Settings.from_env()
    app = FastAPI(
        title="llama-sgf Memory Proxy",
        version=__version__,
        description=(
            "Bounded Semantic Gravity Fields memory in front of an unmodified "
            "llama.cpp server. Reference: https://arxiv.org/abs/2612.17084"
        ),
    )
    app.state.settings = config
    app.state.memory = memory

    def get_memory(request: Request) -> SemanticGravityMemory:
        existing = request.app.state.memory
        if existing is None:
            existing = SemanticGravityMemory(request.app.state.settings)
            request.app.state.memory = existing
        return existing

    @app.get("/health")
    def health(request: Request) -> dict[str, Any]:
        return {
            "status": "ok",
            "version": __version__,
            "llama_server_url": request.app.state.settings.llama_server_url,
        }

    @app.get("/v1/models")
    def models() -> dict[str, Any]:
        return {
            "object": "list",
            "data": [
                {
                    "id": DEFAULT_MODEL_NAME,
                    "object": "model",
                    "created": int(time.time()),
                    "owned_by": "llama-sgf",
                }
            ],
        }

    @app.post("/v1/chat/completions")
    async def chat_completions(
        request: Request,
        memory: SemanticGravityMemory = Depends(get_memory),
    ) -> Any:
        try:
            raw = await request.json()
        except Exception as exc:  # noqa: BLE001 - malformed body
            raise HTTPException(status_code=400, detail=f"invalid JSON body: {exc}")
        try:
            parsed = ChatCompletionRequest.model_validate(raw)
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=exc.errors())

        last_user_index = next(
            (
                index
                for index in range(len(parsed.messages) - 1, -1, -1)
                if parsed.messages[index].role == "user"
            ),
            None,
        )
        if last_user_index is None:
            raise HTTPException(status_code=400, detail="no user message supplied")

        query = _content_text(parsed.messages[last_user_index].content).strip()
        if not query:
            raise HTTPException(status_code=400, detail="empty user message")
        anchor = _anchor_from(parsed.messages)

        # Absorb any client-side history SGF has not seen yet (idempotent).
        history = [
            {"role": message.role, "content": _content_text(message.content)}
            for message in parsed.messages[:last_user_index]
        ]
        memory.absorb_history(history)

        settings = request.app.state.settings
        agent_mode = settings.agent_passthrough and _uses_agent_tools(parsed)
        if agent_mode:
            # Tool/result chains must survive verbatim; SGF's compressed zones
            # would drop them.  Long-term text memory still gets the turns.
            if parsed.tools:
                parsed.tools = _trim_tools(parsed.tools, settings)
            sgf_messages, agent_tokens = _agent_messages(parsed, settings)
            logger.info(
                "agent passthrough: messages=%d prompt_tokens~%d tools=%d",
                len(sgf_messages),
                agent_tokens,
                len(parsed.tools or []),
            )
            sgf_stats = {
                "estimated_prompt_tokens": agent_tokens,
                "orbital_hits": 0,
                "orbital_hit_turns": [],
                "active_wells": len(memory.wells),
                "recall_latency_ms": 0.0,
                "zone_tokens": {"agent_tool_chain": agent_tokens},
            }
        else:
            sgf_messages, sgf_stats = memory.build_messages(query, anchor)
        memory.ingest_turn("user", query)

        payload = _llama_payload(settings, parsed, sgf_messages, stream=parsed.stream)

        if parsed.stream:
            return StreamingResponse(
                _stream_llama(request.app.state.settings, payload, memory),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "Connection": "keep-alive",
                    "X-Accel-Buffering": "no",
                },
            )

        try:
            response = await run_in_threadpool(
                lambda: requests.post(
                    request.app.state.settings.llama_server_url,
                    json=payload,
                    timeout=request.app.state.settings.request_timeout,
                )
            )
            response.raise_for_status()
        except requests.RequestException as exc:
            raise HTTPException(
                status_code=502, detail=f"llama-server request failed: {exc}"
            )

        try:
            data = response.json()
        except ValueError as exc:
            raise HTTPException(
                status_code=502, detail=f"llama-server returned invalid JSON: {exc}"
            )

        reply = _first_reply_text(data)
        if reply:
            memory.ingest_turn("assistant", reply)

        if request.app.state.settings.include_metadata:
            data["sgf"] = {
                "agent_mode": agent_mode,
                "recall_hits": sgf_stats["orbital_hits"],
                "recall_turns": sgf_stats["orbital_hit_turns"],
                "active_wells": sgf_stats["active_wells"],
                "estimated_prompt_tokens": sgf_stats["estimated_prompt_tokens"],
                "recall_latency_ms": sgf_stats["recall_latency_ms"],
                "zones": sgf_stats["zone_tokens"],
            }
        return JSONResponse(data)

    @app.get("/sgf/stats")
    def sgf_stats(
        request: Request,
        memory: SemanticGravityMemory = Depends(get_memory),
    ) -> dict[str, Any]:
        snapshot = memory.stats()
        snapshot["settings"] = request.app.state.settings.as_dict()
        return snapshot

    @app.get("/sgf/recall")
    def sgf_recall(
        query: str = Query(..., min_length=1),
        top_k: int = Query(4, ge=1, le=64),
        min_sim: float = Query(0.0, ge=0.0, le=1.0),
        memory: SemanticGravityMemory = Depends(get_memory),
    ) -> dict[str, Any]:
        started = time.perf_counter()
        hits = memory.orbital_recall(query, top_k=top_k, min_sim=min_sim)
        return {
            "query": query,
            "hits": hits,
            "latency_ms": round((time.perf_counter() - started) * 1000.0, 2),
        }

    @app.post("/sgf/reset")
    def sgf_reset(
        archive: bool = Query(True),
        memory: SemanticGravityMemory = Depends(get_memory),
    ) -> dict[str, Any]:
        archived = memory.reset(archive=archive)
        return {"reset": True, "archived": archived}

    return app


app = create_app()


def main() -> None:
    """Run the proxy with uvicorn (``python -m sgf_local.server``)."""

    import uvicorn

    settings = Settings.from_env()
    uvicorn.run(
        create_app(settings),
        host=settings.proxy_host,
        port=settings.proxy_port,
        log_level="info",
    )


if __name__ == "__main__":  # pragma: no cover
    main()
