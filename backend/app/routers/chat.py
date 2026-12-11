from __future__ import annotations

import asyncio
import json
import logging
import time
from datetime import datetime, timezone
from typing import Any, AsyncIterator, Dict, List, Optional
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ..config import get_settings
from ..database import get_db, get_session_factory
from ..models import Conversation, DocumentChunk, Message, TelemetryEvent
from ..schemas import (
    ChatRequest,
    DocumentChunkCitation,
    ModelInfo,
    RegenerateRequest,
    ToolCallRecord,
    ToolDefinitionInfo,
)
from ..services.ollama import (
    OllamaClient,
    OllamaToolSupportError,
    OllamaUnavailableError,
    get_ollama_client,
)
from ..services.rag import format_rag_context, retrieve_relevant_chunks
from ..services.tools import (
    TOOL_DEFINITIONS,
    execute_tool_call,
    get_ollama_tool_schemas,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["chat"])


def _format_sse(event: str, payload: Dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload)}\n\n"


def _build_conversation_title(raw_message: str, max_length: int = 60) -> str:
    """Normalize whitespace and truncate at a word boundary when possible."""
    collapsed = " ".join(raw_message.split())
    if len(collapsed) <= max_length:
        return collapsed

    truncated = collapsed[: max_length - 1].rstrip()
    last_space = truncated.rfind(" ")
    if last_space >= max_length // 2:
        truncated = truncated[:last_space].rstrip()
    return f"{truncated}…"


async def _persist_assistant_message(
    session_factory: async_sessionmaker[AsyncSession],
    conversation_id: str,
    content: str,
    thinking: Optional[str] = None,
    model: Optional[str] = None,
    stats: Optional[Dict[str, Any]] = None,
    citations: Optional[List[DocumentChunkCitation]] = None,
    tool_calls: Optional[List[ToolCallRecord]] = None,
) -> None:
    if not content and not thinking and not tool_calls:
        return

    stats_payload = None
    if stats:
        filtered_stats = {k: v for k, v in stats.items() if v is not None}
        if filtered_stats:
            stats_payload = json.dumps(filtered_stats)

    citations_payload = (
        json.dumps([c.model_dump() for c in citations]) if citations else None
    )
    tool_calls_payload = (
        json.dumps([t.model_dump() for t in tool_calls]) if tool_calls else None
    )

    async with session_factory() as db:
        conversation = await db.get(Conversation, conversation_id)
        if not conversation:
            return

        db.add(
            Message(
                conversation_id=conversation_id,
                role="assistant",
                content=content,
                thinking=thinking or None,
                model=model,
                stats_json=stats_payload,
                citations_json=citations_payload,
                tool_calls_json=tool_calls_payload,
            )
        )
        conversation.updated_at = datetime.now(timezone.utc)
        await db.commit()


async def _record_telemetry(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    conversation_id: str,
    model: str,
    status: str,
    ttft_ms: Optional[float],
    total_duration_ms: float,
    stats: Optional[Dict[str, Any]],
    rag_enabled: bool,
    rag_chunks_used: int,
    rag_mode: str,
    tools_enabled: bool,
    tool_calls_count: int,
    error_message: Optional[str] = None,
) -> None:
    prompt_tokens = int((stats or {}).get("prompt_eval_count") or 0)
    completion_tokens = int((stats or {}).get("eval_count") or 0)
    eval_duration_ns = (stats or {}).get("eval_duration") or 0

    tps: Optional[float] = None
    if completion_tokens > 0 and eval_duration_ns > 0:
        tps = round(completion_tokens / (eval_duration_ns / 1_000_000_000), 1)
    elif completion_tokens > 0 and total_duration_ms > 0:
        tps = round(completion_tokens / (total_duration_ms / 1000.0), 1)

    async with session_factory() as db:
        db.add(
            TelemetryEvent(
                conversation_id=conversation_id,
                model=model,
                status=status,
                ttft_ms=round(ttft_ms, 1) if ttft_ms is not None else None,
                total_duration_ms=round(total_duration_ms, 1),
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                tokens_per_second=tps,
                rag_enabled=rag_enabled,
                rag_chunks_used=rag_chunks_used,
                rag_mode=rag_mode,
                tools_enabled=tools_enabled,
                tool_calls_count=tool_calls_count,
                error_message=error_message[:500] if error_message else None,
            )
        )
        await db.commit()


async def _validate_model_and_conversation(
    conversation_id: str,
    model: str,
    db: AsyncSession,
    ollama_client: OllamaClient,
) -> Conversation:
    try:
        installed_models = await ollama_client.get_installed_model_names()
    except OllamaUnavailableError as exc:
        raise HTTPException(status_code=502, detail="Ollama is unavailable") from exc

    if model not in installed_models:
        raise HTTPException(
            status_code=400,
            detail=f"Selected model '{model}' is not installed",
        )

    conversation = await db.get(Conversation, conversation_id)
    if not conversation:
        raise HTTPException(status_code=404, detail="Conversation not found")

    return conversation


async def _load_history(
    conversation_id: str,
    db: AsyncSession,
    max_messages: int,
) -> List[Dict[str, str]]:
    if max_messages <= 0:
        return []

    result = await db.execute(
        select(Message)
        .where(Message.conversation_id == conversation_id)
        .order_by(Message.created_at, Message.id)
    )
    previous_messages = result.scalars().all()
    if len(previous_messages) > max_messages:
        previous_messages = previous_messages[-max_messages:]

    return [
        {"role": item.role, "content": item.content}
        for item in previous_messages
    ]


async def _stream_completion(
    session_factory: async_sessionmaker[AsyncSession],
    ollama_client: OllamaClient,
    conversation_id: str,
    history: List[Dict[str, str]],
    user_query: str,
    model: str,
    system_prompt: str,
    options: Dict[str, Any],
    use_rag: bool = False,
    rag_top_k: Optional[int] = None,
    enable_tools: bool = False,
    enabled_tools: Optional[List[str]] = None,
) -> AsyncIterator[str]:
    settings = get_settings()
    stream_started = time.perf_counter()
    first_token_at: Optional[float] = None

    citations: List[DocumentChunkCitation] = []
    rag_mode = "none"
    rag_context_block = ""

    if use_rag and user_query.strip():
        async with session_factory() as db:
            citations, rag_mode = await retrieve_relevant_chunks(
                db=db,
                ollama_client=ollama_client,
                query=user_query,
                top_k=rag_top_k or settings.rag_top_k,
                embedding_model=settings.embedding_model,
            )
            if citations:
                chunk_ids = [c.chunk_id for c in citations]
                chunk_rows = (
                    await db.execute(
                        select(DocumentChunk).where(DocumentChunk.id.in_(chunk_ids))
                    )
                ).scalars().all()
                full_contents = {row.id: row.content for row in chunk_rows}
                rag_context_block = format_rag_context(citations, full_contents)

    messages: List[Dict[str, Any]] = []
    combined_system = "\n\n".join(
        part for part in (system_prompt.strip(), rag_context_block) if part
    )
    if combined_system:
        messages.append({"role": "system", "content": combined_system})
    messages.extend(history)

    tool_schemas = get_ollama_tool_schemas(enabled_tools) if enable_tools else []
    assistant_parts: List[str] = []
    thinking_parts: List[str] = []
    tool_records: List[ToolCallRecord] = []
    completion_stats: Optional[Dict[str, Any]] = None
    persisted = False
    telemetry_recorded = False

    async def save_partial() -> None:
        nonlocal persisted
        if persisted or (not assistant_parts and not thinking_parts and not tool_records):
            return
        persisted = True
        await _persist_assistant_message(
            session_factory,
            conversation_id,
            "".join(assistant_parts),
            thinking="".join(thinking_parts) or None,
            model=model,
            stats=completion_stats,
            citations=citations or None,
            tool_calls=tool_records or None,
        )

    async def save_telemetry(status: str, error_msg: Optional[str] = None) -> None:
        nonlocal telemetry_recorded
        if telemetry_recorded:
            return
        telemetry_recorded = True
        total_ms = (time.perf_counter() - stream_started) * 1000
        ttft_ms = (
            (first_token_at - stream_started) * 1000
            if first_token_at is not None
            else None
        )
        await _record_telemetry(
            session_factory,
            conversation_id=conversation_id,
            model=model,
            status=status,
            ttft_ms=ttft_ms,
            total_duration_ms=total_ms,
            stats=completion_stats,
            rag_enabled=use_rag,
            rag_chunks_used=len(citations),
            rag_mode=rag_mode,
            tools_enabled=enable_tools and bool(tool_schemas),
            tool_calls_count=len(tool_records),
            error_message=error_msg,
        )

    try:
        if citations:
            yield _format_sse(
                "citations",
                {
                    "mode": rag_mode,
                    "citations": [c.model_dump() for c in citations],
                },
            )

        max_iters = settings.max_tool_iterations if tool_schemas else 1
        active_tools: Optional[List[Dict[str, Any]]] = tool_schemas or None

        for _iteration in range(max_iters):
            round_tool_calls: List[Dict[str, Any]] = []
            round_content: List[str] = []
            round_done_stats: Optional[Dict[str, Any]] = None

            try:
                stream = (
                    ollama_client.stream_chat(
                        model,
                        messages,
                        options,
                        tools=active_tools,
                    )
                    if active_tools
                    else ollama_client.stream_chat(model, messages, options)
                )
                async for chunk in stream:
                    message_data = chunk.get("message", {})

                    thinking = message_data.get("thinking", "")
                    if thinking:
                        if first_token_at is None:
                            first_token_at = time.perf_counter()
                        thinking_parts.append(thinking)
                        yield _format_sse("thinking", {"content": thinking})

                    chunk_tools = message_data.get("tool_calls") or []
                    if chunk_tools:
                        if first_token_at is None:
                            first_token_at = time.perf_counter()
                        round_tool_calls.extend(chunk_tools)

                    content = message_data.get("content", "")
                    if content:
                        if first_token_at is None:
                            first_token_at = time.perf_counter()
                        round_content.append(content)
                        assistant_parts.append(content)
                        yield _format_sse("message", {"content": content})

                    if chunk.get("done"):
                        round_done_stats = {
                            "eval_count": chunk.get("eval_count"),
                            "eval_duration": chunk.get("eval_duration"),
                            "prompt_eval_count": chunk.get("prompt_eval_count"),
                            "prompt_eval_duration": chunk.get("prompt_eval_duration"),
                            "total_duration": chunk.get("total_duration"),
                            "load_duration": chunk.get("load_duration"),
                        }
                        completion_stats = round_done_stats
            except OllamaToolSupportError as exc:
                logger.warning("Model '%s' rejected native tools, retrying without tools: %s", model, exc)
                active_tools = None
                continue

            if not round_tool_calls:
                break

            messages.append(
                {
                    "role": "assistant",
                    "content": "".join(round_content),
                    "tool_calls": round_tool_calls,
                }
            )

            async with session_factory() as db:
                for raw_tc in round_tool_calls:
                    fn_info = raw_tc.get("function", {})
                    fn_name = str(fn_info.get("name", ""))
                    raw_args = fn_info.get("arguments") or {}
                    if isinstance(raw_args, str):
                        try:
                            parsed_args = json.loads(raw_args)
                        except json.JSONDecodeError:
                            parsed_args = {"raw": raw_args}
                    else:
                        parsed_args = dict(raw_args)

                    tc_id = str(raw_tc.get("id") or uuid4())
                    yield _format_sse(
                        "tool_call",
                        {
                            "id": tc_id,
                            "name": fn_name,
                            "arguments": parsed_args,
                        },
                    )

                    result_text, tc_status, duration_ms = await execute_tool_call(
                        name=fn_name,
                        arguments=parsed_args,
                        db=db,
                        ollama_client=ollama_client,
                        settings=settings,
                    )
                    record = ToolCallRecord(
                        id=tc_id,
                        name=fn_name,
                        arguments=parsed_args,
                        result=result_text,
                        duration_ms=duration_ms,
                        status="ok" if tc_status == "ok" else "error",
                    )
                    tool_records.append(record)
                    yield _format_sse("tool_result", record.model_dump())

                    messages.append(
                        {
                            "role": "tool",
                            "tool_name": fn_name,
                            "content": result_text,
                        }
                    )

        await save_partial()
        await save_telemetry("completed")

        total_ms = round((time.perf_counter() - stream_started) * 1000, 1)
        ttft_ms = (
            round((first_token_at - stream_started) * 1000, 1)
            if first_token_at is not None
            else None
        )
        done_payload = dict(completion_stats or {})
        done_payload["telemetry"] = {
            "ttft_ms": ttft_ms,
            "total_duration_ms": total_ms,
            "rag_mode": rag_mode,
            "rag_chunks_used": len(citations),
            "tool_calls_count": len(tool_records),
        }
        yield _format_sse("done", done_payload)

    except asyncio.CancelledError:
        try:
            await asyncio.shield(save_partial())
            await asyncio.shield(save_telemetry("cancelled"))
        except Exception:
            logger.exception("Failed to persist partial assistant message on cancel")
        raise
    except OllamaUnavailableError as exc:
        logger.warning("Ollama streaming error: %s", exc)
        try:
            await save_partial()
            await save_telemetry("error", str(exc))
        except Exception:
            logger.exception("Failed to persist partial assistant message on error")
        yield _format_sse("error", {"error": "Ollama streaming failed"})
    except Exception as exc:
        logger.exception("Unexpected streaming error")
        try:
            await save_partial()
            await save_telemetry("error", str(exc))
        except Exception:
            logger.exception("Failed to persist partial assistant message on error")
        yield _format_sse("error", {"error": "Unexpected error while streaming response"})


def _sse_response(generator: AsyncIterator[str]) -> StreamingResponse:
    return StreamingResponse(
        generator,
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/chat/stream")
async def chat_stream(
    request: ChatRequest,
    db: AsyncSession = Depends(get_db),
    session_factory: async_sessionmaker[AsyncSession] = Depends(get_session_factory),
    ollama_client: OllamaClient = Depends(get_ollama_client),
) -> StreamingResponse:
    """Persist the user message and stream the assistant response over SSE."""
    settings = get_settings()
    conversation = await _validate_model_and_conversation(
        request.conversation_id,
        request.model,
        db,
        ollama_client,
    )

    history = await _load_history(
        request.conversation_id,
        db,
        settings.max_history_messages - 1,
    )

    user_message = Message(
        conversation_id=request.conversation_id,
        role="user",
        content=request.message,
    )
    db.add(user_message)

    if conversation.title == "New conversation":
        conversation.title = _build_conversation_title(request.message)

    conversation.updated_at = datetime.now(timezone.utc)
    await db.commit()

    history.append({"role": "user", "content": request.message})

    return _sse_response(
        _stream_completion(
            session_factory=session_factory,
            ollama_client=ollama_client,
            conversation_id=request.conversation_id,
            history=history,
            user_query=request.message,
            model=request.model,
            system_prompt=request.system_prompt,
            options=request.options.model_dump(),
            use_rag=request.use_rag,
            rag_top_k=request.rag_top_k,
            enable_tools=request.enable_tools,
            enabled_tools=request.enabled_tools,
        )
    )


@router.post("/chat/regenerate")
async def regenerate_response(
    request: RegenerateRequest,
    db: AsyncSession = Depends(get_db),
    session_factory: async_sessionmaker[AsyncSession] = Depends(get_session_factory),
    ollama_client: OllamaClient = Depends(get_ollama_client),
) -> StreamingResponse:
    """Remove trailing assistant replies after the last user turn and re-stream."""
    settings = get_settings()
    conversation = await _validate_model_and_conversation(
        request.conversation_id,
        request.model,
        db,
        ollama_client,
    )

    result = await db.execute(
        select(Message)
        .where(Message.conversation_id == request.conversation_id)
        .order_by(Message.created_at, Message.id)
    )
    all_messages = result.scalars().all()

    last_user_idx = -1
    for idx in range(len(all_messages) - 1, -1, -1):
        if all_messages[idx].role == "user":
            last_user_idx = idx
            break

    if last_user_idx == -1:
        raise HTTPException(
            status_code=400,
            detail="Conversation has no user message to regenerate from",
        )

    last_user_query = all_messages[last_user_idx].content

    trailing_ids = [msg.id for msg in all_messages[last_user_idx + 1 :]]
    if trailing_ids:
        await db.execute(delete(Message).where(Message.id.in_(trailing_ids)))
        conversation.updated_at = datetime.now(timezone.utc)
        await db.commit()

    kept_messages = all_messages[: last_user_idx + 1]
    if len(kept_messages) > settings.max_history_messages:
        kept_messages = kept_messages[-settings.max_history_messages :]

    history = [
        {"role": item.role, "content": item.content}
        for item in kept_messages
    ]

    return _sse_response(
        _stream_completion(
            session_factory=session_factory,
            ollama_client=ollama_client,
            conversation_id=request.conversation_id,
            history=history,
            user_query=last_user_query,
            model=request.model,
            system_prompt=request.system_prompt,
            options=request.options.model_dump(),
            use_rag=request.use_rag,
            rag_top_k=request.rag_top_k,
            enable_tools=request.enable_tools,
            enabled_tools=request.enabled_tools,
        )
    )


@router.get("/models", response_model=List[ModelInfo])
async def list_models(
    ollama_client: OllamaClient = Depends(get_ollama_client),
) -> List[ModelInfo]:
    """List installed local Ollama models with parameter size and quantization."""
    try:
        models = await ollama_client.list_models()
    except OllamaUnavailableError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    return [ModelInfo(**model) for model in models]


@router.get("/tools", response_model=List[ToolDefinitionInfo])
async def list_tools() -> List[ToolDefinitionInfo]:
    """List built-in local sandboxed tools available for tool calling."""
    return TOOL_DEFINITIONS
