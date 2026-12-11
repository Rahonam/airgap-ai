from __future__ import annotations

from collections import defaultdict
from typing import Dict, List

from fastapi import APIRouter, Depends
from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from ..database import get_db
from ..models import Document, DocumentChunk, TelemetryEvent
from ..schemas import (
    DeleteResponse,
    ModelTelemetryStats,
    TelemetryEventResponse,
    TelemetrySummaryResponse,
)

router = APIRouter(prefix="/api/telemetry", tags=["telemetry"])


def serialize_event(event: TelemetryEvent) -> TelemetryEventResponse:
    """Convert a TelemetryEvent ORM row into its API schema."""
    return TelemetryEventResponse(
        id=event.id,
        conversation_id=event.conversation_id,
        model=event.model,
        status=event.status,
        ttft_ms=event.ttft_ms,
        total_duration_ms=event.total_duration_ms,
        prompt_tokens=event.prompt_tokens,
        completion_tokens=event.completion_tokens,
        tokens_per_second=event.tokens_per_second,
        rag_enabled=event.rag_enabled,
        rag_chunks_used=event.rag_chunks_used,
        rag_mode=event.rag_mode,
        tools_enabled=event.tools_enabled,
        tool_calls_count=event.tool_calls_count,
        error_message=event.error_message,
        created_at=event.created_at.isoformat(),
    )


@router.get("/summary", response_model=TelemetrySummaryResponse)
async def get_telemetry_summary(
    db: AsyncSession = Depends(get_db),
) -> TelemetrySummaryResponse:
    """Return aggregated local inference observability metrics and recent turns."""
    events = (
        await db.execute(
            select(TelemetryEvent).order_by(TelemetryEvent.created_at.desc())
        )
    ).scalars().all()

    doc_count = (await db.execute(select(func.count(Document.id)))).scalar() or 0
    chunk_count = (await db.execute(select(func.count(DocumentChunk.id)))).scalar() or 0

    total = len(events)
    completed = sum(1 for e in events if e.status == "completed")
    errors = sum(1 for e in events if e.status == "error")
    cancelled = sum(1 for e in events if e.status == "cancelled")
    success_rate = round((completed / total) * 100, 1) if total else 100.0

    ttfts = [e.ttft_ms for e in events if e.ttft_ms is not None]
    tps_vals = [e.tokens_per_second for e in events if e.tokens_per_second is not None]

    grouped: Dict[str, List[TelemetryEvent]] = defaultdict(list)
    for event in events:
        grouped[event.model].append(event)

    by_model: List[ModelTelemetryStats] = []
    for model_name, model_events in sorted(grouped.items()):
        m_ttfts = [e.ttft_ms for e in model_events if e.ttft_ms is not None]
        m_tps = [e.tokens_per_second for e in model_events if e.tokens_per_second is not None]
        by_model.append(
            ModelTelemetryStats(
                model=model_name,
                requests=len(model_events),
                avg_tokens_per_second=round(sum(m_tps) / len(m_tps), 1) if m_tps else None,
                avg_ttft_ms=round(sum(m_ttfts) / len(m_ttfts), 1) if m_ttfts else None,
                total_tokens=sum(e.prompt_tokens + e.completion_tokens for e in model_events),
            )
        )

    return TelemetrySummaryResponse(
        total_requests=total,
        completed_requests=completed,
        error_requests=errors,
        cancelled_requests=cancelled,
        success_rate=success_rate,
        avg_ttft_ms=round(sum(ttfts) / len(ttfts), 1) if ttfts else None,
        avg_tokens_per_second=round(sum(tps_vals) / len(tps_vals), 1) if tps_vals else None,
        total_prompt_tokens=sum(e.prompt_tokens for e in events),
        total_completion_tokens=sum(e.completion_tokens for e in events),
        rag_requests=sum(1 for e in events if e.rag_enabled),
        tool_invocations=sum(e.tool_calls_count for e in events),
        indexed_documents=doc_count,
        indexed_chunks=chunk_count,
        by_model=by_model,
        recent_events=[serialize_event(e) for e in events[:20]],
    )


@router.delete("", response_model=DeleteResponse)
async def clear_telemetry(db: AsyncSession = Depends(get_db)) -> DeleteResponse:
    """Clear all locally stored telemetry events."""
    await db.execute(delete(TelemetryEvent))
    await db.commit()
    return DeleteResponse(deleted=True)
