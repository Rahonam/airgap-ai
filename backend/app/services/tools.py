from __future__ import annotations

import ast
import json
import math
import operator
import time
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from ..config import Settings
from ..models import Conversation, Document, DocumentChunk, Message, TelemetryEvent
from ..schemas import ToolDefinitionInfo
from .ollama import OllamaClient
from .rag import retrieve_relevant_chunks

_BIN_OPS: Dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS: Dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_SAFE_MATH_FUNCS: Dict[str, Callable[..., float]] = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sqrt": math.sqrt,
    "pow": pow,
    "log": math.log,
    "log10": math.log10,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "ceil": math.ceil,
    "floor": math.floor,
}

_SAFE_MATH_CONSTS: Dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
    "tau": math.tau,
}


def _eval_math_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_math_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.Name) and node.id in _SAFE_MATH_CONSTS:
        return _SAFE_MATH_CONSTS[node.id]
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left = _eval_math_node(node.left)
        right = _eval_math_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 1000:
            raise ValueError("Exponent too large")
        return _BIN_OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_math_node(node.operand))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        fn = _SAFE_MATH_FUNCS.get(node.func.id)
        if fn is None or node.keywords:
            raise ValueError(f"Unsupported function '{node.func.id}'")
        args = [_eval_math_node(arg) for arg in node.args]
        return float(fn(*args))
    raise ValueError("Unsupported expression")


def safe_calculate(expression: str) -> str:
    """Safely evaluate a mathematical expression via AST allowlisting."""
    parsed = ast.parse(expression.strip(), mode="eval")
    result = _eval_math_node(parsed)
    if result.is_integer():
        return str(int(result))
    return f"{result:.10g}"


TOOL_DEFINITIONS: List[ToolDefinitionInfo] = [
    ToolDefinitionInfo(
        name="get_current_datetime",
        description="Get the current local and UTC date, time, and day of week.",
        parameters={
            "type": "object",
            "properties": {},
            "required": [],
        },
    ),
    ToolDefinitionInfo(
        name="calculate",
        description=(
            "Evaluate a mathematical expression safely (supports arithmetic, "
            "powers, sqrt, log, trig functions, pi, and e)."
        ),
        parameters={
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "Mathematical expression such as '(125 * 1.18) / 4' or 'sqrt(144) + pi'.",
                }
            },
            "required": ["expression"],
        },
    ),
    ToolDefinitionInfo(
        name="search_knowledge_base",
        description="Search indexed local documents in the AirGap AI knowledge base.",
        parameters={
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Search query to look up relevant local document excerpts.",
                },
                "top_k": {
                    "type": "integer",
                    "description": "Number of matching chunks to return (1-8).",
                },
            },
            "required": ["query"],
        },
    ),
    ToolDefinitionInfo(
        name="get_workspace_stats",
        description="Inspect local AirGap AI counts for documents, chunks, conversations, and telemetry runs.",
        parameters={
            "type": "object",
            "properties": {},
            "required": [],
        },
    ),
    ToolDefinitionInfo(
        name="analyze_text_stats",
        description="Count characters, words, lines, and estimated tokens in a text snippet.",
        parameters={
            "type": "object",
            "properties": {
                "text": {
                    "type": "string",
                    "description": "The text snippet to measure.",
                }
            },
            "required": ["text"],
        },
    ),
]


def get_ollama_tool_schemas(enabled_names: Optional[List[str]]) -> List[Dict[str, Any]]:
    """Build Ollama-compatible tool definitions filtered by enabled tool names."""
    allowed = set(enabled_names) if enabled_names is not None else {t.name for t in TOOL_DEFINITIONS}
    return [
        {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.parameters,
            },
        }
        for tool in TOOL_DEFINITIONS
        if tool.name in allowed
    ]


async def execute_tool_call(
    name: str,
    arguments: Dict[str, Any],
    db: AsyncSession,
    ollama_client: OllamaClient,
    settings: Settings,
) -> Tuple[str, str, float]:
    """Execute one local sandboxed tool and return (result_text, status, duration_ms)."""
    started = time.perf_counter()
    try:
        if name == "get_current_datetime":
            now_local = datetime.now().astimezone()
            now_utc = datetime.now(timezone.utc)
            payload = {
                "local_iso": now_local.isoformat(),
                "utc_iso": now_utc.isoformat(),
                "weekday": now_local.strftime("%A"),
                "timezone": str(now_local.tzinfo),
            }
            return json.dumps(payload), "ok", round((time.perf_counter() - started) * 1000, 2)

        if name == "calculate":
            expr = str(arguments.get("expression", "")).strip()
            if not expr:
                raise ValueError("Missing 'expression' argument")
            value = safe_calculate(expr)
            return json.dumps({"expression": expr, "result": value}), "ok", round((time.perf_counter() - started) * 1000, 2)

        if name == "search_knowledge_base":
            query = str(arguments.get("query", "")).strip()
            if not query:
                raise ValueError("Missing 'query' argument")
            top_k = max(1, min(8, int(arguments.get("top_k", settings.rag_top_k))))
            citations, mode = await retrieve_relevant_chunks(
                db=db,
                ollama_client=ollama_client,
                query=query,
                top_k=top_k,
                embedding_model=settings.embedding_model,
            )
            payload = {
                "retrieval_mode": mode,
                "matches": [cite.model_dump() for cite in citations],
            }
            return json.dumps(payload), "ok", round((time.perf_counter() - started) * 1000, 2)

        if name == "get_workspace_stats":
            doc_count = (await db.execute(select(func.count(Document.id)))).scalar() or 0
            chunk_count = (await db.execute(select(func.count(DocumentChunk.id)))).scalar() or 0
            conv_count = (await db.execute(select(func.count(Conversation.id)))).scalar() or 0
            msg_count = (await db.execute(select(func.count(Message.id)))).scalar() or 0
            tel_count = (await db.execute(select(func.count(TelemetryEvent.id)))).scalar() or 0
            payload = {
                "documents": doc_count,
                "chunks": chunk_count,
                "conversations": conv_count,
                "messages": msg_count,
                "telemetry_events": tel_count,
            }
            return json.dumps(payload), "ok", round((time.perf_counter() - started) * 1000, 2)

        if name == "analyze_text_stats":
            text = str(arguments.get("text", ""))
            words = len(text.split())
            lines = len(text.splitlines()) if text else 0
            chars = len(text)
            est_tokens = max(1, round(chars / 4)) if chars else 0
            payload = {
                "characters": chars,
                "words": words,
                "lines": lines,
                "estimated_tokens": est_tokens,
            }
            return json.dumps(payload), "ok", round((time.perf_counter() - started) * 1000, 2)

        raise ValueError(f"Unknown tool '{name}'")
    except Exception as exc:
        return (
            json.dumps({"error": str(exc)}),
            "error",
            round((time.perf_counter() - started) * 1000, 2),
        )
