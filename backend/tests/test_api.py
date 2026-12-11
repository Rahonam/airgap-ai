from __future__ import annotations

import asyncio
import base64
import io
import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from typing import Any, AsyncIterator, Dict, List, Optional

from unittest.mock import patch

from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.database import (
    create_engine_and_sessionmaker,
    get_db,
    get_session_factory,
    init_db,
)
from app.main import create_app
from app.services.ollama import (
    OllamaToolSupportError,
    OllamaUnavailableError,
    get_ollama_client,
)


class FakeOllamaClient:
    """In-memory mock of OllamaClient for deterministic API testing."""

    def __init__(self, available: bool = True) -> None:
        self.available = available
        self.fail_after_first_chunk = False
        self.embed_enabled = False
        self.simulate_tool_call = False
        self.reject_tools = False
        self.models = [
            {
                "name": "qwen3.5:4b-mlx",
                "size": 2_400_000_000,
                "parameter_size": "4B",
                "quantization": "Q4_K_M",
            }
        ]
        self.last_messages: List[Dict[str, Any]] = []

    async def check_health(self) -> bool:
        return self.available

    async def list_models(self) -> List[Dict[str, Any]]:
        if not self.available:
            raise OllamaUnavailableError("Ollama offline")
        return self.models

    async def get_installed_model_names(self) -> set[str]:
        models = await self.list_models()
        return {model["name"] for model in models}

    async def embed(self, model: str, inputs: List[str]) -> Optional[List[List[float]]]:
        if not self.embed_enabled:
            return None
        return [
            [1.0 if "quantum" in text.lower() else 0.1, 0.5]
            for text in inputs
        ]

    async def stream_chat(
        self,
        model: str,
        messages: List[Dict[str, Any]],
        options: Dict[str, Any],
        tools: Optional[List[Dict[str, Any]]] = None,
    ) -> AsyncIterator[Dict[str, Any]]:
        if not self.available:
            raise OllamaUnavailableError("Ollama offline")

        self.last_messages = messages

        if tools and self.reject_tools:
            raise OllamaToolSupportError("Model does not support tools")

        has_tool_result = any(m.get("role") == "tool" for m in messages)
        if tools and self.simulate_tool_call and not has_tool_result:
            yield {
                "message": {
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "function": {
                                "name": "calculate",
                                "arguments": {"expression": "6 * 7"},
                            },
                        }
                    ],
                },
                "done": True,
                "prompt_eval_count": 10,
                "eval_count": 5,
                "eval_duration": 50_000_000,
            }
            return

        yield {"message": {"thinking": "Checking context."}, "done": False}
        yield {"message": {"content": "Hello "}, "done": False}
        if self.fail_after_first_chunk:
            raise OllamaUnavailableError("Stream interrupted")
        yield {"message": {"content": "world!"}, "done": False}
        yield {
            "message": {"content": ""},
            "done": True,
            "prompt_eval_count": 12,
            "eval_count": 2,
            "eval_duration": 100_000_000,
        }


def _parse_sse(raw_text: str) -> List[tuple[str, Dict[str, Any]]]:
    events: List[tuple[str, Dict[str, Any]]] = []
    for frame in raw_text.strip().split("\n\n"):
        if not frame.strip():
            continue
        event_name = "message"
        data_lines: List[str] = []
        for line in frame.splitlines():
            if line.startswith("event:"):
                event_name = line[6:].strip()
            elif line.startswith("data:"):
                data_lines.append(line[5:].strip())
        if data_lines:
            events.append((event_name, json.loads("\n".join(data_lines))))
    return events


class BackendAPITests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        db_path = Path(self.temp_dir.name) / "test_chat.db"
        self.engine, self.session_factory = create_engine_and_sessionmaker(
            f"sqlite+aiosqlite:///{db_path}"
        )
        asyncio.run(init_db(self.engine))

        self.fake_ollama = FakeOllamaClient()
        self.app = create_app()

        async def override_get_db():
            async with self.session_factory() as session:
                yield session

        self.app.dependency_overrides[get_db] = override_get_db
        self.app.dependency_overrides[get_session_factory] = lambda: self.session_factory
        self.app.dependency_overrides[get_ollama_client] = lambda: self.fake_ollama

        self.client = TestClient(self.app)

    def tearDown(self) -> None:
        self.client.close()
        asyncio.run(self.engine.dispose())
        self.temp_dir.cleanup()

    def test_health_reports_ok_and_degraded(self) -> None:
        res = self.client.get("/health")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json()["status"], "ok")
        self.assertEqual(res.json()["database"], "ok")
        self.assertEqual(res.json()["ollama"], "ok")

        self.fake_ollama.available = False
        degraded = self.client.get("/health")
        self.assertEqual(degraded.status_code, 200)
        self.assertEqual(degraded.json()["status"], "degraded")
        self.assertEqual(degraded.json()["ollama"], "unavailable")

    def test_conversation_crud_lifecycle(self) -> None:
        created = self.client.post("/api/conversations", json={"title": "  My Chat  "})
        self.assertEqual(created.status_code, 201)
        conv = created.json()
        self.assertEqual(conv["title"], "My Chat")
        conv_id = conv["id"]

        listed = self.client.get("/api/conversations")
        self.assertEqual(listed.status_code, 200)
        self.assertEqual(len(listed.json()), 1)

        renamed = self.client.patch(
            f"/api/conversations/{conv_id}",
            json={"title": "Renamed Chat"},
        )
        self.assertEqual(renamed.status_code, 200)
        self.assertEqual(renamed.json()["title"], "Renamed Chat")

        detail = self.client.get(f"/api/conversations/{conv_id}")
        self.assertEqual(detail.status_code, 200)
        self.assertEqual(detail.json()["messages"], [])

        deleted = self.client.delete(f"/api/conversations/{conv_id}")
        self.assertEqual(deleted.status_code, 200)
        self.assertEqual(deleted.json(), {"deleted": True})

        missing = self.client.get(f"/api/conversations/{conv_id}")
        self.assertEqual(missing.status_code, 404)

    def test_chat_stream_persists_and_auto_titles(self) -> None:
        conv = self.client.post("/api/conversations", json={}).json()
        conv_id = conv["id"]

        res = self.client.post(
            "/api/chat/stream",
            json={
                "conversation_id": conv_id,
                "message": "Explain FastAPI lifespan",
                "model": "qwen3.5:4b-mlx",
            },
        )
        self.assertEqual(res.status_code, 200)
        events = _parse_sse(res.text)

        event_types = [name for name, _ in events]
        self.assertIn("thinking", event_types)
        self.assertIn("message", event_types)
        self.assertEqual(event_types[-1], "done")

        detail = self.client.get(f"/api/conversations/{conv_id}").json()
        self.assertEqual(detail["title"], "Explain FastAPI lifespan")
        self.assertEqual(len(detail["messages"]), 2)
        self.assertEqual(detail["messages"][0]["role"], "user")
        self.assertEqual(detail["messages"][1]["role"], "assistant")
        self.assertEqual(detail["messages"][1]["content"], "Hello world!")
        self.assertEqual(detail["messages"][1]["thinking"], "Checking context.")
        self.assertEqual(detail["messages"][1]["model"], "qwen3.5:4b-mlx")
        self.assertEqual(detail["messages"][1]["stats"]["eval_count"], 2)

    def test_regenerate_replaces_last_assistant_message(self) -> None:
        conv_id = self.client.post("/api/conversations", json={}).json()["id"]
        self.client.post(
            "/api/chat/stream",
            json={
                "conversation_id": conv_id,
                "message": "Hi there",
                "model": "qwen3.5:4b-mlx",
            },
        )

        regen = self.client.post(
            "/api/chat/regenerate",
            json={
                "conversation_id": conv_id,
                "model": "qwen3.5:4b-mlx",
            },
        )
        self.assertEqual(regen.status_code, 200)

        detail = self.client.get(f"/api/conversations/{conv_id}").json()
        self.assertEqual(len(detail["messages"]), 2)
        self.assertEqual(detail["messages"][0]["content"], "Hi there")
        self.assertEqual(detail["messages"][1]["content"], "Hello world!")

    def test_rejects_uninstalled_model_and_blank_message(self) -> None:
        conv_id = self.client.post("/api/conversations", json={}).json()["id"]

        bad_model = self.client.post(
            "/api/chat/stream",
            json={
                "conversation_id": conv_id,
                "message": "Hello",
                "model": "nonexistent:latest",
            },
        )
        self.assertEqual(bad_model.status_code, 400)

        blank_msg = self.client.post(
            "/api/chat/stream",
            json={
                "conversation_id": conv_id,
                "message": "   ",
                "model": "qwen3.5:4b-mlx",
            },
        )
        self.assertEqual(blank_msg.status_code, 422)

    def test_list_models_success_and_unavailable(self) -> None:
        res = self.client.get("/api/models")
        self.assertEqual(res.status_code, 200)
        models = res.json()
        self.assertEqual(len(models), 1)
        self.assertEqual(models[0]["name"], "qwen3.5:4b-mlx")
        self.assertEqual(models[0]["parameter_size"], "4B")

        self.fake_ollama.available = False
        err = self.client.get("/api/models")
        self.assertEqual(err.status_code, 502)

    def test_max_history_one_omits_prior_turns_and_persists_partial_on_error(self) -> None:
        from app.config import get_settings

        conv_id = self.client.post("/api/conversations", json={}).json()["id"]
        self.client.post(
            "/api/chat/stream",
            json={
                "conversation_id": conv_id,
                "message": "First turn\nwith newline and extra   spaces",
                "model": "qwen3.5:4b-mlx",
            },
        )

        get_settings.cache_clear()
        with patch.dict("os.environ", {"MAX_HISTORY_MESSAGES": "1"}):
            get_settings.cache_clear()
            self.fake_ollama.fail_after_first_chunk = True
            res = self.client.post(
                "/api/chat/stream",
                json={
                    "conversation_id": conv_id,
                    "message": "Second turn",
                    "model": "qwen3.5:4b-mlx",
                },
            )
            self.assertEqual(res.status_code, 200)
            events = _parse_sse(res.text)
            self.assertEqual(events[-1][0], "error")
            self.assertEqual(
                [msg["content"] for msg in self.fake_ollama.last_messages if msg["role"] != "system"],
                ["Second turn"],
            )
        get_settings.cache_clear()

        detail = self.client.get(f"/api/conversations/{conv_id}").json()
        self.assertEqual(detail["title"], "First turn with newline and extra spaces")
        self.assertEqual(detail["messages"][-1]["content"], "Hello ")
        self.assertEqual(detail["messages"][-1]["thinking"], "Checking context.")

    def test_missing_conversation_returns_404_across_routes(self) -> None:
        missing_id = "does-not-exist"
        self.assertEqual(
            self.client.patch(f"/api/conversations/{missing_id}", json={"title": "X"}).status_code,
            404,
        )
        self.assertEqual(
            self.client.delete(f"/api/conversations/{missing_id}").status_code,
            404,
        )
        self.assertEqual(
            self.client.post(
                "/api/chat/stream",
                json={
                    "conversation_id": missing_id,
                    "message": "Hello",
                    "model": "qwen3.5:4b-mlx",
                },
            ).status_code,
            404,
        )
        self.assertEqual(
            self.client.post(
                "/api/chat/regenerate",
                json={
                    "conversation_id": missing_id,
                    "model": "qwen3.5:4b-mlx",
                },
            ).status_code,
            404,
        )

    def test_init_db_migrates_legacy_messages_table(self) -> None:
        from sqlalchemy import text

        legacy_db_path = Path(self.temp_dir.name) / "legacy.db"
        legacy_engine, _ = create_engine_and_sessionmaker(
            f"sqlite+aiosqlite:///{legacy_db_path}"
        )

        async def setup_and_migrate() -> set[str]:
            async with legacy_engine.begin() as conn:
                await conn.execute(
                    text(
                        "CREATE TABLE conversations ("
                        "id VARCHAR(36) PRIMARY KEY, "
                        "title VARCHAR(200), "
                        "created_at DATETIME, "
                        "updated_at DATETIME)"
                    )
                )
                await conn.execute(
                    text(
                        "CREATE TABLE messages ("
                        "id VARCHAR(36) PRIMARY KEY, "
                        "conversation_id VARCHAR(36), "
                        "role VARCHAR(20), "
                        "content TEXT, "
                        "created_at DATETIME)"
                    )
                )

            await init_db(legacy_engine)

            async with legacy_engine.begin() as conn:
                result = await conn.execute(text("PRAGMA table_info(messages)"))
                cols = {row[1] for row in result.fetchall()}
            await legacy_engine.dispose()
            return cols

        columns = asyncio.run(setup_and_migrate())
        self.assertTrue(
            {"thinking", "model", "stats_json", "citations_json", "tool_calls_json"}.issubset(
                columns
            )
        )

    def test_rag_document_ingestion_search_and_chat_citations(self) -> None:
        # Build an in-memory DOCX archive + Markdown file + minimal PDF
        docx_buf = io.BytesIO()
        with zipfile.ZipFile(docx_buf, "w") as zf:
            zf.writestr(
                "word/document.xml",
                '<?xml version="1.0" encoding="UTF-8"?>'
                '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
                "<w:body><w:p><w:r><w:t>AirGap policy forbids external cloud uploads.</w:t></w:r></w:p></w:body>"
                "</w:document>",
            )

        pdf_bytes = (
            b"%PDF-1.4\n1 0 obj\n<< /Length 44 >>\nstream\n"
            b"BT /F1 12 Tf 72 720 Td (Confidential quantum handbook) Tj ET\n"
            b"endstream\nendobj\n%%EOF"
        )

        self.fake_ollama.embed_enabled = True
        upload_res = self.client.post(
            "/api/documents/upload",
            json={
                "files": [
                    {
                        "filename": "notes.md",
                        "content_base64": base64.b64encode(
                            b"# Encryption\nAll SQLite data remains on localhost."
                        ).decode("ascii"),
                    },
                    {
                        "filename": "policy.docx",
                        "content_base64": base64.b64encode(docx_buf.getvalue()).decode("ascii"),
                    },
                    {
                        "filename": "handbook.pdf",
                        "content_base64": base64.b64encode(pdf_bytes).decode("ascii"),
                    },
                ]
            },
        )
        self.assertEqual(upload_res.status_code, 201)
        uploaded = upload_res.json()
        self.assertEqual(len(uploaded["documents"]), 3)
        self.assertEqual(uploaded["retrieval_mode"], "hybrid")

        listed = self.client.get("/api/documents")
        self.assertEqual(listed.status_code, 200)
        self.assertEqual(len(listed.json()), 3)

        conv_id = self.client.post("/api/conversations", json={}).json()["id"]
        chat_res = self.client.post(
            "/api/chat/stream",
            json={
                "conversation_id": conv_id,
                "message": "What does the quantum handbook say?",
                "model": "qwen3.5:4b-mlx",
                "use_rag": True,
            },
        )
        self.assertEqual(chat_res.status_code, 200)
        events = _parse_sse(chat_res.text)
        event_names = [name for name, _ in events]
        self.assertIn("citations", event_names)

        citations_payload = dict(events)["citations"]["citations"]
        self.assertTrue(len(citations_payload) >= 1)
        self.assertIn("[Source 1:", self.fake_ollama.last_messages[0]["content"])

        detail = self.client.get(f"/api/conversations/{conv_id}").json()
        self.assertIsNotNone(detail["messages"][1]["citations"])

        doc_id = uploaded["documents"][0]["id"]
        self.assertEqual(self.client.delete(f"/api/documents/{doc_id}").status_code, 200)
        self.assertEqual(self.client.delete("/api/documents").status_code, 200)
        self.assertEqual(self.client.get("/api/documents").json(), [])

    def test_tool_calling_loop_and_telemetry_summary(self) -> None:
        tools_res = self.client.get("/api/tools")
        self.assertEqual(tools_res.status_code, 200)
        tool_names = {t["name"] for t in tools_res.json()}
        self.assertIn("calculate", tool_names)
        self.assertIn("search_knowledge_base", tool_names)

        conv_id = self.client.post("/api/conversations", json={}).json()["id"]
        self.fake_ollama.simulate_tool_call = True

        res = self.client.post(
            "/api/chat/stream",
            json={
                "conversation_id": conv_id,
                "message": "Compute 6 * 7",
                "model": "qwen3.5:4b-mlx",
                "enable_tools": True,
                "enabled_tools": ["calculate"],
            },
        )
        self.assertEqual(res.status_code, 200)
        events = _parse_sse(res.text)
        event_names = [name for name, _ in events]
        self.assertIn("tool_call", event_names)
        self.assertIn("tool_result", event_names)
        self.assertEqual(event_names[-1], "done")

        tool_result_event = next(data for name, data in events if name == "tool_result")
        self.assertEqual(tool_result_event["name"], "calculate")
        self.assertEqual(json.loads(tool_result_event["result"])["result"], "42")

        detail = self.client.get(f"/api/conversations/{conv_id}").json()
        self.assertEqual(len(detail["messages"][1]["tool_calls"]), 1)

        # Verify fallback when model rejects native tool calling
        self.fake_ollama.simulate_tool_call = False
        self.fake_ollama.reject_tools = True
        fallback_res = self.client.post(
            "/api/chat/stream",
            json={
                "conversation_id": conv_id,
                "message": "Fallback message",
                "model": "qwen3.5:4b-mlx",
                "enable_tools": True,
            },
        )
        self.assertEqual(fallback_res.status_code, 200)
        self.assertIn("message", [name for name, _ in _parse_sse(fallback_res.text)])

        # Verify telemetry aggregation & clearing
        summary = self.client.get("/api/telemetry/summary")
        self.assertEqual(summary.status_code, 200)
        data = summary.json()
        self.assertEqual(data["total_requests"], 2)
        self.assertEqual(data["completed_requests"], 2)
        self.assertEqual(data["tool_invocations"], 1)
        self.assertEqual(len(data["by_model"]), 1)

        cleared = self.client.delete("/api/telemetry")
        self.assertEqual(cleared.status_code, 200)
        self.assertEqual(self.client.get("/api/telemetry/summary").json()["total_requests"], 0)


if __name__ == "__main__":
    unittest.main()
