from __future__ import annotations

import json
from typing import Any, AsyncIterator, Dict, List, Optional, Set

import httpx
from fastapi import Request


class OllamaUnavailableError(Exception):
    """Raised when the Ollama service cannot be reached or returns an HTTP error."""


class OllamaToolSupportError(OllamaUnavailableError):
    """Raised when the selected Ollama model does not support native tool calling."""


class OllamaClient:
    """Async client wrapper around the local Ollama HTTP API."""

    def __init__(self, base_url: str, http_client: httpx.AsyncClient) -> None:
        self.base_url = base_url.rstrip("/")
        self.http_client = http_client

    async def check_health(self) -> bool:
        """Return True if Ollama responds cleanly to /api/tags."""
        try:
            response = await self.http_client.get(
                f"{self.base_url}/api/tags",
                timeout=2.0,
            )
            response.raise_for_status()
            return True
        except httpx.HTTPError:
            return False

    async def list_models(self) -> List[Dict[str, Any]]:
        """Return metadata dictionaries for all installed Ollama models."""
        try:
            response = await self.http_client.get(
                f"{self.base_url}/api/tags",
                timeout=10.0,
            )
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise OllamaUnavailableError(
                f"Could not retrieve Ollama models: {exc}"
            ) from exc

        data = response.json()
        return [
            {
                "name": model["name"],
                "size": model.get("size"),
                "parameter_size": model.get("details", {}).get("parameter_size"),
                "quantization": model.get("details", {}).get("quantization_level"),
            }
            for model in data.get("models", [])
        ]

    async def get_installed_model_names(self) -> Set[str]:
        """Return the set of installed Ollama model names."""
        models = await self.list_models()
        return {model["name"] for model in models}

    async def embed(self, model: str, inputs: List[str]) -> Optional[List[List[float]]]:
        """Generate embedding vectors via Ollama /api/embed, returning None if unavailable."""
        if not inputs or not model:
            return None

        try:
            response = await self.http_client.post(
                f"{self.base_url}/api/embed",
                json={"model": model, "input": inputs},
                timeout=30.0,
            )
            if response.status_code == 200:
                data = response.json()
                embeddings = data.get("embeddings")
                if isinstance(embeddings, list) and len(embeddings) == len(inputs):
                    return embeddings
                return None

            if response.status_code == 404:
                # Fallback for older Ollama servers using /api/embeddings
                vectors: List[List[float]] = []
                for text_item in inputs:
                    legacy_res = await self.http_client.post(
                        f"{self.base_url}/api/embeddings",
                        json={"model": model, "prompt": text_item},
                        timeout=30.0,
                    )
                    if legacy_res.status_code != 200:
                        return None
                    vec = legacy_res.json().get("embedding")
                    if not isinstance(vec, list):
                        return None
                    vectors.append(vec)
                return vectors
        except httpx.HTTPError:
            return None

        return None

    async def stream_chat(
        self,
        model: str,
        messages: List[Dict[str, Any]],
        options: Dict[str, Any],
        tools: Optional[List[Dict[str, Any]]] = None,
    ) -> AsyncIterator[Dict[str, Any]]:
        """Stream parsed NDJSON response chunks from Ollama /api/chat."""
        payload: Dict[str, Any] = {
            "model": model,
            "messages": messages,
            "options": options,
            "stream": True,
        }
        if tools:
            payload["tools"] = tools

        try:
            async with self.http_client.stream(
                "POST",
                f"{self.base_url}/api/chat",
                json=payload,
                timeout=httpx.Timeout(connect=10.0, read=None, write=10.0, pool=10.0),
            ) as response:
                if response.status_code >= 400:
                    raw_body = (await response.aread()).decode("utf-8", errors="replace")
                    if response.status_code == 400 and "tool" in raw_body.lower():
                        raise OllamaToolSupportError(raw_body)
                    raise OllamaUnavailableError(
                        f"Ollama HTTP {response.status_code}: {raw_body}"
                    )

                async for line in response.aiter_lines():
                    if not line.strip():
                        continue
                    try:
                        yield json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise OllamaUnavailableError(
                            f"Malformed JSON chunk from Ollama: {exc}"
                        ) from exc
        except httpx.HTTPError as exc:
            raise OllamaUnavailableError(str(exc)) from exc


def get_ollama_client(request: Request) -> OllamaClient:
    """FastAPI dependency returning the lifespan-managed OllamaClient."""
    return request.app.state.ollama_client
