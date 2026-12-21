"""Plug in any model: models.toml says which ones exist, this file talks to them.

Every model is reached through the OpenAI-style HTTP interface, so there is one adapter,
not one per company.
"""

import json
import os
import tomllib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import httpx
from pydantic import BaseModel

MODELS_FILE = Path(__file__).resolve().parents[2] / "models.toml"


class ModelError(Exception):
    """Base for everything that can go wrong with a model."""


class UnknownModel(ModelError):
    pass


class PaidModelBlocked(ModelError):
    pass


# Why a model call failed, as a fixed code: safe to record where the message is not.
UnavailableReason = Literal[
    "no_server", "timeout", "model_missing", "http_error", "bad_reply", "unavailable"
]


class ModelUnavailable(ModelError):
    """The server is off, the model isn't installed, or it sent something unusable."""

    def __init__(self, message: str, reason: UnavailableReason = "unavailable"):
        super().__init__(message)
        self.reason: UnavailableReason = reason


class InvalidJsonReply(ModelUnavailable):
    """The server answered, but the model's reply was not a usable JSON object."""


class ModelConfig(BaseModel):
    base_url: str
    base_url_env: str | None = None  # NAME of a variable that, when set, replaces base_url
    model: str
    paid: bool  # has no default on purpose: whoever adds a model has to say it
    api_key_env: str | None = None
    dim: int | None = None
    query_prefix: str = ""
    document_prefix: str = ""
    extra_body: dict[str, Any] = {}  # added to every request, for settings only some servers know


class TokenUsage(BaseModel):
    input_tokens: int
    output_tokens: int


class _HttpModel:
    def __init__(self, name: str, config: ModelConfig, client: httpx.Client, key: str | None):
        self.name = name
        self._config = config
        self._client = client
        self._headers = {"Authorization": f"Bearer {key}"} if key else {}

    def _post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        url = self._config.base_url.rstrip("/") + path
        try:
            response = self._client.post(
                url, json=self._config.extra_body | body, headers=self._headers
            )
            response.raise_for_status()
            return response.json()
        except httpx.HTTPStatusError as error:
            # The server's own words help most: "model 'x' not found, try pulling it first".
            reason = f"{error.response.status_code} {error.response.text[:200].strip()}"
            missing = error.response.status_code == 404
            if missing:
                reason += f" Install it (Ollama: ollama pull {self._config.model})."
            raise ModelUnavailable(
                f"{self.name} at {url}: {reason}", "model_missing" if missing else "http_error"
            ) from error
        except httpx.ConnectError as error:
            raise ModelUnavailable(
                f"{self.name} at {url}: nothing answers. Start the server (Ollama: ollama serve).",
                "no_server",
            ) from error
        except httpx.TimeoutException as error:
            raise ModelUnavailable(f"{self.name} at {url}: no answer in time", "timeout") from error
        except httpx.HTTPError as error:
            raise ModelUnavailable(f"{self.name} at {url}: {error}") from error
        except ValueError as error:  # the reply is not JSON
            raise ModelUnavailable(f"{self.name} at {url}: {error}", "bad_reply") from error


def _parse_usage(data: Mapping[str, Any]) -> TokenUsage | None:
    usage = data.get("usage")
    if not isinstance(usage, Mapping):
        return None
    prompt = usage.get("prompt_tokens")
    completion = usage.get("completion_tokens")
    if (
        isinstance(prompt, int)
        and isinstance(completion, int)
        and not isinstance(prompt, bool)
        and not isinstance(completion, bool)
        and prompt >= 0
        and completion >= 0
    ):
        return TokenUsage(input_tokens=prompt, output_tokens=completion)
    return None


class HttpChatModel(_HttpModel):
    def __init__(self, name: str, config: ModelConfig, client: httpx.Client, key: str | None):
        super().__init__(name, config, client, key)
        self.last_usage: TokenUsage | None = None

    def complete_json(self, system: str, user: str, schema: dict[str, Any]) -> dict[str, Any]:
        self.last_usage = None
        data = self._post(
            "/chat/completions",
            {
                "model": self._config.model,
                "temperature": 0,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "answer", "strict": True, "schema": schema},
                },
            },
        )
        self.last_usage = _parse_usage(data)
        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as error:
            raise ModelUnavailable(f"{self.name} did not return a reply", "bad_reply") from error
        try:
            result = json.loads(content)
        except (TypeError, ValueError) as error:
            raise InvalidJsonReply(f"{self.name} did not return JSON", "bad_reply") from error
        if not isinstance(result, dict):
            raise InvalidJsonReply(f"{self.name} did not return a JSON object", "bad_reply")
        return result


class HttpEmbedModel(_HttpModel):
    def __init__(self, name: str, config: ModelConfig, client: httpx.Client, key: str | None):
        super().__init__(name, config, client, key)
        if config.dim is None:
            raise ModelError(f"{name}: an embedding model needs dim")
        self.dim = config.dim

    def embed_query(self, text: str) -> list[float]:
        return self._embed([self._config.query_prefix + text])[0]

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return self._embed([self._config.document_prefix + t for t in texts]) if texts else []

    def _embed(self, texts: list[str]) -> list[list[float]]:
        data = self._post("/embeddings", {"model": self._config.model, "input": texts})
        try:
            rows = sorted(data["data"], key=lambda row: row["index"])
            vectors = [row["embedding"] for row in rows]
        except (KeyError, TypeError) as error:
            raise ModelUnavailable(f"{self.name} did not return embeddings", "bad_reply") from error
        if len(vectors) != len(texts) or any(len(v) != self.dim for v in vectors):
            raise ModelUnavailable(
                f"{self.name}: expected {len(texts)} vectors of {self.dim}", "bad_reply"
            )
        return vectors


class ModelRegistry:
    def __init__(
        self,
        path: Path = MODELS_FILE,
        env: Mapping[str, str] = os.environ,
        client: httpx.Client | None = None,
    ):
        with path.open("rb") as f:
            raw = tomllib.load(f)
        self.default_chat: str = raw["default_chat"]
        self.default_embed: str = raw["default_embed"]
        self.chat_models = {n: ModelConfig(**c) for n, c in raw.get("chat", {}).items()}
        self.embed_models = {n: ModelConfig(**c) for n, c in raw.get("embed", {}).items()}
        self._env = env
        # Small models on a laptop are slow, so reading may take minutes. Connecting may not.
        self._client = client or httpx.Client(timeout=httpx.Timeout(300, connect=5))

    def chat(
        self, name: str | None = None, extra_body: Mapping[str, Any] | None = None
    ) -> HttpChatModel:
        name = name or self.default_chat
        config = self._at(self._allowed(name, self.chat_models))
        if extra_body:
            config = config.model_copy(update={"extra_body": config.extra_body | dict(extra_body)})
        return HttpChatModel(name, config, self._client, self._key(config))

    def embed(self, name: str | None = None) -> HttpEmbedModel:
        name = name or self.default_embed
        config = self._at(self._allowed(name, self.embed_models))
        return HttpEmbedModel(name, config, self._client, self._key(config))

    def _allowed(self, name: str, configs: dict[str, ModelConfig]) -> ModelConfig:
        if name not in configs:
            raise UnknownModel(f"{name} is not in models.toml")
        if configs[name].paid and self._env.get("BELEGT_ALLOW_PAID") != "1":
            raise PaidModelBlocked(f"{name} costs money and BELEGT_ALLOW_PAID is not 1")
        return configs[name]

    def _at(self, config: ModelConfig) -> ModelConfig:
        """The same model at another address, if base_url_env names a variable that is set.

        In Docker, localhost is the container itself, and Ollama runs on the computer.
        """
        url = self._env.get(config.base_url_env) if config.base_url_env else None
        return config.model_copy(update={"base_url": url}) if url else config

    def _key(self, config: ModelConfig) -> str | None:
        if not config.api_key_env:
            return None
        key = self._env.get(config.api_key_env)
        if not key:
            raise ModelError(f"{config.api_key_env} is not set")
        return key
