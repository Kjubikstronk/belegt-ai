import json

import httpx
import pytest

from belegt.models import (
    InvalidJsonReply,
    ModelError,
    ModelRegistry,
    ModelUnavailable,
    PaidModelBlocked,
    UnknownModel,
)

TOML = """
default_chat = "free"
default_embed = "vectors"
[chat.free]
base_url = "http://local/v1"
model = "small"
paid = false
extra_body = { reasoning_effort = "none" }
[chat.expensive]
base_url = "https://cloud/v1"
model = "big"
paid = true
api_key_env = "CLOUD_KEY"
[embed.vectors]
base_url = "http://local/v1/"
model = "emb"
dim = 2
paid = false
query_prefix = "query: "
"""


def registry(tmp_path, handler, env=None):
    path = tmp_path / "models.toml"
    path.write_text(TOML, encoding="utf-8")
    client = httpx.Client(transport=httpx.MockTransport(handler))
    return ModelRegistry(path, env or {}, client)


def never(request):
    raise AssertionError(f"called {request.url}")


def chat_reply(content):
    return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})


def test_the_real_models_file_is_free_by_default():
    real = ModelRegistry(env={})
    assert real.chat().name == real.default_chat
    assert real.embed().name == real.default_embed


def test_paid_models_are_blocked_before_any_request(tmp_path):
    with pytest.raises(PaidModelBlocked):
        registry(tmp_path, never, {"CLOUD_KEY": "k"}).chat("expensive")


def test_paid_model_runs_once_allowed_and_sends_its_key(tmp_path):
    seen = {}

    def handler(request):
        seen.update(url=str(request.url), auth=request.headers["authorization"])
        return chat_reply('{"ok": true}')

    env = {"BELEGT_ALLOW_PAID": "1", "CLOUD_KEY": "k"}
    model = registry(tmp_path, handler, env).chat("expensive")
    assert model.complete_json("s", "u", {}) == {"ok": True}
    assert seen == {"url": "https://cloud/v1/chat/completions", "auth": "Bearer k"}


def test_missing_key_and_unknown_model_say_what_is_wrong(tmp_path):
    with pytest.raises(ModelError, match="CLOUD_KEY"):
        registry(tmp_path, never, {"BELEGT_ALLOW_PAID": "1"}).chat("expensive")
    with pytest.raises(UnknownModel):
        registry(tmp_path, never).chat("nope")


@pytest.mark.parametrize("content", ["not json", "[1]", None])
def test_chat_without_a_json_object_is_unavailable(tmp_path, content):
    with pytest.raises(ModelUnavailable):
        registry(tmp_path, lambda r: chat_reply(content)).chat().complete_json("s", "u", {})


def test_a_server_that_is_off_is_unavailable(tmp_path):
    def off(request):
        raise httpx.ConnectError("refused")

    with pytest.raises(ModelUnavailable, match="free at http://local.*Start the server"):
        registry(tmp_path, off).chat().complete_json("s", "u", {})


def test_embeddings_keep_their_order_and_prefix(tmp_path):
    seen = []

    def handler(request):
        seen.append(json.loads(request.content)["input"])
        rows = [{"index": 1, "embedding": [0, 1]}, {"index": 0, "embedding": [1, 0]}]
        return httpx.Response(200, json={"data": rows[-len(seen[-1]) :]})

    model = registry(tmp_path, handler).embed()
    assert model.embed_documents(["a", "b"]) == [[1, 0], [0, 1]]
    assert model.embed_query("a") == [1, 0]
    assert model.embed_documents([]) == []
    assert seen == [["a", "b"], ["query: a"]]


def test_vectors_of_the_wrong_size_are_refused(tmp_path):
    def handler(request):
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": [1, 2, 3]}]})

    with pytest.raises(ModelUnavailable, match="vectors of 2"):
        registry(tmp_path, handler).embed().embed_query("a")


def test_extra_settings_are_sent_along(tmp_path):
    seen = {}

    def handler(request):
        seen.update(json.loads(request.content))
        return chat_reply("{}")

    registry(tmp_path, handler).chat().complete_json("s", "u", {})
    assert (seen["reasoning_effort"], seen["model"], seen["temperature"]) == ("none", "small", 0)


def test_a_missing_model_is_explained_in_the_servers_words(tmp_path):
    def missing(request):
        return httpx.Response(404, json={"error": {"message": "model 'small' not found"}})

    with pytest.raises(ModelUnavailable, match="404 .*model 'small' not found.*ollama pull"):
        registry(tmp_path, missing).chat().complete_json("s", "u", {})


def test_a_setting_moves_a_model_to_another_address(tmp_path):
    """In Docker, localhost is the container, and Ollama runs on the computer itself."""
    path = tmp_path / "models.toml"
    moved = TOML.replace('model = "small"', 'model = "small"\nbase_url_env = "MOVED"')
    path.write_text(moved, encoding="utf-8")
    seen = []

    def handler(request):
        seen.append(str(request.url))
        return chat_reply("{}")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    for env in ({}, {"MOVED": ""}, {"MOVED": "http://elsewhere:11434/v1"}):
        ModelRegistry(path, env, client).chat().complete_json("s", "u", {})
    assert seen == [
        "http://local/v1/chat/completions",
        "http://local/v1/chat/completions",
        "http://elsewhere:11434/v1/chat/completions",
    ]


@pytest.mark.parametrize("content", ["{truncated", "[1]", None])
def test_broken_model_json_raises_invalid_json_reply(tmp_path, content):
    with pytest.raises(InvalidJsonReply):
        registry(tmp_path, lambda r: chat_reply(content)).chat().complete_json("s", "u", {})


def test_missing_choices_envelope_is_unavailable_not_invalid_json(tmp_path):
    with pytest.raises(ModelUnavailable) as info:
        registry(
            tmp_path, lambda r: httpx.Response(200, json={"unexpected": 1})
        ).chat().complete_json("s", "u", {})
    assert not isinstance(info.value, InvalidJsonReply)


def _raise(error):
    def handler(request):
        raise error

    return handler


@pytest.mark.parametrize(
    "handler, reason",
    [
        (_raise(httpx.ConnectError("refused")), "no_server"),
        (_raise(httpx.ReadTimeout("slow")), "timeout"),
        (lambda r: httpx.Response(404, json={"error": "model not found"}), "model_missing"),
        (lambda r: httpx.Response(500, text="boom"), "http_error"),
        (lambda r: httpx.Response(200, text="<html>not json</html>"), "bad_reply"),
        (lambda r: chat_reply("not json"), "bad_reply"),
    ],
)
def test_every_failure_has_a_fixed_reason_that_can_be_recorded(tmp_path, handler, reason):
    with pytest.raises(ModelUnavailable) as failed:
        registry(tmp_path, handler).chat().complete_json("s", "u", {})
    assert failed.value.reason == reason
