"""The rules for the image, checked without Docker: what goes in, who runs it, where it listens."""

import re
from pathlib import Path

from belegt.models import ModelRegistry

ROOT = Path(__file__).resolve().parents[1]
DOCKERFILE = (ROOT / "Dockerfile").read_text(encoding="utf-8")
COMPOSE = (ROOT / "compose.yml").read_text(encoding="utf-8")


def rules(text: str) -> list[str]:
    return [line.strip() for line in text.splitlines() if line.strip() and line[0] != "#"]


def test_only_what_the_image_needs_goes_in():
    """Everything is out first, then a short list comes back: .env, data/ and team/ never."""
    ignore = rules((ROOT / ".dockerignore").read_text(encoding="utf-8"))
    assert ignore[0] == "*"
    assert ignore.index("packs/*/users.toml") > ignore.index("!packs")
    allowed = {rule[1:] for rule in ignore if rule.startswith("!")}
    assert allowed == {"pyproject.toml", "uv.lock", "models.toml", "packs", "src"}
    copied = re.findall(r"^COPY (?!--from)(.+) \S+$", DOCKERFILE, re.MULTILINE)
    inputs = {name for line in copied for name in line.split()}
    assert inputs and inputs <= allowed
    for name in inputs:
        assert (ROOT / name).exists(), f"Missing Docker build input: {name}"


def test_the_page_does_not_run_as_root():
    users = re.findall(r"^USER (\S+)$", DOCKERFILE, re.MULTILINE)
    assert users and users[-1] not in ("root", "0")  # the last USER is the one that runs


def test_the_base_image_is_pinned():
    (base,) = re.findall(r"^FROM (\S+)", DOCKERFILE, re.MULTILINE)
    assert re.search(r":\d+\.\d+\.\d+-.+@sha256:[0-9a-f]{64}$", base)


def test_ports_are_only_open_on_this_computer():
    published = re.findall(r'^\s+- "([^"]+:\d+)"$', COMPOSE, re.MULTILINE)
    assert published and all(p.startswith("127.0.0.1:") for p in published)


def test_the_container_can_reach_every_local_model():
    """Each model at localhost can be moved, and compose moves them to the computer."""
    registry = ModelRegistry(env={})
    configs = [*registry.chat_models.values(), *registry.embed_models.values()]
    local = [c for c in configs if "localhost" in c.base_url]
    assert local and all(c.base_url_env == "BELEGT_OLLAMA_URL" for c in local)
    assert (
        "BELEGT_OLLAMA_URL: ${BELEGT_OLLAMA_URL:-http://host.docker.internal:11434/v1}" in COMPOSE
    )
