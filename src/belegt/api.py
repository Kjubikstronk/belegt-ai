"""The HTTP interface. The page in src/belegt/web/ uses only this."""

import os
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, Header, HTTPException, Response
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.types import Scope

from .access import Users, groups_of, load_users, narrow, readable
from .agent import SearchAgent
from .answer import ModelAnswerer
from .baseline import KeywordSearcher, QuoteBestHit, load_text_pack
from .contract import Answer, Answerer, Passage
from .models import ModelError, ModelRegistry, PaidModelBlocked, UnknownModel
from .packs import Pack, load_pack, read_passages
from .search import DEFAULT_MODE, PgSearcher, SearchError, fingerprints
from .trace import append_trace, trace_file_from_env

WEB = Path(__file__).parent / "web"  # the page: index.html, app.js, style.css

# Who is asking: a name from the pack's users.toml. Left out, only open documents can be read.
# There is no sign-in. In a company, the proxy that signs people in would set this header.
User = Annotated[str | None, Header(alias="X-Belegt-User")]


class PageFiles(StaticFiles):
    """The HTML, script and stylesheet keep their names across releases."""

    async def get_response(self, path: str, scope: Scope) -> Response:
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-cache"
        return response


class PackView(Pack):
    multi_search_available: bool


class Ask(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    model: str | None = None
    doc_ids: list[str] | None = None
    multi_search: bool = False


class Utf8JSONResponse(JSONResponse):
    # JSON is UTF-8 anyway, but Windows PowerShell 5.1 reads a reply without a charset as Latin-1.
    media_type = "application/json; charset=utf-8"


def create_app(
    pack: Pack,
    passages: Sequence[Passage],
    answerer: Answerer,
    registry: ModelRegistry,
    users: Users | None = None,
    agent_factory: Callable[[], Answerer] | None = None,
) -> FastAPI:
    app = FastAPI(title="Belegt", default_response_class=Utf8JSONResponse)
    by_id = {p.id: p for p in passages}

    def may_read(user: str | None) -> list[str]:
        return readable(pack, groups_of(users or {}, user))

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/pack")
    def get_pack(user: User = None) -> PackView:
        allowed = may_read(user)
        return PackView(
            **pack.model_dump(exclude={"documents"}),
            documents=[d for d in pack.documents if d.id in allowed],
            multi_search_available=agent_factory is not None and len(allowed) > 1,
        )

    @app.get("/api/models")
    def models() -> list[dict[str, str | bool]]:
        return [
            {"name": name, "paid": c.paid, "default": name == registry.default_chat}
            for name, c in registry.chat_models.items()
        ]

    @app.get("/api/passages/{passage_id}")
    def passage(passage_id: str, user: User = None) -> Passage:
        found = by_id.get(passage_id)
        if found is None or found.doc_id not in may_read(user):  # the same reply for both
            raise HTTPException(404, "no such passage")
        return found

    @app.post("/api/ask")
    def ask(body: Ask, user: User = None) -> Answer:
        # Inside the search, so the model never sees what this person may not read.
        doc_ids = narrow(body.doc_ids, may_read(user))
        try:
            selected = answerer
            if body.multi_search:
                if agent_factory is None or len(set(doc_ids)) < 2:
                    raise HTTPException(409, "Mehrfachsuche für diese Auswahl nicht verfügbar.")
                # Each plan and its search terms belong to one request only.
                selected = agent_factory()
            return selected.ask(body.question, model=body.model, doc_ids=doc_ids)
        except UnknownModel as error:
            raise HTTPException(400, str(error)) from error
        except PaidModelBlocked as error:
            raise HTTPException(403, str(error)) from error
        except (ModelError, SearchError) as error:  # server off, model or index missing, no key
            raise HTTPException(503, str(error)) from error

    app.mount("/", PageFiles(directory=WEB, html=True))  # last, so /api and /docs come first
    return app


def demo() -> FastAPI:
    """No downloads, no database, no model: uv run uvicorn belegt.api:demo --factory"""
    pack = load_pack("demo")
    passages = load_text_pack(pack)
    answerer = QuoteBestHit(KeywordSearcher(passages), {d.id: d.title for d in pack.documents})
    return create_app(pack, passages, answerer, ModelRegistry(), load_users(pack))


def app() -> FastAPI:
    """With a real model: uv run uvicorn belegt.api:app --factory

    BELEGT_PACK picks the documents. The model comes from models.toml or from the request.
    """
    pack = load_pack(os.environ.get("BELEGT_PACK", "eu-recht"))
    passages = load_text_pack(pack) or read_passages(pack)
    registry = ModelRegistry()
    titles = {d.id: d.title for d in pack.documents}
    # Needs the database and the index: uv run python -m belegt.search index <pack>
    searcher = PgSearcher(
        pack.name, registry.embed(), DEFAULT_MODE, expected=fingerprints(passages, titles)
    )
    trace_file = trace_file_from_env()
    on_trace = (lambda entry: append_trace(entry, trace_file)) if trace_file else None
    answerer = ModelAnswerer(searcher, registry.chat, titles, on_trace=on_trace)

    def new_agent() -> SearchAgent:
        return SearchAgent(searcher, registry.chat, titles, on_trace=on_trace)

    return create_app(pack, passages, answerer, registry, load_users(pack), agent_factory=new_agent)
