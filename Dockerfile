# The page and the API. Ollama stays on the computer itself, where it can use the hardware.
# uv and Python 3.13 in one image, pinned by digest: a rebuild gets the same base.
FROM ghcr.io/astral-sh/uv:0.13.17-python3.13-trixie-slim@sha256:a6ced85b17bc59dd6655cccf3f5eaff122a447d3b5f8386cc16250e0721421ce

# Use the image's Python, keep no download cache in the image, compile once at build time.
ENV UV_PYTHON_DOWNLOADS=never \
    UV_NO_CACHE=1 \
    UV_COMPILE_BYTECODE=1
WORKDIR /app

# The packages first, exactly as uv.lock says. A change in the code doesn't download them again.
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project

COPY models.toml ./
COPY packs ./packs
COPY src ./src
RUN uv sync --locked --no-dev

# Not root. /app stays root's, so nothing inside can change the code. Traces go to the home folder.
RUN useradd --create-home --uid 10001 belegt
USER belegt
ENV PATH="/app/.venv/bin:$PATH" \
    BELEGT_TRACE_FILE=/home/belegt/traces.jsonl \
    BELEGT_PACK=demo

EXPOSE 8000
# The index first: the first start embeds every passage, later starts only what changed.
CMD ["sh", "-c", "python -m belegt.search index \"$BELEGT_PACK\" && exec uvicorn belegt.api:app --factory --host 0.0.0.0 --port 8000"]
