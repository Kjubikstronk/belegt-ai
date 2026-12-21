# Belegt

Ask a question in German and read the highlighted passage beside the answer. Belegt checks each quote against the source text before showing it. A matching quote can still be interpreted incorrectly.

[Watch the short demo](docs/demo.gif) · [Try it locally](#try-it) · [Compare retrieval methods](#retrieval-results)

## How it works

The Python service splits documents into passages with section references. PostgreSQL and pgvector retrieve relevant passages. A local language model drafts an answer, and Python checks its citations. FastAPI serves the API and the German interface together.

The default models run locally through Ollama. [Model settings](models.toml) also support OpenAI-compatible endpoints. Paid models are blocked by default.

## Document packs

| Pack | What's in it |
|---|---|
| `eu-recht` | NIS 2, Austria's NISG 2026, GDPR, AI Act, DORA (in German) |
| `demo` | Made-up house rules, for trying it out and for the tests |

## Try it

Install [uv](https://docs.astral.sh/uv/) and run these commands from the repository root. The demo searches by keyword and quotes the best match. It needs no model, database or API key.

```
uv sync
uv run uvicorn belegt.api:demo --factory
```

Open <http://127.0.0.1:8000/>. Try “Ist laute Arbeit am Sonntag erlaubt?” to see the highlighted rule. Then ask “Wie hoch ist die Miete?” to see what happens when the demo finds no match. [Replay both questions](docs/demo.gif) or explore the [API](http://127.0.0.1:8000/docs).

### With a real model

Install [Ollama](https://ollama.com) and [Docker](https://docs.docker.com/get-started/get-docker/), copy `.env.example` to `.env`, then:

```
ollama pull qwen3.5:4b
ollama pull qwen3-embedding:0.6b
docker compose up -d db
uv run --env-file .env python -m belegt.search index demo
uv run --env-file .env uvicorn belegt.api:app --factory
```

The database is Postgres with pgvector. `index` puts each passage into it with its embedding, so the search finds passages by meaning: "Hund" finds the rule about "Hunde". For the laws, set `BELEGT_PACK=eu-recht` in `.env` and run `index eu-recht`. When the passages or the embedding model change later, for example after a `git pull`, the search stops and asks you to run `index` again.

### With Docker, in one command

With [Ollama](https://ollama.com) running and both models pulled (`ollama pull qwen3.5:4b`, `ollama pull qwen3-embedding:0.6b`), `docker compose up --build` starts the database and the page at <http://127.0.0.1:8000/>. The first start puts the passages into the index, later starts only what changed. Keep `--build`: without it, Docker reuses the image it built before, so after a `git pull` the old code and the old passages keep running. Ollama stays on your computer: the container reaches it at `host.docker.internal`, and `BELEGT_OLLAMA_URL` in `.env` changes that. Tried with Docker Desktop. On Linux, Ollama must listen on an address the container can reach (`OLLAMA_HOST`), which is not tested yet.

### From an AI assistant

Belegt is also an MCP server with two read-only tools, `search` and `read_passage`. In Claude Code, for example:

```
claude mcp add belegt -- uv run --directory /path/to/belegt python -m belegt.mcp demo
```

The assistant gets passages with their source and writes the answer itself, so the quote check doesn't apply there. For the laws (`python -m belegt.mcp` without `demo`) the server searches by meaning like the page, so it needs the database and `index eu-recht` from above.

### Who may read what

Each document in `pack.toml` names the groups that may read it (`groups = ["everyone"]` for the laws). The demo ships with fictional roles in [users.example.toml](packs/demo/users.example.toml). When running from source, an optional `packs/<pack>/users.toml` replaces the examples. Git and Docker ignore this local file. The API reads the person from the `X-Belegt-User` header, the MCP server from `--user`. Passages a person may not read are left out inside the search, so the model never sees them. A hidden document gets the same reply as one that doesn't exist. There is no sign-in: the name is taken as given.

The demo has one closed document, the property manager's notes. Ask “Wie hoch ist die Miete?” with and without the header:

```
curl -X POST http://127.0.0.1:8000/api/ask -H "Content-Type: application/json" -H "X-Belegt-User: hausverwaltung" -d '{"question": "Wie hoch ist die Miete?"}'
```

In Windows PowerShell 5.1, `curl` is a different command, and `curl.exe` loses the quotes inside the JSON. Use this there instead:

```
Invoke-RestMethod -Method Post http://127.0.0.1:8000/api/ask -ContentType "application/json; charset=utf-8" -Headers @{"X-Belegt-User" = "hausverwaltung"} -Body '{"question": "Wie hoch ist die Miete?"}'
```

## Retrieval results

How often did the expected section appear first or among the first five passages? These runs use the same 20 answerable German questions from the **development set**. Each row links to the recorded results.

| Search method | First | Top five |
|---|---:|---:|
| [In-memory keyword search](evals/results/20261219T005903Z_eu-recht_dev_baseline.json) | 4/20 | 6/20 |
| [PostgreSQL word search](evals/results/20261219T005929Z_eu-recht_dev_baseline.json) | 13/20 | 17/20 |
| [Semantic search with BGE-M3](evals/results/20261219T010050Z_eu-recht_dev_baseline.json) | 13/20 | 19/20 |
| [Combined search](evals/results/20261219T010058Z_eu-recht_dev_baseline.json) | 13/20 | 18/20 |

Semantic search found two more expected sections in the top five than PostgreSQL word search. Both ranked the expected section first on 13 questions. The semantic search missed the expected section for the question about when high-risk AI obligations apply (q13).

**What the numbers leave out.** These runs used a baseline that quotes the first hit without a chat model. In the semantic run it returned an answer for all five questions labeled unanswerable (q21–q25). For example, it quoted a passage when asked for a registration fee the documents did not specify. Finding related text does not establish that it answers the question.

To repeat the keyword run after setup, use the following command.

```
uv run python -m belegt.evals eu-recht --split dev --search keyword
```

For the other runs, start the database and Ollama as above, pull BGE-M3 and index the laws. The evaluator writes a new JSON file in `evals/results/` for each run.

```
uv run --env-file .env python -m belegt.search index eu-recht
uv run --env-file .env python -m belegt.evals eu-recht --split dev --search words
uv run --env-file .env python -m belegt.evals eu-recht --split dev --search meaning
uv run --env-file .env python -m belegt.evals eu-recht --split dev --search both
```

### Questions that need two laws

"We are a bank and customer data leaked: what do we report under DORA, and by when under the GDPR?" One search for that question finds DORA passages only. With `--searches 4`, the model first names the laws the question needs, each of them is searched, and the answer goes through the same quote check.

```
uv run --env-file .env python -m belegt.evals eu-recht --search meaning --model qwen-4b --searches 4 --questions multi_law.jsonl
```

| Ten questions that need two laws, qwen3.5:4b | Both laws cited | Median seconds, dev / test |
|---|---:|---:|
| One search ([dev](evals/results/20261219T125532Z_eu-recht_dev_qwen-4b.json), [test](evals/results/20261219T130513Z_eu-recht_test_qwen-4b.json)) | 2/10 | 4.4 / 3.3 |
| Search per law ([dev](evals/results/20261219T125706Z_eu-recht_dev_qwen-4b.json), [test](evals/results/20261219T130633Z_eu-recht_test_qwen-4b.json)) | 6/10 | 7.6 / 7.4 |

Ten questions are few: one question is 10 points. The page uses one search by default. With a local model and at least two readable documents, leave the document picker on “Allen Dokumenten” and check “Mehrere Dokumente gezielt durchsuchen” to try the slower search per law. It makes one extra planning call and runs up to four searches.

API clients can set `"multi_search": true` on `POST /api/ask` when `GET /api/pack` returns `multi_search_available`. The selection must include at least two readable documents. Otherwise the API returns HTTP 409. The model-free demo always uses one search.

## Limitations

- Belegt searches the versions in the selected pack. Later amendments require an updated pack and index.
- Quote matching checks wording. It cannot establish whether a rule applies to your circumstances. Check the original source before relying on an answer.
- The development set is small and used during development. These retrieval scores do not measure answer accuracy on unseen questions.

## Tests

`uv run pytest` needs nothing else. `uv run pytest -m live` also asks the real models and the database (`ollama pull qwen3-embedding:0.6b`, `docker compose up -d db`).

## Good to know

- This is a private learning project, not legal advice. Only the Official Journal and the Bundesgesetzblatt are binding.
- EU texts: EUR-Lex, © European Union. Austrian law: RIS.
- Built with AI coding agents, planned, checked and decided by me.
