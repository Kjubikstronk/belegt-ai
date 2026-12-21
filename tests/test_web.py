"""The page in src/belegt/web/: served next to the API, safe with text from documents."""

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from belegt.api import WEB, demo
from belegt.packs import load_pack

ROOT = Path(__file__).resolve().parents[1]
client = TestClient(demo())


def read(name: str) -> str:
    return (WEB / name).read_text(encoding="utf-8")


@pytest.mark.parametrize("path", ["/", "/index.html", "/app.js", "/style.css"])
def test_page_files_revalidate_and_reuse_unchanged_content(path):
    first = client.get(path)
    assert first.status_code == 200
    assert first.headers.get("cache-control") == "no-cache"

    unchanged = client.get(path, headers={"If-None-Match": first.headers["etag"]})
    assert unchanged.status_code == 304
    assert unchanged.content == b""
    assert unchanged.headers["cache-control"] == "no-cache"

    stale = client.get(path, headers={"If-None-Match": '"old-version"'})
    assert stale.status_code == 200 and stale.content == first.content


def test_the_page_is_served_next_to_the_api():
    page = client.get("/")
    assert page.status_code == 200
    assert page.headers["content-type"].startswith("text/html")
    assert 'src="app.js"' in page.text
    # A browser refuses a script served as text/plain, which Windows sometimes does.
    assert "javascript" in client.get("/app.js").headers["content-type"]
    assert client.get("/style.css").headers["content-type"].startswith("text/css")
    assert client.get("/api/health").json() == {"status": "ok"}
    assert client.get("/docs").status_code == 200
    assert (
        client.post(
            "/api/ask", json={"question": "Ist laute Arbeit am Sonntag erlaubt?"}
        ).status_code
        == 200
    )
    assert client.get("/nothing-here").status_code == 404


def test_the_page_loads_nothing_from_another_server():
    for file in WEB.iterdir():
        text = file.read_text(encoding="utf-8")
        assert not re.search(r"https?://|(src|href)=\"//", text), (
            f"{file.name} names another server"
        )
    page = read("index.html")
    assert "default-src 'self'" in page  # and the browser enforces it
    assert re.findall(r'fetch\("(/[^"]*)"|fetch\(`(/[^`]*)`', read("app.js"))
    assert not re.search(r"fetch\((?![\"`]/|path\))", read("app.js")), "fetch only our own /api"


def test_text_from_documents_and_models_never_goes_in_as_html():
    script = read("app.js")
    for way in (
        "innerHTML",
        "outerHTML",
        "insertAdjacentHTML",
        "document.write",
        "eval(",
        "Function(",
    ):
        assert way not in script, way


def test_structure_logic_and_looks_stay_apart():
    page = read("index.html")
    assert not re.search(r"<script(?![^>]*\bsrc=)", page), "no script inside the page"
    assert "<style" not in page and " style=" not in page, "looks belong in style.css"
    assert ".style." not in read("app.js"), "looks belong in style.css"
    assert read("style.css").index(":root") < read("style.css").index("body")  # variables first


def test_each_pack_offers_examples_that_are_not_eval_questions():
    asked = {
        json.loads(line)["question"]
        for file in (ROOT / "evals").glob("*/*.jsonl")
        for line in file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    for name in ("demo", "eu-recht"):
        examples = load_pack(name).examples
        assert examples, name
        assert not set(examples) & asked, f"{name}: an example is an eval question"
    assert client.get("/api/pack").json()["examples"] == load_pack("demo").examples


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js for the page's logic")
def test_the_pages_logic():
    # Files by name, not the folder: Node 20 searches a folder, newer versions read globs.
    files = [p.relative_to(ROOT).as_posix() for p in (ROOT / "tests" / "web").glob("*.test.js")]
    assert files, "no *.test.js in tests/web/"
    run = subprocess.run(
        ["node", "--test", *sorted(files)], cwd=ROOT, capture_output=True, text=True, timeout=60
    )
    assert run.returncode == 0, run.stdout + run.stderr
