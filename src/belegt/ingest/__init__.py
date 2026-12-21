"""Documents to passages: download the originals into data/, split them, write .jsonl files.

    uv run python -m belegt.ingest eu-recht

Downloading and splitting are separate steps. A second run splits the files it downloaded
before, so it needs no internet and gives the same passages, byte for byte.
"""

import json
import time
from pathlib import Path

import httpx

from ..contract import Passage
from ..packs import ROOT, Document, load_pack, passages_file
from .eurlex import split_eurlex
from .ris import in_force, records, split_ris, xml_url
from .tree import MAX_CHARS, split

__all__ = ["MAX_CHARS", "ingest", "split_document", "write_passages"]

EURLEX_HEADERS = {"Accept": "application/xhtml+xml", "Accept-Language": "deu"}


def ingest(name: str, fresh: bool = False, root: Path = ROOT) -> list[str]:
    """Split every EUR-Lex and RIS document of a pack. Returns what to tell the person."""
    pack = load_pack(name, root / "packs")
    report = []
    with httpx.Client(timeout=httpx.Timeout(60, connect=10), follow_redirects=True) as client:
        for doc in pack.documents:
            if doc.splitter not in {"eurlex", "ris"}:
                report.append(f"{doc.id}: splitter {doc.splitter!r} is not done here, skipped")
                continue
            raw = root / "data" / pack.name / "raw"
            download(doc, raw, client, fresh)
            notes: list[str] = []
            passages = split_document(doc, raw, notes)
            target = passages_file(pack, doc, root)
            write_passages(target, passages)
            sections = len({p.section for p in passages})
            report.append(
                f"{doc.id}: {sections} sections, {len(passages)} passages -> "
                f"{target.relative_to(root).as_posix()}"
            )
            report += [f"  {n}" for n in notes]
    return report


def split_document(doc: Document, raw: Path, notes: list[str]) -> list[Passage]:
    """The passages of one downloaded document. Needs no internet."""
    if doc.splitter == "eurlex":
        sections = split_eurlex((raw / f"{doc.id}.xhtml").read_bytes())
    else:
        folder = raw / doc.id
        found = json.loads((folder / "index.json").read_text(encoding="utf-8"))
        sections = []
        for record in in_force(found, doc.version):
            record_id = record["Data"]["Metadaten"]["Technisch"]["ID"]
            section = split_ris((folder / f"{record_id}.xml").read_bytes())
            if section is None:
                name = record["Data"]["Metadaten"]["Bundesrecht"]["BrKons"]
                notes.append(f"{name['ArtikelParagraphAnlage']}: no law text in the XML, skipped")
            else:
                sections.append(section)
    return [p for s in sections for p in split(doc.id, s, notes)]


def write_passages(target: Path, passages: list[Passage]) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    # newline="\n": the same bytes on Windows and Linux
    with target.open("w", encoding="utf-8", newline="\n") as f:
        f.writelines(p.model_dump_json() + "\n" for p in passages)


def download(doc: Document, raw: Path, client: httpx.Client, fresh: bool = False) -> None:
    if doc.url is None:
        raise ValueError(f"{doc.id} has no url to download")
    if doc.splitter == "eurlex":
        target = raw / f"{doc.id}.xhtml"
        if fresh or not target.exists():
            _save(target, _get(client, doc.url, EURLEX_HEADERS))
        return
    folder = raw / doc.id
    index = folder / "index.json"
    if fresh or not index.exists():
        found = _ris_search(client, doc.url)
        _save(index, json.dumps(found, ensure_ascii=False, indent=1).encode("utf-8"))
    for record in json.loads(index.read_text(encoding="utf-8")):
        target = folder / f"{record['Data']['Metadaten']['Technisch']['ID']}.xml"
        if fresh or not target.exists():
            url = xml_url(record)
            # The same file is also on www.ris.bka.gv.at. ogd.ris.bka.gv.at often stops answering.
            _save(target, _get(client, url, mirror=url.replace("//ogd.ris.", "//www.ris.")))


def _ris_search(client: httpx.Client, url: str) -> list[dict]:
    """Every record of the search, page by page."""
    found: list[dict] = []
    page = 1
    while True:
        answer = json.loads(_get(client, f"{url}&DokumenteProSeite=OneHundred&Seitennummer={page}"))
        batch = records(answer)
        found += batch
        total = int(answer["OgdSearchResult"]["OgdDocumentResults"]["Hits"]["#text"])
        if not batch or len(found) >= total:
            return found
        page += 1


def _get(
    client: httpx.Client,
    url: str,
    headers: dict[str, str] | None = None,
    mirror: str | None = None,
) -> bytes:
    """GET with three tries. With a mirror: a short first try, then the mirror."""
    for attempt in range(3):
        try:
            if mirror and attempt == 0:
                response = client.get(url, headers=headers, timeout=15)
            else:
                response = client.get(mirror or url, headers=headers)
            if response.status_code < 500 or attempt == 2:
                response.raise_for_status()
                return response.content
        except httpx.TransportError:
            if attempt == 2:
                raise
        time.sleep(2 * (attempt + 1))
    raise AssertionError("unreachable")


def _save(target: Path, content: bytes) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(content)
