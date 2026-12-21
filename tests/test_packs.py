from pathlib import Path

import pytest
from pydantic import ValidationError

from belegt.contract import Passage
from belegt.packs import PACKS_DIR, Document, load_pack, passages_file, read_passages

BASE = {"id": "x", "title": "x", "publisher": "x", "version": "1", "splitter": "pages"}
BASE |= {"groups": ["everyone"]}


@pytest.mark.parametrize("name", [p.parent.name for p in PACKS_DIR.glob("*/pack.toml")])
def test_every_pack_loads_with_unique_ids(name):
    ids = [d.id for d in load_pack(name).documents]
    assert ids and len(ids) == len(set(ids))


def test_a_document_has_exactly_one_source():
    with pytest.raises(ValidationError, match="either path or url"):
        Document(**BASE, republish=True)


def test_republishing_is_always_a_decision():
    with pytest.raises(ValidationError, match="republish"):
        Document(**BASE, path="x.md")


def test_text_we_may_not_republish_stays_out_of_the_repo():
    pack = load_pack("demo")
    kept = Document(**BASE, path="x.md", republish=True)
    private = Document(**BASE, path="x.md", republish=False)
    assert passages_file(pack, kept, Path("r")) == Path("r/packs/demo/passages/x.jsonl")
    assert passages_file(pack, private, Path("r")) == Path("r/data/demo/x.jsonl")


def test_split_documents_are_read_back(tmp_path):
    demo = load_pack("demo")
    pack = demo.model_copy(update={"documents": demo.documents[:1]})
    with pytest.raises(FileNotFoundError, match="belegt.ingest demo"):
        read_passages(pack, tmp_path)
    passage = Passage(id="a", doc_id="hausordnung", section="§ 1", text="Größe\u2028neu")
    file = passages_file(pack, pack.documents[0], tmp_path)
    file.parent.mkdir(parents=True)
    file.write_text(passage.model_dump_json() + "\n  \n", encoding="utf-8")
    assert read_passages(pack, tmp_path) == [passage]
