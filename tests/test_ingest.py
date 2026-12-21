import copy
import json
import re
import unicodedata
from pathlib import Path

import pytest

from belegt.contract import Passage
from belegt.ingest import MAX_CHARS, split_document, tree, write_passages
from belegt.ingest.ris import in_force, xml_url
from belegt.ingest.tree import Node, Section, split
from belegt.packs import ROOT, Document, load_pack, passages_file

FIXTURES = Path(__file__).parent / "fixtures" / "ingest"
MARKS = re.compile("[▼►◄]")
SCREEN_READER = re.compile(r"\b(Absatz|Ziffer|Litera) eins\b|\bParagraph \d+")


def made_up(doc_id: str) -> Document:
    return Document(
        id=doc_id,
        title="Muster",
        publisher="Muster",
        version="2026-10-01",
        splitter="eurlex" if doc_id == "muster-eu" else "ris",
        republish=True,
        groups=["everyone"],
        url="https://example.invalid/muster",
    )


def passages(doc_id: str, notes: list[str] | None = None) -> list[Passage]:
    return split_document(made_up(doc_id), FIXTURES, [] if notes is None else notes)


def by_point(found: list[Passage], section: str) -> dict[str, Passage]:
    return {p.point: p for p in found if p.section == section}


@pytest.fixture
def small(monkeypatch):
    """Split the small samples the way long texts are split."""
    monkeypatch.setattr(tree, "SPLIT_ABOVE", 150)


# EUR-Lex


def test_eurlex_finds_articles_and_annexes_in_order():
    sections = list(dict.fromkeys(p.section for p in passages("muster-eu")))
    # The first annex has the id "anx_\xa0I": its name comes from the title instead.
    assert sections == ["Art. 1", "Art. 2", "Anhang I", "Anhang II", "Anhang III"]


def test_change_marks_and_footnote_marks_are_gone():
    found = passages("muster-eu")
    assert not any(MARKS.search(p.text) or "()" in p.text for p in found)
    text = "\n".join(p.text for p in found)
    assert "Die Hausverwaltung prüft jedes Gerät einmal im Jahr." in text
    assert "im Sinne der Richtlinie 99/1/EU;" in text


def test_an_exponent_stays_an_exponent():
    assert "mehr als 10^3 Watt" in "\n".join(p.text for p in passages("muster-eu"))


def test_a_letter_with_a_separate_accent_becomes_one_character():
    # "u" + combining diaeresis, as some sources send it, and "ü" are then the same text.
    assert tree.clean("Pru\u0308fung") == "Pr\u00fcfung"


def test_a_plain_paragraph_after_a_numbered_one_belongs_to_it(small):
    first = by_point(passages("muster-eu"), "Art. 2")["Abs. 1"]
    assert first.text.endswith("Das Ergebnis hängt eine Woche lang im Stiegenhaus aus.")


def test_a_long_paragraph_is_split_at_its_points_and_each_keeps_the_opening(small):
    art2 = by_point(passages("muster-eu"), "Art. 2")
    early, late = art2["Abs. 2 lit. a"], art2["Abs. 2 lit. b Ziff. i"]
    assert early.id == "muster-eu:art2:2.a"
    for p in early, late:
        assert p.text.startswith("(2) Die Bewohner melden der Hausverwaltung eine Störung\n")
    assert "24 Stunden" in early.text and "72 Stunden" not in early.text
    assert "b) innerhalb von 72 Stunden" in late.text and "i) wo die Störung" in late.text


def test_words_after_the_points_are_a_subparagraph_of_their_own(small):
    after = by_point(passages("muster-eu"), "Art. 2")["Abs. 2 UAbs. 2"]
    assert after.text.startswith("Abweichend von Unterabsatz 1 Buchstabe b")


def test_lettered_and_oddly_printed_paragraphs_are_paragraphs(small):
    art2 = by_point(passages("muster-eu"), "Art. 2")
    assert art2["Abs. 2a"].text.startswith("(2a) Fahrräder")
    assert art2["Abs. 2b"].text.startswith("2b. Kinderwagen")


def test_a_paragraph_quoted_into_another_law_is_not_one_of_ours(small):
    art2 = by_point(passages("muster-eu"), "Art. 2")
    assert "Abs. 5" not in art2
    assert art2["Abs. 3"].text.endswith("„(5) Der Hof bleibt nachts verschlossen.“")


def test_a_table_cell_that_spans_rows_is_repeated_in_each_row():
    annex = "\n".join(p.text for p in passages("muster-eu") if p.section == "Anhang I")
    assert "1. Keller | a) Waschküche | — Trockner" in annex
    assert "1. Keller | b) Heizraum | — Heizkessel nach der Norm, mit Abgasrohr" in annex
    assert "Fußnote" not in annex  # the text of a footnote is not part of the table


def test_annex_sections_hold_the_lines_below_them(small):
    annex = by_point(passages("muster-eu"), "Anhang II")
    assert set(annex) == {"Abschnitt A", "Abschnitt B"}
    assert annex["Abschnitt A"].text.startswith("Abschnitt A — Geräte mit Stecker\n2. Ein")
    assert "3. Ein Föhn" in annex["Abschnitt A"].text


def test_a_second_title_line_is_the_heading_and_a_part_title_joins_its_part():
    [annex] = [p for p in passages("muster-eu") if p.section == "Anhang III"]
    assert annex.heading == "Geräte im Garten"
    assert (
        annex.text == "Abschnitt 1\nGeräte mit Motor\nEin Rasenmäher wird vor dem Winter geleert."
    )


# RIS


def index() -> list[dict]:
    return json.loads((FIXTURES / "muster-at" / "index.json").read_text(encoding="utf-8"))


def ids(found: list[dict]) -> list[str]:
    return [r["Data"]["Metadaten"]["Technisch"]["ID"] for r in found]


def test_only_the_records_in_force_on_the_version_count_in_legal_order():
    assert ids(in_force(index(), "2026-10-01")) == [
        "NOR1001",  # § 0, the new one
        "NOR1003",  # § 1, the new one
        "NOR1005",  # § 3
        "NOR1004",  # § 3a
        "NOR1010",  # § 10, after § 3a and not after § 1
        "NOR1006",  # Anl. 1
        "NOR1007",  # Anl. 2
    ]
    assert ids(in_force(index(), "2026-01-01"))[:2] == ["NOR1000", "NOR1002"]


def test_two_records_in_force_for_one_section_is_an_error():
    found = index()
    twin = copy.deepcopy(found[0])
    twin["Data"]["Metadaten"]["Technisch"]["ID"] = "NOR9999"
    with pytest.raises(ValueError, match="two records of § 10"):
        in_force([*found, twin], "2026-10-01")


def test_records_without_law_text_are_skipped_and_reported():
    notes: list[str] = []
    found = passages("muster-at", notes)
    assert list(dict.fromkeys(p.section for p in found)) == ["§ 1", "§ 3", "§ 3a", "§ 10"]
    assert notes == [
        "§ 0: no law text in the XML, skipped",
        "Anl. 1: no law text in the XML, skipped",
        "Anl. 2: no law text in the XML, skipped",
    ]


def test_ris_text_keeps_its_hyphens_and_spaces_but_not_the_headings_above_it():
    first = next(p for p in passages("muster-at") if p.section == "§ 1")
    assert first.heading == "Zweck"
    assert first.text.startswith("(Verfassungsbestimmung) (1) Dieses Gesetz regelt")
    assert "im Muster-Haus." in first.text
    assert "Hauptstück" not in first.text and "§ 1." not in first.text


def test_flat_ris_lists_are_nested_again(small):
    meldung = by_point(passages("muster-at"), "§ 3")
    assert "24 Stunden" in meldung["Abs. 2 Z 1"].text
    report = meldung["Abs. 2 Z 3 lit. a"].text
    assert report.startswith("(2) Für die Meldung einer Störung haben die Bewohner")
    assert "\n3. nach einem Monat einen Bericht mit\na) einer Beschreibung" in report
    assert meldung["Abs. 2 Z 4"].text.endswith("4. auf Verlangen weitere Angaben")
    closing = meldung["Abs. 2 Schlussteil"].text
    assert closing.startswith("(2) Für die Meldung") and "Abweichend von Z 2" in closing


def test_the_xml_of_a_record_is_its_main_document():
    found = {r["Data"]["Metadaten"]["Technisch"]["ID"]: r for r in index()}
    assert xml_url(found["NOR1006"]) == "https://ogd.ris.example/NOR1006.xml"
    assert xml_url(found["NOR1010"]) == "https://ogd.ris.example/NOR1010.xml"


# Both


@pytest.mark.parametrize("doc_id", ["muster-eu", "muster-at"])
def test_passages_are_short_unique_and_not_empty(doc_id, small):
    found = passages(doc_id)
    assert len({p.id for p in found}) == len(found)
    assert all(p.text.strip() and len(p.text) <= MAX_CHARS for p in found)


def test_a_block_without_points_is_cut_between_sentences(monkeypatch):
    monkeypatch.setattr(tree, "SPLIT_ABOVE", 36)
    monkeypatch.setattr(tree, "MAX_CHARS", 40)
    body = Node(text="Der erste Satz steht hier. Der zweite folgt. Der dritte endet.")
    notes: list[str] = []
    found = split("x", Section("Art. 1", "art1", "", body), notes)
    assert [p.point for p in found] == ["Satz 1", "Satz 2–3"]
    assert [p.text for p in found] == [
        "Der erste Satz steht hier.",
        "Der zweite folgt. Der dritte endet.",
    ]
    assert notes == ["x Art. 1: cut between sentences into 2 parts"]


def fine(monkeypatch, closing: str) -> list[Passage]:
    """§ 9 (4) with two offences and a Schlussteil, long enough to be cut at its points."""
    monkeypatch.setattr(tree, "SPLIT_ABOVE", 60)
    offences = [
        Node(label="1.", point="Z 1", slug="1", text="sich nicht fristgerecht registriert,"),
        Node(label="2.", point="Z 2", slug="2", text="die Selbstdeklaration versäumt,"),
    ]
    paragraph = Node(label="(4)", point="Abs. 4", slug="4", text="Wer", children=offences)
    paragraph.children.append(Node(text=closing, kind="schluss"))
    return split("x", Section("§ 9", "par9", "Strafen", Node(children=[paragraph])), [])


def test_words_that_finish_the_sentence_end_every_point(monkeypatch):
    found = fine(monkeypatch, "ist mit Geldstrafe bis zu 50 000 EUR zu bestrafen.")
    assert [p.id for p in found] == ["x:par9:4.1", "x:par9:4.2"]
    assert found[0].text == (
        "(4) Wer\n1. sich nicht fristgerecht registriert,\n"
        "ist mit Geldstrafe bis zu 50 000 EUR zu bestrafen."
    )
    assert found[1].text.endswith("versäumt,\nist mit Geldstrafe bis zu 50 000 EUR zu bestrafen.")


def test_a_schlussteil_that_starts_a_new_sentence_stays_a_passage_of_its_own(monkeypatch):
    found = fine(monkeypatch, "Abweichend von Z 2 gilt die Frist nicht.")
    assert [p.point for p in found] == ["Abs. 4 Z 1", "Abs. 4 Z 2", "Abs. 4 Schlussteil"]
    assert found[0].text == "(4) Wer\n1. sich nicht fristgerecht registriert,"


def test_splitting_twice_gives_the_same_bytes(tmp_path):
    for doc_id in "muster-eu", "muster-at":
        write_passages(tmp_path / "1.jsonl", passages(doc_id))
        write_passages(tmp_path / "2.jsonl", passages(doc_id))
        first = (tmp_path / "1.jsonl").read_bytes()
        assert first == (tmp_path / "2.jsonl").read_bytes()
        assert b"\r\n" not in first


# The committed passages of the real laws

PACK = load_pack("eu-recht")


def committed(doc_id: str) -> list[Passage]:
    doc = next(d for d in PACK.documents if d.id == doc_id)
    lines = passages_file(PACK, doc).read_text(encoding="utf-8").splitlines()
    return [Passage.model_validate_json(line) for line in lines]


@pytest.mark.parametrize(
    "doc_id, articles, annexes",
    [("nis2", 46, 3), ("dsgvo", 99, 0), ("ki-vo", 119, 14), ("dora", 64, 0)],
)
def test_every_article_and_annex_of_an_eu_text_is_there(doc_id, articles, annexes):
    sections = {p.section for p in committed(doc_id)}
    assert len({s for s in sections if s.startswith("Art. ")}) == articles
    assert len({s for s in sections if s.startswith("Anhang ")}) == annexes
    assert all(s.startswith(("Art. ", "Anhang ")) for s in sections)


def test_every_paragraph_sign_of_the_nisg_is_there():
    expected = {f"§ {n}" for n in range(1, 52)} | {"§ 3a", "§ 3b"}
    assert {p.section for p in committed("nisg")} == expected


def test_nis2_article_23_4_has_both_deadlines_each_with_its_opening_sentence():
    art23 = by_point(committed("nis2"), "Art. 23")
    early, late = art23["Abs. 4 lit. a"].text, art23["Abs. 4 lit. b"].text
    assert "24 Stunden" in early and "72 Stunden" not in early
    assert "72 Stunden" in late and "24 Stunden" not in late
    for text in early, late:
        assert text.startswith("(4) Die Mitgliedstaaten stellen sicher, dass die betreffenden")


def test_each_offence_in_nisg_45_4_says_what_it_costs():
    found = committed("nisg")
    offences = [p for p in found if p.section == "§ 45" and p.point.startswith("Abs. 4 Z ")]
    assert len(offences) == 19
    assert all(p.text.endswith("bis zu 100 000 EUR zu bestrafen.") for p in offences)
    assert "Abs. 4 Schlussteil" not in {p.point for p in found if p.section == "§ 45"}


def test_ai_act_article_113_has_the_dates_as_amended():
    text = "\n".join(p.text for p in committed("ki-vo") if p.section == "Art. 113")
    assert "2. Dezember 2027" in text and "2. August 2028" in text


@pytest.mark.parametrize("doc_id", [d.id for d in PACK.documents])
def test_committed_passages_are_clean_short_and_unique(doc_id):
    found = committed(doc_id)
    assert found and len({p.id for p in found}) == len(found)
    for p in found:
        assert p.doc_id == doc_id and p.text.strip(), p.id
        assert len(p.text) <= MAX_CHARS, p.id
        assert not MARKS.search(p.text), p.id
        assert unicodedata.normalize("NFC", p.text) == p.text, p.id
        # Words RIS prints for screen readers only: "Absatz eins", "Paragraph 44,"
        assert not SCREEN_READER.search(p.text), p.id


@pytest.mark.parametrize("doc_id", [d.id for d in PACK.documents])
def test_committed_passages_are_what_the_downloads_split_into(doc_id, tmp_path):
    raw = ROOT / "data" / PACK.name / "raw"
    doc = next(d for d in PACK.documents if d.id == doc_id)
    if not (raw / f"{doc_id}.xhtml").exists() and not (raw / doc_id).exists():
        pytest.skip("needs the downloads: uv run python -m belegt.ingest eu-recht")
    write_passages(tmp_path / "fresh.jsonl", split_document(doc, raw, []))
    assert (tmp_path / "fresh.jsonl").read_bytes() == passages_file(PACK, doc).read_bytes()
