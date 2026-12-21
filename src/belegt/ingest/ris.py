"""Split an Austrian law from the RIS interface: one XML record per paragraph sign (§).

The search answer lists every record of the law, old versions included. We keep the ones in
force on the pack's `version`. In a record, only the part after the heading "Text" is law:
paragraphs are `<absatz typ="abs">` starting with "(1)", and lists are `<liste>`. Lists are
flat in the XML: the points a) to d) under Z 4 come as a sibling list after Z 4, so the
nesting is rebuilt from the kind of label ("1.", "a)", "aa)").
"""

import re
import xml.etree.ElementTree as ET
from typing import Any

from .tree import Node, Section, clean

NS = "{http://www.bka.gv.at}"
# "(1)", or "(Verfassungsbestimmung) (1)" in front of a constitutional provision
_PARAGRAPH = re.compile(r"(\((?:Verfassungs|Grundsatz)bestimmung\)\s*)?\((\d+[a-z]*)\)\s*")
_NAME = re.compile(r"(§|Anl\.)\s*(\d+)\s*([a-z]*)")


def records(answer: dict[str, Any]) -> list[dict[str, Any]]:
    """The records in one page of the search answer. A single hit comes without a list."""
    found = answer["OgdSearchResult"]["OgdDocumentResults"].get("OgdDocumentReference", [])
    return found if isinstance(found, list) else [found]


def in_force(found: list[dict[str, Any]], version: str) -> list[dict[str, Any]]:
    """One record per section: the one in force on `version` (YYYY-MM-DD), in legal order."""
    chosen: dict[str, dict[str, Any]] = {}
    for record in found:
        meta = record["Data"]["Metadaten"]["Bundesrecht"]["BrKons"]
        start, end = meta.get("Inkrafttretensdatum"), meta.get("Ausserkrafttretensdatum")
        if (start and start > version) or (end and end < version):
            continue
        name = clean(meta["ArtikelParagraphAnlage"])
        if name in chosen:
            raise ValueError(f"two records of {name} are in force on {version}")
        chosen[name] = record
    return [chosen[n] for n in sorted(chosen, key=_order)]


def xml_url(record: dict[str, Any]) -> str:
    content = record["Data"]["Dokumentliste"]["ContentReference"]
    if isinstance(content, list):  # an annex also lists its PDF
        content = next(c for c in content if c["ContentType"] == "MainDocument")
    urls = content["Urls"]["ContentUrl"]
    urls = urls if isinstance(urls, list) else [urls]
    return next(u["Url"] for u in urls if u["DataType"] == "Xml")


def split_ris(xml: bytes) -> Section | None:
    """One section, or None if the record holds no law text (a table of contents, a PDF)."""
    root = ET.fromstring(xml)
    name = heading = ""
    in_text = False
    body = Node()
    paragraph = body
    for e in root.iter(f"{NS}abschnitt"):
        for child in e:
            tag = child.tag.removeprefix(NS)
            if tag == "ueberschrift" and child.get("typ") == "titel":
                in_text = (child.text or "").strip() == "Text"
            elif child.get("ct") == "artikel_anlage":
                name = clean("".join(child.itertext()))
            elif not in_text:
                continue
            elif tag == "ueberschrift":
                # The "para" heading names the §. "g1", "g2" are the part of the law above it.
                if child.get("typ") == "para" and not heading:
                    heading = clean("".join(child.itertext()))
            elif tag == "absatz" and child.get("typ") != "erltext":  # erltext: a note
                text = _inline(child)
                found = _PARAGRAPH.match(text)
                if re.fullmatch(r"\(Anm\.:[^)]*\)", text):  # only a note: "(Anm.: als PDF …)"
                    continue
                if found:
                    label = f"{found[1] or ''}({found[2]})"
                    paragraph = Node(label=label, point=f"Abs. {found[2]}", slug=found[2])
                    paragraph.text = text[found.end() :]
                    body.children.append(paragraph)
                elif text:
                    _add_text(paragraph, text)
            elif tag == "liste":
                _list(child, paragraph)
    if not body.text and not body.children:
        return None
    found = _NAME.fullmatch(name)
    if not found:
        raise ValueError(f"unexpected section name {name!r}")
    slug = ("par" if found[1] == "§" else "anl") + found[2] + found[3]
    return Section(section=name, slug=slug, heading=heading, body=body)


def _order(name: str) -> tuple[int, int, str]:
    found = _NAME.fullmatch(name)
    if not found:
        return (2, 0, name)
    return (0 if found[1] == "§" else 1, int(found[2]), found[3])


def _add_text(node: Node, text: str) -> None:
    if not node.text and not node.children:
        node.text = text
    else:
        node.children.append(Node(text=text))


def _inline(e: ET.Element) -> str:
    return clean(_words(e))


def _words(e: ET.Element) -> str:
    parts = [e.text or ""]
    for child in e:
        tag = child.tag.removeprefix(NS)
        if tag in {"gldsym", "symbol"}:  # "§ 23." and "1.": the § is the section, "1." a label
            pass
        elif tag == "gdash":  # a hyphen that must not break the line: "NIS-2-Richtlinie"
            parts.append("-")
        elif tag == "br":
            parts.append(" ")
        else:
            parts.append(_words(child))
        parts.append(child.tail or "")
    return "".join(parts)


def _kind(label: str) -> str:
    if re.fullmatch(r"\d+[a-z]*\.", label):
        return "Z"
    if re.fullmatch(r"([a-z])\1\)", label):
        return "sublit."
    if re.fullmatch(r"[a-z]\)", label):
        return "lit."
    return label  # a dash, or something unexpected: cited as printed


def _list(liste: ET.Element, parent: Node) -> None:
    open_: list[tuple[str, Node]] = []  # the chain of points the next one may belong under
    dashes: dict[int, int] = {}
    for e in liste.iter():
        tag = e.tag.removeprefix(NS)
        if tag == "listelem":
            symbol = e.find(f"{NS}symbol")
            label = clean(symbol.text or "") if symbol is not None else ""
            kind = _kind(label)
            if kind in [k for k, _ in open_]:  # a sibling of an open point: close the deeper ones
                while open_[-1][0] != kind:
                    open_.pop()
                open_.pop()
            holder = open_[-1][1] if open_ else parent
            point = Node(label=label, text=_inline(e))
            if kind in {"Z", "lit.", "sublit."}:
                name = label.strip(".)")
                point.point, point.slug = f"{kind} {name}", name
            else:
                dashes[id(holder)] = dashes.get(id(holder), 0) + 1
                number = dashes[id(holder)]
                point.point, point.slug = f"Spiegelstr. {number}", f"s{number}"
            holder.children.append(point)
            open_.append((kind, point))
        elif tag == "schlussteil":  # the words after a list, closing the paragraph
            parent.children.append(Node(text=_inline(e), kind="schluss"))
            open_ = []
