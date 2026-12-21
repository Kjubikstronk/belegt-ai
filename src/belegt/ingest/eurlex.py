"""Split a consolidated EUR-Lex text into articles and annexes.

The input is the XHTML that publications.europa.eu sends for `Accept: application/xhtml+xml`.
It is well-formed XML, so the standard library reads it. What matters in it:

- an article is `<div id="art_23">`, an annex `<div id="anx_III">`
- a paragraph is `<div class="norm">` that starts with `<span class="no-parag">(4)</span>`;
  a plain `<p class="norm">` after it is a further subparagraph of the same paragraph
- a point is `<div class="grid-container grid-list">`: the label in the first column, the text
  in the second, and the points below it nested inside
- change marks of the consolidation (▼M1, ►C1 … ◄) and footnote links are dropped
"""

import re
import xml.etree.ElementTree as ET

from .tree import Node, Section, clean, line, render

NS = "{http://www.w3.org/1999/xhtml}"
_SKIP = {"modref", "arrow"}  # the lines that only hold a change mark: "▼M1", "►B"
_BLOCK = {"p", "div", "table", "tbody", "thead", "tr", "td", "th", "hr", "col", "colgroup"}
_MARK = re.compile(r"[▼►◄][A-Z]*\d*")
_PARAGRAPH = re.compile(r"\(?(\d+[a-z]*)[.)]")  # "(4)", "(2a)", and once "1b."
_LABEL = re.compile(r"\(?(?:\d+[a-z]*|[a-z]{1,3})[.)]|[—–-]")
_HEADING = re.compile(r"(\d+[a-z]*\.|[a-z]\))\s+(.+)", re.S)
_PART = re.compile(r"(Abschnitt|Teil)\s+([A-Z0-9]+)\b")
_ROMAN = re.compile(r"[ivx]+")


def split_eurlex(xhtml: bytes) -> list[Section]:
    root = ET.fromstring(xhtml)
    sections = []
    for e in root.iter():
        name = e.get("id") or ""
        if re.fullmatch(r"art_\d+[a-z]*", name):
            sections.append(_article(e))
        elif re.fullmatch(r"anx_[^.]+", name):
            sections.append(_annex(e))
    return sections


def _tag(e: ET.Element) -> str:
    return e.tag.removeprefix(NS)


def _classes(e: ET.Element) -> set[str]:
    return set((e.get("class") or "").split())


def _article(e: ET.Element) -> Section:
    number = e.get("id", "").removeprefix("art_")
    title = e.find(f"{NS}div[@class='eli-title']")
    body = Node()
    paragraph = body
    for child in e:
        if _classes(child) & {"title-article-norm", "eli-title", *_SKIP}:
            continue
        marker = child.find(f"{NS}span[@class='no-parag']") if _tag(child) == "div" else None
        if marker is None:
            paragraph.children += _block(child)
            continue
        label = clean(marker.text or "")
        content = _blocks(child, skip=marker)
        found = _PARAGRAPH.fullmatch(label)
        if found:
            paragraph = Node(label=label, point=f"Abs. {found[1]}", slug=found[1])
            _fill(paragraph, content)
            body.children.append(paragraph)
        else:
            # „(5) …: a paragraph quoted into another law (Art. 105-109 AI Act), not one of ours.
            quoted = Node(label=label)
            _fill(quoted, content)
            paragraph.children.append(Node(text=render(quoted)))
    _name_points(body)
    return Section(
        section=f"Art. {number}",
        slug=f"art{number}",
        heading=clean("".join(title.itertext())) if title is not None else "",
        body=body,
    )


def _annex(e: ET.Element) -> Section:
    number = heading = ""
    nodes: list[Node] = []
    for child in e:
        classes = _classes(child)
        if "title-annex-1" in classes and not number:  # "ANHANG I"; the id has "anx_\xa0I"
            number = clean("".join(child.itertext())).split()[-1]
        elif "title-annex-1" in classes:  # a second title line, as in AI Act Annex X
            heading = clean("".join(child.itertext()))
        elif "title-annex-2" in classes:
            heading = clean("".join(child.itertext()))
        else:
            nodes += _block(child)
    body = Node(children=_nest_headings(nodes))
    _name_points(body)
    return Section(
        section=f"Anhang {number}", slug=f"anhang-{number.lower()}", heading=heading, body=body
    )


def _fill(node: Node, content: list[Node]) -> None:
    """A node's own text is its first plain block. Everything after it is a child."""
    if content and not content[0].point and not content[0].label and content[0].kind == "text":
        node.text = content.pop(0).text
    node.children += content


def _blocks(container: ET.Element, skip: ET.Element | None = None) -> list[Node]:
    """The content of an element as nodes: its blocks, with loose text between them."""
    nodes: list[Node] = []
    words = [container.text or ""]

    def flush() -> None:
        text = clean("".join(words))
        words.clear()
        if text:
            nodes.append(Node(text=text))

    for child in container:
        if child is skip:
            words.append(child.tail or "")
        elif _tag(child) in _BLOCK:
            flush()
            nodes += _block(child)
            words.append(child.tail or "")
        else:
            words.append(_inline(child) + (child.tail or ""))
    flush()
    return nodes


def _block(e: ET.Element) -> list[Node]:
    classes, tag = _classes(e), _tag(e)
    if classes & _SKIP or tag in {"hr", "col", "colgroup"}:
        return []
    if "grid-list" in classes:
        return [_point(e)]
    if tag == "table":
        return [_table(e)]
    if any(_tag(c) == "a" and re.fullmatch(r"E\d+", c.get("id") or "") for c in e):
        return []  # the text of a footnote, inside an annex table
    if tag != "p":
        return _blocks(e)
    head = clean(e.text or "")
    level = next((c[-1] for c in classes if c.startswith("title-gr-seq-level-")), "")
    if level.isdigit():  # a heading in an annex: "1. Einleitung", "Abschnitt A"
        text = clean(_inline(e))
        return [Node(text=text, kind=f"h{level}")] if text else []
    if _LABEL.fullmatch(head) and len(e) and _tag(e[0]) == "span" and not (e[0].text or "").strip():
        # <p>2.<span/>Richtlinie …</p>: a numbered line, as in the list of laws in AI Act Annex I
        rest = clean("".join(_inline(c) + (c.tail or "") for c in e))
        return [Node(label=head, text=rest)]
    text = clean(_inline(e))
    return [Node(text=text)] if text else []


def _point(e: ET.Element) -> Node:
    columns = [c for c in e if _tag(c) == "div"]
    label = clean("".join(columns[0].itertext())) if columns else ""
    point = Node(label=label)
    _fill(point, _blocks(columns[1]) if len(columns) > 1 else [])
    return point


def _table(e: ET.Element) -> Node:
    """One line per row, cells joined by " | ". A cell that spans rows is repeated in each."""
    rows: list[str] = []
    spanning: dict[int, tuple[str, int]] = {}  # column -> (text, rows still to fill)
    for tr in e.iter(f"{NS}tr"):
        cells = iter(c for c in tr if _tag(c) in {"td", "th"})
        row: list[str] = []
        column = 0
        while True:
            if column in spanning:
                text, left = spanning.pop(column)
                if left > 1:
                    spanning[column] = (text, left - 1)
                row.append(text)
                column += 1
                continue
            cell = next(cells, None)
            if cell is None:
                if any(c > column for c in spanning):
                    column += 1
                    continue
                break
            text = clean(" ".join(render(n) for n in _blocks(cell)))
            row.append(text)
            if int(cell.get("rowspan", "1")) > 1:
                spanning[column] = (text, int(cell.get("rowspan", "1")) - 1)
            column += int(cell.get("colspan", "1"))
        if any(row):
            rows.append(" | ".join(c for c in row if c))
    if not rows:
        return Node()
    return Node(kind="table", text=rows[0], children=[Node(kind="row", text=r) for r in rows[1:]])


def _inline(e: ET.Element) -> str:
    """The text of an inline element and everything in it, without its tail."""
    if _tag(e) == "a" and (e.get("href") or "").startswith("#"):
        return ""  # a footnote mark: the footnotes themselves are not part of the passages
    if _MARK.fullmatch("".join(e.itertext()).strip()):
        return ""  # a change mark inside the text: ►C1 … ◄
    if _tag(e) == "br":
        return " "
    if "superscript" in _classes(e):
        return "^" + "".join(e.itertext()).strip()  # 10^25, not "1025"
    return (e.text or "") + "".join(_inline(c) + (c.tail or "") for c in e)


def _nest_headings(nodes: list[Node]) -> list[Node]:
    """In annexes, a numbered heading ("1. Einleitung") holds the blocks below it."""
    out: list[Node] = []
    open_: list[tuple[int, Node]] = []
    for node in nodes:
        if node.kind.startswith("h") and node.kind[1:].isdigit():
            level = int(node.kind[1:])
            numbered, part = _HEADING.fullmatch(node.text), _PART.match(node.text)
            last = open_[-1][1] if open_ and open_[-1][0] == level else None
            if not (numbered or part) and last and not last.children and _PART.fullmatch(last.text):
                last.text += "\n" + node.text  # "Abschnitt 1", then its title as a second line
                continue
            while open_ and open_[-1][0] >= level:
                open_.pop()
            if numbered or part:
                if numbered:
                    heading = Node(label=numbered[1], text=numbered[2], kind="heading")
                else:
                    point, slug = f"{part[1]} {part[2]}", f"{part[1]}-{part[2]}".lower()
                    heading = Node(point=point, slug=slug, text=node.text, kind="heading")
                (open_[-1][1].children if open_ else out).append(heading)
                open_.append((level, heading))
                continue
            node.kind = "text"
        (open_[-1][1].children if open_ else out).append(node)
    return out


def _name_points(node: Node) -> None:
    """How each point is cited: "lit. a", "Nr. 1", "Ziff. ii", "Spiegelstr. 2"."""
    labels = [c.label.strip("().") for c in node.children if c.label and not c.point]
    letters = any(re.fullmatch(r"[a-z]{1,3}", x) and not _ROMAN.fullmatch(x) for x in labels)
    dashes = 0
    for child in node.children:
        if child.label and not child.point:
            name = child.label.strip("().")
            if child.label in {"—", "–", "-"}:
                dashes += 1
                child.point, child.slug = f"Spiegelstr. {dashes}", f"s{dashes}"
            elif re.fullmatch(r"\d+[a-z]*", name):
                child.point, child.slug = f"Nr. {name}", name
            elif _ROMAN.fullmatch(name) and not letters:
                child.point, child.slug = f"Ziff. {name}", name
            elif re.fullmatch(r"[a-z]{1,3}", name):
                child.point, child.slug = f"lit. {name}", name
            else:  # unexpected: keep the label as printed, and keep the text readable
                child.text = line(child)
                child.label = ""
        _name_points(child)
