"""From the structure of one section to passages. Both splitters build this tree, then call split().

A section (an article, a paragraph sign, an annex) is a tree of nodes: paragraphs, points and
plain blocks. If the whole section is short, it is one passage. If not, it is cut along that
tree, and every point keeps the sentence that introduces it, because "a) innerhalb von 24
Stunden" means nothing alone.
"""

import re
import unicodedata
from dataclasses import dataclass, field

from ..contract import Passage

SPLIT_ABOVE = 1200  # a part longer than this is cut at its points or subparagraphs
MAX_CHARS = 2000  # no passage is longer: five of them must fit a small model's context

_MARKS = re.compile(r"[▼►][A-Z]*\d*|◄")
_EMPTY_BRACKETS = re.compile(r"\s*\(\s*\)")
_SPACE_BEFORE = re.compile(r"\s+(?=[,;.:])")  # left where a mark was: "des Rates (¹), die"
_SENTENCE_END = re.compile(r"(?<=[a-zäöüß)\d][.;])\s+(?=[A-ZÄÖÜ„])")


def clean(text: str) -> str:
    """One line of law text: NFC, no change marks, no soft hyphens, single spaces.

    NFC, so that "ü" is one character everywhere and a quote matches whichever way it was typed.
    """
    text = unicodedata.normalize("NFC", text)
    text = _MARKS.sub("", text.replace("\u00ad", ""))
    text = _EMPTY_BRACKETS.sub("", text)  # what is left of a footnote mark like "(¹)"
    return _SPACE_BEFORE.sub("", " ".join(text.split()))


@dataclass
class Node:
    """A paragraph, a point, or a plain block of text."""

    label: str = ""  # as printed: "(4)", "a)", "1."
    point: str = ""  # how it is cited: "Abs. 4", "lit. a", "Z 1". "" means a plain block
    slug: str = ""  # its part of the passage id: "4", "a", "1"
    text: str = ""  # its own words, before its children
    children: list["Node"] = field(default_factory=list)
    # "heading" for a title in an annex. A plain block is a "text" (a subparagraph), "schluss",
    # "table" or "row"
    kind: str = "text"


@dataclass
class Section:
    section: str  # "Art. 23", "§ 34", "Anhang I"
    slug: str  # "art23", "par34", "anhang-i"
    heading: str
    body: Node


@dataclass
class _Part:
    cite: list[str]
    ids: list[str]
    text: str


def line(node: Node) -> str:
    return " ".join(x for x in (node.label, node.text) if x)


def render(node: Node) -> str:
    return "\n".join(x for x in (line(node), *(render(c) for c in node.children)) if x)


def split(doc_id: str, section: Section, notes: list[str]) -> list[Passage]:
    """The passages of one section. Fallbacks that cut less cleanly are added to notes."""
    parts = _split(section.body, [], [], [], notes, f"{doc_id} {section.section}")
    return [
        Passage(
            id=":".join([doc_id, section.slug, *([".".join(p.ids)] if p.ids else [])]),
            doc_id=doc_id,
            section=section.section,
            point=" ".join(p.cite),
            heading=section.heading,
            text=p.text,
        )
        for p in parts
    ]


def _join(*lines: str) -> str:
    return "\n".join(x for x in lines if x)


def _split(
    node: Node, cite: list[str], ids: list[str], context: list[str], notes: list[str], where: str
) -> list[_Part]:
    whole = _join(*context, render(node))
    if len(whole) <= SPLIT_ABOVE or (not node.children and len(whole) <= MAX_CHARS):
        return [_Part(cite, ids, whole)]
    if not node.children:
        return _sentences(node, cite, ids, context, notes, where)

    if node.kind == "heading":  # a title goes above every part below it, not into one of its own
        context = [*context, line(node)]
        node = Node(children=node.children)
    opening = line(node)
    # Each subparagraph is a plain block followed by the points it introduces.
    groups: list[tuple[Node, list[Node]]] = [(Node(label=node.label, text=node.text), [])]
    for child in node.children:
        if child.point:
            groups[-1][1].append(child)
        else:
            groups.append((child, []))
    if not line(groups[0][0]) and not groups[0][1]:
        groups.pop(0)

    parts: list[_Part] = []
    run: list[tuple[int, Node]] = []  # plain subparagraphs, packed together below
    attached: Node | None = None  # a Schlussteil that already ends each point above it
    tables = sum(1 for head, _ in groups if head.kind == "table")
    table_number = 0
    for number, (head, points) in enumerate(groups, 1):
        if head.kind == "table":
            table_number += 1
            table_cite = [f"Tabelle {table_number}"] if tables > 1 else []
            table_ids = [f"t{table_number}"] if tables > 1 else []
            parts += _pack(run, cite, ids, context, "UAbs.", "u", notes, where)
            run = []
            parts += _pack(
                list(enumerate(head.children, 1)),
                cite + table_cite,
                ids + table_ids,
                [*context, head.text],
                "Zeile",
                "z",
                notes,
                where,
            )
        elif head.kind == "schluss":
            if head is attached:
                continue
            # The words after a list (Austrian "Schlussteil") that start a sentence of their own.
            parts += _pack(run, cite, ids, context, "UAbs.", "u", notes, where)
            run = []
            lead = [*context, opening] if opening else context
            s_cite, s_ids = [*cite, "Schlussteil"], [*ids, "schluss"]
            if len(_join(*lead, render(head))) > MAX_CHARS:
                parts += _sentences(head, s_cite, s_ids, lead, notes, where)
            else:
                parts.append(_Part(s_cite, s_ids, _join(*lead, render(head))))
        elif not points:
            run.append((number, head))
        else:
            parts += _pack(run, cite, ids, context, "UAbs.", "u", notes, where)
            run = []
            # The first subparagraph is cited without its number: "Abs. 4 lit. a".
            g_cite = cite if number == 1 else [*cite, f"UAbs. {number}"]
            g_ids = ids if number == 1 else [*ids, f"u{number}"]
            closing = _closing(groups, number)
            tail = [line(closing)] if closing else []
            group = Node(label=head.label, text=head.text, children=points)
            if len(_join(*context, render(group), *tail)) <= SPLIT_ABOVE:
                parts.append(_Part(g_cite, g_ids, _join(*context, render(group), *tail)))
                attached = closing
                continue
            lead = [*context, line(head)]
            if closing and all(
                not p.children and len(_join(*lead, line(p), *tail)) <= MAX_CHARS for p in points
            ):
                # "(4) Wer / 1. … / ist mit Geldstrafe … zu bestrafen.": each point is a whole rule.
                for p in points:
                    text = _join(*lead, line(p), *tail)
                    parts.append(_Part([*g_cite, p.point], [*g_ids, p.slug], text))
                attached = closing
                continue
            for point in points:
                parts += _split(
                    point, [*g_cite, point.point], [*g_ids, point.slug], lead, notes, where
                )
    parts += _pack(run, cite, ids, context, "UAbs.", "u", notes, where)
    return parts


def _closing(groups: list[tuple[Node, list[Node]]], number: int) -> Node | None:
    """The Schlussteil right after group number, if it goes on with the points' sentence.

    Lowercase means it does: "ist mit Geldstrafe … zu bestrafen." A capital starts a new one.
    """
    if number < len(groups):
        head = groups[number][0]
        if head.kind == "schluss" and head.text[:1].islower():
            return head
    return None


def _pack(
    run: list[tuple[int, Node]],
    cite: list[str],
    ids: list[str],
    context: list[str],
    word: str,
    slug: str,
    notes: list[str],
    where: str,
) -> list[_Part]:
    """Plain blocks in a row, packed into as few passages as fit."""
    chunks: list[list[tuple[int, Node]]] = []
    for item in run:
        if chunks and len(_join(*context, *(render(n) for _, n in chunks[-1] + [item]))) <= (
            SPLIT_ABOVE
        ):
            chunks[-1].append(item)
        else:
            chunks.append([item])
    parts = []
    for chunk in chunks:
        first, last = chunk[0][0], chunk[-1][0]
        span = f"{first}" if first == last else f"{first}–{last}"
        name = word if first == last or word != "Zeile" else "Zeilen"
        chunk_cite = [*cite, f"{name} {span}"]
        chunk_ids = [*ids, slug + span.replace("–", "-")]  # ids stay ASCII
        text = _join(*context, *(render(n) for _, n in chunk))
        if len(text) > MAX_CHARS:  # one block, too long on its own
            parts += _sentences(chunk[0][1], chunk_cite, chunk_ids, context, notes, where)
        else:
            parts.append(_Part(chunk_cite, chunk_ids, text))
    return parts


def _sentences(
    node: Node, cite: list[str], ids: list[str], context: list[str], notes: list[str], where: str
) -> list[_Part]:
    """Last resort for a block with no points: cut between sentences."""
    sentences = _SENTENCE_END.split(line(node))
    chunks: list[list[int]] = []
    for i in range(len(sentences)):
        if chunks and len(_join(*context, " ".join(sentences[j] for j in chunks[-1] + [i]))) <= (
            SPLIT_ABOVE
        ):
            chunks[-1].append(i)
        else:
            chunks.append([i])
    notes.append(f"{' '.join([where, *cite])}: cut between sentences into {len(chunks)} parts")
    parts = []
    for chunk in chunks:
        first, last = chunk[0] + 1, chunk[-1] + 1
        span = f"{first}" if first == last else f"{first}–{last}"
        text = _join(*context, " ".join(sentences[i] for i in chunk))
        parts.append(_Part([*cite, f"Satz {span}"], [*ids, "s" + span.replace("–", "-")], text))
    return parts
