"""Is this quote really in the text? Decided by code, not by a model."""

import re

MIN_LENGTH = 20  # letters and digits. Shorter "quotes" like "24 Stunden" match by accident

_SAME = dict.fromkeys("„“”«»‚‘’'‹›", '"') | dict.fromkeys("‐‑‒–—−", "-")
_INVISIBLE = "\u00ad\u200b\u2060\ufeff"


def _simplify(text: str) -> tuple[str, list[int]]:
    """Even out case, spaces, quotation marks and dashes.

    Also returns, for every character that is left, where it was in the original.
    """
    chars: list[str] = []
    origin: list[int] = []
    for i, char in enumerate(text):
        if char in _INVISIBLE:
            continue
        if char.isspace():
            if chars and chars[-1] != " ":
                chars.append(" ")
                origin.append(i)
            continue
        for part in _SAME.get(char, char).casefold():  # "ß" becomes "ss": two characters
            chars.append(part)
            origin.append(i)
    return "".join(chars), origin


def _splits(text: str, i: int) -> bool:
    """Would a cut here go through a word (un|zulässig) or a number (10| 000 000)?"""
    around = f"{text[max(i - 2, 0) : i]}|{text[i : i + 2]}"
    return bool(re.search(r"\w-?\|-?\w|\d[ .,]\|\d|\d\|[ .,]\d", around))


def find_quote(quote: str, text: str) -> str | None:
    """The quote exactly as it stands in the text, or None if it isn't there."""
    wanted = _simplify(quote)[0].strip(' ".…')
    if sum(char.isalnum() for char in wanted) < MIN_LENGTH:
        return None
    simple, origin = _simplify(text)
    start = simple.find(wanted)
    while start >= 0:
        end = start + len(wanted)
        if not _splits(simple, start) and not _splits(simple, end):
            return text[origin[start] : origin[end - 1] + 1]
        start = simple.find(wanted, start + 1)
    return None
