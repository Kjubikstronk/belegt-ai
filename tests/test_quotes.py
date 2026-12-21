import pytest

from belegt.answer.quotes import find_quote

TEXT = (
    "Die Meldung erfolgt unverzüglich, in jedem Fall aber\n   innerhalb von 24 Stunden – die "
    "„Frühwarnung“ – nach Kenntnisnahme. Maß\u00adnahmen müssen schließlich angemessen sein."
)


@pytest.mark.parametrize(
    ("quote", "found"),
    [
        ("innerhalb von 24 Stunden – die „Frühwarnung“", None),
        (
            'INNERHALB  von 24 Stunden - die "Frühwarnung"',
            "innerhalb von 24 Stunden – die „Frühwarnung",
        ),
        (
            "in jedem Fall aber innerhalb von 24 Stunden",
            "in jedem Fall aber\n   innerhalb von 24 Stunden",
        ),
        (
            "„…Maßnahmen müssen schliesslich angemessen sein.“",
            "Maß\u00adnahmen müssen schließlich angemessen sein",
        ),
    ],
)
def test_small_differences_are_fine_and_the_original_comes_back(quote, found):
    result = find_quote(quote, TEXT)
    assert result is not None and result in TEXT
    assert found is None or result == found


@pytest.mark.parametrize(
    "quote",
    [
        "innerhalb von 72 Stunden – die „Frühwarnung“",  # one number changed
        "Die Meldung erfolgt unverzüglich nach Kenntnisnahme",  # words left out
        "Die Meldung erfolgt […] nach Kenntnisnahme",
        "24 Stunden",  # real, but too short to prove anything
        "",
        '"""""""""""""""""""""""""""""""',
    ],
)
def test_everything_else_is_refused(quote):
    assert find_quote(quote, TEXT) is None


@pytest.mark.parametrize(
    ("quote", "text"),
    [
        # Cut out of a word or a number, a quote can say the opposite of the text.
        ("zulässig für bestimmte Risikogruppen", "Das ist unzulässig für bestimmte Risikogruppen."),
        (
            "öffentliche Stellen melden jeden Vorfall",
            "Nicht-öffentliche Stellen melden jeden Vorfall.",
        ),
        ("Die Frist für die Meldung beträgt 24", "Die Frist für die Meldung beträgt 240 Stunden."),
        ("24 Stunden nach Kenntnisnahme", "Meldung binnen 124 Stunden nach Kenntnisnahme."),
        ("Die Geldbuße beträgt mindestens 10", "Die Geldbuße beträgt mindestens 10 000 000 EUR."),
        (
            "000 EUR oder 2 % des Jahresumsatzes",
            "Es sind 10 000 000 EUR oder 2 % des Jahresumsatzes.",
        ),
        ("5 Prozent des gesamten Umsatzes", "Das sind 1,5 Prozent des gesamten Umsatzes."),
        (
            "snahme ist innerhalb von sieben Tagen",
            "Die Maßnahme ist innerhalb von sieben Tagen fällig.",
        ),
        ("------------------------------", "Anhang ------------------------------ Ende"),
    ],
)
def test_a_quote_is_made_of_whole_words_and_numbers(quote, text):
    assert find_quote(quote, text) is None


def test_a_whole_match_counts_even_after_a_cut_one():
    text = "Unzulässig ist das für alle Betreiber. Zulässig ist das für alle Betreiber mit Vertrag."
    assert find_quote("zulässig ist das für alle Betreiber", text) == (
        "Zulässig ist das für alle Betreiber"
    )


def test_brackets_and_numbers_next_to_punctuation_are_fine():
    text = "Nach Artikel 23(4) gilt: binnen 24 Stunden, 72 Stunden oder einem Monat."
    assert find_quote("(4) gilt: binnen 24 Stunden, 72", text) == "(4) gilt: binnen 24 Stunden, 72"
