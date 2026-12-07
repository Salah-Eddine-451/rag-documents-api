"""Tests du découpage en morceaux (app/chunker.py).

Deux niveaux de vérification de la conservation du texte :
  - sur les positions (`split_spans`) : aucun trou entre les morceaux ;
  - sur le contenu (`split_text`) : chaque morceau est relocalisé dans le texte
    d'origine, puis on vérifie caractère par caractère ce qui est couvert.
"""

import random

import pytest

from app.chunker import chunk_pages, split_spans, split_text
from app.pdf_loader import PageText

SIZE = 200
OVERLAP = 40


# --- Outils de test -------------------------------------------------------


def numbered_words(count: int, prefix: str = "mot") -> str:
    """Texte « mot0000 mot0001 ... » : chaque mot est unique et repérable."""
    return " ".join(f"{prefix}{i:04d}" for i in range(count))


def unique_chars(count: int, base: int = 0x4E00) -> str:
    """Un « mot » de `count` caractères tous différents (idéogrammes).

    Permet de retrouver sans ambiguïté la position de n'importe quel fragment.
    """
    return "".join(chr(base + i) for i in range(count))


def uncovered_characters(text: str, chunks: list[str]) -> list[int]:
    """Positions des caractères non blancs de `text` absents de tous les morceaux.

    Chaque morceau est relocalisé dans `text` ; le texte de test doit donc être
    sans répétition (sinon l'assertion échoue au lieu de fausser le résultat).
    """
    covered: set[int] = set()
    for chunk in chunks:
        assert text.count(chunk) == 1, f"morceau ambigu ou introuvable : {chunk[:30]!r}"
        start = text.index(chunk)
        covered.update(range(start, start + len(chunk)))
    return [i for i, c in enumerate(text) if not c.isspace() and i not in covered]


def check_span_invariants(text: str, size: int, overlap: int) -> list[tuple[int, int]]:
    """Vérifie les garanties du découpage (voir l'en-tête de app/chunker.py)."""
    spans = split_spans(text, size, overlap)

    if not text.strip():
        assert spans == []
        return spans

    # Les morceaux commencent au premier caractère utile et finissent au dernier.
    assert spans[0][0] == len(text) - len(text.lstrip())
    assert spans[-1][1] == len(text.rstrip())

    covered: set[int] = set()
    for start, end in spans:
        assert 0 <= start < end <= len(text)
        assert end - start <= size  # taille
        covered.update(range(start, end))

    # Conservation : aucun caractère non blanc n'est perdu.
    missing = [i for i, c in enumerate(text) if not c.isspace() and i not in covered]
    assert missing == [], f"{len(missing)} caractère(s) perdu(s), dont la position {missing[0]}"

    for (start1, end1), (start2, end2) in zip(spans, spans[1:]):
        assert start2 > start1  # progression
        assert start2 <= end1  # pas de trou
        if overlap == 0:
            assert start2 == end1  # contigus
        else:
            assert 1 <= end1 - start2 <= overlap  # chevauchement réel et borné

    chunks = split_text(text, size, overlap)
    assert chunks == [text[s:e].strip() for s, e in spans]
    assert all(chunks)
    assert all(len(c) <= size for c in chunks)
    return spans


# --- Comportements de base ------------------------------------------------


def test_short_text_gives_single_chunk():
    assert split_text("Un texte court.", SIZE, OVERLAP) == ["Un texte court."]


def test_empty_or_blank_text_gives_no_chunk():
    assert split_text("", SIZE, OVERLAP) == []
    assert split_text("   \n\n  ", SIZE, OVERLAP) == []
    assert split_spans("   \n\n  ", SIZE, OVERLAP) == []


def test_chunks_never_exceed_chunk_size():
    chunks = split_text(numbered_words(300), SIZE, OVERLAP)
    assert len(chunks) > 1
    assert all(len(c) <= SIZE for c in chunks)


def test_consecutive_chunks_overlap():
    chunks = split_text(numbered_words(300), SIZE, OVERLAP)
    for previous, following in zip(chunks, chunks[1:]):
        # Les 3 premiers mots du morceau suivant figurent déjà dans le précédent.
        first_words = " ".join(following.split()[:3])
        assert first_words in previous


def test_zero_overlap_gives_contiguous_chunks_without_repetition():
    text = numbered_words(300)
    chunks = split_text(text, SIZE, 0)
    words = " ".join(chunks).split()
    assert len(words) == len(set(words))
    check_span_invariants(text, SIZE, 0)


def test_prefers_cutting_at_end_of_sentence():
    sentence = "Le risque de crédit désigne la perte potentielle liée à un défaut. "
    chunks = split_text(sentence * 12, SIZE, OVERLAP)
    assert chunks[0].endswith(".")


def test_prefers_cutting_at_paragraph_break():
    first = "Premier paragraphe " + "mot " * 25  # environ 120 caractères
    second = "Second paragraphe " + "mot " * 40
    chunks = split_text(first.strip() + "\n\n" + second.strip(), SIZE, OVERLAP)
    assert chunks[0].startswith("Premier paragraphe")
    assert "Second paragraphe" not in chunks[0]


@pytest.mark.parametrize(
    "size, overlap",
    [(0, 0), (-5, 0), (100, -1), (100, 51)],
)
def test_invalid_parameters_raise(size, overlap):
    with pytest.raises(ValueError):
        split_text("du texte", size, overlap)


# --- Conservation du contenu ---------------------------------------------

CONSERVATION_TEXTS = {
    "mots numérotés": numbered_words(300),
    "paragraphes": "\n\n".join(
        [numbered_words(40, "alpha"), numbered_words(40, "beta"), numbered_words(40, "gamma")]
    ),
    "mot de 700 caractères": "début " + unique_chars(700) + " fin " + numbered_words(50),
    "mot long en fin de morceau": numbered_words(12, "w")
    + " "
    + unique_chars(80)
    + " "
    + unique_chars(200, 0x5E00),
    "mot de 300 caractères coupé": unique_chars(300) + " FIN",
}


@pytest.mark.parametrize("size, overlap", [(200, 40), (200, 0), (80, 40), (50, 10), (30, 15)])
@pytest.mark.parametrize("text", CONSERVATION_TEXTS.values(), ids=CONSERVATION_TEXTS.keys())
def test_every_character_of_the_text_is_covered(text, size, overlap):
    # 1. Par les positions.
    check_span_invariants(text, size, overlap)
    # 2. Par le contenu : relocalisation de chaque morceau dans le texte d'origine.
    chunks = split_text(text, size, overlap)
    assert uncovered_characters(text, chunks) == []


def test_word_longer_than_overlap_at_end_of_chunk_keeps_a_real_overlap():
    # Le 1er morceau s'arrête juste après un mot de 80 caractères (> overlap = 40).
    # Avant correction, le saut vers le mot suivant dépassait la fin du morceau :
    # l'overlap tombait à 0.
    text = "x " * 50 + unique_chars(80) + " " + unique_chars(200, 0x5E00)
    spans = check_span_invariants(text, SIZE, OVERLAP)

    assert spans[0] == (0, 181)  # coupure juste après l'espace qui suit le long mot
    assert spans[1][0] == 181 - OVERLAP  # overlap exact, au milieu du long mot

    chunks = split_text(text, SIZE, OVERLAP)
    assert uncovered_characters(text, chunks) == []


def test_hard_cut_inside_a_long_word_keeps_overlap_and_loses_nothing():
    # Un « mot » de 300 caractères sans espace force une coupure brute à 200.
    text = unique_chars(300) + " FIN"
    spans = check_span_invariants(text, SIZE, OVERLAP)

    assert spans[0] == (0, SIZE)
    assert spans[1][0] == SIZE - OVERLAP  # le suivant reprend DANS le mot, avec overlap

    chunks = split_text(text, SIZE, OVERLAP)
    assert chunks[1][0] == text[SIZE - OVERLAP]
    assert chunks[-1].endswith("FIN")
    assert uncovered_characters(text, chunks) == []


def test_text_without_spaces_is_cut_and_terminates():
    text = "a" * 1000
    spans = check_span_invariants(text, SIZE, OVERLAP)
    assert len(spans) >= 1000 // SIZE


def test_leading_and_trailing_whitespace_does_not_shift_positions():
    text = "   \n" + numbered_words(100) + "  \n  "
    spans = check_span_invariants(text, SIZE, OVERLAP)
    assert text[spans[0][0]] == "m"
    assert text[spans[-1][1] - 1] == "9"


def test_invariants_hold_on_random_texts():
    """Test de robustesse : 600 textes aléatoires (reproductibles, graine fixe).

    Les mots vont de 1 à 350 caractères (donc souvent plus longs que l'overlap,
    voire que chunk_size) et les séparateurs sont variés.
    """
    rng = random.Random(2026)
    alphabet = "abcdefghijklmnopqrstuvwxyzéèàç0123456789,;-"
    separators = [" ", " ", " ", "  ", "\n", "\n\n", "\t", ". ", "! ", "? "]

    for _ in range(600):
        parts = []
        for _ in range(rng.randint(1, 60)):
            word_length = rng.choice([1, 2, 3, 5, 8, 13, 40, 120, 350])
            parts.append("".join(rng.choice(alphabet) for _ in range(word_length)))
            parts.append(rng.choice(separators))
        text = rng.choice(["", " ", "\n"]) + "".join(parts)

        size = rng.randint(20, 400)
        overlap = rng.randint(0, size // 2)
        check_span_invariants(text, size, overlap)


# --- chunk_pages ----------------------------------------------------------


def test_chunks_keep_their_page_number_and_never_cross_pages():
    pages = [
        PageText(1, numbered_words(60, "alpha")),
        PageText(2, numbered_words(60, "beta")),
        PageText(5, numbered_words(60, "gamma")),
    ]
    chunks = chunk_pages(pages, SIZE, OVERLAP)

    expected_prefix = {1: "alpha", 2: "beta", 5: "gamma"}
    assert {c.page_number for c in chunks} == {1, 2, 5}
    for chunk in chunks:
        prefix = expected_prefix[chunk.page_number]
        # Tous les mots du morceau viennent de la page annoncée.
        assert all(w.startswith(prefix) for w in chunk.text.split())


def test_every_page_is_fully_covered_by_its_own_chunks():
    pages = [PageText(n, numbered_words(80, f"p{n}x")) for n in (1, 2, 4)]
    chunks = chunk_pages(pages, SIZE, OVERLAP)
    for page in pages:
        own = [c.text for c in chunks if c.page_number == page.page_number]
        assert uncovered_characters(page.text, own) == []


def test_chunk_indexes_are_sequential_across_pages():
    pages = [PageText(1, numbered_words(60)), PageText(2, numbered_words(60))]
    chunks = chunk_pages(pages, SIZE, OVERLAP)
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))


def test_short_page_gives_one_chunk_with_its_page_number():
    chunks = chunk_pages([PageText(7, "Page très courte.")], SIZE, OVERLAP)
    assert len(chunks) == 1
    assert chunks[0].page_number == 7
    assert chunks[0].chunk_index == 0


def test_no_pages_gives_no_chunks():
    assert chunk_pages([], SIZE, OVERLAP) == []
