"""Découpage du texte en morceaux (chunks) avec chevauchement.

Règle essentielle : un morceau ne dépasse JAMAIS une page. Le numéro de
page associé à chaque morceau est donc toujours exact.

Garanties du découpage (vérifiées par tests/test_chunker.py) :
  1. Conservation : tout caractère non blanc du texte appartient à au moins
     un morceau (aucun trou entre deux morceaux consécutifs).
  2. Taille : un morceau ne dépasse jamais `chunk_size` caractères.
  3. Chevauchement : si overlap > 0, deux morceaux consécutifs partagent au
     moins 1 et au plus `overlap` caractères ; si overlap = 0, ils sont
     exactement contigus.
  4. Progression : le début de chaque morceau est strictement supérieur à
     celui du précédent (le découpage se termine toujours).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from app.pdf_loader import PageText

# Fin de phrase : ponctuation forte suivie d'un espace.
_SENTENCE_END = re.compile(r"[.!?]\s")
_WHITESPACE = re.compile(r"\s")


@dataclass(frozen=True)
class Chunk:
    page_number: int
    chunk_index: int  # position du morceau dans le document, à partir de 0
    text: str


def _validate(chunk_size: int, overlap: int) -> None:
    if chunk_size <= 0:
        raise ValueError("chunk_size doit être strictement positif.")
    if overlap < 0:
        raise ValueError("overlap ne peut pas être négatif.")
    # Garantit que la fenêtre avance toujours (voir _find_end et _next_start).
    if overlap > chunk_size // 2:
        raise ValueError("overlap ne doit pas dépasser la moitié de chunk_size.")


def _find_end(text: str, start: int, chunk_size: int) -> int:
    """Choisit où terminer le morceau qui commence à `start`.

    On cherche, dans la seconde moitié de la fenêtre, la meilleure coupure :
    fin de paragraphe, sinon fin de phrase, sinon espace. À défaut, coupure
    brute à chunk_size. La fin retournée est toujours > start + chunk_size // 2
    (sauf à la fin du texte).
    """
    limit = min(start + chunk_size, len(text))
    if limit == len(text):
        return limit

    window_start = start + chunk_size // 2

    pos = text.rfind("\n\n", window_start, limit)
    if pos != -1:
        return pos + 2

    last_sentence = None
    for match in _SENTENCE_END.finditer(text, window_start, limit):
        last_sentence = match
    if last_sentence is not None:
        return last_sentence.end()

    pos = text.rfind(" ", window_start, limit)
    if pos != -1:
        return pos + 1

    return limit


def _next_start(text: str, end: int, overlap: int) -> int:
    """Début du morceau suivant, pour un morceau qui se termine en `end`.

    On vise `overlap` caractères avant `end`. Le résultat est toujours
    compris dans [end - overlap, end] :
      - jamais avant : le chevauchement ne dépasse pas `overlap` ;
      - jamais après `end` : aucun texte n'est sauté ;
      - strictement avant `end` si overlap > 0 : le chevauchement est réel.

    Pour ne pas commencer au milieu d'un mot, on avance jusqu'au début du mot
    suivant, mais SEULEMENT si ce début de mot est situé avant `end`. Si le
    dernier mot du morceau est plus long que l'overlap (ou coupé brutalement),
    il n'existe aucun début de mot dans la zone : on garde alors la position
    exacte, au milieu du mot, plutôt que de perdre le chevauchement.
    """
    if overlap == 0:
        return end

    pos = end - overlap
    if text[pos - 1].isspace():  # pos est déjà au début d'un mot
        return pos

    boundary = _WHITESPACE.search(text, pos, end)
    if boundary is not None and boundary.end() < end:
        return boundary.end()
    return pos


def split_spans(text: str, chunk_size: int, overlap: int) -> list[tuple[int, int]]:
    """Découpe un texte et renvoie les positions (début, fin) de chaque morceau.

    Les positions se rapportent au texte reçu. Le morceau correspondant est
    `text[début:fin].strip()`. Les zones uniquement blanches sont ignorées.
    """
    _validate(chunk_size, overlap)

    offset = len(text) - len(text.lstrip())
    body = text.strip()
    if not body:
        return []
    if len(body) <= chunk_size:
        return [(offset, offset + len(body))]

    spans: list[tuple[int, int]] = []
    start = 0
    while start < len(body):
        end = _find_end(body, start, chunk_size)
        if body[start:end].strip():
            spans.append((offset + start, offset + end))
        if end >= len(body):
            break
        next_start = _next_start(body, end, overlap)
        if next_start <= start:  # impossible si les invariants tiennent
            raise RuntimeError("Découpage bloqué : la fenêtre n'avance pas.")
        start = next_start
    return spans


def split_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Découpe un texte en morceaux d'au plus `chunk_size` caractères."""
    return [text[s:e].strip() for s, e in split_spans(text, chunk_size, overlap)]


def chunk_pages(pages: list[PageText], chunk_size: int, overlap: int) -> list[Chunk]:
    """Découpe chaque page séparément et numérote les morceaux du document."""
    _validate(chunk_size, overlap)

    chunks: list[Chunk] = []
    for page in pages:
        for piece in split_text(page.text, chunk_size, overlap):
            chunks.append(
                Chunk(page_number=page.page_number, chunk_index=len(chunks), text=piece)
            )
    return chunks
