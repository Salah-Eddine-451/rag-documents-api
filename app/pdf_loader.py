"""Extraction du texte d'un PDF, page par page.

Le numéro de page (à partir de 1) est conservé : c'est lui qui permettra
de citer la source d'une réponse.

Limites connues (à reprendre dans le README) :
  - PDF scannés : aucun OCR. Un PDF sans couche texte lève NoTextError. Un
    scan « mixte » (images + quelques lignes de texte, par exemple un en-tête
    ou un pied de page courant) n'est PAS détecté : seul ce texte sera indexé
    et le corps de la page sera absent des réponses, sans erreur.
  - Pages courtes : une page dont le texte nettoyé compte moins de
    `min_page_chars` caractères (20 par défaut) est ignorée : page de garde,
    séparateur, simple numéro de page, mais aussi un vrai titre très court.
    Les numéros des pages ignorées sont renvoyés dans `empty_pages`.
  - Tableaux, colonnes multiples : pypdf lit le texte dans l'ordre du flux
    du PDF, qui n'est pas toujours l'ordre de lecture visuel.
  - PDF chiffrés : ceux protégés par un mot de passe utilisateur sont
    refusés. Ceux qui n'ont qu'un mot de passe « propriétaire » (cas fréquent
    pour des rapports publics) sont lus ; en AES, cela demande le paquet
    `cryptography` (sinon InvalidPdfError avec un message explicite).
"""

from __future__ import annotations

import logging
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO

from pypdf import PdfReader
from pypdf.errors import DependencyError, PyPdfError

from app.config import get_settings

logger = logging.getLogger(__name__)


class PdfLoadError(Exception):
    """Erreur de base pour tout problème de lecture d'un PDF."""


class InvalidPdfError(PdfLoadError):
    """Le fichier n'est pas un PDF lisible (corrompu, protégé, etc.)."""


class NoTextError(PdfLoadError):
    """Le PDF ne contient aucun texte exploitable (par exemple un scan)."""


def _missing_dependency_message(exc: Exception) -> str:
    return (
        "PDF chiffré impossible à lire sans le paquet « cryptography » "
        f"(pip install cryptography). Détail : {exc}"
    )


@dataclass(frozen=True)
class PageText:
    page_number: int  # à partir de 1
    text: str


@dataclass(frozen=True)
class LoadedPdf:
    pages: list[PageText]  # uniquement les pages qui contiennent du texte
    total_pages: int
    # Pages NON indexées : sans texte exploitable, trop courtes, ou dont
    # l'extraction a échoué (ces dernières sont aussi dans `failed_pages`).
    empty_pages: list[int]
    failed_pages: list[int] = field(default_factory=list)


# Un tiret en fin de ligne suivi d'une minuscule : mot coupé par la mise en page.
_LINE_HYPHEN = re.compile(r"(\w)-\n(?=[a-zà-öø-ÿ])")
_PARAGRAPH_BREAK = re.compile(r"\n\s*\n")
_SPACES = re.compile(r"[ \t]+")


def normalize_text(raw: str) -> str:
    """Nettoie le texte brut extrait d'une page.

    - NFKC : « ﬁnancier » (ligature) devient « financier ». Effet de bord
      connu : certains symboles sont simplifiés (« m² » devient « m2 »).
    - Supprime les traits d'union de fin de ligne (« gestion-\\nnaire »).
      Limite : « peut-\\nêtre » devient « peutêtre ».
    - Les retours à la ligne simples deviennent des espaces ; les lignes
      vides (paragraphes) sont conservées sous la forme « \\n\\n ».
    """
    text = unicodedata.normalize("NFKC", raw)
    text = text.replace("\u00ad", "")  # trait d'union conditionnel
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _LINE_HYPHEN.sub(r"\1", text)

    paragraphs = []
    for block in _PARAGRAPH_BREAK.split(text):
        block = _SPACES.sub(" ", block.replace("\n", " ")).strip()
        if block:
            paragraphs.append(block)
    return "\n\n".join(paragraphs)


def _open_reader(source: str | Path | BinaryIO) -> tuple[PdfReader, int]:
    """Ouvre le PDF et renvoie (lecteur, nombre de pages).

    Toute erreur due au contenu du fichier devient InvalidPdfError. Seules les
    erreurs d'accès au fichier (introuvable, droits, dossier) sont propagées
    telles quelles : ce ne sont pas des problèmes de PDF.
    """
    try:
        reader = PdfReader(source)
        if reader.is_encrypted and reader.decrypt("") == 0:
            raise InvalidPdfError("Le PDF est protégé par un mot de passe.")
        return reader, len(reader.pages)
    except PdfLoadError:
        raise
    except OSError:
        raise
    except DependencyError as exc:
        # N'hérite pas de PyPdfError : à traiter séparément.
        raise InvalidPdfError(_missing_dependency_message(exc)) from exc
    except PyPdfError as exc:
        raise InvalidPdfError(f"PDF illisible : {exc}") from exc
    except Exception as exc:
        # pypdf 7.2.0 laisse parfois passer des TypeError, KeyError, etc. sur
        # des fichiers corrompus : tout cela signifie « PDF illisible ».
        raise InvalidPdfError(
            f"PDF corrompu ({type(exc).__name__} : {exc})"
        ) from exc


def load_pdf(source: str | Path | BinaryIO, min_chars: int | None = None) -> LoadedPdf:
    """Lit un PDF (chemin ou fichier binaire) et renvoie le texte par page.

    Lève :
      - InvalidPdfError : fichier vide, corrompu, tronqué, protégé par un mot
        de passe, ou chiffré sans la bibliothèque nécessaire ;
      - NoTextError     : aucune page ne contient de texte (PDF scanné) ;
      - OSError         : (FileNotFoundError, etc.) si `source` est un chemin
        inaccessible.
    """
    if min_chars is None:
        min_chars = get_settings().min_page_chars

    reader, total_pages = _open_reader(source)

    pages: list[PageText] = []
    empty_pages: list[int] = []
    failed_pages: list[int] = []

    for number in range(1, total_pages + 1):
        # L'accès à la page ET l'extraction sont protégés : sur un PDF abîmé,
        # c'est l'accès `reader.pages[i]` lui-même qui peut échouer.
        try:
            raw = reader.pages[number - 1].extract_text() or ""
        except DependencyError as exc:
            # Pas une page défectueuse : il manque une bibliothèque pour TOUT le
            # document (cas d'un PDF AES lisible sans mot de passe mais dont le
            # déchiffrement du contenu exige `cryptography`). Sans ce cas, on
            # finirait par un trompeur « peut-être un scan ».
            raise InvalidPdfError(_missing_dependency_message(exc)) from exc
        except Exception as exc:  # une page défectueuse ne doit pas bloquer le document
            logger.warning(
                "Extraction impossible pour la page %d (%s).", number, type(exc).__name__
            )
            failed_pages.append(number)
            empty_pages.append(number)
            continue

        text = normalize_text(raw)
        if len(text) < min_chars:
            empty_pages.append(number)
        else:
            pages.append(PageText(page_number=number, text=text))

    if not pages:
        raise NoTextError(
            "Aucun texte exploitable : le PDF est peut-être un scan (non pris en charge)."
        )

    if empty_pages:
        logger.info("Pages non indexées : %s", empty_pages)
    if len(empty_pages) * 2 > total_pages:
        logger.warning(
            "Plus de la moitié des pages (%d/%d) n'ont pas de texte : "
            "le document est peut-être un scan partiel.",
            len(empty_pages),
            total_pages,
        )

    return LoadedPdf(
        pages=pages,
        total_pages=total_pages,
        empty_pages=empty_pages,
        failed_pages=failed_pages,
    )
