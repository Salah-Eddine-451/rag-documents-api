"""Utilitaires du frontend Streamlit : configuration, client HTTP, erreurs.

Ce module ne dépend pas de Streamlit et n'importe rien du dossier ``app/`` :
le frontend ne connaît l'API que par ses contrats JSON.

Principe : chaque appel à l'API renvoie un :class:`ApiResult`. Aucune
exception réseau ne remonte à l'interface, et un échec n'est jamais
présenté comme un succès.
"""

from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass
from typing import Any, Callable, Literal, TypeVar
from urllib.parse import quote, urlsplit

import requests

# --- Configuration de l'API -------------------------------------------------

DEFAULT_API_URL = "http://127.0.0.1:8000"
API_URL_ENV_VAR = "RAG_API_URL"
API_START_COMMAND = "python -m uvicorn app.main:app --host 127.0.0.1 --port 8000"

# --- Timeouts (secondes) ----------------------------------------------------
# Valeurs provisoires, à calibrer lors des tests sur la machine réelle (CPU).
TIMEOUT_SHORT_S = 5.0  # /health, GET /documents, DELETE
TIMEOUT_ASK_S = 180.0  # POST /ask (génération sur CPU)
TIMEOUT_UPLOAD_S = 600.0  # POST /documents (extraction + embeddings)

# Longueur maximale d'un message du serveur repris tel quel dans l'interface.
MAX_DETAIL_CHARS = 300

# Limite d'upload : alignée sur `max_upload_mb` du backend (20 Mo).
MAX_UPLOAD_MB = 20
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024

# Nombre maximal de numéros de pages listés dans l'interface.
MAX_PAGES_SHOWN = 50

# Longueur maximale d'une question : alignée sur le backend (après normalisation).
MAX_QUESTION_CHARS = 1000

# Raisons de refus renvoyées par POST /ask.
REFUSAL_REASONS = ("no_relevant_chunks", "model_declined")

ErrorKind = Literal[
    "unreachable",  # API injoignable
    "timeout",  # délai dépassé
    "validation",  # 422
    "too_large",  # 413
    "not_found",  # 404
    "bad_gateway",  # 502
    "unavailable",  # 503
    "server",  # 500 et autres 5xx
    "invalid_response",  # réponse 2xx qui n'est pas du JSON
    "client",  # autre refus (4xx) ou requête non envoyable
]


@dataclass(frozen=True)
class ApiResult:
    """Résultat d'un appel à l'API.

    ``ok`` n'est vrai que pour une réponse 2xx dont le corps est du JSON.
    En cas d'échec, ``error`` contient un message lisible (en anglais) et
    ``error_kind`` la catégorie ; ``status_code`` vaut ``None`` si aucune
    réponse HTTP n'a été reçue. ``data`` contient le corps JSON décodé
    (succès) ou, pour un échec, le corps JSON de type objet s'il existe.
    """

    ok: bool
    status_code: int | None = None
    data: Any = None
    error: str | None = None
    error_kind: ErrorKind | None = None


# --- URL de l'API -----------------------------------------------------------


def normalize_api_url(raw: str) -> str:
    """Valide et normalise l'URL de base de l'API (sans « / » final).

    Lève ``ValueError`` avec un message lisible si l'URL est inutilisable.
    """
    message = (
        "The API URL must start with http:// or https:// and include a host, "
        f"for example {DEFAULT_API_URL}."
    )
    url = (raw or "").strip().rstrip("/")
    try:
        parts = urlsplit(url)
        _ = parts.port  # lève ValueError si le port est invalide
    except ValueError:
        raise ValueError(message) from None
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError(message)
    if parts.query or parts.fragment:
        raise ValueError("The API URL must not contain a query string or a fragment.")
    return url


def get_default_api_url() -> str:
    """URL initiale : variable d'environnement ``RAG_API_URL`` si elle est valide.

    Une valeur invalide est ignorée et remplacée par ``DEFAULT_API_URL``.
    """
    raw = os.getenv(API_URL_ENV_VAR, "").strip()
    if raw:
        try:
            return normalize_api_url(raw)
        except ValueError:
            pass
    return DEFAULT_API_URL


# --- Traduction des erreurs -------------------------------------------------


def clean_detail(value: Any) -> str | None:
    """Rend un message du serveur affichable, ou ``None`` s'il ne l'est pas.

    Seules les chaînes non vides sont acceptées ; les espaces sont
    normalisés et le texte est tronqué.
    """
    if not isinstance(value, str):
        return None
    text = " ".join(value.split())
    if not text:
        return None
    if len(text) > MAX_DETAIL_CHARS:
        text = text[: MAX_DETAIL_CHARS - 1].rstrip() + "…"
    return text


def validation_fields(detail: Any) -> list[str]:
    """Noms des champs fautifs d'un 422 FastAPI (``detail`` sous forme de liste).

    Seuls les noms de champs sont extraits, jamais les valeurs saisies.
    """
    if not isinstance(detail, list):
        return []
    fields: list[str] = []
    for item in detail:
        loc = item.get("loc") if isinstance(item, dict) else None
        if isinstance(loc, (list, tuple)) and loc and isinstance(loc[-1], str):
            name = loc[-1]
            if name not in fields:
                fields.append(name)
    return fields


def _with_detail(base: str, detail: str | None) -> str:
    return f"{base} {detail}" if detail else base


def describe_http_error(status_code: int, body: Any) -> tuple[ErrorKind, str]:
    """Convertit une réponse HTTP d'erreur en (catégorie, message lisible).

    ``body`` est le corps JSON décodé (ou ``None``). Les erreurs de
    l'API ont la forme ``{"detail": "..."}`` ; les 422 de validation ont un
    ``detail`` sous forme de liste. Aucune trace technique n'est affichée.
    """
    raw_detail = body.get("detail") if isinstance(body, dict) else None
    detail = clean_detail(raw_detail)

    if status_code == 413:
        return "too_large", _with_detail("The file is too large for the API.", detail)
    if status_code == 422:
        if detail:
            return "validation", f"The request was rejected: {detail}"
        fields = validation_fields(raw_detail)
        if fields:
            return (
                "validation",
                f"The request was rejected because of invalid input ({', '.join(fields)}).",
            )
        return "validation", "The request was rejected as invalid."
    if status_code == 404:
        return "not_found", _with_detail("The requested resource was not found.", detail)
    if status_code == 502:
        return "bad_gateway", _with_detail(
            "The language model service returned an unusable response.", detail
        )
    if status_code == 503:
        return "unavailable", _with_detail(
            "A required service is unavailable (Ollama or the vector database).", detail
        )
    if status_code >= 500:
        return "server", "The server encountered an internal error. Please try again."
    return "client", f"The API rejected the request (HTTP {status_code})."


# --- Client HTTP ------------------------------------------------------------


def _failure(
    kind: ErrorKind,
    message: str,
    status_code: int | None = None,
    data: Any = None,
) -> ApiResult:
    return ApiResult(
        ok=False, status_code=status_code, data=data, error=message, error_kind=kind
    )


def _parse_json(response: requests.Response) -> Any:
    try:
        return response.json()
    except ValueError:
        return None


def request_json(
    method: str,
    base_url: str,
    path: str,
    *,
    timeout: float,
    **kwargs: Any,
) -> ApiResult:
    """Point d'entrée unique pour tous les appels à l'API.

    Exécute la requête, capture les erreurs réseau et traduit les réponses
    d'erreur. Aucun retry automatique : un upload ou une suppression
    relancés seuls pourraient être exécutés deux fois.
    """
    url = f"{base_url.rstrip('/')}/{path.lstrip('/')}"
    try:
        response = requests.request(method, url, timeout=timeout, **kwargs)
    except requests.exceptions.ConnectTimeout:
        return _failure(
            "unreachable",
            f"Cannot reach the API at {base_url}. Start it with: {API_START_COMMAND}",
        )
    except requests.exceptions.Timeout:
        return _failure(
            "timeout",
            f"The API did not answer within {int(timeout)} seconds. The server may "
            "still be working: check the document list before retrying.",
        )
    except requests.exceptions.ConnectionError:
        return _failure(
            "unreachable",
            f"Cannot reach the API at {base_url}. Start it with: {API_START_COMMAND}",
        )
    except requests.exceptions.RequestException:
        return _failure("client", "The request could not be sent to the API.")

    body = _parse_json(response)
    if 200 <= response.status_code < 300:
        if body is None:
            return _failure(
                "invalid_response",
                "The API returned an unexpected response (not JSON).",
                status_code=response.status_code,
            )
        return ApiResult(ok=True, status_code=response.status_code, data=body)

    kind, message = describe_http_error(response.status_code, body)
    return _failure(
        kind,
        message,
        status_code=response.status_code,
        data=body if isinstance(body, dict) else None,
    )


# --- Endpoints --------------------------------------------------------------


def get_health(base_url: str) -> ApiResult:
    """``GET /health``."""
    return request_json("GET", base_url, "/health", timeout=TIMEOUT_SHORT_S)


# --- Documents --------------------------------------------------------------


@dataclass(frozen=True)
class DocumentItem:
    """Un document de ``GET /documents``."""

    document_id: str
    filename: str
    chunk_count: int


@dataclass(frozen=True)
class UploadedDocument:
    """Réponse de ``POST /documents``.

    ``empty_pages`` : pages NON indexées (sans texte exploitable, trop
    courtes ou dont l'extraction a échoué). ``failed_pages`` : parmi elles,
    celles dont l'extraction a échoué.
    """

    document_id: str
    filename: str
    chunk_count: int
    total_pages: int
    indexed_pages: int
    empty_pages: tuple[int, ...]
    failed_pages: tuple[int, ...]


@dataclass(frozen=True)
class DeleteOutcome:
    """Réponse de ``DELETE /documents/{id}``."""

    document_id: str
    deleted_chunks: int
    deleted: bool


def validate_pdf_upload(filename: str, size: int) -> str | None:
    """Contrôles locaux avant envoi ; renvoie un message d'erreur ou ``None``.

    Ils évitent un appel inutile, mais le backend reste l'autorité
    (signature PDF, taille réelle, contenu).
    """
    if not (filename or "").strip().lower().endswith(".pdf"):
        return "Unsupported file format: only PDF files (.pdf) are accepted."
    if size <= 0:
        return "The selected file is empty."
    if size > MAX_UPLOAD_BYTES:
        return (
            f"The file is too large ({size / (1024 * 1024):.1f} MB). "
            f"The maximum size is {MAX_UPLOAD_MB} MB."
        )
    return None


def _text(value: Any) -> str | None:
    return value if isinstance(value, str) and value.strip() else None


def _pages(value: Any) -> tuple[int, ...] | None:
    if not isinstance(value, list):
        return None
    if not all(isinstance(p, int) and not isinstance(p, bool) and p >= 1 for p in value):
        return None
    return tuple(value)


def parse_uploaded_document(data: Any) -> UploadedDocument | None:
    """Valide le corps de ``POST /documents`` ; ``None`` si le format est inattendu."""
    if not isinstance(data, dict):
        return None
    document_id = _text(data.get("document_id"))
    filename = _text(data.get("filename"))
    chunk_count = _count(data.get("chunk_count"))
    total_pages = _count(data.get("total_pages"))
    indexed_pages = _count(data.get("indexed_pages"))
    empty_pages = _pages(data.get("empty_pages"))
    failed_pages = _pages(data.get("failed_pages"))
    if (
        document_id is None
        or filename is None
        or chunk_count is None
        or total_pages is None
        or indexed_pages is None
        or empty_pages is None
        or failed_pages is None
    ):
        return None
    return UploadedDocument(
        document_id, filename, chunk_count, total_pages, indexed_pages,
        empty_pages, failed_pages,
    )


def parse_document_list(data: Any) -> list[DocumentItem] | None:
    """Valide le corps de ``GET /documents`` ; ``None`` si le format est inattendu."""
    if not isinstance(data, dict) or not isinstance(data.get("documents"), list):
        return None
    items: list[DocumentItem] = []
    for raw in data["documents"]:
        if not isinstance(raw, dict):
            return None
        document_id = _text(raw.get("document_id"))
        filename = _text(raw.get("filename"))
        chunk_count = _count(raw.get("chunk_count"))
        if document_id is None or filename is None or chunk_count is None:
            return None
        items.append(DocumentItem(document_id, filename, chunk_count))
    return items


def parse_delete_outcome(data: Any) -> DeleteOutcome | None:
    """Valide le corps de ``DELETE /documents/{id}`` ; ``None`` si inattendu."""
    if not isinstance(data, dict):
        return None
    document_id = _text(data.get("document_id"))
    deleted_chunks = _count(data.get("deleted_chunks"))
    deleted = data.get("deleted")
    if document_id is None or deleted_chunks is None or not isinstance(deleted, bool):
        return None
    return DeleteOutcome(document_id, deleted_chunks, deleted)


T = TypeVar("T")


def _typed(result: ApiResult, parser: Callable[[Any], T | None]) -> ApiResult:
    """Remplace ``data`` d'un succès par l'objet typé, ou signale une réponse invalide."""
    if not result.ok:
        return result
    parsed = parser(result.data)
    if parsed is None:
        return _failure(
            "invalid_response",
            "The API returned a response in an unexpected format.",
            status_code=result.status_code,
        )
    return ApiResult(ok=True, status_code=result.status_code, data=parsed)


def upload_document(base_url: str, filename: str, content: bytes) -> ApiResult:
    """``POST /documents`` (multipart, champ ``file``). ``data`` : ``UploadedDocument``."""
    result = request_json(
        "POST",
        base_url,
        "/documents",
        timeout=TIMEOUT_UPLOAD_S,
        files={"file": (filename, content, "application/pdf")},
    )
    return _typed(result, parse_uploaded_document)


def list_documents(base_url: str) -> ApiResult:
    """``GET /documents``. ``data`` : liste de ``DocumentItem``."""
    result = request_json("GET", base_url, "/documents", timeout=TIMEOUT_SHORT_S)
    return _typed(result, parse_document_list)


def delete_document(base_url: str, document_id: str) -> ApiResult:
    """``DELETE /documents/{id}``. ``data`` : ``DeleteOutcome``."""
    result = request_json(
        "DELETE",
        base_url,
        f"/documents/{quote(document_id, safe='')}",
        timeout=TIMEOUT_SHORT_S,
    )
    return _typed(result, parse_delete_outcome)


def outcome_unknown(result: ApiResult) -> bool:
    """Vrai si l'opération a pu aboutir malgré l'échec apparent.

    C'est le cas d'un délai dépassé (le serveur peut continuer à travailler)
    et d'une réponse 2xx illisible. L'interface ne doit alors pas affirmer
    que l'opération a échoué.
    """
    return not result.ok and result.error_kind in ("timeout", "invalid_response")


# --- Affichage ----------------------------------------------------------------

_MARKDOWN_SPECIAL = re.compile(r"([\\`*_\[\]()#>~|$:<!])")


def escape_markdown(text: str) -> str:
    """Neutralise le Markdown d'un texte non fiable (ex. nom de fichier).

    Streamlit interprète le Markdown, les ``:emoji:`` et le ``$LaTeX$`` ;
    un nom de fichier ne doit pas pouvoir y injecter de mise en forme.
    """
    return _MARKDOWN_SPECIAL.sub(r"\\\1", " ".join(str(text).split()))


def format_pages(pages: tuple[int, ...] | list[int]) -> str:
    """Liste de pages lisible (« none » si vide, tronquée si très longue)."""
    if not pages:
        return "none"
    shown = ", ".join(str(p) for p in pages[:MAX_PAGES_SHOWN])
    extra = len(pages) - MAX_PAGES_SHOWN
    return shown if extra <= 0 else f"{shown}, … (+{extra} more)"


# --- Chat ---------------------------------------------------------------------


@dataclass(frozen=True)
class AnswerSource:
    """Une page consultée (élément ``sources`` de ``POST /ask``).

    ``best_distance`` vaut ``None`` si la valeur reçue n'est pas un nombre
    fini positif ou nul : elle n'est alors pas affichée.
    """

    document_id: str
    filename: str
    page_number: int
    best_distance: float | None


@dataclass(frozen=True)
class Answer:
    """Réponse de ``POST /ask``.

    ``sources`` : passages transmis au modèle, pas une preuve que chacun a
    servi à rédiger la réponse. ``best_distance`` : plus petite distance de
    tous les passages trouvés, même écartés (0 = identique) ; ce n'est pas
    un pourcentage de confiance.
    """

    answer: str
    refused: bool
    sources: tuple[AnswerSource, ...]
    retrieved_chunks: int
    refusal_reason: str | None
    best_distance: float | None


def normalize_question(question: str) -> str:
    """Condense les espaces et retours à la ligne, comme le fait le backend."""
    return " ".join(str(question).split())


def validate_question(question: str) -> str | None:
    """Contrôles locaux avant envoi ; renvoie un message d'erreur ou ``None``.

    La longueur est mesurée après normalisation, comme côté backend.
    """
    cleaned = normalize_question(question)
    if not cleaned:
        return "Please type a question."
    if len(cleaned) > MAX_QUESTION_CHARS:
        return (
            f"The question is too long ({len(cleaned)} characters). "
            f"The maximum is {MAX_QUESTION_CHARS}."
        )
    return None


def _distance(value: Any) -> float | None:
    """Distance affichable : nombre fini positif ou nul, sinon ``None``."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if not math.isfinite(value) or value < 0:
        return None
    return float(value)


def format_distance(distance: float | None) -> str | None:
    """Distance sur trois décimales, ou ``None`` si elle n'est pas affichable."""
    return None if distance is None else f"{distance:.3f}"


def parse_answer(data: Any) -> Answer | None:
    """Valide le corps de ``POST /ask`` ; ``None`` si le format est inattendu.

    Les sources d'un refus sont conservées si le backend en renvoie.
    """
    if not isinstance(data, dict):
        return None
    answer = data.get("answer")
    refused = data.get("refused")
    raw_sources = data.get("sources")
    retrieved_chunks = _count(data.get("retrieved_chunks"))
    reason = data.get("refusal_reason")
    if (
        not isinstance(answer, str)
        or not isinstance(refused, bool)
        or not isinstance(raw_sources, list)
        or retrieved_chunks is None
    ):
        return None
    if reason is not None and reason not in REFUSAL_REASONS:
        return None
    if refused != (reason is not None):
        return None
    if not refused and not answer.strip():
        return None

    sources: list[AnswerSource] = []
    for raw in raw_sources:
        if not isinstance(raw, dict):
            return None
        document_id = _text(raw.get("document_id"))
        filename = _text(raw.get("filename"))
        page = raw.get("page_number")
        if (
            document_id is None
            or filename is None
            or isinstance(page, bool)
            or not isinstance(page, int)
            or page < 1
        ):
            return None
        sources.append(
            AnswerSource(document_id, filename, page, _distance(raw.get("best_distance")))
        )
    return Answer(
        answer=answer,
        refused=refused,
        sources=tuple(sources),
        retrieved_chunks=retrieved_chunks,
        refusal_reason=reason,
        best_distance=_distance(data.get("best_distance")),
    )


def ask_question(base_url: str, question: str, top_k: int | None = None) -> ApiResult:
    """``POST /ask``. ``data`` : ``Answer``.

    Seule la question (normalisée) est envoyée : jamais l'historique ni les
    réponses précédentes. Une question invalide n'est pas envoyée.
    """
    problem = validate_question(question)
    if problem:
        return _failure("validation", problem)
    result = request_json(
        "POST",
        base_url,
        "/ask",
        timeout=TIMEOUT_ASK_S,
        json={"question": normalize_question(question), "top_k": top_k},
    )
    if result.error_kind == "timeout":
        # Poser une question ne modifie rien : on peut la reposer sans risque.
        return _failure(
            "timeout",
            f"The assistant did not answer within {int(TIMEOUT_ASK_S)} seconds. "
            "The model may be slow on this computer. Try again in a moment, or "
            "use a shorter, more specific question.",
        )
    return _typed(result, parse_answer)


# --- Lecture de /health -----------------------------------------------------


@dataclass(frozen=True)
class HealthSummary:
    """État affichable du tableau de bord, déduit d'un résultat de ``/health``."""

    api_online: bool
    vector_store: Literal["ok", "error", "unknown"]
    documents: int | None
    chunks: int | None
    ollama: str = "Not checked"  # /health ne vérifie pas Ollama
    message: str | None = None


def _count(value: Any) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    return None


def summarize_health(result: ApiResult) -> HealthSummary:
    """Interprète le résultat de :func:`get_health`.

    Le 503 de ``/health`` a pour corps un objet d'état (``status:
    "degraded"``) et non un ``detail`` : l'API est alors en ligne, mais la
    base vectorielle est en erreur.
    """
    body = result.data
    is_health_body = isinstance(body, dict) and "vector_store" in body
    if result.status_code is None or not is_health_body:
        message = result.error or "The API returned an unexpected response."
        return HealthSummary(
            api_online=False, vector_store="unknown", documents=None, chunks=None,
            message=message,
        )

    store = body.get("vector_store")
    return HealthSummary(
        api_online=True,
        vector_store=store if store in ("ok", "error") else "unknown",
        documents=_count(body.get("documents")),
        chunks=_count(body.get("chunks")),
        message=None if result.ok else result.error,
    )