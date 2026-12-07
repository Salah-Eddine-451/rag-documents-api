"""API REST FastAPI du système RAG documentaire.

Endpoints :
  GET    /health                    état de l'API et de la base vectorielle
  POST   /documents                 importer et indexer un PDF
  GET    /documents                 lister les documents indexés
  DELETE /documents/{document_id}   supprimer un document
  POST   /ask                       poser une question aux documents

Architecture :
  - `create_app()` construit l'application SANS ouvrir ni Ollama ni ChromaDB.
    Les ressources (Settings, LLMClient, VectorStore, RAGService) sont créées une
    seule fois par le `lifespan` au démarrage, rangées dans `app.state`, puis
    fermées à l'arrêt. Importer ce module n'a donc aucun effet de bord.
  - Les ressources créées par `create_app` elles-mêmes sont les seules fermées à
    l'arrêt ; celles qu'on lui injecte (tests) restent à la charge de l'appelant.
  - Les routes sont synchrones (`def`) : FastAPI les exécute dans son pool de
    threads, ce qui évite de bloquer la boucle d'événements avec Ollama, ChromaDB
    ou la lecture des PDF.
  - Chaque route reçoit ses ressources par `Depends` (remplaçables dans les tests
    avec `app.dependency_overrides`).

Erreurs HTTP : toutes au format `{"detail": "message en français"}`. Les détails
techniques (chemins, traces, messages d'exceptions) vont dans les logs du serveur,
jamais dans la réponse.
  422  requête invalide, fichier non PDF, PDF illisible ou sans texte
  413  fichier trop volumineux
  404  document inconnu
  503  Ollama ou base vectorielle indisponible
  502  réponse inutilisable d'Ollama
  500  erreur interne inattendue

Limites connues :
  - Le serveur reçoit tout le fichier envoyé (fichier temporaire de Starlette)
    AVANT que la route puisse le refuser pour sa taille : la limite protège la
    mémoire et la base, pas la bande passante ni le disque temporaire.
  - /health ne vérifie PAS Ollama (il ne déclenche aucun appel au modèle).
  - Le PDF d'origine est conservé dans `settings.raw_dir`, sous le nom
    « {document_id}.pdf » ; les statistiques de pages ne sont pas persistées.
"""

import io
import logging
import re
import unicodedata
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path, PureWindowsPath
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, File, HTTPException
from fastapi import Path as PathParam
from fastapi import Request, UploadFile, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from app.chunker import chunk_pages
from app.config import Settings, get_settings
from app.llm_client import (
    LLMClient,
    LLMError,
    ModelNotFoundError,
    OllamaTimeoutError,
    OllamaUnavailableError,
)
from app.pdf_loader import InvalidPdfError, NoTextError, PdfLoadError, load_pdf
from app.rag_service import InvalidQuestionError, RAGService
from app.schemas import (
    AskRequest,
    AskResponse,
    DeleteDocumentResponse,
    DocumentListResponse,
    DocumentResponse,
    DocumentSummary,
)
from app.vector_store import VectorStore, VectorStoreError

logger = logging.getLogger(__name__)

API_VERSION = "1.0.0"
MAX_FILENAME_CHARS = 255
# Un PDF commence par « %PDF- » (les lecteurs tolèrent quelques octets avant).
PDF_SIGNATURE = b"%PDF-"
PDF_SIGNATURE_WINDOW = 1024
# Forme exacte des identifiants créés par `uuid.uuid4()` : seule forme acceptée
# pour retrouver un fichier sur le disque.
_UUID4 = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}")


# --- Modèles propres à ce module -----------------------------------------


class ErrorResponse(BaseModel):
    """Format de toutes les erreurs de l'API."""

    detail: str = Field(description="Message d'erreur en français, sans détail technique.")


class HealthResponse(BaseModel):
    """État de l'API (réponse de `GET /health`)."""

    status: Literal["ok", "degraded"] = Field(
        description="`ok` si l'API et la base vectorielle répondent ; `degraded` sinon."
    )
    vector_store: Literal["ok", "error"] = Field(description="État de la base vectorielle.")
    ollama: Literal["not_checked"] = Field(
        default="not_checked",
        description="Ollama n'est PAS vérifié par ce endpoint (aucun appel au modèle).",
    )
    documents: int | None = Field(description="Nombre de documents indexés (nul si la base est en erreur).")
    chunks: int | None = Field(description="Nombre de passages indexés (nul si la base est en erreur).")


# --- Ressources et dépendances -------------------------------------------


def _resource(request: Request, name: str):
    """Lit une ressource créée par le lifespan ; 503 si l'application n'a pas démarré."""
    try:
        return getattr(request.app.state, name)
    except AttributeError:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE, "Le service n'est pas initialisé."
        ) from None


def get_app_settings(request: Request) -> Settings:
    return _resource(request, "settings")


def get_llm(request: Request) -> LLMClient:
    return _resource(request, "llm")


def get_store(request: Request) -> VectorStore:
    return _resource(request, "store")


def get_rag(request: Request) -> RAGService:
    return _resource(request, "rag")


SettingsDep = Annotated[Settings, Depends(get_app_settings)]
LLMDep = Annotated[LLMClient, Depends(get_llm)]
StoreDep = Annotated[VectorStore, Depends(get_store)]
RagDep = Annotated[RAGService, Depends(get_rag)]


# --- Traduction des erreurs en réponses HTTP -----------------------------


def _error(status_code: int, message: str) -> JSONResponse:
    return JSONResponse(status_code=status_code, content={"detail": message})


def handle_llm_error(request: Request, exc: LLMError) -> JSONResponse:
    """Erreurs d'Ollama : 503 si indisponible, 502 si la réponse est inutilisable."""
    logger.warning("Erreur Ollama (%s) : %s", type(exc).__name__, exc)
    if isinstance(exc, OllamaTimeoutError):
        return _error(503, "Ollama n'a pas répondu à temps. Réessayez plus tard.")
    if isinstance(exc, OllamaUnavailableError):
        return _error(503, "Ollama est injoignable. Vérifiez qu'il est lancé.")
    if isinstance(exc, ModelNotFoundError):
        return _error(503, "Un modèle requis n'est pas installé sur le serveur Ollama.")
    return _error(502, "Ollama a renvoyé une réponse inutilisable.")


def handle_vector_store_error(request: Request, exc: VectorStoreError) -> JSONResponse:
    logger.error("Erreur de la base vectorielle (%s) : %s", type(exc).__name__, exc)
    return _error(503, "La base vectorielle est momentanément indisponible.")


def handle_invalid_question(request: Request, exc: InvalidQuestionError) -> JSONResponse:
    # Message écrit par rag_service (sans donnée sensible) : on peut le renvoyer.
    return _error(422, str(exc))


def handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
    logger.exception("Erreur interne inattendue sur %s %s", request.method, request.url.path)
    return _error(500, "Erreur interne du serveur.")


# --- Fonctions utilitaires (fichiers) ------------------------------------


def clean_filename(raw_name: str | None) -> str:
    """Nom de fichier sûr à afficher et à stocker dans les métadonnées.

    Ne garde que le dernier composant (les séparateurs `/` ET `\\` sont traités
    sur tous les systèmes), retire les caractères de contrôle, et exige
    l'extension `.pdf` (casse ignorée). Ce nom n'est JAMAIS utilisé pour
    construire un chemin : le fichier stocké porte le nom de l'identifiant.

    Raises:
        HTTPException: 422 si le nom est absent, vide, trop long ou non PDF.
    """
    if not raw_name:
        raise HTTPException(422, "Le nom du fichier est manquant.")
    name = PureWindowsPath(raw_name).name
    name = "".join(c for c in name if unicodedata.category(c)[0] != "C").strip()
    if not name or name in {".", ".."}:
        raise HTTPException(422, "Le nom du fichier est invalide.")
    if len(name) > MAX_FILENAME_CHARS:
        raise HTTPException(422, f"Le nom du fichier est trop long ({MAX_FILENAME_CHARS} caractères maximum).")
    if Path(name).suffix.lower() != ".pdf":
        raise HTTPException(422, "Seuls les fichiers PDF (extension .pdf) sont acceptés.")
    return name


def read_upload(file: UploadFile, max_bytes: int) -> bytes:
    """Lit le fichier envoyé, sans jamais dépasser `max_bytes + 1` octets en mémoire.

    Raises:
        HTTPException: 413 si le fichier dépasse la limite ; 422 s'il est vide ou
            ne commence pas par la signature d'un PDF. Le `content_type` annoncé
            par le client n'est pas utilisé : il est trivial à falsifier.
    """
    too_big = HTTPException(
        413, f"Le fichier dépasse la taille maximale autorisée ({max_bytes // (1024 * 1024)} Mo)."
    )
    if file.size is not None and file.size > max_bytes:
        raise too_big
    data = file.file.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise too_big
    if not data:
        raise HTTPException(422, "Le fichier est vide.")
    if PDF_SIGNATURE not in data[:PDF_SIGNATURE_WINDOW]:
        raise HTTPException(422, "Le contenu du fichier n'est pas celui d'un PDF.")
    return data


def stored_pdf_path(raw_dir: Path, document_id: str) -> Path | None:
    """Chemin du PDF conservé pour `document_id`, ou None si l'identifiant n'a pas la
    forme d'un UUID v4 créé par l'API.

    Le chemin est TOUJOURS dérivé de l'identifiant, jamais d'une valeur libre du
    client ; un identifiant de forme inattendue ne désigne donc aucun fichier.
    """
    if not _UUID4.fullmatch(document_id):
        return None
    path = raw_dir / f"{document_id}.pdf"
    if path.resolve().parent != raw_dir.resolve():  # défense en profondeur
        return None
    return path


def save_pdf(raw_dir: Path, document_id: str, data: bytes) -> Path:
    """Écrit le PDF d'origine de façon atomique (fichier partiel puis renommage)."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    final = raw_dir / f"{document_id}.pdf"
    partial = raw_dir / f"{document_id}.pdf.part"
    try:
        partial.write_bytes(data)
        partial.replace(final)
    except BaseException:
        _remove_file(partial)
        raise
    return final


def _remove_file(path: Path) -> None:
    """Supprime un fichier s'il existe ; une erreur est journalisée, pas propagée."""
    try:
        path.unlink(missing_ok=True)
    except OSError:
        logger.exception("Suppression impossible du fichier %s", path.name)


def discard_document(store: VectorStore, pdf_path: Path, document_id: str) -> None:
    """Annule une indexation échouée : retire les chunks éventuels et le PDF (au mieux)."""
    try:
        store.delete_document(document_id)
    except Exception:
        logger.exception("Nettoyage de la base impossible pour le document %s", document_id)
    _remove_file(pdf_path)


# --- Application ----------------------------------------------------------

_ERRORS = {
    422: {"model": ErrorResponse, "description": "Requête ou fichier invalide."},
    503: {"model": ErrorResponse, "description": "Ollama ou base vectorielle indisponible."},
}


def create_app(
    *,
    settings: Settings | None = None,
    llm: LLMClient | None = None,
    store: VectorStore | None = None,
    rag_service: RAGService | None = None,
) -> FastAPI:
    """Construit l'application. Aucune ressource n'est ouverte avant le démarrage.

    Les paramètres servent à injecter des remplaçants (tests) ; absents, les
    ressources réelles sont créées par le lifespan, une seule fois.
    """

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        resolved_settings = settings if settings is not None else get_settings()
        owns_store = store is None
        resolved_store = store if store is not None else VectorStore(resolved_settings)
        try:
            resolved_llm = llm if llm is not None else LLMClient(resolved_settings)
            resolved_rag = (
                rag_service
                if rag_service is not None
                else RAGService(resolved_llm, resolved_store, resolved_settings)
            )
            resolved_settings.raw_dir.mkdir(parents=True, exist_ok=True)
        except Exception:
            if owns_store:
                resolved_store.close()
            raise

        app.state.settings = resolved_settings
        app.state.llm = resolved_llm
        app.state.store = resolved_store
        app.state.rag = resolved_rag
        logger.info("API démarrée (base : %s).", resolved_settings.chroma_dir.name)
        try:
            yield
        finally:
            if owns_store:
                resolved_store.close()
            logger.info("API arrêtée.")

    app = FastAPI(
        title="RAG Documents API",
        description=(
            "Questions-réponses locales sur des documents PDF : indexation, recherche "
            "sémantique (ChromaDB), génération avec Ollama, réponses accompagnées des "
            "sources (document et page) et refus lorsque les documents ne contiennent "
            "pas l'information."
        ),
        version=API_VERSION,
        lifespan=lifespan,
    )
    app.add_exception_handler(LLMError, handle_llm_error)
    app.add_exception_handler(VectorStoreError, handle_vector_store_error)
    app.add_exception_handler(InvalidQuestionError, handle_invalid_question)
    app.add_exception_handler(Exception, handle_unexpected_error)

    @app.get(
        "/health",
        response_model=HealthResponse,
        responses={503: {"model": HealthResponse, "description": "Base vectorielle en erreur."}},
        tags=["Santé"],
        summary="État de l'API",
    )
    def health(store: StoreDep):
        """Vérifie que l'API et la base vectorielle répondent.

        Ollama n'est pas vérifié (aucun modèle n'est sollicité). Le nombre de
        documents oblige à lire les métadonnées de la base : coût négligeable à
        l'échelle de ce projet.
        """
        try:
            documents = len(store.list_documents())
            chunks = store.count_chunks()
        except VectorStoreError as exc:
            logger.error("Santé : base vectorielle en erreur (%s) : %s", type(exc).__name__, exc)
            degraded = HealthResponse(status="degraded", vector_store="error", documents=None, chunks=None)
            return JSONResponse(status_code=503, content=degraded.model_dump())
        return HealthResponse(status="ok", vector_store="ok", documents=documents, chunks=chunks)

    @app.post(
        "/documents",
        response_model=DocumentResponse,
        status_code=status.HTTP_201_CREATED,
        responses={
            **_ERRORS,
            413: {"model": ErrorResponse, "description": "Fichier trop volumineux."},
        },
        tags=["Documents"],
        summary="Importer et indexer un PDF",
    )
    def upload_document(
        file: Annotated[UploadFile, File(description="Fichier PDF à indexer.")],
        settings: SettingsDep,
        llm: LLMDep,
        store: StoreDep,
    ):
        """Extrait le texte page par page, le découpe, calcule les embeddings et indexe le PDF.

        Un échec laisse la base et le dossier des PDF dans leur état d'avant.
        """
        filename = clean_filename(file.filename)
        data = read_upload(file, settings.max_upload_mb * 1024 * 1024)

        try:
            loaded = load_pdf(io.BytesIO(data))
        except NoTextError:
            raise HTTPException(
                422, "Aucun texte exploitable dans ce PDF (document scanné ? l'OCR n'est pas pris en charge)."
            ) from None
        except PdfLoadError as exc:
            kind = "invalide" if isinstance(exc, InvalidPdfError) else "illisible"
            logger.warning("PDF %s refusé (%s) : %s", kind, type(exc).__name__, exc)
            raise HTTPException(
                422, "Le fichier n'est pas un PDF lisible (corrompu, protégé par un mot de passe ou chiffré)."
            ) from None

        chunks = chunk_pages(loaded.pages, settings.chunk_size, settings.chunk_overlap)
        if not chunks:
            raise HTTPException(422, "Aucun texte exploitable dans ce PDF.")

        document_id = str(uuid.uuid4())
        # Construite AVANT toute écriture : si ses invariants échouent, rien n'est stocké.
        response = DocumentResponse(
            document_id=document_id,
            filename=filename,
            chunk_count=len(chunks),
            total_pages=loaded.total_pages,
            indexed_pages=len(loaded.pages),
            empty_pages=loaded.empty_pages,
            failed_pages=loaded.failed_pages,
        )

        embeddings = llm.embed([chunk.text for chunk in chunks])  # LLMError -> 503 / 502

        try:
            pdf_path = save_pdf(settings.raw_dir, document_id, data)
        except OSError:
            logger.exception("Enregistrement du PDF impossible pour le document %s", document_id)
            raise HTTPException(500, "Impossible d'enregistrer le fichier sur le serveur.") from None

        try:
            store.add_chunks(document_id, filename, chunks, embeddings)
        except Exception:
            discard_document(store, pdf_path, document_id)
            raise  # traduite par les gestionnaires d'erreurs (503 ou 500)

        logger.info(
            "Document %s indexé : %d chunk(s), %d/%d page(s).",
            document_id, len(chunks), len(loaded.pages), loaded.total_pages,
        )
        return response

    @app.get(
        "/documents",
        response_model=DocumentListResponse,
        responses={503: _ERRORS[503]},
        tags=["Documents"],
        summary="Lister les documents indexés",
    )
    def list_documents(store: StoreDep):
        """Documents présents dans la base. Les statistiques de pages ne sont pas conservées."""
        documents = [DocumentSummary.model_validate(info) for info in store.list_documents()]
        return DocumentListResponse(documents=documents, total=len(documents))

    @app.delete(
        "/documents/{document_id}",
        response_model=DeleteDocumentResponse,
        responses={
            404: {"model": ErrorResponse, "description": "Document inconnu."},
            503: _ERRORS[503],
        },
        tags=["Documents"],
        summary="Supprimer un document",
    )
    def delete_document(
        document_id: Annotated[str, PathParam(min_length=1, max_length=128, description="Identifiant du document.")],
        settings: SettingsDep,
        store: StoreDep,
    ):
        """Supprime le PDF d'origine puis les passages indexés du document.

        Le fichier part en premier : si sa suppression échoue, rien n'a changé et on
        peut réessayer. Une suppression de la base qui échouerait ensuite se
        rejoue sans problème (fichier déjà absent).
        """
        if not store.has_document(document_id):
            raise HTTPException(404, "Document introuvable.")

        pdf_path = stored_pdf_path(settings.raw_dir, document_id)
        if pdf_path is not None:
            try:
                pdf_path.unlink(missing_ok=True)
            except OSError:
                logger.exception("Suppression impossible du PDF du document %s", document_id)
                raise HTTPException(500, "Impossible de supprimer le fichier PDF du serveur.") from None

        deleted_chunks = store.delete_document(document_id)
        if deleted_chunks == 0:  # supprimé entre-temps par une autre requête
            raise HTTPException(404, "Document introuvable.")
        return DeleteDocumentResponse(document_id=document_id, deleted_chunks=deleted_chunks, deleted=True)

    @app.post(
        "/ask",
        response_model=AskResponse,
        responses={**_ERRORS, 502: {"model": ErrorResponse, "description": "Réponse inutilisable d'Ollama."}},
        tags=["Questions"],
        summary="Poser une question aux documents",
    )
    def ask(payload: AskRequest, rag: RagDep):
        """Répond uniquement à partir des documents indexés, avec les sources consultées.

        Un refus (`refused=true`) est une réponse normale (HTTP 200), pas une erreur.
        """
        result = rag.ask(question=payload.question, top_k=payload.top_k)
        return AskResponse.model_validate(result)

    return app


# `uvicorn app.main:app` : l'application est créée à l'import, mais Ollama et
# ChromaDB ne sont ouverts qu'au démarrage du serveur (lifespan).
app = create_app()