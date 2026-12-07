"""Base vectorielle : stockage et recherche des chunks avec ChromaDB.

Ce module ne connaît ni Ollama ni les PDF : il reçoit des chunks (voir
`app/chunker.py`) ET leurs embeddings déjà calculés (voir `app/llm_client.py`).
ChromaDB ne calcule jamais d'embedding ici : la collection est créée avec
`embedding_function=None`, ce qui évite le modèle par défaut de ChromaDB
(téléchargement et mémoire inutiles).

Choix de conception :
  - stockage persistant dans `settings.chroma_dir` (`data/chroma/`) ;
  - distance cosinus (0 = identique, 1 = sans rapport, jusqu'à 2 = opposé).
    Les distances sont renvoyées BRUTES : le seuil de refus (`max_distance`)
    est appliqué par l'appelant ;
  - identifiant d'un chunk : « {document_id}:{chunk_index} » ;
  - métadonnées de chaque chunk : document_id, filename, page_number,
    chunk_index (le texte du chunk est stocké comme « document » Chroma) ;
  - un document est indexé en une fois : si l'ajout échoue en cours de route,
    les chunks déjà insérés sont supprimés (pas de document à moitié indexé).

Limites connues :
  - ChromaDB ignore SILENCIEUSEMENT un ajout dont l'identifiant existe déjà ;
    c'est pourquoi on vérifie nous-mêmes qu'un document n'est pas déjà indexé.
  - La recherche HNSW est approximative (résultats quasi exacts sur de petites
    collections comme les nôtres).
  - Une seule instance de VectorStore doit utiliser un dossier à la fois ;
    l'accès concurrent depuis plusieurs PROCESSUS n'est pas prévu.
  - Mémoire : un vecteur de 1024 flottants pèse environ 4 Ko ; 10 000 chunks
    représentent donc de l'ordre de quelques dizaines de Mo d'index.
"""

from __future__ import annotations

import logging
import math
import threading
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass

import chromadb
from chromadb.config import Settings as ChromaSettings

from app.chunker import Chunk
from app.config import Settings, get_settings
from app.llm_client import EMBEDDING_DIM

logger = logging.getLogger(__name__)

# Nombre de chunks envoyés à ChromaDB par appel (limite la mémoire utilisée).
DEFAULT_BATCH_SIZE = 128
# Nombre de métadonnées lues à la fois lors du listage des documents.
_LIST_PAGE_SIZE = 1000


# --- Exceptions -----------------------------------------------------------


class VectorStoreError(Exception):
    """Erreur de base pour tout problème de la base vectorielle."""


class DuplicateDocumentError(VectorStoreError):
    """Un document avec le même identifiant est déjà indexé."""


# --- Types de résultat ----------------------------------------------------


@dataclass(frozen=True)
class SearchHit:
    """Un chunk retrouvé par une recherche."""

    chunk_id: str
    document_id: str
    filename: str
    page_number: int
    chunk_index: int
    text: str
    distance: float  # distance cosinus brute : plus c'est petit, plus c'est proche


@dataclass(frozen=True)
class DocumentInfo:
    """Résumé d'un document indexé."""

    document_id: str
    filename: str
    chunk_count: int


def make_chunk_id(document_id: str, chunk_index: int) -> str:
    """Identifiant d'un chunk dans la base : « document_id:chunk_index »."""
    return f"{document_id}:{chunk_index}"


# --- Base vectorielle -----------------------------------------------------


class VectorStore:
    """Stockage persistant des chunks et recherche par similarité cosinus."""

    def __init__(self, settings: Settings | None = None) -> None:
        """Ouvre (ou crée) la base dans `settings.chroma_dir`.

        Raises:
            VectorStoreError: dossier inutilisable, base illisible, ou collection
                existante qui n'utilise pas la distance cosinus.
        """
        self._settings = settings or get_settings()
        self._lock = threading.RLock()
        try:
            path = self._settings.chroma_dir
            path.mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(
                path=str(path),
                settings=ChromaSettings(anonymized_telemetry=False),
            )
            self._collection = self._client.get_or_create_collection(
                name=self._settings.collection_name,
                metadata={"hnsw:space": "cosine"},
                embedding_function=None,  # embeddings toujours fournis par nous
            )
        except Exception as exc:
            raise VectorStoreError(
                f"Impossible d'ouvrir la base vectorielle dans {self._settings.chroma_dir} : "
                f"{type(exc).__name__} : {exc}"
            ) from exc
        self._check_cosine()

    def _check_cosine(self) -> None:
        """Refuse une collection déjà existante qui n'est pas en distance cosinus.

        `get_or_create_collection` garde silencieusement la configuration de la
        collection existante : sans cette vérification, on pourrait comparer des
        vecteurs avec une autre distance sans le savoir.
        """
        try:
            space = self._collection.configuration["hnsw"]["space"]
        except Exception:
            space = (self._collection.metadata or {}).get("hnsw:space")
        if space != "cosine":
            self.close()
            raise VectorStoreError(
                f"La collection « {self._settings.collection_name} » utilise la distance "
                f"« {space} » au lieu de « cosine ». Supprimez le dossier "
                f"{self._settings.chroma_dir} pour la recréer."
            )

    # --- Gestion des erreurs et du cycle de vie ---------------------------

    @contextmanager
    def _backend_errors(self, action: str) -> Iterator[None]:
        """Convertit toute erreur de ChromaDB en VectorStoreError."""
        try:
            yield
        except VectorStoreError:
            raise
        except Exception as exc:
            raise VectorStoreError(
                f"Erreur de la base vectorielle ({action}) : {type(exc).__name__} : {exc}"
            ) from exc

    def close(self) -> None:
        """Ferme la base (libère les fichiers ; important sous Windows)."""
        close = getattr(self._client, "close", None)
        if close is not None:
            try:
                close()
            except Exception:  # fermeture au mieux : rien à faire en cas d'échec
                logger.warning("Fermeture de la base vectorielle impossible.", exc_info=True)

    # --- Validation -------------------------------------------------------

    @staticmethod
    def _check_vector(vector: Sequence[float], label: str) -> None:
        if len(vector) != EMBEDDING_DIM:
            raise ValueError(
                f"{label} : dimension {len(vector)} au lieu de {EMBEDDING_DIM}."
            )
        if not all(math.isfinite(x) for x in vector):
            raise ValueError(f"{label} : contient NaN ou une valeur infinie.")

    @staticmethod
    def _check_text_id(value: str, label: str) -> None:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{label} ne peut pas être vide.")

    # --- Ajout ------------------------------------------------------------

    def add_chunks(
        self,
        document_id: str,
        filename: str,
        chunks: Sequence[Chunk],
        embeddings: Sequence[Sequence[float]],
        batch_size: int = DEFAULT_BATCH_SIZE,
    ) -> int:
        """Indexe tous les chunks d'un document ; renvoie leur nombre.

        `embeddings[i]` est le vecteur de `chunks[i]`. L'opération est « tout ou
        rien » : si l'insertion échoue, les chunks déjà ajoutés sont retirés.

        Raises:
            ValueError: arguments invalides (identifiants vides, aucun chunk,
                nombre de vecteurs différent, mauvaise dimension, NaN, index de
                chunk en double, texte vide, `batch_size` invalide). Rien n'est
                écrit dans ce cas.
            DuplicateDocumentError: `document_id` est déjà indexé.
            VectorStoreError: erreur de ChromaDB.
        """
        self._check_text_id(document_id, "document_id")
        self._check_text_id(filename, "filename")
        if batch_size <= 0:
            raise ValueError("batch_size doit être strictement positif.")
        if not chunks:
            raise ValueError("Aucun chunk à indexer.")
        if len(chunks) != len(embeddings):
            raise ValueError(
                f"{len(chunks)} chunk(s) mais {len(embeddings)} embedding(s)."
            )
        indexes = [chunk.chunk_index for chunk in chunks]
        if len(set(indexes)) != len(indexes):
            raise ValueError("Deux chunks ont le même chunk_index.")
        for position, (chunk, vector) in enumerate(zip(chunks, embeddings)):
            if not chunk.text.strip():
                raise ValueError(f"Le chunk n°{position} est vide.")
            self._check_vector(vector, f"Embedding du chunk n°{position}")

        with self._lock:
            if self._has_document(document_id):
                raise DuplicateDocumentError(
                    f"Le document « {document_id} » est déjà indexé."
                )
            try:
                for start in range(0, len(chunks), batch_size):
                    batch = slice(start, start + batch_size)
                    with self._backend_errors("ajout de chunks"):
                        self._collection.add(
                            ids=[make_chunk_id(document_id, c.chunk_index) for c in chunks[batch]],
                            embeddings=[[float(x) for x in v] for v in embeddings[batch]],
                            documents=[c.text for c in chunks[batch]],
                            metadatas=[
                                {
                                    "document_id": document_id,
                                    "filename": filename,
                                    "page_number": c.page_number,
                                    "chunk_index": c.chunk_index,
                                }
                                for c in chunks[batch]
                            ],
                        )
            except VectorStoreError as exc:
                self._rollback(document_id, exc)
                raise
        return len(chunks)

    def _rollback(self, document_id: str, cause: Exception) -> None:
        """Retire les chunks déjà insérés d'un ajout qui a échoué (au mieux)."""
        try:
            with self._backend_errors("annulation de l'ajout"):
                self._collection.delete(where={"document_id": document_id})
        except VectorStoreError:
            logger.error(
                "Annulation impossible pour « %s » après l'échec « %s » : la base peut "
                "contenir un document partiel ; supprimez-le avec delete_document.",
                document_id,
                cause,
            )

    # --- Recherche --------------------------------------------------------

    def search(
        self, query_embedding: Sequence[float], top_k: int | None = None
    ) -> list[SearchHit]:
        """Renvoie les `top_k` chunks les plus proches, du plus proche au plus éloigné.

        Args:
            query_embedding: vecteur de la question (calculé par LLMClient).
            top_k: nombre de résultats ; par défaut `settings.top_k`.

        Les distances sont brutes (aucun seuil appliqué). Une base vide donne
        une liste vide.

        Raises:
            ValueError: `top_k` invalide ou vecteur incorrect (dimension, NaN).
            VectorStoreError: erreur de ChromaDB ou résultat inexploitable.
        """
        top_k = self._settings.top_k if top_k is None else top_k
        if top_k <= 0:
            raise ValueError("top_k doit être strictement positif.")
        self._check_vector(query_embedding, "Embedding de la requête")

        with self._lock:
            with self._backend_errors("comptage"):
                total = self._collection.count()
            if total == 0:
                return []
            with self._backend_errors("recherche"):
                raw = self._collection.query(
                    query_embeddings=[[float(x) for x in query_embedding]],
                    n_results=min(top_k, total),
                    include=["documents", "metadatas", "distances"],
                )
        return self._parse_hits(raw)

    @staticmethod
    def _parse_hits(raw: dict) -> list[SearchHit]:
        try:
            ids = raw["ids"][0]
            documents = raw["documents"][0]
            metadatas = raw["metadatas"][0]
            distances = raw["distances"][0]
            hits = [
                SearchHit(
                    chunk_id=chunk_id,
                    document_id=str(meta["document_id"]),
                    filename=str(meta["filename"]),
                    page_number=int(meta["page_number"]),
                    chunk_index=int(meta["chunk_index"]),
                    text=text,
                    distance=float(distance),
                )
                for chunk_id, text, meta, distance in zip(ids, documents, metadatas, distances)
            ]
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise VectorStoreError(
                f"Résultat de recherche inexploitable : {type(exc).__name__} : {exc}"
            ) from exc
        return sorted(hits, key=lambda hit: hit.distance)

    # --- Suppression et consultation -------------------------------------

    def delete_document(self, document_id: str) -> int:
        """Supprime tous les chunks d'un document ; renvoie le nombre supprimé.

        Un document inconnu n'est pas une erreur : le résultat est simplement 0.
        """
        self._check_text_id(document_id, "document_id")
        with self._lock:
            deleted = self.count_chunks(document_id)
            if deleted:
                with self._backend_errors("suppression"):
                    self._collection.delete(where={"document_id": document_id})
        return deleted

    def _has_document(self, document_id: str) -> bool:
        with self._backend_errors("lecture"):
            found = self._collection.get(
                where={"document_id": document_id}, limit=1, include=[]
            )
        return bool(found["ids"])

    def has_document(self, document_id: str) -> bool:
        """Indique si au moins un chunk de ce document est indexé."""
        self._check_text_id(document_id, "document_id")
        with self._lock:
            return self._has_document(document_id)

    def count_chunks(self, document_id: str | None = None) -> int:
        """Nombre de chunks d'un document, ou de toute la base si `document_id` est None."""
        if document_id is not None:
            self._check_text_id(document_id, "document_id")
        with self._lock:
            with self._backend_errors("comptage"):
                if document_id is None:
                    return self._collection.count()
                found = self._collection.get(where={"document_id": document_id}, include=[])
                return len(found["ids"])

    def list_documents(self) -> list[DocumentInfo]:
        """Liste les documents indexés (triés par nom de fichier, puis identifiant).

        Les métadonnées sont lues par pages pour limiter la mémoire utilisée.
        """
        counts: dict[str, int] = {}
        names: dict[str, str] = {}
        with self._lock:
            offset = 0
            while True:
                with self._backend_errors("liste des documents"):
                    page = self._collection.get(
                        include=["metadatas"], limit=_LIST_PAGE_SIZE, offset=offset
                    )
                metadatas = page["metadatas"] or []
                with self._backend_errors("lecture des métadonnées"):
                    for meta in metadatas:
                        document_id = str(meta["document_id"])
                        counts[document_id] = counts.get(document_id, 0) + 1
                        names[document_id] = str(meta["filename"])
                if len(metadatas) < _LIST_PAGE_SIZE:
                    break
                offset += _LIST_PAGE_SIZE
        documents = [DocumentInfo(i, names[i], counts[i]) for i in counts]
        return sorted(documents, key=lambda d: (d.filename, d.document_id))