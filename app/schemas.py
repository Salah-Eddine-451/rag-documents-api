"""Modèles Pydantic (v2) des requêtes et des réponses de l'API.

Ce module décrit uniquement la FORME des échanges HTTP : il ne contient aucune
logique métier et n'importe pas FastAPI. Les limites de la question et de
`top_k` sont reprises de `app/rag_service.py` (une seule source de vérité).

Cohérence avec la couche métier :
  - `AskRequest` est volontairement au moins aussi strict que `RAGService.ask` :
    une requête acceptée ici ne peut pas être rejetée ensuite par le service
    pour sa longueur ou son `top_k`.
  - Les modèles de réponse (`AskResponse`, `DocumentResponse`, ...) vérifient les
    invariants que la couche métier garantit déjà. Une violation signale un
    bogue côté serveur, pas une erreur du client.
  - `SourceResponse`, `AskResponse` et `DocumentSummary` se construisent
    directement depuis les objets métier (`from_attributes=True`).
"""

from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.rag_service import MAX_QUESTION_CHARS, MAX_TOP_K

RefusalReason = Literal["no_relevant_chunks", "model_declined"]

PageNumber = Annotated[int, Field(ge=1, description="Numéro de page, à partir de 1.")]


# --- Requête --------------------------------------------------------------


class AskRequest(BaseModel):
    """Question posée aux documents indexés (corps de `POST /ask`)."""

    model_config = ConfigDict(extra="forbid")

    question: str = Field(
        strict=True,  # une vraie chaîne : pas de conversion depuis des octets
        min_length=1,
        max_length=MAX_QUESTION_CHARS,
        description=f"Question en langage naturel (1 à {MAX_QUESTION_CHARS} caractères).",
        examples=["Quel est le ratio de solvabilité de la banque ?"],
    )
    top_k: int | None = Field(
        default=None,
        ge=1,
        le=MAX_TOP_K,
        description=(
            f"Nombre de passages recherchés (entier de 1 à {MAX_TOP_K}). "
            "Si absent : valeur de la configuration."
        ),
    )

    @field_validator("question")
    @classmethod
    def question_must_not_be_blank(cls, value: str) -> str:
        """Refuse une question composée uniquement d'espaces (la valeur n'est pas modifiée)."""
        if not value.strip():
            raise ValueError("La question ne peut pas être vide.")
        return value

    @field_validator("top_k", mode="before")
    @classmethod
    def top_k_must_be_a_real_integer(cls, value: object) -> object:
        """Refuse les booléens, les décimaux et les textes (`true`, `2.0`, `"3"`).

        Sans cela, Pydantic convertirait silencieusement `true` en 1.
        """
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError("top_k doit être un entier (les booléens, décimaux et textes sont refusés).")
        return value


# --- Réponse à une question ----------------------------------------------


class SourceResponse(BaseModel):
    """Une page de document consultée pour répondre."""

    model_config = ConfigDict(from_attributes=True)

    document_id: str = Field(min_length=1, description="Identifiant du document.")
    filename: str = Field(min_length=1, description="Nom du fichier PDF d'origine.")
    page_number: PageNumber
    best_distance: float = Field(
        allow_inf_nan=False,
        description=(
            "Plus petite distance cosinus parmi les passages retenus de cette page "
            "(0 = identique ; plus la valeur est petite, plus le passage est proche)."
        ),
    )


class AskResponse(BaseModel):
    """Réponse à une question, avec les sources consultées."""

    model_config = ConfigDict(from_attributes=True)

    answer: str = Field(description="Réponse, ou message de refus si `refused` vaut vrai.")
    refused: bool = Field(description="Vrai si le système refuse de répondre.")
    sources: list[SourceResponse] = Field(
        description=(
            "Pages consultées, sans doublon (document, page). Ce sont les passages transmis "
            "au modèle, pas une preuve que chacun a servi à rédiger la réponse. "
            "Vide en cas de refus."
        )
    )
    retrieved_chunks: int = Field(
        ge=0,
        description="Nombre de passages transmis au modèle (0 si le refus vient du seuil de distance).",
    )
    refusal_reason: RefusalReason | None = Field(
        description=(
            "`no_relevant_chunks` : aucun passage assez proche, le modèle n'a pas été appelé. "
            "`model_declined` : le modèle a indiqué que les extraits ne permettent pas de répondre. "
            "Nul si la question a reçu une réponse."
        )
    )
    best_distance: float | None = Field(
        allow_inf_nan=False,
        description=(
            "Plus petite distance de tous les passages trouvés, même écartés ; nulle si "
            "la recherche n'a rien renvoyé. Utile pour calibrer le seuil de refus."
        ),
    )

    @model_validator(mode="after")
    def check_refusal_consistency(self) -> Self:
        """Vérifie que `refused`, `refusal_reason`, `sources` et `retrieved_chunks` concordent."""
        if self.refused != (self.refusal_reason is not None):
            raise ValueError("`refused` et `refusal_reason` doivent être cohérents.")
        if self.refused and self.sources:
            raise ValueError("Un refus ne peut pas contenir de sources.")
        if self.refusal_reason == "no_relevant_chunks" and self.retrieved_chunks != 0:
            raise ValueError("Un refus `no_relevant_chunks` n'a transmis aucun passage au modèle.")
        return self


# --- Documents -------------------------------------------------------------


class DocumentSummary(BaseModel):
    """Document indexé, tel que la base vectorielle le décrit (élément de `GET /documents`)."""

    model_config = ConfigDict(from_attributes=True)

    document_id: str = Field(min_length=1, description="Identifiant du document.")
    filename: str = Field(min_length=1, description="Nom du fichier PDF d'origine.")
    chunk_count: int = Field(ge=1, description="Nombre de passages (chunks) indexés pour ce document.")


class DocumentResponse(BaseModel):
    """Résultat de l'indexation d'un document (réponse de `POST /documents`)."""

    document_id: str = Field(min_length=1, description="Identifiant attribué au document.")
    filename: str = Field(min_length=1, description="Nom du fichier PDF d'origine.")
    chunk_count: int = Field(ge=1, description="Nombre de passages (chunks) indexés.")
    total_pages: int = Field(ge=1, description="Nombre total de pages du PDF.")
    indexed_pages: int = Field(ge=1, description="Nombre de pages dont le texte a été indexé.")
    empty_pages: list[PageNumber] = Field(
        description=(
            "Pages NON indexées : sans texte exploitable, trop courtes (page de garde, simple "
            "numéro) ou dont l'extraction a échoué."
        )
    )
    failed_pages: list[PageNumber] = Field(
        description="Parmi les pages non indexées, celles dont l'extraction a échoué (PDF abîmé)."
    )

    @model_validator(mode="after")
    def check_page_counts(self) -> Self:
        """Vérifie que les pages indexées et non indexées couvrent exactement le PDF."""
        if len(set(self.empty_pages)) != len(self.empty_pages):
            raise ValueError("`empty_pages` contient des doublons.")
        if any(page > self.total_pages for page in self.empty_pages):
            raise ValueError("`empty_pages` contient une page au-delà de `total_pages`.")
        if self.indexed_pages + len(self.empty_pages) != self.total_pages:
            raise ValueError("`indexed_pages` + pages non indexées doit être égal à `total_pages`.")
        if not set(self.failed_pages) <= set(self.empty_pages):
            raise ValueError("Toute page de `failed_pages` doit aussi figurer dans `empty_pages`.")
        return self


class DocumentListResponse(BaseModel):
    """Liste des documents indexés (réponse de `GET /documents`)."""

    documents: list[DocumentSummary] = Field(description="Documents indexés.")
    total: int = Field(ge=0, description="Nombre de documents indexés.")

    @model_validator(mode="after")
    def check_total(self) -> Self:
        if self.total != len(self.documents):
            raise ValueError("`total` doit être égal au nombre de documents listés.")
        return self


class DeleteDocumentResponse(BaseModel):
    """Résultat de la suppression d'un document (réponse de `DELETE /documents/{id}`)."""

    document_id: str = Field(min_length=1, description="Identifiant du document visé.")
    deleted_chunks: int = Field(ge=0, description="Nombre de passages supprimés de la base.")
    deleted: bool = Field(description="Vrai si au moins un passage a été supprimé.")

    @model_validator(mode="after")
    def check_deleted_flag(self) -> Self:
        if self.deleted != (self.deleted_chunks > 0):
            raise ValueError("`deleted` doit valoir vrai exactement quand `deleted_chunks` est positif.")
        return self