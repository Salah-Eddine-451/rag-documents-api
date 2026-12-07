"""Client Ollama : embeddings (bge-m3) et génération de texte (qwen2.5:1.5b).

Ce module est la SEULE porte d'entrée vers Ollama. Il fait trois choses :
  - appeler Ollama avec les réglages de `app/config.py` ;
  - vérifier que les réponses sont exploitables (nombre et dimension des
    vecteurs, texte non vide) ;
  - traduire toutes les erreurs du package `ollama` / `httpx` en quelques
    exceptions du projet (`LLMError` et ses sous-classes), pour que le reste
    de l'application n'ait pas à connaître ces bibliothèques.

Il ne construit AUCUN prompt : le texte à envoyer au modèle est préparé par
l'appelant.

Limite connue : si le prompt dépasse `num_ctx`, Ollama le tronque sans lever
d'erreur. On ne peut donc que le SIGNALER (avertissement dans les logs, quand
le nombre de tokens du prompt atteint `num_ctx`) ; ce n'est pas une garantie.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator, Sequence
from contextlib import contextmanager

import httpx
import ollama
from ollama import RequestError, ResponseError

from app.config import Settings, get_settings

logger = logging.getLogger(__name__)

# Dimension des vecteurs produits par bge-m3.
EMBEDDING_DIM = 1024
# Nombre maximal de textes par appel d'embedding : évite les requêtes énormes
# (mémoire limitée : 8 Go) lors de l'indexation d'un long document.
DEFAULT_BATCH_SIZE = 32


# --- Exceptions -----------------------------------------------------------


class LLMError(Exception):
    """Erreur de base pour tout problème lié à Ollama."""


class OllamaUnavailableError(LLMError):
    """Ollama est injoignable (non lancé, mauvaise adresse, connexion coupée)."""


class OllamaTimeoutError(OllamaUnavailableError):
    """Ollama n'a pas répondu dans le délai `request_timeout_s`."""


class ModelNotFoundError(LLMError):
    """Le modèle demandé n'est pas installé dans Ollama."""


class LLMResponseError(LLMError):
    """Ollama a répondu, mais par une erreur ou une réponse inutilisable."""


# --- Client ---------------------------------------------------------------


class LLMClient:
    """Interface unique vers Ollama pour les embeddings et la génération."""

    def __init__(
        self,
        settings: Settings | None = None,
        client: ollama.Client | None = None,
    ) -> None:
        """Prépare le client.

        Args:
            settings: réglages ; par défaut ceux de `get_settings()`.
            client: client `ollama.Client` déjà construit (utile aux tests).
                Par défaut, un client est créé avec l'adresse et le délai
                d'attente de la configuration. Aucune connexion n'est ouverte
                avant le premier appel.
        """
        self._settings = settings or get_settings()
        self._client = client or ollama.Client(
            host=self._settings.ollama_host,
            timeout=self._settings.request_timeout_s,
        )

    # --- Traduction des erreurs ------------------------------------------

    @contextmanager
    def _translate_errors(self, model: str, action: str) -> Iterator[None]:
        """Convertit les erreurs d'`ollama` et d'`httpx` en erreurs du projet."""
        host = self._settings.ollama_host
        try:
            yield
        except LLMError:
            raise
        except ConnectionError as exc:  # levée par `ollama` quand le serveur est absent
            raise OllamaUnavailableError(
                f"Impossible de joindre Ollama à l'adresse {host} ({action}). "
                "Vérifiez qu'Ollama est lancé."
            ) from exc
        except httpx.TimeoutException as exc:
            raise OllamaTimeoutError(
                f"Ollama n'a pas répondu en {self._settings.request_timeout_s:g} s "
                f"({action}, modèle « {model} »)."
            ) from exc
        except ResponseError as exc:
            if exc.status_code == 404:
                raise ModelNotFoundError(
                    f"Le modèle « {model} » n'est pas installé. "
                    f"Installez-le avec : ollama pull {model}"
                ) from exc
            raise LLMResponseError(
                f"Ollama a renvoyé une erreur ({action}, modèle « {model} ») : "
                f"{exc.error} (HTTP {exc.status_code})"
            ) from exc
        except RequestError as exc:
            raise LLMResponseError(f"Requête refusée par `ollama` ({action}) : {exc.error}") from exc
        except httpx.HTTPError as exc:  # connexion coupée en cours de route, etc.
            raise OllamaUnavailableError(
                f"Communication avec Ollama interrompue ({action}) : "
                f"{type(exc).__name__} : {exc}"
            ) from exc
        except ValueError as exc:  # JSON invalide ou réponse qui ne respecte pas le format
            raise LLMResponseError(
                f"Réponse d'Ollama illisible ({action}, modèle « {model} ») : {exc}"
            ) from exc

    # --- Embeddings ---------------------------------------------------------

    def embed(
        self, texts: Sequence[str], batch_size: int = DEFAULT_BATCH_SIZE
    ) -> list[list[float]]:
        """Calcule l'embedding de chaque texte avec le modèle d'embedding.

        Les textes sont envoyés par lots de `batch_size`. L'ordre est conservé :
        le vecteur i correspond au texte i.

        Raises:
            ValueError: `batch_size` invalide, ou texte vide / non textuel.
            OllamaUnavailableError, OllamaTimeoutError, ModelNotFoundError,
            LLMResponseError: voir `_translate_errors` ; LLMResponseError aussi
                si le nombre ou la dimension des vecteurs est incorrect.
        """
        if batch_size <= 0:
            raise ValueError("batch_size doit être strictement positif.")
        for index, text in enumerate(texts):
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"Le texte n°{index} est vide ou n'est pas une chaîne.")
        if not texts:
            return []

        model = self._settings.embedding_model
        vectors: list[list[float]] = []
        for start in range(0, len(texts), batch_size):
            batch = list(texts[start : start + batch_size])
            with self._translate_errors(model, "calcul d'embeddings"):
                response = self._client.embed(model=model, input=batch)
            vectors.extend(self._check_embeddings(response.embeddings, len(batch), model))
        return vectors

    def embed_query(self, text: str) -> list[float]:
        """Calcule l'embedding d'un seul texte (par exemple une question)."""
        return self.embed([text])[0]

    @staticmethod
    def _check_embeddings(
        embeddings: Sequence[Sequence[float]], expected_count: int, model: str
    ) -> list[list[float]]:
        if len(embeddings) != expected_count:
            raise LLMResponseError(
                f"Le modèle « {model} » a renvoyé {len(embeddings)} vecteur(s) "
                f"pour {expected_count} texte(s)."
            )
        for vector in embeddings:
            if len(vector) != EMBEDDING_DIM:
                raise LLMResponseError(
                    f"Dimension inattendue pour « {model} » : {len(vector)} "
                    f"au lieu de {EMBEDDING_DIM}. Le modèle d'embedding a-t-il changé ?"
                )
        return [[float(value) for value in vector] for vector in embeddings]

    # --- Génération ---------------------------------------------------------

    def generate(
        self, prompt: str, system: str | None = None, max_tokens: int | None = None
    ) -> str:
        """Génère une réponse avec le modèle de génération.

        `num_ctx` et `temperature` viennent de la configuration (température 0 :
        réponses reproductibles). Le texte renvoyé est débarrassé des espaces
        de début et de fin.

        Args:
            prompt: message de l'utilisateur, déjà complet (contexte inclus).
            system: consigne système optionnelle.
            max_tokens: nombre maximal de tokens de la réponse (transmis à
                Ollama sous le nom `num_predict`). Les tokens de la réponse
                comptent dans `num_ctx` : sans limite, une réponse qui
                s'emballe pourrait faire perdre le début du prompt. Par défaut
                (None), aucune limite n'est envoyée : comportement inchangé.

        Raises:
            ValueError: `prompt` vide, ou `max_tokens` qui n'est ni None ni un
                entier strictement positif.
            OllamaUnavailableError, OllamaTimeoutError, ModelNotFoundError,
            LLMResponseError: voir `_translate_errors` ; LLMResponseError aussi
                si le modèle renvoie un texte vide.
        """
        if not prompt.strip():
            raise ValueError("Le prompt est vide.")
        if max_tokens is not None and (
            isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens <= 0
        ):
            raise ValueError("max_tokens doit être None ou un entier strictement positif.")

        model = self._settings.generation_model
        options: dict[str, int | float] = {
            "num_ctx": self._settings.num_ctx,
            "temperature": self._settings.temperature,
        }
        if max_tokens is not None:
            options["num_predict"] = max_tokens
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        with self._translate_errors(model, "génération"):
            response = self._client.chat(
                model=model,
                messages=messages,
                options=options,
            )

        answer = (response.message.content or "").strip()
        if not answer:
            raise LLMResponseError(f"Le modèle « {model} » a renvoyé une réponse vide.")

        used = response.prompt_eval_count
        if used is not None and used >= self._settings.num_ctx:
            logger.warning(
                "Le prompt (%d tokens) atteint num_ctx (%d) : Ollama l'a "
                "probablement tronqué.",
                used,
                self._settings.num_ctx,
            )
        return answer