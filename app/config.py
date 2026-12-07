"""Paramètres centralisés de l'application.

Tous les réglages du pipeline RAG sont ici, pour qu'on puisse les
retrouver et les modifier au même endroit (et les surcharger dans les tests).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

# Racine du projet : le dossier qui contient « app/ ».
BASE_DIR = Path(__file__).resolve().parent.parent


def _default_data_dir() -> Path:
    return Path(os.getenv("RAG_DATA_DIR", BASE_DIR / "data"))


@dataclass(frozen=True)
class Settings:
    # --- Ollama -----------------------------------------------------------
    ollama_host: str = field(
        default_factory=lambda: os.getenv("RAG_OLLAMA_HOST", "http://localhost:11434")
    )
    embedding_model: str = "bge-m3:latest"  # vecteurs de dimension 1024
    generation_model: str = "qwen2.5:1.5b"
    # Taille du contexte du LLM, fixée explicitement : sinon Ollama utilise sa
    # valeur par défaut et peut tronquer le prompt sans aucune erreur.
    num_ctx: int = 4096
    temperature: float = 0.0  # réponses reproductibles
    request_timeout_s: float = 120.0  # le premier appel charge le modèle

    # --- Découpage en morceaux (chunks) -----------------------------------
    chunk_size: int = 800  # caractères
    chunk_overlap: int = 150  # caractères
    min_page_chars: int = 20  # en dessous, la page est considérée vide

    # --- Recherche --------------------------------------------------------
    # Budget du prompt : top_k * chunk_size = 3 200 caractères de contexte au
    # maximum, soit environ un millier de tokens (estimation pour du
    # français), ce qui laisse de la marge dans num_ctx = 4096.
    top_k: int = 4
    # Distance cosinus maximale acceptée (0 = identique, 1 = sans rapport).
    # VALEUR PROVISOIRE : elle sera calibrée sur les questions d'évaluation.
    max_distance: float = 0.6

    # --- Stockage et API --------------------------------------------------
    collection_name: str = "documents"
    max_upload_mb: int = 20
    data_dir: Path = field(default_factory=_default_data_dir)

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def chroma_dir(self) -> Path:
        return self.data_dir / "chroma"


@lru_cache
def get_settings() -> Settings:
    """Renvoie l'unique instance de configuration (créée une seule fois)."""
    return Settings()
