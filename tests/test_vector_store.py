"""Tests de la base vectorielle (app/vector_store.py).

Aucun serveur Ollama n'est nécessaire : les « embeddings » sont des vecteurs
fabriqués à la main (voir `onehot` et `blend`). Chaque test travaille dans un
dossier temporaire ; le dossier `data/chroma/` du projet n'est jamais touché.
"""

import math

import chromadb
import pytest
from chromadb.config import Settings as ChromaSettings

import app.vector_store as vector_store_module
from app.chunker import Chunk
from app.config import Settings
from app.llm_client import EMBEDDING_DIM
from app.vector_store import (
    DocumentInfo,
    DuplicateDocumentError,
    VectorStore,
    VectorStoreError,
    make_chunk_id,
)


# --- Outils de test -------------------------------------------------------


def onehot(position: int) -> list[float]:
    """Vecteur unitaire : 1 à `position`, 0 ailleurs. Deux vecteurs différents
    sont orthogonaux (distance cosinus = 1) ; deux identiques sont à distance 0."""
    vector = [0.0] * EMBEDDING_DIM
    vector[position] = 1.0
    return vector


def blend(first: int, second: int, weight: float) -> list[float]:
    """Mélange de deux directions : proche de `first` si `weight` est petit."""
    vector = [0.0] * EMBEDDING_DIM
    vector[first] = 1.0 - weight
    vector[second] = weight
    return vector


def make_chunks(*specs: tuple[int, str, int]) -> list[Chunk]:
    """Chunks à partir de tuples (chunk_index, texte, page)."""
    return [Chunk(page_number=page, chunk_index=index, text=text) for index, text, page in specs]


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(data_dir=tmp_path / "data")


@pytest.fixture
def store(settings):
    instance = VectorStore(settings)
    yield instance
    instance.close()


def index_two_documents(store: VectorStore) -> None:
    """Document « a » (3 chunks, directions 0, 1, 2) et « b » (2 chunks, directions 10, 11)."""
    store.add_chunks(
        "a",
        "rapport.pdf",
        make_chunks((0, "risque de crédit", 1), (1, "liquidité", 1), (2, "solvabilité", 2)),
        [onehot(0), onehot(1), onehot(2)],
    )
    store.add_chunks(
        "b",
        "bilan.pdf",
        make_chunks((0, "actifs", 1), (1, "passifs", 3)),
        [onehot(10), onehot(11)],
    )


# --- Création et configuration -------------------------------------------


def test_database_is_created_in_the_configured_chroma_dir(settings, store):
    assert settings.chroma_dir == settings.data_dir / "chroma"
    assert settings.chroma_dir.is_dir()
    assert any(settings.chroma_dir.iterdir())  # fichiers de la base


def test_collection_uses_cosine_distance(store):
    store.add_chunks("a", "a.pdf", make_chunks((0, "un", 1), (1, "deux", 1)), [onehot(0), onehot(1)])
    hits = store.search(onehot(0), top_k=2)
    # Cosinus : identique -> 0, orthogonal -> 1. (En L2 par défaut, ce serait 2.)
    assert hits[0].distance == pytest.approx(0.0, abs=1e-5)
    assert hits[1].distance == pytest.approx(1.0, abs=1e-5)


def test_collection_does_not_use_a_default_embedding_function(store):
    # La configuration doit indiquer qu'aucune fonction d'embedding n'est utilisée.
    assert store._collection.configuration["embedding_function"] is None


def test_existing_collection_with_another_distance_is_refused(settings):
    settings.chroma_dir.mkdir(parents=True)
    client = chromadb.PersistentClient(
        path=str(settings.chroma_dir), settings=ChromaSettings(anonymized_telemetry=False)
    )
    client.create_collection(
        settings.collection_name, metadata={"hnsw:space": "l2"}, embedding_function=None
    )
    client.close()
    with pytest.raises(VectorStoreError, match="cosine"):
        VectorStore(settings)


def test_unusable_directory_raises_vector_store_error(tmp_path):
    blocker = tmp_path / "fichier.txt"
    blocker.write_text("je ne suis pas un dossier")
    with pytest.raises(VectorStoreError):
        VectorStore(Settings(data_dir=blocker))


# --- Ajout ----------------------------------------------------------------


def test_add_chunks_returns_count_and_stores_everything(store):
    index_two_documents(store)
    assert store.count_chunks() == 5
    assert store.count_chunks("a") == 3
    assert store.count_chunks("b") == 2
    assert store.has_document("a") and store.has_document("b")
    assert not store.has_document("inconnu")


def test_add_chunks_return_value(store):
    added = store.add_chunks("a", "a.pdf", make_chunks((0, "un", 1), (1, "deux", 1)), [onehot(0), onehot(1)])
    assert added == 2


def test_metadata_text_and_chunk_id_round_trip(store):
    index_two_documents(store)
    (hit,) = store.search(onehot(2), top_k=1)

    assert hit.chunk_id == make_chunk_id("a", 2) == "a:2"
    assert hit.document_id == "a"
    assert hit.filename == "rapport.pdf"
    assert hit.page_number == 2
    assert hit.chunk_index == 2
    assert hit.text == "solvabilité"


def test_accented_and_multiline_text_is_stored_unchanged(store):
    text = "Les créances douteuses ont augmenté.\n\nDeuxième paragraphe : « 12 % » — ok."
    store.add_chunks("a", "é.pdf", make_chunks((0, text, 1)), [onehot(0)])
    (hit,) = store.search(onehot(0), top_k=1)
    assert hit.text == text
    assert hit.filename == "é.pdf"


def test_chunk_indexes_need_not_start_at_zero_or_be_contiguous(store):
    # Un document peut être indexé avec les index de chunks d'un document plus grand.
    store.add_chunks("a", "a.pdf", make_chunks((5, "cinq", 1), (9, "neuf", 2)), [onehot(0), onehot(1)])
    assert {h.chunk_id for h in store.search(onehot(0), top_k=2)} == {"a:5", "a:9"}


def test_embeddings_are_stored_as_given_not_recomputed(store):
    store.add_chunks("a", "a.pdf", make_chunks((0, "texte quelconque", 1)), [onehot(7)])
    # Le texte n'a aucun rapport avec la requête : seul le vecteur compte.
    assert store.search(onehot(7), top_k=1)[0].distance == pytest.approx(0.0, abs=1e-5)
    assert store.search(onehot(8), top_k=1)[0].distance == pytest.approx(1.0, abs=1e-5)


def test_duplicate_document_is_refused_and_original_is_untouched(store):
    store.add_chunks("a", "a.pdf", make_chunks((0, "original", 1)), [onehot(0)])
    with pytest.raises(DuplicateDocumentError):
        store.add_chunks("a", "a.pdf", make_chunks((0, "remplaçant", 1), (1, "autre", 1)), [onehot(1), onehot(2)])

    assert store.count_chunks("a") == 1
    assert store.search(onehot(0), top_k=1)[0].text == "original"


def test_duplicate_error_is_a_vector_store_error():
    assert issubclass(DuplicateDocumentError, VectorStoreError)


def test_large_document_is_added_in_batches(store):
    count = 11
    chunks = make_chunks(*[(i, f"texte {i}", 1) for i in range(count)])
    store.add_chunks("a", "a.pdf", chunks, [onehot(i) for i in range(count)], batch_size=3)

    assert store.count_chunks("a") == count
    for i in (0, 5, 10):  # chaque lot est bien retrouvable
        assert store.search(onehot(i), top_k=1)[0].chunk_index == i


def test_batches_sent_to_chromadb_respect_batch_size(store, monkeypatch):
    class CountingCollection:
        """Délègue à la vraie collection et note la taille de chaque appel à `add`."""

        def __init__(self, real):
            self._real, self.batch_sizes = real, []

        def add(self, **kwargs):
            self.batch_sizes.append(len(kwargs["ids"]))
            return self._real.add(**kwargs)

        def __getattr__(self, name):
            return getattr(self._real, name)

    counting = CountingCollection(store._collection)
    monkeypatch.setattr(store, "_collection", counting)
    chunks = make_chunks(*[(i, f"texte {i}", 1) for i in range(7)])
    store.add_chunks("a", "a.pdf", chunks, [onehot(i) for i in range(7)], batch_size=3)
    assert counting.batch_sizes == [3, 3, 1]


def test_failed_batch_leaves_no_partial_document(store, monkeypatch):
    index_two_documents(store)  # un autre document, qui doit rester intact

    class FlakyCollection:
        """Délègue à la vraie collection mais échoue au 2e appel à `add`."""

        def __init__(self, real):
            self._real, self.add_calls = real, 0

        def add(self, **kwargs):
            self.add_calls += 1
            if self.add_calls == 2:
                raise RuntimeError("disque plein")
            return self._real.add(**kwargs)

        def __getattr__(self, name):
            return getattr(self._real, name)

    flaky = FlakyCollection(store._collection)
    monkeypatch.setattr(store, "_collection", flaky)
    chunks = make_chunks(*[(i, f"texte {i}", 1) for i in range(5)])

    with pytest.raises(VectorStoreError, match="disque plein"):
        store.add_chunks("c", "c.pdf", chunks, [onehot(20 + i) for i in range(5)], batch_size=2)

    assert flaky.add_calls == 2
    assert store.count_chunks("c") == 0  # le 1er lot a été retiré
    assert store.count_chunks("a") == 3 and store.count_chunks("b") == 2
    # Le document peut être indexé de nouveau après l'échec.
    monkeypatch.undo()
    store.add_chunks("c", "c.pdf", chunks, [onehot(20 + i) for i in range(5)], batch_size=2)
    assert store.count_chunks("c") == 5


# --- Validation des arguments (rien n'est écrit) -------------------------

GOOD = make_chunks((0, "un", 1), (1, "deux", 1))
GOOD_VECTORS = [onehot(0), onehot(1)]


@pytest.mark.parametrize(
    "document_id, filename, chunks, vectors",
    [
        ("", "a.pdf", GOOD, GOOD_VECTORS),
        ("   ", "a.pdf", GOOD, GOOD_VECTORS),
        ("a", "", GOOD, GOOD_VECTORS),
        ("a", "a.pdf", [], []),
        ("a", "a.pdf", GOOD, GOOD_VECTORS[:1]),  # un vecteur manquant
        ("a", "a.pdf", GOOD, GOOD_VECTORS + [onehot(2)]),  # un vecteur en trop
        ("a", "a.pdf", GOOD, [onehot(0), [0.1] * 768]),  # mauvaise dimension
        ("a", "a.pdf", GOOD, [onehot(0), [float("nan")] * EMBEDDING_DIM]),
        ("a", "a.pdf", GOOD, [onehot(0), [math.inf] * EMBEDDING_DIM]),
        ("a", "a.pdf", make_chunks((0, "un", 1), (0, "deux", 1)), GOOD_VECTORS),  # index en double
        ("a", "a.pdf", make_chunks((0, "un", 1), (1, "   ", 1)), GOOD_VECTORS),  # texte vide
    ],
    ids=[
        "document_id vide", "document_id blanc", "filename vide", "aucun chunk",
        "vecteur manquant", "vecteur en trop", "mauvaise dimension", "NaN", "infini",
        "index en double", "texte vide",
    ],
)
def test_invalid_add_raises_value_error_and_writes_nothing(store, document_id, filename, chunks, vectors):
    with pytest.raises(ValueError):
        store.add_chunks(document_id, filename, chunks, vectors)
    assert store.count_chunks() == 0


@pytest.mark.parametrize("batch_size", [0, -3])
def test_invalid_batch_size_raises_value_error(store, batch_size):
    with pytest.raises(ValueError):
        store.add_chunks("a", "a.pdf", GOOD, GOOD_VECTORS, batch_size=batch_size)
    assert store.count_chunks() == 0


# --- Recherche ------------------------------------------------------------


def test_search_returns_nearest_first_with_increasing_distances(store):
    store.add_chunks(
        "a",
        "a.pdf",
        make_chunks((0, "très proche", 1), (1, "moyen", 1), (2, "loin", 1)),
        [blend(0, 5, 0.1), blend(0, 5, 0.5), blend(0, 5, 0.9)],
    )
    hits = store.search(onehot(0), top_k=3)

    assert [h.text for h in hits] == ["très proche", "moyen", "loin"]
    distances = [h.distance for h in hits]
    assert distances == sorted(distances)
    assert 0.0 <= distances[0] < distances[1] < distances[2] <= 1.0


def test_search_searches_across_documents(store):
    index_two_documents(store)
    assert store.search(onehot(11), top_k=1)[0].document_id == "b"
    assert store.search(onehot(1), top_k=1)[0].document_id == "a"


def test_search_respects_top_k(store):
    index_two_documents(store)
    assert len(store.search(onehot(0), top_k=1)) == 1
    assert len(store.search(onehot(0), top_k=3)) == 3


def test_search_uses_configured_top_k_by_default(tmp_path):
    custom = VectorStore(Settings(data_dir=tmp_path / "data", top_k=2))
    try:
        index_two_documents(custom)
        assert len(custom.search(onehot(0))) == 2
    finally:
        custom.close()


def test_search_with_top_k_larger_than_collection_returns_everything(store):
    index_two_documents(store)
    assert len(store.search(onehot(0), top_k=50)) == 5


def test_search_on_empty_store_returns_empty_list(store):
    assert store.search(onehot(0)) == []


def test_search_does_not_filter_by_distance(store):
    # Le seuil de refus appartient à l'appelant : même un résultat sans rapport est renvoyé.
    store.add_chunks("a", "a.pdf", make_chunks((0, "sans rapport", 1)), [onehot(3)])
    (hit,) = store.search(onehot(4), top_k=1)
    assert hit.distance == pytest.approx(1.0, abs=1e-5)


@pytest.mark.parametrize("top_k", [0, -1])
def test_search_rejects_invalid_top_k(store, top_k):
    with pytest.raises(ValueError):
        store.search(onehot(0), top_k=top_k)


@pytest.mark.parametrize(
    "query",
    [[0.1] * 3, [float("nan")] * EMBEDDING_DIM, [math.inf] * EMBEDDING_DIM],
    ids=["mauvaise dimension", "NaN", "infini"],
)
def test_search_rejects_invalid_query_vector(store, query):
    index_two_documents(store)
    with pytest.raises(ValueError):
        store.search(query)


# --- Suppression ----------------------------------------------------------


def test_delete_document_removes_only_its_chunks(store):
    index_two_documents(store)
    assert store.delete_document("a") == 3

    assert store.count_chunks("a") == 0
    assert not store.has_document("a")
    assert store.count_chunks("b") == 2
    # Les chunks supprimés n'apparaissent plus dans les résultats.
    assert {h.document_id for h in store.search(onehot(0), top_k=10)} == {"b"}


def test_delete_unknown_document_returns_zero_and_changes_nothing(store):
    index_two_documents(store)
    assert store.delete_document("inconnu") == 0
    assert store.count_chunks() == 5


def test_delete_twice_returns_zero_the_second_time(store):
    index_two_documents(store)
    assert store.delete_document("a") == 3
    assert store.delete_document("a") == 0


def test_document_can_be_added_again_after_deletion(store):
    index_two_documents(store)
    store.delete_document("a")
    store.add_chunks("a", "nouveau.pdf", make_chunks((0, "nouvelle version", 1)), [onehot(0)])
    assert store.search(onehot(0), top_k=1)[0].text == "nouvelle version"


def test_delete_everything_leaves_an_empty_searchable_store(store):
    index_two_documents(store)
    store.delete_document("a")
    store.delete_document("b")
    assert store.count_chunks() == 0
    assert store.search(onehot(0)) == []


def test_delete_with_blank_id_raises_value_error(store):
    with pytest.raises(ValueError):
        store.delete_document("  ")


# --- Consultation ---------------------------------------------------------


def test_list_documents_gives_name_and_chunk_count(store):
    index_two_documents(store)
    assert store.list_documents() == [
        DocumentInfo("b", "bilan.pdf", 2),
        DocumentInfo("a", "rapport.pdf", 3),
    ]


def test_list_documents_on_empty_store(store):
    assert store.list_documents() == []


def test_list_documents_reads_all_pages(store, monkeypatch):
    monkeypatch.setattr(vector_store_module, "_LIST_PAGE_SIZE", 2)
    for number in range(5):  # 5 documents de 1 à 3 chunks : plusieurs pages de 2
        chunks = make_chunks(*[(i, f"texte {i}", 1) for i in range(number % 3 + 1)])
        store.add_chunks(f"doc{number}", f"f{number}.pdf", chunks, [onehot(number * 3 + i) for i in range(len(chunks))])
    listed = {d.document_id: d.chunk_count for d in store.list_documents()}
    assert listed == {"doc0": 1, "doc1": 2, "doc2": 3, "doc3": 1, "doc4": 2}


def test_count_chunks_rejects_blank_id(store):
    with pytest.raises(ValueError):
        store.count_chunks("")


# --- Persistance ----------------------------------------------------------


def test_data_survives_closing_and_reopening(settings):
    first = VectorStore(settings)
    index_two_documents(first)
    first.close()

    second = VectorStore(settings)
    try:
        assert second.count_chunks() == 5
        assert [d.document_id for d in second.list_documents()] == ["b", "a"]
        (hit,) = second.search(onehot(1), top_k=1)
        assert hit.text == "liquidité" and hit.page_number == 1
        # La distance cosinus est conservée à la réouverture.
        assert second.search(onehot(0), top_k=5)[-1].distance == pytest.approx(1.0, abs=1e-5)
    finally:
        second.close()


def test_deletion_is_persistent_too(settings):
    first = VectorStore(settings)
    index_two_documents(first)
    first.delete_document("a")
    first.close()

    second = VectorStore(settings)
    try:
        assert second.count_chunks() == 2
    finally:
        second.close()


# --- Erreurs du moteur ChromaDB -------------------------------------------


def test_backend_failure_during_search_becomes_vector_store_error(store, monkeypatch):
    index_two_documents(store)

    def broken_query(**kwargs):
        raise RuntimeError("index corrompu")

    monkeypatch.setattr(store._collection, "query", broken_query, raising=False)
    with pytest.raises(VectorStoreError, match="index corrompu"):
        store.search(onehot(0))


def test_malformed_search_result_becomes_vector_store_error(store):
    with pytest.raises(VectorStoreError, match="inexploitable"):
        store._parse_hits({"ids": [["x"]], "documents": [["t"]], "metadatas": [[{}]], "distances": [[0.1]]})


def test_close_can_be_called_twice(settings):
    instance = VectorStore(settings)
    instance.close()
    instance.close()