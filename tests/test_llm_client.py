"""Tests du client Ollama (app/llm_client.py).

Aucun serveur Ollama n'est nécessaire. Le vrai package `ollama` est utilisé,
avec un transport httpx simulé : les erreurs (connexion, 404, délai dépassé,
réponse invalide) traversent donc le vrai code de `ollama`.
"""

import json
import logging
import time

import httpx
import ollama
import pytest

from app.config import Settings
from app.llm_client import (
    EMBEDDING_DIM,
    LLMClient,
    LLMError,
    LLMResponseError,
    ModelNotFoundError,
    OllamaTimeoutError,
    OllamaUnavailableError,
)

SETTINGS = Settings()
VECTOR = [0.5] * EMBEDDING_DIM


def make_client(handler, settings: Settings = SETTINGS) -> tuple[LLMClient, list[dict]]:
    """Client branché sur un faux serveur ; renvoie aussi les corps de requêtes reçus."""
    received: list[dict] = []

    def recording_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else {}
        received.append({"path": request.url.path, **body})
        return handler(request)

    http_client = ollama.Client(
        host="http://ollama.test", transport=httpx.MockTransport(recording_handler)
    )
    return LLMClient(settings=settings, client=http_client), received


def embed_ok(request: httpx.Request) -> httpx.Response:
    """Faux /api/embed : un vecteur par texte reçu."""
    count = len(json.loads(request.content)["input"])
    return httpx.Response(200, json={"model": "bge-m3:latest", "embeddings": [VECTOR] * count})


def chat_ok(content: str = "Réponse.", prompt_tokens: int = 100):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "qwen2.5:1.5b",
                "message": {"role": "assistant", "content": content},
                "done": True,
                "prompt_eval_count": prompt_tokens,
            },
        )

    return handler


def raising(error: Exception):
    def handler(request: httpx.Request) -> httpx.Response:
        raise error

    return handler


# --- embed ----------------------------------------------------------------


def test_embed_sends_model_and_all_texts_and_returns_one_vector_per_text():
    client, received = make_client(embed_ok)
    vectors = client.embed(["premier", "second", "troisième"])

    assert len(vectors) == 3
    assert all(len(v) == EMBEDDING_DIM for v in vectors)
    assert len(received) == 1  # un seul appel pour 3 textes
    assert received[0]["path"] == "/api/embed"
    assert received[0]["model"] == SETTINGS.embedding_model == "bge-m3:latest"
    assert received[0]["input"] == ["premier", "second", "troisième"]


def test_embed_keeps_the_order_of_the_texts():
    def handler(request: httpx.Request) -> httpx.Response:
        # Le vecteur de chaque texte commence par sa longueur : repérable.
        texts = json.loads(request.content)["input"]
        embeddings = [[float(len(t))] + [0.0] * (EMBEDDING_DIM - 1) for t in texts]
        return httpx.Response(200, json={"model": "m", "embeddings": embeddings})

    client, _ = make_client(handler)
    vectors = client.embed(["a", "bbb", "cc"], batch_size=2)
    assert [v[0] for v in vectors] == [1.0, 3.0, 2.0]


def test_embed_splits_into_batches():
    client, received = make_client(embed_ok)
    vectors = client.embed([f"texte {i}" for i in range(5)], batch_size=2)

    assert len(vectors) == 5
    assert [len(r["input"]) for r in received] == [2, 2, 1]


def test_embed_empty_list_makes_no_call():
    client, received = make_client(embed_ok)
    assert client.embed([]) == []
    assert received == []


@pytest.mark.parametrize("bad", ["", "   \n", None, 42])
def test_embed_rejects_blank_or_non_string_text_before_any_call(bad):
    client, received = make_client(embed_ok)
    with pytest.raises(ValueError):
        client.embed(["ok", bad])
    assert received == []


@pytest.mark.parametrize("batch_size", [0, -1])
def test_embed_rejects_invalid_batch_size(batch_size):
    client, _ = make_client(embed_ok)
    with pytest.raises(ValueError):
        client.embed(["a"], batch_size=batch_size)


def test_embed_query_returns_a_single_vector():
    client, _ = make_client(embed_ok)
    vector = client.embed_query("Quel est le ratio de solvabilité ?")
    assert len(vector) == EMBEDDING_DIM
    assert all(isinstance(x, float) for x in vector)


def test_embed_rejects_wrong_dimension():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"model": "m", "embeddings": [[0.1] * 768]})

    client, _ = make_client(handler)
    with pytest.raises(LLMResponseError, match="768"):
        client.embed(["texte"])


def test_embed_rejects_wrong_vector_count():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"model": "m", "embeddings": [VECTOR]})

    client, _ = make_client(handler)
    with pytest.raises(LLMResponseError, match="1 vecteur"):
        client.embed(["a", "b"])


# --- generate -------------------------------------------------------------


def test_generate_uses_generation_model_and_configured_options():
    client, received = make_client(chat_ok("Voici la réponse."))
    answer = client.generate("Quelle est la capitale ?", system="Réponds en français.")

    assert answer == "Voici la réponse."
    request = received[0]
    assert request["path"] == "/api/chat"
    assert request["model"] == SETTINGS.generation_model == "qwen2.5:1.5b"
    assert request["options"] == {"num_ctx": 4096, "temperature": 0.0}
    assert request["messages"] == [
        {"role": "system", "content": "Réponds en français."},
        {"role": "user", "content": "Quelle est la capitale ?"},
    ]
    assert request.get("stream") is False


def test_generate_without_system_sends_only_the_user_message():
    client, received = make_client(chat_ok())
    client.generate("Bonjour")
    assert received[0]["messages"] == [{"role": "user", "content": "Bonjour"}]


def test_generate_sends_num_predict_when_max_tokens_is_set():
    client, received = make_client(chat_ok())
    client.generate("Bonjour", system="Consigne.", max_tokens=1024)
    assert received[0]["options"] == {"num_ctx": 4096, "temperature": 0.0, "num_predict": 1024}


def test_generate_existing_call_styles_send_no_num_predict():
    # Compatibilité : les appels écrits avant l'ajout de `max_tokens` ne changent pas.
    client, received = make_client(chat_ok())
    client.generate("Bonjour")
    client.generate("Bonjour", "Consigne système.")  # `system` en position
    client.generate("Bonjour", system="Consigne.")
    client.generate("Bonjour", max_tokens=None)
    for request in received:
        assert request["options"] == {"num_ctx": 4096, "temperature": 0.0}
        assert "num_predict" not in request["options"]
    assert received[1]["messages"][0] == {"role": "system", "content": "Consigne système."}


@pytest.mark.parametrize("max_tokens", [0, -5, True, 2.5, "100"])
def test_generate_rejects_invalid_max_tokens_before_any_call(max_tokens):
    client, received = make_client(chat_ok())
    with pytest.raises(ValueError, match="max_tokens"):
        client.generate("Bonjour", max_tokens=max_tokens)
    assert received == []


def test_generate_honours_custom_settings():
    settings = Settings(num_ctx=2048, temperature=0.3)
    client, received = make_client(chat_ok(), settings)
    client.generate("Bonjour")
    assert received[0]["options"] == {"num_ctx": 2048, "temperature": 0.3}


def test_generate_strips_whitespace():
    client, _ = make_client(chat_ok("  \n Réponse.\n "))
    assert client.generate("Bonjour") == "Réponse."


@pytest.mark.parametrize("content", ["", "   \n"])
def test_generate_rejects_empty_answer(content):
    client, _ = make_client(chat_ok(content))
    with pytest.raises(LLMResponseError, match="vide"):
        client.generate("Bonjour")


@pytest.mark.parametrize("prompt", ["", "  \n"])
def test_generate_rejects_blank_prompt_before_any_call(prompt):
    client, received = make_client(chat_ok())
    with pytest.raises(ValueError):
        client.generate(prompt)
    assert received == []


def test_generate_warns_when_prompt_fills_the_context(caplog):
    client, _ = make_client(chat_ok(prompt_tokens=SETTINGS.num_ctx))
    with caplog.at_level(logging.WARNING, logger="app.llm_client"):
        client.generate("Bonjour")
    assert "tronqué" in caplog.text


def test_generate_does_not_warn_when_prompt_fits(caplog):
    client, _ = make_client(chat_ok(prompt_tokens=SETTINGS.num_ctx - 1))
    with caplog.at_level(logging.WARNING, logger="app.llm_client"):
        client.generate("Bonjour")
    assert caplog.text == ""


# --- Erreurs (identiques pour embed et generate) --------------------------

CALLS = {
    "embed": lambda client: client.embed(["texte"]),
    "generate": lambda client: client.generate("Bonjour"),
}


@pytest.fixture(params=CALLS)
def call(request):
    return CALLS[request.param]


def test_connection_refused_becomes_unavailable_error(call):
    client, _ = make_client(raising(httpx.ConnectError("refused")))
    with pytest.raises(OllamaUnavailableError, match="Ollama est lancé"):
        call(client)


def test_timeout_becomes_timeout_error(call):
    client, _ = make_client(raising(httpx.ReadTimeout("trop lent")))
    with pytest.raises(OllamaTimeoutError, match="120"):
        call(client)


def test_timeout_error_is_also_an_unavailable_error(call):
    client, _ = make_client(raising(httpx.ReadTimeout("trop lent")))
    with pytest.raises(OllamaUnavailableError):
        call(client)


def test_dropped_connection_becomes_unavailable_error(call):
    client, _ = make_client(raising(httpx.RemoteProtocolError("connexion coupée")))
    with pytest.raises(OllamaUnavailableError, match="interrompue"):
        call(client)


def test_missing_model_gives_the_pull_command(call):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"error": "model not found, try pulling it first"})

    client, _ = make_client(handler)
    with pytest.raises(ModelNotFoundError, match=r"ollama pull (bge-m3:latest|qwen2\.5:1\.5b)"):
        call(client)


def test_server_error_becomes_response_error_with_status(call):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": "out of memory"})

    client, _ = make_client(handler)
    with pytest.raises(LLMResponseError, match="out of memory") as info:
        call(client)
    assert "500" in str(info.value)
    assert not isinstance(info.value, ModelNotFoundError)


@pytest.mark.parametrize("body", ["pas du json", '{"inattendu": true}'])
def test_unusable_response_becomes_response_error(call, body):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=body, headers={"content-type": "application/json"})

    client, _ = make_client(handler)
    with pytest.raises(LLMResponseError, match="illisible"):
        call(client)


def test_every_project_error_is_an_llm_error():
    for error in (OllamaUnavailableError, OllamaTimeoutError, ModelNotFoundError, LLMResponseError):
        assert issubclass(error, LLMError)


def test_real_connection_failure_on_a_closed_port():
    """Sans faux transport : le vrai `ollama` face à un port où rien n'écoute."""
    settings = Settings(ollama_host="http://127.0.0.1:1", request_timeout_s=5.0)
    client = LLMClient(settings=settings)
    started = time.monotonic()
    with pytest.raises(OllamaUnavailableError, match="127.0.0.1:1"):
        client.embed(["texte"])
    assert time.monotonic() - started < 5.0  # échec immédiat, pas un délai d'attente


def test_default_client_uses_configured_host_and_timeout():
    settings = Settings(ollama_host="http://hote.test:9999", request_timeout_s=7.0)
    client = LLMClient(settings=settings)  # aucune connexion à la construction
    http = client._client._client  # httpx.Client interne d'`ollama`
    assert str(http.base_url).startswith("http://hote.test:9999")
    assert http.timeout.read == 7.0