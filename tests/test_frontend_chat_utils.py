"""Tests des utilitaires « chat » du frontend (frontend_utils.py, POST /ask).

Aucun réseau réel, aucun Streamlit, aucun Ollama : `requests.request` est simulé.
"""

from __future__ import annotations

import json
from unittest import mock

import pytest
import requests

import frontend_utils as u

BASE = "http://api.test:8000"

SOURCE_1 = {
    "document_id": "id-a",
    "filename": "rapport.pdf",
    "page_number": 3,
    "best_distance": 0.254,
}
SOURCE_2 = {
    "document_id": "id-b",
    "filename": "guide.pdf",
    "page_number": 1,
    "best_distance": 0.31,
}

ANSWER_BODY = {
    "answer": "Le ratio de solvabilité est de douze pour cent.",
    "refused": False,
    "sources": [SOURCE_1],
    "retrieved_chunks": 2,
    "refusal_reason": None,
    "best_distance": 0.254,
}

REFUSAL_NO_CHUNKS = {
    "answer": "Je ne peux pas répondre à cette question à partir des documents fournis.",
    "refused": True,
    "sources": [],
    "retrieved_chunks": 0,
    "refusal_reason": "no_relevant_chunks",
    "best_distance": 0.68,
}

REFUSAL_MODEL = {
    "answer": "Je ne peux pas répondre à cette question à partir des documents fournis.",
    "refused": True,
    "sources": [],
    "retrieved_chunks": 3,
    "refusal_reason": "model_declined",
    "best_distance": 0.41,
}


def make_response(status: int, body=None, raw: bytes | None = None) -> requests.Response:
    response = requests.Response()
    response.status_code = status
    response._content = raw if raw is not None else json.dumps(body).encode()
    return response


def ask(question="Quel est le ratio ?", *, response=None, side_effect=None, top_k=None):
    with mock.patch("requests.request", return_value=response, side_effect=side_effect) as m:
        return u.ask_question(BASE, question, top_k), m


# --- 1. Requête valide ---------------------------------------------------------


def test_valid_question_is_posted_to_ask_with_json_body_and_ask_timeout():
    result, m = ask(response=make_response(200, ANSWER_BODY))
    args, kwargs = m.call_args
    assert args == ("POST", f"{BASE}/ask")
    assert kwargs["json"] == {"question": "Quel est le ratio ?", "top_k": None}
    assert kwargs["timeout"] == u.TIMEOUT_ASK_S
    assert result.ok and result.status_code == 200


def test_top_k_is_forwarded_when_given():
    _, m = ask(response=make_response(200, ANSWER_BODY), top_k=6)
    assert m.call_args.kwargs["json"]["top_k"] == 6


def test_only_the_normalized_question_is_sent():
    _, m = ask("  Quel   est\nle\tratio ?  ", response=make_response(200, ANSWER_BODY))
    assert m.call_args.kwargs["json"] == {"question": "Quel est le ratio ?", "top_k": None}
    assert set(m.call_args.kwargs) == {"json", "timeout"}  # ni historique, ni en-têtes, ni fichiers


def test_question_with_accents_is_sent_unchanged():
    _, m = ask("Quelle est la durée de l'engagement ? €", response=make_response(200, ANSWER_BODY))
    assert m.call_args.kwargs["json"]["question"] == "Quelle est la durée de l'engagement ? €"


# --- 2. Validation de la question ----------------------------------------------


@pytest.mark.parametrize("question", ["", " ", "   \n\t  ", " "])
def test_empty_question_is_rejected_locally_without_request(question):
    result, m = ask(question, response=make_response(200, ANSWER_BODY))
    assert not result.ok and result.error_kind == "validation" and result.status_code is None
    assert result.error == "Please type a question."
    m.assert_not_called()


def test_validate_question_accepts_a_normal_question():
    assert u.validate_question("Quel est l'objet de ce document ?") is None


def test_question_limit_is_1000_characters_after_normalization():
    assert u.MAX_QUESTION_CHARS == 1000
    assert u.validate_question("a" * 1000) is None
    message = u.validate_question("a" * 1001)
    assert "too long" in message and "1001" in message and "1000" in message


def test_length_is_measured_after_whitespace_normalization():
    # 1500 caractères bruts, 1000 après condensation des espaces : accepté, comme au backend.
    question = "a" * 500 + " " * 500 + "b" * 499
    assert len(question) > 1000 and len(u.normalize_question(question)) == 1000
    assert u.validate_question(question) is None


def test_too_long_question_is_not_sent():
    result, m = ask("a" * 1001, response=make_response(200, ANSWER_BODY))
    assert result.error_kind == "validation" and "too long" in result.error
    m.assert_not_called()


# --- 3. Réponse réussie ----------------------------------------------------------


def test_successful_answer_is_parsed_into_a_typed_answer():
    result, _ = ask(response=make_response(200, ANSWER_BODY))
    answer = result.data
    assert isinstance(answer, u.Answer)
    assert answer.answer == "Le ratio de solvabilité est de douze pour cent."
    assert answer.refused is False and answer.refusal_reason is None
    assert answer.retrieved_chunks == 2 and answer.best_distance == 0.254
    assert answer.sources == (u.AnswerSource("id-a", "rapport.pdf", 3, 0.254),)


# --- 4 et 5. Refus ----------------------------------------------------------------


def test_refusal_no_relevant_chunks():
    result, _ = ask(response=make_response(200, REFUSAL_NO_CHUNKS))
    answer = result.data
    assert result.ok and answer.refused and answer.refusal_reason == "no_relevant_chunks"
    assert answer.sources == () and answer.retrieved_chunks == 0 and answer.best_distance == 0.68
    assert answer.answer == REFUSAL_NO_CHUNKS["answer"]  # le texte du backend n'est pas remplacé


def test_refusal_model_declined():
    result, _ = ask(response=make_response(200, REFUSAL_MODEL))
    answer = result.data
    assert result.ok and answer.refused and answer.refusal_reason == "model_declined"
    assert answer.retrieved_chunks == 3 and answer.best_distance == 0.41


def test_refusal_with_sources_keeps_the_sources_returned_by_the_backend():
    body = {**REFUSAL_MODEL, "sources": [SOURCE_1, SOURCE_2]}
    result, _ = ask(response=make_response(200, body))
    assert result.ok and [s.filename for s in result.data.sources] == ["rapport.pdf", "guide.pdf"]


def test_refusal_with_null_best_distance_is_valid():
    body = {**REFUSAL_NO_CHUNKS, "best_distance": None}
    result, _ = ask(response=make_response(200, body))
    assert result.ok and result.data.best_distance is None


# --- 6 et 7. Sources ----------------------------------------------------------------


def test_response_with_multiple_sources_keeps_order_and_fields():
    body = {**ANSWER_BODY, "sources": [SOURCE_1, SOURCE_2], "retrieved_chunks": 4}
    result, _ = ask(response=make_response(200, body))
    sources = result.data.sources
    assert [(s.document_id, s.filename, s.page_number, s.best_distance) for s in sources] == [
        ("id-a", "rapport.pdf", 3, 0.254),
        ("id-b", "guide.pdf", 1, 0.31),
    ]
    assert result.data.retrieved_chunks == 4


def test_non_refused_answer_without_sources_is_still_displayable():
    result, _ = ask(response=make_response(200, {**ANSWER_BODY, "sources": []}))
    assert result.ok and result.data.sources == ()


@pytest.mark.parametrize(
    "value, expected",
    [(0, 0.0), (0.0, 0.0), (1, 1.0), (0.123456, 0.123456), (None, None), (True, None),
     (-0.1, None), ("0.2", None), (float("nan"), None), (float("inf"), None)],
)
def test_invalid_distances_are_hidden_not_fatal(value, expected):
    body = {**ANSWER_BODY, "best_distance": value, "sources": [{**SOURCE_1, "best_distance": value}]}
    result, _ = ask(response=make_response(200, body))
    assert result.ok
    assert result.data.best_distance == expected and result.data.sources[0].best_distance == expected


def test_format_distance():
    assert u.format_distance(0.25) == "0.250"
    assert u.format_distance(0.0) == "0.000"
    assert u.format_distance(None) is None


# --- 8. Réponse mal formée ------------------------------------------------------------


def _mutated(**changes):
    body = {**ANSWER_BODY, "sources": [dict(SOURCE_1)]}
    for key, value in changes.items():
        if value is KeyError:
            body.pop(key)
        else:
            body[key] = value
    return body


@pytest.mark.parametrize(
    "body",
    [
        _mutated(answer=KeyError),
        _mutated(answer=None),
        _mutated(answer=12),
        _mutated(answer="   "),  # réponse vide sans refus
        _mutated(refused=KeyError),
        _mutated(refused="false"),
        _mutated(refused=0),
        _mutated(sources=KeyError),
        _mutated(sources="x"),
        _mutated(sources=[1]),
        _mutated(sources=[{**SOURCE_1, "document_id": ""}]),
        _mutated(sources=[{**SOURCE_1, "filename": None}]),
        _mutated(sources=[{**SOURCE_1, "page_number": 0}]),
        _mutated(sources=[{**SOURCE_1, "page_number": True}]),
        _mutated(sources=[{**SOURCE_1, "page_number": "3"}]),
        _mutated(sources=[{**SOURCE_1, "page_number": 1.5}]),
        _mutated(retrieved_chunks=KeyError),
        _mutated(retrieved_chunks=-1),
        _mutated(retrieved_chunks=True),
        _mutated(retrieved_chunks="2"),
        _mutated(refusal_reason="autre_raison", refused=True),
        _mutated(refusal_reason="model_declined"),  # raison sans refus
        _mutated(refused=True),  # refus sans raison
        ["a", "b"],
        "texte",
        42,
    ],
)
def test_malformed_200_response_is_invalid(body):
    result, _ = ask(response=make_response(200, body))
    assert not result.ok and result.error_kind == "invalid_response"
    assert result.status_code == 200 and "unexpected format" in result.error


def test_200_response_that_is_not_json_is_invalid():
    result, _ = ask(response=make_response(200, raw=b"<html>proxy</html>"))
    assert not result.ok and result.error_kind == "invalid_response"
    assert "proxy" not in result.error


# --- 9. Connexion --------------------------------------------------------------------


@pytest.mark.parametrize(
    "exc", [requests.exceptions.ConnectionError(), requests.exceptions.ConnectTimeout()]
)
def test_connection_errors_are_reported_without_leaking_details(exc):
    result, _ = ask(side_effect=exc)
    assert not result.ok and result.error_kind == "unreachable" and result.status_code is None
    assert BASE in result.error and "uvicorn" in result.error


def test_unexpected_request_exception_is_a_client_error():
    result, _ = ask(side_effect=requests.exceptions.InvalidURL("secret"))
    assert result.error_kind == "client" and "secret" not in result.error


# --- 10. Timeout -----------------------------------------------------------------------


def test_timeout_has_an_ask_specific_message():
    result, _ = ask(side_effect=requests.exceptions.ReadTimeout())
    assert not result.ok and result.error_kind == "timeout" and result.status_code is None
    assert f"{int(u.TIMEOUT_ASK_S)} seconds" in result.error
    assert "document list" not in result.error  # message réservé aux uploads
    assert "Try again" in result.error


# --- 11. Erreurs HTTP -------------------------------------------------------------------


@pytest.mark.parametrize(
    "status, body, kind",
    [
        (422, {"detail": "La question est vide."}, "validation"),
        (422, {"detail": [{"loc": ["body", "question"], "msg": "x", "input": "SECRET"}]}, "validation"),
        (502, {"detail": "Réponse inutilisable."}, "bad_gateway"),
        (503, {"detail": "Ollama est injoignable."}, "unavailable"),
        (503, {"detail": "Le modèle est introuvable."}, "unavailable"),
        (500, {"detail": "Erreur interne du serveur."}, "server"),
        (404, {"detail": "Not Found"}, "not_found"),
        (405, {"detail": "Method Not Allowed"}, "client"),
    ],
)
def test_http_errors_are_translated(status, body, kind):
    result, _ = ask(response=make_response(status, body))
    assert not result.ok and result.status_code == status and result.error_kind == kind
    assert "SECRET" not in result.error


def test_503_message_includes_the_backend_detail():
    result, _ = ask(response=make_response(503, {"detail": "Ollama est injoignable."}))
    assert "Ollama est injoignable." in result.error


def test_500_with_html_body_does_not_leak_it():
    result, _ = ask(response=make_response(500, raw=b"<html>Traceback secret</html>"))
    assert result.error_kind == "server" and "secret" not in result.error


# --- Non-régression : les fonctions de l'étape 4 restent utilisables ----------------------


def test_existing_document_functions_still_exported():
    for name in ("upload_document", "list_documents", "delete_document", "get_health",
                 "summarize_health", "validate_pdf_upload", "outcome_unknown"):
        assert callable(getattr(u, name))