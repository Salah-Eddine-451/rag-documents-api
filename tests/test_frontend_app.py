"""Tests de l'interface Streamlit (frontend.py) avec `streamlit.testing.v1.AppTest`.

L'API est simulée : les fonctions de `frontend_utils` sont remplacées par un faux
objet, et tout appel réseau réel fait échouer le test. Aucun backend, aucun
Ollama. Ces tests sont ignorés si Streamlit n'est pas installé.
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest
import requests

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

import frontend_utils as u  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
URL = "http://127.0.0.1:8000"

SOURCE_A = u.AnswerSource("id-a", "rapport.pdf", 3, 0.254)
SOURCE_B = u.AnswerSource("id-b", "guide.pdf", 1, 0.31)
DOC_A = u.DocumentItem("id-a", "rapport.pdf", 3)
DOC_B = u.DocumentItem("id-b", "guide.pdf", 1)


def answer(text="Le ratio de solvabilité est de douze pour cent.", sources=(SOURCE_A,), chunks=2,
           distance=0.254) -> u.Answer:
    return u.Answer(text, False, tuple(sources), chunks, None, distance)


def refusal(reason="no_relevant_chunks", sources=(), chunks=0, distance=0.68) -> u.Answer:
    return u.Answer(
        "Je ne peux pas répondre à cette question à partir des documents fournis.",
        True, tuple(sources), chunks, reason, distance,
    )


def failure(kind, message, status=None) -> u.ApiResult:
    return u.ApiResult(ok=False, status_code=status, data=None, error=message, error_kind=kind)


class FakeApi:
    """Remplace les appels HTTP de `frontend_utils` et enregistre leurs arguments."""

    def __init__(self) -> None:
        self.health = u.ApiResult(
            True, 200,
            {"status": "ok", "vector_store": "ok", "ollama": "not_checked", "documents": 2, "chunks": 7},
        )
        self.documents = [DOC_A, DOC_B]
        self.list_error: u.ApiResult | None = None
        self.ask_result = u.ApiResult(True, 200, answer())
        self.delete_result: u.ApiResult | None = None
        self.upload_result: u.ApiResult | None = None
        self.ask_calls: list[tuple] = []
        self.delete_calls: list[tuple] = []
        self.upload_calls: list[tuple] = []

    def get_health(self, base_url):
        return self.health

    def list_documents(self, base_url):
        return self.list_error or u.ApiResult(True, 200, list(self.documents))

    def ask_question(self, base_url, question, top_k=None):
        self.ask_calls.append((base_url, question, top_k))
        return self.ask_result

    def delete_document(self, base_url, document_id):
        self.delete_calls.append((base_url, document_id))
        if self.delete_result is not None:
            return self.delete_result
        self.documents = [d for d in self.documents if d.document_id != document_id]
        return u.ApiResult(True, 200, u.DeleteOutcome(document_id, 3, True))

    def upload_document(self, base_url, filename, content):
        self.upload_calls.append((base_url, filename, content))
        return self.upload_result or u.ApiResult(
            True, 201, u.UploadedDocument("new-id", filename, 4, 5, 3, (2, 5), (5,))
        )


@pytest.fixture
def fake(monkeypatch) -> FakeApi:
    api = FakeApi()
    for name in ("get_health", "list_documents", "ask_question", "delete_document", "upload_document"):
        monkeypatch.setattr(u, name, getattr(api, name))

    def no_network(*args, **kwargs):
        raise AssertionError("appel réseau réel pendant un test d'interface")

    monkeypatch.setattr(requests, "request", no_network)
    return api


def new_app(page: str | None = None, **state) -> AppTest:
    at = AppTest.from_file(str(ROOT / "frontend.py"), default_timeout=30)
    for key, value in state.items():
        at.session_state[key] = value
    at.run()
    assert not at.exception, at.exception
    if page:
        goto(at, page)
    return at


def goto(at: AppTest, page: str) -> AppTest:
    at.sidebar.radio[0].set_value(page).run()
    assert not at.exception, at.exception
    return at


def shown(at: AppTest) -> str:
    """Tout le texte affiché dans la page principale."""
    parts: list[str] = []
    for group in (at.text, at.caption, at.markdown, at.code, at.warning, at.error, at.success, at.info):
        parts += [str(element.value) for element in group]
    return "\n".join(parts)


def ask(at: AppTest, question: str) -> AppTest:
    at.chat_input[0].set_value(question).run()
    assert not at.exception, at.exception
    return at


def roles(at: AppTest) -> list[str]:
    return [m["role"] for m in at.session_state["chat_messages"]]


# --- Navigation --------------------------------------------------------------------------------


def test_three_sections_and_chat_is_no_longer_a_placeholder(fake):
    at = new_app()
    assert at.sidebar.radio[0].options == ["Dashboard", "Documents", "Chat"]
    goto(at, "Chat")
    assert "The chat is not available yet." not in shown(at)
    assert len(at.chat_input) == 1


# --- Chat : accueil, envoi, affichage ------------------------------------------------------------


def test_welcome_message_is_shown_when_the_conversation_is_empty(fake):
    at = new_app("Chat")
    text = shown(at)
    assert "Questions in French are supported" in text and "earlier messages are not sent" in text
    assert fake.ask_calls == []
    assert at.session_state["chat_messages"] == []


def test_question_is_sent_once_and_the_answer_is_displayed(fake):
    at = new_app("Chat")
    ask(at, "Quel est le ratio de solvabilité ?")
    assert fake.ask_calls == [(URL, "Quel est le ratio de solvabilité ?", None)]
    assert roles(at) == ["user", "assistant"]
    text = shown(at)
    assert "Quel est le ratio de solvabilité ?" in text
    assert "Le ratio de solvabilité est de douze pour cent." in text
    assert "Sources consulted" in text and "rapport.pdf" in text and "page 3" in text
    assert "Document ID: id-a" in text and "distance 0.254" in text
    assert "2 passage(s) retrieved" in text and "closest distance 0.254" in text
    assert "not a confidence score" in text
    assert [m.name for m in at.chat_message] == ["user", "assistant"]


def test_multiple_sources_are_all_displayed(fake):
    fake.ask_result = u.ApiResult(True, 200, answer(sources=(SOURCE_A, SOURCE_B), chunks=4))
    at = ask(new_app("Chat"), "Question ?")
    text = shown(at)
    assert "rapport.pdf" in text and "page 3" in text and "guide.pdf" in text and "page 1" in text
    assert "Document ID: id-a" in text and "Document ID: id-b" in text
    assert "4 passage(s) retrieved" in text


def test_distance_is_hidden_when_invalid(fake):
    fake.ask_result = u.ApiResult(
        True, 200, answer(sources=(u.AnswerSource("id-a", "rapport.pdf", 3, None),), distance=None)
    )
    text = shown(ask(new_app("Chat"), "Question ?"))
    assert "rapport.pdf" in text and "2 passage(s) retrieved" in text
    assert "closest distance" not in text and "distance 0." not in text and "nan" not in text.lower()


def test_answer_without_sources_says_so(fake):
    fake.ask_result = u.ApiResult(True, 200, answer(sources=(), chunks=1))
    text = shown(ask(new_app("Chat"), "Question ?"))
    assert "No source was returned for this answer." in text


def test_answer_text_is_displayed_literally_not_as_markdown(fake):
    fake.ask_result = u.ApiResult(
        True, 200, answer(text="![x](http://evil.example/p.png) **gras** [lien](http://evil.example)")
    )
    at = ask(new_app("Chat"), "Question ?")
    assert any("![x](http://evil.example/p.png)" in t.value for t in at.text)
    assert not any("evil.example" in m.value for m in at.markdown)


# --- Chat : refus ------------------------------------------------------------------------------


def test_refusal_no_relevant_chunks(fake):
    fake.ask_result = u.ApiResult(True, 200, refusal("no_relevant_chunks"))
    at = ask(new_app("Chat"), "Question hors sujet ?")
    warnings = [w.value for w in at.warning]
    assert any("close enough to this question" in w for w in warnings)
    text = shown(at)
    assert "Sources consulted" not in text
    assert "0 passage(s) retrieved" in text and "closest distance 0.680" in text
    assert "Reply from the service: Je ne peux pas répondre" in text
    assert not any(t.value == refusal().answer for t in at.text)  # pas présenté comme une réponse


def test_refusal_model_declined(fake):
    fake.ask_result = u.ApiResult(True, 200, refusal("model_declined", chunks=3, distance=0.41))
    at = ask(new_app("Chat"), "Question ?")
    assert any("do not contain enough information" in w.value for w in at.warning)
    assert "3 passage(s) retrieved" in shown(at)
    assert not any("close enough to this question" in w.value for w in at.warning)


def test_refusal_with_sources_displays_them(fake):
    fake.ask_result = u.ApiResult(
        True, 200, refusal("model_declined", sources=(SOURCE_A, SOURCE_B), chunks=3, distance=0.41)
    )
    text = shown(ask(new_app("Chat"), "Question ?"))
    assert "Sources consulted" in text and "rapport.pdf" in text and "guide.pdf" in text


# --- Chat : erreurs ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "result",
    [
        failure("unreachable", f"Cannot reach the API at {URL}. Start it with: uvicorn"),
        failure("timeout", "The assistant did not answer within 180 seconds."),
        failure("unavailable", "A required service is unavailable (Ollama or the vector database).", 503),
        failure("bad_gateway", "The language model service returned an unusable response.", 502),
        failure("validation", "The request was rejected: La question est vide.", 422),
        failure("server", "The server encountered an internal error. Please try again.", 500),
        failure("invalid_response", "The API returned a response in an unexpected format.", 200),
    ],
)
def test_errors_are_displayed_without_crashing_and_keep_the_question(fake, result):
    fake.ask_result = result
    at = ask(new_app("Chat"), "Question ?")
    assert not at.exception
    assert [e.value for e in at.error] == [result.error]
    assert roles(at) == ["user", "assistant"]
    assert at.session_state["chat_messages"][1]["error"] == result.error
    assert len(fake.ask_calls) == 1  # pas de nouvel essai automatique
    assert at.chat_input[0].disabled is False  # on peut poser une autre question


def test_conversation_continues_after_an_error(fake):
    fake.ask_result = failure("timeout", "The assistant did not answer within 180 seconds.")
    at = ask(new_app("Chat"), "Première ?")
    fake.ask_result = u.ApiResult(True, 200, answer())
    ask(at, "Deuxième ?")
    assert roles(at) == ["user", "assistant", "user", "assistant"]
    assert len(fake.ask_calls) == 2


# --- Chat : validation de la saisie -----------------------------------------------------------------


@pytest.mark.parametrize("question", ["   ", "\n\t ", " "])
def test_blank_question_is_not_sent_nor_stored(fake, question):
    at = ask(new_app("Chat"), question)
    assert fake.ask_calls == []
    assert at.session_state["chat_messages"] == []
    assert any(w.value == "Please type a question." for w in at.warning)


def test_over_long_input_never_reaches_the_api_above_the_limit(fake):
    # Le champ de saisie tronque à `max_chars` (comme le navigateur) ; la validation de
    # `frontend_utils` (testée à part) reste une seconde protection.
    ask(new_app("Chat"), "a" * 1001)
    assert all(len(call[1]) <= u.MAX_QUESTION_CHARS for call in fake.ask_calls)


def test_question_is_normalized_before_sending_and_display(fake):
    at = ask(new_app("Chat"), "  Quel   est\nle ratio ?  ")
    assert fake.ask_calls[0][1] == "Quel est le ratio ?"
    assert at.session_state["chat_messages"][0] == {"role": "user", "content": "Quel est le ratio ?"}


def test_chat_input_limits_the_length(fake):
    at = new_app("Chat")
    assert at.chat_input[0].max_chars == u.MAX_QUESTION_CHARS == 1000


# --- Chat : historique, doublons, effacement ---------------------------------------------------------------


def test_history_persists_across_reruns_and_navigation_without_new_requests(fake):
    at = ask(new_app("Chat"), "Question ?")
    assert len(fake.ask_calls) == 1
    at.run()
    at.run()
    goto(at, "Documents")
    goto(at, "Dashboard")
    goto(at, "Chat")
    assert len(fake.ask_calls) == 1  # aucune requête relancée par un simple rerun
    assert roles(at) == ["user", "assistant"]
    text = shown(at)
    assert "Question ?" in text and "Le ratio de solvabilité est de douze pour cent." in text


def test_messages_accumulate_in_order(fake):
    at = new_app("Chat")
    for question in ("Un ?", "Deux ?", "Trois ?"):
        ask(at, question)
    contents = [m.get("content") for m in at.session_state["chat_messages"] if m["role"] == "user"]
    assert contents == ["Un ?", "Deux ?", "Trois ?"]
    assert roles(at) == ["user", "assistant"] * 3
    assert len(fake.ask_calls) == 3


def test_only_the_new_question_is_sent_never_previous_messages(fake):
    at = new_app("Chat")
    fake.ask_result = u.ApiResult(True, 200, answer(text="RÉPONSE-PRÉCÉDENTE"))
    ask(at, "Première question")
    ask(at, "Seconde question")
    assert [call[1] for call in fake.ask_calls] == ["Première question", "Seconde question"]
    assert all(len(call) == 3 and call[2] is None for call in fake.ask_calls)
    assert not any("RÉPONSE-PRÉCÉDENTE" in str(call) for call in fake.ask_calls)


def test_pending_question_is_processed_exactly_once(fake):
    at = new_app(
        "Chat",
        chat_messages=[{"role": "user", "content": "Question en attente"}],
        chat_pending="Question en attente",
    )
    assert fake.ask_calls == [(URL, "Question en attente", None)]
    assert roles(at) == ["user", "assistant"]
    at.run()
    at.run()
    assert len(fake.ask_calls) == 1


def test_interrupted_question_is_flagged_and_never_resent(fake):
    at = new_app("Chat", chat_messages=[{"role": "user", "content": "Restée sans réponse"}])
    assert fake.ask_calls == []
    assert any("was interrupted" in w.value for w in at.warning)
    assert roles(at) == ["user", "assistant"]
    at.run()
    at.run()
    assert roles(at) == ["user", "assistant"]  # l'avertissement n'est pas dupliqué
    assert fake.ask_calls == []


def test_question_still_in_flight_is_shown_as_waiting_and_locks_the_page(fake):
    # Cas réel : l'utilisateur a changé de page pendant la requête ; une nouvelle exécution
    # démarre alors que l'ancienne attend encore la réponse.
    at = new_app(
        "Chat",
        chat_messages=[{"role": "user", "content": "Question en cours"}],
        chat_state={"inflight_since": time.time()},
    )
    assert any("still being processed" in i.value for i in at.info)
    assert not any("was interrupted" in w.value for w in at.warning)  # pas de faux « interrompue »
    assert at.chat_input[0].disabled is True  # pas de seconde question en parallèle
    assert at.button(key="clear_chat").disabled is True
    assert at.button(key="refresh_chat").disabled is False
    assert roles(at) == ["user"] and fake.ask_calls == []
    at.run()
    at.run()
    assert fake.ask_calls == [] and roles(at) == ["user"]  # ni renvoi ni avertissement parasite


def test_waiting_ends_when_the_answer_arrives_and_the_page_is_refreshed(fake):
    at = new_app(
        "Chat",
        chat_messages=[{"role": "user", "content": "Question en cours"}],
        chat_state={"inflight_since": time.time()},
    )
    # L'ancienne exécution termine : elle enregistre la réponse dans les mêmes objets.
    at.session_state["chat_messages"].append({"role": "assistant", "answer": answer()})
    at.session_state["chat_state"]["inflight_since"] = None
    at.button(key="refresh_chat").click().run()
    assert not at.info and at.chat_input[0].disabled is False
    assert "Le ratio de solvabilité est de douze pour cent." in shown(at)
    assert fake.ask_calls == [] and roles(at) == ["user", "assistant"]


def test_lost_in_flight_request_is_abandoned_after_the_timeout(fake):
    lost = time.time() - (u.TIMEOUT_ASK_S + 1000)
    at = new_app(
        "Chat",
        chat_messages=[{"role": "user", "content": "Perdue"}],
        chat_state={"inflight_since": lost},
    )
    assert any("was interrupted" in w.value for w in at.warning)
    assert at.session_state["chat_state"]["inflight_since"] is None
    assert at.chat_input[0].disabled is False and fake.ask_calls == []


@pytest.mark.parametrize("ok", [True, False])
def test_in_flight_flag_is_cleared_after_a_request(fake, ok):
    if not ok:
        fake.ask_result = failure("timeout", "The assistant did not answer within 180 seconds.")
    at = ask(new_app("Chat"), "Question ?")
    assert at.session_state["chat_state"]["inflight_since"] is None
    assert at.chat_input[0].disabled is False and not at.info


def test_unexpected_exception_during_a_request_does_not_leave_the_page_locked(fake, monkeypatch):
    def boom(base_url, question, top_k=None):
        raise RuntimeError("bug inattendu")

    monkeypatch.setattr(u, "ask_question", boom)
    at = AppTest.from_file(str(ROOT / "frontend.py"), default_timeout=30)
    at.session_state["page"] = "Chat"
    at.run()
    at.chat_input[0].set_value("Question ?").run()
    assert at.exception  # le bug est visible, pas masqué
    assert at.session_state["chat_state"]["inflight_since"] is None
    at.run()
    assert any("was interrupted" in w.value for w in at.warning)
    assert at.chat_input[0].disabled is False


def test_clear_conversation_empties_history_and_shows_the_welcome_again(fake):
    at = ask(new_app("Chat"), "Question ?")
    assert at.button(key="clear_chat").disabled is False
    at.button(key="clear_chat").click().run()
    assert at.session_state["chat_messages"] == []
    text = shown(at)
    assert "Questions in French are supported" in text and "Question ?" not in text
    assert at.button(key="clear_chat").disabled is True
    assert len(fake.ask_calls) == 1  # effacer n'envoie rien
    at.run()
    assert at.session_state["chat_messages"] == [] and len(fake.ask_calls) == 1


def test_clear_button_is_disabled_when_there_is_nothing_to_clear(fake):
    assert new_app("Chat").button(key="clear_chat").disabled is True


def test_after_clearing_a_new_question_works(fake):
    at = ask(new_app("Chat"), "Avant ?")
    at.button(key="clear_chat").click().run()
    ask(at, "Après ?")
    assert [call[1] for call in fake.ask_calls] == ["Avant ?", "Après ?"]
    assert roles(at) == ["user", "assistant"]


# --- Régression : Dashboard ----------------------------------------------------------------------------


def test_dashboard_still_shows_health_and_counts(fake):
    at = new_app()
    metrics = {m.label: m.value for m in at.metric}
    assert metrics == {
        "API": "Online", "Vector database": "Operational", "Ollama": "Not checked",
        "Documents": "2", "Chunks": "7",
    }
    assert any("The API is online" in s.value for s in at.success)


def test_dashboard_shows_offline_api_without_crashing(fake):
    fake.health = failure("unreachable", f"Cannot reach the API at {URL}. Start it with: uvicorn")
    at = new_app()
    assert not at.exception
    assert any("The API is offline" in e.value for e in at.error)
    assert {m.label: m.value for m in at.metric}["API"] == "Offline"


def test_dashboard_shows_degraded_vector_store(fake):
    fake.health = u.ApiResult(
        False, 503, {"status": "degraded", "vector_store": "error", "documents": None, "chunks": None},
        "unavailable", "unavailable",
    )
    at = new_app()
    assert any("vector database reports an error" in w.value for w in at.warning)


def test_invalid_api_url_blocks_the_pages(fake):
    at = new_app()
    at.sidebar.text_input[0].set_value("pas une url").run()
    assert any("Fix the API base URL" in e.value for e in at.error)
    assert fake.ask_calls == []


# --- Régression : Documents ------------------------------------------------------------------------------


def test_documents_page_lists_documents(fake):
    at = new_app("Documents")
    text = shown(at)
    assert "2 document(s), 4 chunk(s) in total." in text
    assert "rapport.pdf" in text and "guide.pdf" in text and "id-a" in text and "id-b" in text
    assert len(at.file_uploader) == 1


def test_documents_page_empty_state_and_list_error(fake):
    fake.documents = []
    assert any("No documents are indexed yet" in i.value for i in new_app("Documents").info)
    fake.list_error = failure("unavailable", "A required service is unavailable.", 503)
    at = new_app("Documents")
    assert any("Could not load the document list." in e.value for e in at.error)


def test_delete_requires_confirmation_and_cancel_deletes_nothing(fake):
    at = new_app("Documents")
    at.button(key="delete_id-a").click().run()
    assert fake.delete_calls == []
    assert any("This cannot be undone." in w.value for w in at.warning)
    at.button(key="cancel_id-a").click().run()
    assert fake.delete_calls == [] and not any("cannot be undone" in w.value for w in at.warning)
    assert len(fake.documents) == 2


def test_confirmed_delete_calls_the_api_once_and_refreshes_the_list(fake):
    at = new_app("Documents")
    at.button(key="delete_id-a").click().run()
    at.button(key="confirm_id-a").click().run()
    assert fake.delete_calls == [(URL, "id-a")]
    assert any("Deleted rapport.pdf" in s.value for s in at.success)
    assert "1 document(s), 1 chunk(s) in total." in shown(at)
    at.run()
    assert len(fake.delete_calls) == 1


def test_delete_failure_is_not_presented_as_success(fake):
    fake.delete_result = failure("unavailable", "A required service is unavailable.", 503)
    at = new_app("Documents")
    at.button(key="delete_id-a").click().run()
    at.button(key="confirm_id-a").click().run()
    assert not at.success
    assert any("Deletion of rapport.pdf failed." in e.value for e in at.error)
    assert len(fake.documents) == 2


def test_delete_timeout_is_reported_as_unknown(fake):
    fake.delete_result = failure("timeout", "The API did not answer within 5 seconds.")
    at = new_app("Documents")
    at.button(key="delete_id-a").click().run()
    at.button(key="confirm_id-a").click().run()
    assert any("outcome of deleting rapport.pdf is unknown" in w.value for w in at.warning)
    assert not at.error


def submit_upload(at: AppTest, filename: str, content: bytes) -> AppTest:
    at.file_uploader[0].upload(filename, content, "application/pdf")
    at.button(key="FormSubmitter:upload_form-Upload and index").click().run()
    assert not at.exception, at.exception
    return at


def test_upload_success_shows_the_full_result(fake):
    at = submit_upload(new_app("Documents"), "nouveau.pdf", b"%PDF-1.4 contenu")
    assert fake.upload_calls == [(URL, "nouveau.pdf", b"%PDF-1.4 contenu")]
    text = shown(at)
    assert "Indexed nouveau.pdf: 4 chunk(s) from 3 of 5 page(s)." in text
    assert "Filename: nouveau.pdf" in text
    assert "Empty pages (not indexed): 2, 5" in text and "Failed pages: 5" in text
    assert {m.label: m.value for m in at.metric} == {
        "Chunks": "4", "Total pages": "5", "Indexed pages": "3",
    }
    assert [c.value for c in at.code][0] == "new-id"


@pytest.mark.parametrize(
    "filename, content, message",
    [
        ("vide.pdf", b"", "The selected file is empty."),
        ("gros.pdf", b"%PDF-" + b"0" * (20 * 1024 * 1024), "too large"),
    ],
)
# Un fichier non PDF est déjà refusé par Streamlit (`type=["pdf"]`) avant notre code ; sa
# validation côté `frontend_utils` est testée dans test_frontend_utils.py.
def test_invalid_upload_is_rejected_locally(fake, filename, content, message):
    at = submit_upload(new_app("Documents"), filename, content)
    assert fake.upload_calls == []
    assert any(message in e.value for e in at.error)


def test_upload_timeout_is_reported_as_unknown_not_failed(fake):
    fake.upload_result = failure("timeout", "The API did not answer within 600 seconds.")
    at = submit_upload(new_app("Documents"), "a.pdf", b"%PDF-1.4 x")
    assert any("outcome is unknown" in w.value for w in at.warning)
    assert not at.error and not at.success


def test_upload_http_error_is_reported_as_failure(fake):
    fake.upload_result = failure("validation", "The request was rejected: Le fichier n'est pas un PDF.", 422)
    at = submit_upload(new_app("Documents"), "a.pdf", b"%PDF-1.4 x")
    assert any(e.value.startswith("Upload failed.") for e in at.error)