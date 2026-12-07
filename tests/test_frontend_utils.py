"""Tests des utilitaires « documents » du frontend (frontend_utils.py).

Aucun réseau réel, aucun Streamlit : `requests.request` est simulé.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from unittest import mock

import pytest
import requests

import frontend_utils as u

BASE = "http://api.test:8000"

UPLOAD_BODY = {
    "document_id": "7f0c1d2e-0000-4000-8000-000000000001",
    "filename": "rapport.pdf",
    "chunk_count": 12,
    "total_pages": 5,
    "indexed_pages": 3,
    "empty_pages": [2, 5],
    "failed_pages": [5],
}


def make_response(status: int, body=None, raw: bytes | None = None) -> requests.Response:
    response = requests.Response()
    response.status_code = status
    response._content = raw if raw is not None else json.dumps(body).encode()
    return response


def call(function, *args, response=None, side_effect=None):
    """Appelle `function` avec `requests.request` simulé ; renvoie (résultat, mock)."""
    with mock.patch("requests.request", return_value=response, side_effect=side_effect) as m:
        return function(*args), m


# --- validate_pdf_upload -----------------------------------------------------


@pytest.mark.parametrize("name", ["a.pdf", "Rapport Été.PDF", "x.y.Pdf", "  a.pdf  "])
def test_valid_pdf_names_are_accepted(name):
    assert u.validate_pdf_upload(name, 1000) is None


@pytest.mark.parametrize("name", ["a.txt", "a", "", "pdf", "a.pdf.exe", "a.docx", "a.pdfx"])
def test_non_pdf_names_are_rejected(name):
    assert "Unsupported file format" in u.validate_pdf_upload(name, 1000)


def test_empty_file_is_rejected():
    assert "empty" in u.validate_pdf_upload("a.pdf", 0)


def test_size_limit_is_exactly_20_mb():
    limit = 20 * 1024 * 1024
    assert u.MAX_UPLOAD_BYTES == limit
    assert u.validate_pdf_upload("a.pdf", limit) is None
    message = u.validate_pdf_upload("a.pdf", limit + 1)
    assert "too large" in message and "20 MB" in message


def test_extension_is_checked_before_size():
    assert "Unsupported" in u.validate_pdf_upload("a.txt", 0)


# --- upload_document ---------------------------------------------------------


def test_upload_sends_multipart_field_file_with_long_timeout():
    result, m = call(
        u.upload_document, BASE, "Rapport Été.pdf", b"%PDF-1.4 data",
        response=make_response(201, UPLOAD_BODY),
    )
    assert result.ok and result.status_code == 201
    args, kwargs = m.call_args
    assert args == ("POST", f"{BASE}/documents")
    assert kwargs["files"] == {"file": ("Rapport Été.pdf", b"%PDF-1.4 data", "application/pdf")}
    assert kwargs["timeout"] == u.TIMEOUT_UPLOAD_S


def test_upload_success_returns_typed_document():
    result, _ = call(u.upload_document, BASE, "a.pdf", b"x", response=make_response(201, UPLOAD_BODY))
    doc = result.data
    assert isinstance(doc, u.UploadedDocument)
    assert (doc.document_id, doc.filename, doc.chunk_count) == (
        UPLOAD_BODY["document_id"], "rapport.pdf", 12,
    )
    assert (doc.total_pages, doc.indexed_pages) == (5, 3)
    assert doc.empty_pages == (2, 5) and doc.failed_pages == (5,)


@pytest.mark.parametrize(
    "mutation",
    [
        lambda b: b.pop("document_id"),
        lambda b: b.update(document_id=""),
        lambda b: b.update(filename=None),
        lambda b: b.update(chunk_count=True),
        lambda b: b.update(chunk_count="12"),
        lambda b: b.update(chunk_count=-1),
        lambda b: b.update(total_pages=None),
        lambda b: b.update(indexed_pages=1.5),
        lambda b: b.update(empty_pages="2,5"),
        lambda b: b.update(empty_pages=[0]),
        lambda b: b.update(failed_pages=[True]),
        lambda b: b.pop("failed_pages"),
    ],
)
def test_upload_201_with_unexpected_shape_is_invalid_and_outcome_unknown(mutation):
    body = dict(UPLOAD_BODY)
    mutation(body)
    result, _ = call(u.upload_document, BASE, "a.pdf", b"x", response=make_response(201, body))
    assert not result.ok and result.error_kind == "invalid_response"
    assert result.status_code == 201
    assert u.outcome_unknown(result)


@pytest.mark.parametrize("body", [[1, 2], "texte", 3])
def test_upload_201_with_non_object_body_is_invalid(body):
    result, _ = call(u.upload_document, BASE, "a.pdf", b"x", response=make_response(201, body))
    assert result.error_kind == "invalid_response"


def test_upload_201_with_non_json_body_is_invalid_and_unknown():
    result, _ = call(u.upload_document, BASE, "a.pdf", b"x", response=make_response(201, raw=b"<html>"))
    assert result.error_kind == "invalid_response" and u.outcome_unknown(result)


def test_upload_timeout_is_unknown_not_failed():
    result, _ = call(u.upload_document, BASE, "a.pdf", b"x", side_effect=requests.exceptions.ReadTimeout())
    assert not result.ok and result.error_kind == "timeout"
    assert u.outcome_unknown(result)
    assert "failed" not in result.error.lower()
    assert "check the document list" in result.error


def test_upload_connection_refused_is_a_clear_failure():
    result, _ = call(u.upload_document, BASE, "a.pdf", b"x", side_effect=requests.exceptions.ConnectionError())
    assert result.error_kind == "unreachable" and not u.outcome_unknown(result)
    assert BASE in result.error


@pytest.mark.parametrize(
    "status, body, kind",
    [
        (413, {"detail": "Le fichier dépasse la taille maximale autorisée (20 Mo)."}, "too_large"),
        (422, {"detail": "Le fichier n'est pas un PDF valide."}, "validation"),
        (422, {"detail": [{"loc": ["body", "file"], "msg": "Field required"}]}, "validation"),
        (502, {"detail": "Réponse inattendue."}, "bad_gateway"),
        (503, {"detail": "Ollama est injoignable."}, "unavailable"),
        (500, {"detail": "Erreur interne du serveur."}, "server"),
    ],
)
def test_upload_http_errors_are_translated_and_not_unknown(status, body, kind):
    result, _ = call(u.upload_document, BASE, "a.pdf", b"x", response=make_response(status, body))
    assert not result.ok and result.status_code == status and result.error_kind == kind
    assert not u.outcome_unknown(result)


def test_upload_500_with_html_does_not_leak_the_body():
    result, _ = call(
        u.upload_document, BASE, "a.pdf", b"x",
        response=make_response(500, raw=b"<html>Traceback secret</html>"),
    )
    assert result.error_kind == "server" and "secret" not in result.error


# --- list_documents ----------------------------------------------------------

DOC_A = {"document_id": "id-a", "filename": "a.pdf", "chunk_count": 3}
DOC_B = {"document_id": "id-b", "filename": "b.pdf", "chunk_count": 1}


def test_list_returns_typed_items_in_order():
    result, m = call(
        u.list_documents, BASE, response=make_response(200, {"documents": [DOC_A, DOC_B], "total": 2})
    )
    assert result.ok
    assert result.data == [u.DocumentItem("id-a", "a.pdf", 3), u.DocumentItem("id-b", "b.pdf", 1)]
    assert m.call_args.args == ("GET", f"{BASE}/documents")
    assert m.call_args.kwargs["timeout"] == u.TIMEOUT_SHORT_S


def test_list_empty_is_a_valid_success():
    result, _ = call(u.list_documents, BASE, response=make_response(200, {"documents": [], "total": 0}))
    assert result.ok and result.data == []


@pytest.mark.parametrize(
    "body",
    [
        {"total": 0},
        {"documents": "x"},
        {"documents": [DOC_A, "oops"]},
        {"documents": [{"document_id": "id", "filename": "a.pdf"}]},
        {"documents": [{**DOC_A, "chunk_count": True}]},
        {"documents": [{**DOC_A, "document_id": ""}]},
        [DOC_A],
    ],
)
def test_list_with_unexpected_shape_is_invalid(body):
    result, _ = call(u.list_documents, BASE, response=make_response(200, body))
    assert not result.ok and result.error_kind == "invalid_response"


def test_list_errors_are_translated():
    result, _ = call(u.list_documents, BASE, response=make_response(503, {"detail": "Base vectorielle indisponible."}))
    assert result.error_kind == "unavailable" and "Base vectorielle indisponible." in result.error
    result, _ = call(u.list_documents, BASE, side_effect=requests.exceptions.ReadTimeout())
    assert result.error_kind == "timeout"


# --- delete_document ---------------------------------------------------------


def test_delete_uses_delete_method_and_short_timeout():
    body = {"document_id": "id-a", "deleted_chunks": 3, "deleted": True}
    result, m = call(u.delete_document, BASE, "id-a", response=make_response(200, body))
    assert m.call_args.args == ("DELETE", f"{BASE}/documents/id-a")
    assert m.call_args.kwargs["timeout"] == u.TIMEOUT_SHORT_S
    assert result.ok and result.data == u.DeleteOutcome("id-a", 3, True)


def test_delete_url_encodes_the_document_id():
    body = {"document_id": "x", "deleted_chunks": 0, "deleted": False}
    _, m = call(u.delete_document, BASE, "../a b/?x=1#f", response=make_response(200, body))
    assert m.call_args.args[1] == f"{BASE}/documents/..%2Fa%20b%2F%3Fx%3D1%23f"


def test_delete_not_found_is_translated():
    result, _ = call(u.delete_document, BASE, "id-a", response=make_response(404, {"detail": "Document introuvable."}))
    assert not result.ok and result.error_kind == "not_found" and result.status_code == 404


@pytest.mark.parametrize(
    "body",
    [
        {"document_id": "id-a", "deleted_chunks": 3},
        {"document_id": "id-a", "deleted_chunks": 3, "deleted": "yes"},
        {"document_id": "id-a", "deleted_chunks": -1, "deleted": True},
        {"deleted_chunks": 3, "deleted": True},
        "ok",
    ],
)
def test_delete_with_unexpected_shape_is_invalid_and_unknown(body):
    result, _ = call(u.delete_document, BASE, "id-a", response=make_response(200, body))
    assert result.error_kind == "invalid_response" and u.outcome_unknown(result)


def test_delete_timeout_is_unknown():
    result, _ = call(u.delete_document, BASE, "id-a", side_effect=requests.exceptions.ReadTimeout())
    assert result.error_kind == "timeout" and u.outcome_unknown(result)


# --- outcome_unknown ---------------------------------------------------------


def test_outcome_unknown_only_for_timeout_and_invalid_response():
    ok = u.ApiResult(ok=True, status_code=200, data=[])
    assert not u.outcome_unknown(ok)
    for kind in ("unreachable", "validation", "too_large", "not_found", "bad_gateway",
                 "unavailable", "server", "client"):
        assert not u.outcome_unknown(u.ApiResult(ok=False, error="x", error_kind=kind))
    for kind in ("timeout", "invalid_response"):
        assert u.outcome_unknown(u.ApiResult(ok=False, error="x", error_kind=kind))


# --- Affichage ---------------------------------------------------------------


def test_format_pages():
    assert u.format_pages(()) == "none"
    assert u.format_pages((2, 5)) == "2, 5"
    long = tuple(range(1, 61))
    text = u.format_pages(long)
    assert text.startswith("1, 2, 3") and "50, …" in text and "(+10 more)" in text and "51" not in text


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("rapport.pdf", "rapport.pdf"),
        ("**gras**.pdf", r"\*\*gras\*\*.pdf"),
        ("[lien](http://x)", r"\[lien\]\(http\://x\)"),
        (":red[x].pdf", r"\:red\[x\].pdf"),
        ("$a$.pdf", r"\$a\$.pdf"),
        ("a\nb\t c.pdf", "a b c.pdf"),
        ("a_b`c`.pdf", r"a\_b\`c\`.pdf"),
        ("<b>x</b>", r"\<b\>x\</b\>"),
    ],
)
def test_escape_markdown_neutralises_formatting(raw, expected):
    assert u.escape_markdown(raw) == expected


def test_frontend_utils_has_no_streamlit_and_no_backend_import():
    root = Path(__file__).resolve().parent.parent
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]); import frontend_utils;"
        "print([m for m in sys.modules if m == 'streamlit' or m == 'app' or m.startswith('app.')])"
    )
    out = subprocess.run(
        [sys.executable, "-I", "-c", code, str(root)], capture_output=True, text=True, check=True
    ).stdout
    assert out.strip() == "[]"