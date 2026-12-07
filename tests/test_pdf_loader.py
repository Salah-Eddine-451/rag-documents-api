"""Tests de l'extraction PDF (app/pdf_loader.py).

Les PDF de test sont fabriqués en mémoire : aucun fichier externe nécessaire.
"""

import base64
import io
import logging

import pytest
from pypdf import PdfReader, PdfWriter
from pypdf.errors import DependencyError

import app.pdf_loader as pdf_loader
from app.pdf_loader import InvalidPdfError, NoTextError, load_pdf, normalize_text


def build_pdf(pages: list[str]) -> bytes:
    """Construit un PDF minimal (police Helvetica) ; une chaîne vide = page blanche."""
    objects: dict[int, bytes] = {}
    font_id = 3
    kids = []
    next_id = 4
    page_objects = []

    for text in pages:
        page_id, content_id = next_id, next_id + 1
        next_id += 2
        kids.append(f"{page_id} 0 R")
        if text:
            escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            stream = f"BT /F1 12 Tf 50 700 Td ({escaped}) Tj ET".encode("cp1252")
        else:
            stream = b""
        page_objects.append(
            (
                page_id,
                f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                f"/Contents {content_id} 0 R /Resources << /Font << /F1 {font_id} 0 R >> >> >>".encode(),
            )
        )
        page_objects.append(
            (content_id, b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream")
        )

    objects[1] = b"<< /Type /Catalog /Pages 2 0 R >>"
    objects[2] = f"<< /Type /Pages /Kids [{' '.join(kids)}] /Count {len(pages)} >>".encode()
    objects[font_id] = (
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
    )
    for obj_id, body in page_objects:
        objects[obj_id] = body

    out = bytearray(b"%PDF-1.4\n")
    offsets = {}
    for obj_id in sorted(objects):
        offsets[obj_id] = len(out)
        out += f"{obj_id} 0 obj\n".encode() + objects[obj_id] + b"\nendobj\n"

    xref_pos = len(out)
    size = max(objects) + 1
    out += f"xref\n0 {size}\n".encode() + b"0000000000 65535 f \n"
    for obj_id in range(1, size):
        out += f"{offsets[obj_id]:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {size} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF".encode()
    return bytes(out)


def blank_pdf(page_count: int) -> bytes:
    writer = PdfWriter()
    for _ in range(page_count):
        writer.add_blank_page(width=200, height=200)
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


# --- load_pdf -------------------------------------------------------------


def test_extracts_text_with_one_based_page_numbers():
    data = build_pdf(
        ["Le risque de credit est important.", "La liquidite de la banque est suffisante."]
    )
    result = load_pdf(io.BytesIO(data))

    assert result.total_pages == 2
    assert [p.page_number for p in result.pages] == [1, 2]
    assert "risque de credit" in result.pages[0].text
    assert "liquidite" in result.pages[1].text


def test_accented_french_text_is_extracted():
    data = build_pdf(["Les créances douteuses ont augmenté de dix pour cent."])
    result = load_pdf(io.BytesIO(data))
    assert "créances douteuses" in result.pages[0].text


def test_blank_page_is_reported_and_keeps_numbering():
    data = build_pdf(["Premiere page avec du texte.", "", "Troisieme page avec du texte."])
    result = load_pdf(io.BytesIO(data))

    assert result.total_pages == 3
    assert result.empty_pages == [2]
    assert [p.page_number for p in result.pages] == [1, 3]


def test_pdf_without_any_text_raises_no_text_error():
    with pytest.raises(NoTextError):
        load_pdf(io.BytesIO(blank_pdf(2)))


def test_invalid_file_raises_invalid_pdf_error():
    with pytest.raises(InvalidPdfError):
        load_pdf(io.BytesIO(b"ceci n'est pas un pdf"))


def test_loads_from_a_file_path(tmp_path):
    path = tmp_path / "rapport.pdf"
    path.write_bytes(build_pdf(["Contenu du rapport annuel."]))
    result = load_pdf(path)
    assert result.pages[0].page_number == 1


# --- normalize_text -------------------------------------------------------


def test_ligatures_are_expanded():
    assert normalize_text("le ﬁnancement et l'ofﬁce") == "le financement et l'office"


def test_line_end_hyphenation_is_joined():
    assert normalize_text("la gestion-\nnaire du fonds") == "la gestionnaire du fonds"


def test_hyphen_before_uppercase_or_digit_is_kept():
    assert normalize_text("Covid-\n19") == "Covid- 19"


def test_single_newlines_become_spaces_and_paragraphs_are_kept():
    raw = "ligne un\nligne deux\n\n\n   \nnouveau paragraphe"
    assert normalize_text(raw) == "ligne un ligne deux\n\nnouveau paragraphe"


def test_repeated_spaces_are_collapsed():
    assert normalize_text("a    b \t c") == "a b c"


# --- Erreurs de lecture (fichiers illisibles) -----------------------------

GOOD_TEXT = "Contenu du rapport annuel de la banque."


def encrypted_pdf(user_password: str) -> bytes:
    """PDF chiffré en RC4 (ne nécessite pas la bibliothèque `cryptography`)."""
    writer = PdfWriter()
    writer.append(PdfReader(io.BytesIO(build_pdf([GOOD_TEXT]))))
    try:
        writer.encrypt(user_password=user_password, owner_password="proprietaire", algorithm="RC4-128")
    except Exception as exc:  # RC4 retiré ou déprécié dans une future version de pypdf
        pytest.skip(f"chiffrement RC4 indisponible dans cette version de pypdf : {exc}")
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


def test_empty_file_raises_invalid_pdf_error():
    with pytest.raises(InvalidPdfError):
        load_pdf(io.BytesIO(b""))


def test_truncated_pdf_raises_invalid_pdf_error():
    data = build_pdf([GOOD_TEXT])
    with pytest.raises(InvalidPdfError):
        load_pdf(io.BytesIO(data[: len(data) // 2]))


def test_pdf_header_alone_raises_invalid_pdf_error():
    with pytest.raises(InvalidPdfError):
        load_pdf(io.BytesIO(b"%PDF-1.4\n"))


def test_missing_file_path_propagates_file_not_found(tmp_path):
    # Un chemin faux est une erreur d'appel, pas un « PDF invalide ».
    with pytest.raises(FileNotFoundError):
        load_pdf(tmp_path / "absent.pdf")


def test_password_protected_pdf_raises_invalid_pdf_error():
    with pytest.raises(InvalidPdfError, match="mot de passe"):
        load_pdf(io.BytesIO(encrypted_pdf(user_password="secret")))


def test_owner_password_only_pdf_is_readable():
    # Cas fréquent des rapports publics : lecture libre, modification protégée.
    result = load_pdf(io.BytesIO(encrypted_pdf(user_password="")))
    assert "rapport annuel" in result.pages[0].text


# PDF réels chiffrés en AES, protégés en MODIFICATION seulement (mot de passe
# utilisateur vide) : lisibles par tout lecteur. Générés avec pypdf 7.2.0 ; le
# texte de la page est « {GOOD_TEXT} ». Ils servent à vérifier le comportement
# réel selon que le paquet `cryptography` est installé ou non.
AES_OWNER_ONLY_PDFS = {
    "AES-128": (
        "JVBERi0xLjQKJeLjz9MKMSAwIG9iago8PAovUHJvZHVjZXIgPDM5NjU4OTMzNTM4ZTRmNTU5N2Q1"
        "ZTQxNzc0YjgwOTVkN2Q3M2M0N2EwYjdkYjk0OTA1OGZmM2M5NDllZjEyMmM+Cj4+CmVuZG9iagoy"
        "IDAgb2JqCjw8Ci9UeXBlIC9QYWdlcwovQ291bnQgMQovS2lkcyBbIDQgMCBSIF0KPj4KZW5kb2Jq"
        "CjMgMCBvYmoKPDwKL1R5cGUgL0NhdGFsb2cKL1BhZ2VzIDIgMCBSCi9PdXRsaW5lcyA3IDAgUgo+"
        "PgplbmRvYmoKNCAwIG9iago8PAovVHlwZSAvUGFnZQovTWVkaWFCb3ggWyAwIDAgNjEyIDc5MiBd"
        "Ci9Db250ZW50cyA1IDAgUgovUmVzb3VyY2VzIDw8Ci9Gb250IDw8Ci9GMSA2IDAgUgo+Pgo+Pgov"
        "UGFyZW50IDIgMCBSCj4+CmVuZG9iago1IDAgb2JqCjw8Ci9MZW5ndGggOTYKPj4Kc3RyZWFtCkK8"
        "5NI81sbSC5XfLnD93vaO/LGJ788Ivmph/dHgsSyFOetZIlGZVU2iEQi2+jOBcRYvpaI8gIw13zU4"
        "y/HYlZNUb4WhW2YmCArZNh4wUaT99W0Peud3bH75AvwTTQHW+AplbmRzdHJlYW0KZW5kb2JqCjYg"
        "MCBvYmoKPDwKL1R5cGUgL0ZvbnQKL1N1YnR5cGUgL1R5cGUxCi9CYXNlRm9udCAvSGVsdmV0aWNh"
        "Ci9FbmNvZGluZyAvV2luQW5zaUVuY29kaW5nCj4+CmVuZG9iago3IDAgb2JqCjw8Cj4+CmVuZG9i"
        "ago4IDAgb2JqCjw8Ci9WIDQKL1IgNAovTGVuZ3RoIDEyOAovUCA0Mjk0OTY3MjkyCi9GaWx0ZXIg"
        "L1N0YW5kYXJkCi9PIDw5MTUyNDVkNzI1YzAzYTAwMWFhMDM4MWE5Y2U1MWNiMzM2YjE0ZjYzYTJk"
        "MjI3MWQyOThlNDZjOGYxZDA1YmVlPgovVSA8ODY2MzVhMmJkZjhlMmFjZjhjNzZmMzY0M2Y4NzYx"
        "NjMyOGJmNGU1ZTRlNzU4YTQxNjQwMDRlNTZmZmZhMDEwOD4KL0NGIDw8Ci9TdGRDRiA8PAovQXV0"
        "aEV2ZW50IC9Eb2NPcGVuCi9DRk0gL0FFU1YyCi9MZW5ndGggMTYKPj4KPj4KL1N0bUYgL1N0ZENG"
        "Ci9TdHJGIC9TdGRDRgo+PgplbmRvYmoKeHJlZgowIDkKMDAwMDAwMDAwMCA2NTUzNSBmIAowMDAw"
        "MDAwMDE1IDAwMDAwIG4gCjAwMDAwMDAxMTMgMDAwMDAgbiAKMDAwMDAwMDE3MiAwMDAwMCBuIAow"
        "MDAwMDAwMjM3IDAwMDAwIG4gCjAwMDAwMDAzNjUgMDAwMDAgbiAKMDAwMDAwMDUxMSAwMDAwMCBu"
        "IAowMDAwMDAwNjA4IDAwMDAwIG4gCjAwMDAwMDA2MjkgMDAwMDAgbiAKdHJhaWxlcgo8PAovU2l6"
        "ZSA5Ci9Sb290IDMgMCBSCi9JbmZvIDEgMCBSCi9JRCBbIDw4MGNiNTc4MGU3ZjM4YWQxYzU2NTYx"
        "ZjQyNjFlZWRlZT4gPDgwY2I1NzgwZTdmMzhhZDFjNTY1NjFmNDI2MWVlZGVlPiBdCi9FbmNyeXB0"
        "IDggMCBSCj4+CnN0YXJ0eHJlZgo5MzYKJSVFT0YK"
    ),
    "AES-256": (
        "JVBERi0xLjQKJeLjz9MKMSAwIG9iago8PAovUHJvZHVjZXIgPDY5NDllNWIwOWM4NWY5OWM2ZjFi"
        "NWIxNjg2Y2VkODBhZGRhZDMyYmMzN2ZiZmUzMTM3ZWNiMmMyMzM2NzZkYTQ+Cj4+CmVuZG9iagoy"
        "IDAgb2JqCjw8Ci9UeXBlIC9QYWdlcwovQ291bnQgMQovS2lkcyBbIDQgMCBSIF0KPj4KZW5kb2Jq"
        "CjMgMCBvYmoKPDwKL1R5cGUgL0NhdGFsb2cKL1BhZ2VzIDIgMCBSCi9PdXRsaW5lcyA3IDAgUgo+"
        "PgplbmRvYmoKNCAwIG9iago8PAovVHlwZSAvUGFnZQovTWVkaWFCb3ggWyAwIDAgNjEyIDc5MiBd"
        "Ci9Db250ZW50cyA1IDAgUgovUmVzb3VyY2VzIDw8Ci9Gb250IDw8Ci9GMSA2IDAgUgo+Pgo+Pgov"
        "UGFyZW50IDIgMCBSCj4+CmVuZG9iago1IDAgb2JqCjw8Ci9MZW5ndGggOTYKPj4Kc3RyZWFtCkfm"
        "urmDS6xotqjxJC09B8xCRj8wnzEa8HrR7MZxvPWLsDmIgvB14dGIL2ZjKboAlMmhf2lRWdCtpHJG"
        "BTLIOqO5GXgZGLsnbgTqIo85ymYHr1uAbVX7H4RTOW5wqbltqQplbmRzdHJlYW0KZW5kb2JqCjYg"
        "MCBvYmoKPDwKL1R5cGUgL0ZvbnQKL1N1YnR5cGUgL1R5cGUxCi9CYXNlRm9udCAvSGVsdmV0aWNh"
        "Ci9FbmNvZGluZyAvV2luQW5zaUVuY29kaW5nCj4+CmVuZG9iago3IDAgb2JqCjw8Cj4+CmVuZG9i"
        "ago4IDAgb2JqCjw8Ci9WIDUKL1IgNgovTGVuZ3RoIDI1NgovUCA0Mjk0OTY3MjkyCi9GaWx0ZXIg"
        "L1N0YW5kYXJkCi9PIDwwZDZkZjllZTk1YWUyZWNmOTg4MzUzNWNjYjU1YzMxODRmMWQzZjkzYjVi"
        "MDg5YzZkMDBkNGMyZDczODg4NTNiYmM1ZWI4ZTFiNmM1N2YwZTlhZDg1YmU1ZjE4MzE0YmM+Ci9V"
        "IDw3MTIwZGE2MzRkNmExYzMxODZjN2Y1Nzg1ZjU3YzU5NTFlZjZjMDAxMGIzMDc2ZTQ5NWU4Yjcw"
        "ZjMxOThhMWZmZjU5Y2M1NDY1NzQxN2IyM2QzODRlY2Y1ZDM2NzYyOGM+Ci9DRiA8PAovU3RkQ0Yg"
        "PDwKL0F1dGhFdmVudCAvRG9jT3BlbgovQ0ZNIC9BRVNWMwovTGVuZ3RoIDMyCj4+Cj4+Ci9TdG1G"
        "IC9TdGRDRgovU3RyRiAvU3RkQ0YKL09FIDwxYWM2N2QxNDAzZDI2YjcxMmE4MDg5NDU0N2QyNWQ3"
        "NGVjZGViMzVmNzFlZmMzNjcwMjk1N2M2NTBjZmZlZTgwPgovVUUgPDFiZWViNWRlYWQwNzQ1M2Qw"
        "YThiNzc2ZTlmNWEyMTIyNDI5OGZkY2Y5YTRkNWJiYjdlMjAxODhjZWJjOGRjYzA+Ci9QZXJtcyA8"
        "NjI4OGJmZjRlZDdmOTBjZjViMjNkYzU5N2Q5NDJjMDk+Cj4+CmVuZG9iagp4cmVmCjAgOQowMDAw"
        "MDAwMDAwIDY1NTM1IGYgCjAwMDAwMDAwMTUgMDAwMDAgbiAKMDAwMDAwMDExMyAwMDAwMCBuIAow"
        "MDAwMDAwMTcyIDAwMDAwIG4gCjAwMDAwMDAyMzcgMDAwMDAgbiAKMDAwMDAwMDM2NSAwMDAwMCBu"
        "IAowMDAwMDAwNTExIDAwMDAwIG4gCjAwMDAwMDA2MDggMDAwMDAgbiAKMDAwMDAwMDYyOSAwMDAw"
        "MCBuIAp0cmFpbGVyCjw8Ci9TaXplIDkKL1Jvb3QgMyAwIFIKL0luZm8gMSAwIFIKL0lEIFsgPGI4"
        "YTNhMzM1YzlmMzUzZmMxYWY5MWQ3YzA2NTAzZTlhPiA8YjhhM2EzMzVjOWYzNTNmYzFhZjkxZDdj"
        "MDY1MDNlOWE+IF0KL0VuY3J5cHQgOCAwIFIKPj4Kc3RhcnR4cmVmCjExODQKJSVFT0YK"
    ),
}

try:
    import cryptography  # noqa: F401

    HAS_CRYPTOGRAPHY = True
except ImportError:
    HAS_CRYPTOGRAPHY = False


@pytest.mark.parametrize("algorithm", AES_OWNER_ONLY_PDFS)
def test_real_aes_owner_only_pdf_depends_on_cryptography(algorithm):
    data = base64.b64decode(AES_OWNER_ONLY_PDFS[algorithm])
    if HAS_CRYPTOGRAPHY:
        result = load_pdf(io.BytesIO(data))
        assert "rapport annuel" in result.pages[0].text
    else:
        # Sans `cryptography` : message explicite, JAMAIS « peut-être un scan ».
        with pytest.raises(InvalidPdfError) as info:
            load_pdf(io.BytesIO(data))
        assert "sans le paquet" in str(info.value)
        assert "scan" not in str(info.value)


class _RaisingReader:
    """Faux PdfReader dont la construction échoue avec l'erreur donnée."""

    def __init__(self, error: Exception):
        self._error = error

    def __call__(self, source):
        raise self._error


def test_dependency_error_becomes_invalid_pdf_error(monkeypatch):
    # DependencyError (AES sans `cryptography`) n'hérite pas de PyPdfError.
    error = DependencyError("cryptography>=3.1 is required for AES algorithm")
    monkeypatch.setattr(pdf_loader, "PdfReader", _RaisingReader(error))
    with pytest.raises(InvalidPdfError) as info:
        load_pdf(io.BytesIO(b"peu importe"))
    # Message dédié (installer `cryptography`), pas le message « PDF corrompu ».
    assert "sans le paquet" in str(info.value)
    assert "corrompu" not in str(info.value)


@pytest.mark.parametrize(
    "error",
    [TypeError("can only concatenate str"), KeyError("/Root"), ValueError("x"), RecursionError()],
)
def test_unexpected_parser_errors_become_invalid_pdf_error(monkeypatch, error):
    # pypdf 7.2.0 laisse passer des TypeError sur certains fichiers corrompus.
    monkeypatch.setattr(pdf_loader, "PdfReader", _RaisingReader(error))
    with pytest.raises(InvalidPdfError):
        load_pdf(io.BytesIO(b"peu importe"))


def test_random_corruptions_never_leak_foreign_exceptions():
    """Test de robustesse : 400 PDF abîmés au hasard (graine fixe).

    Quelle que soit l'altération, load_pdf ne doit lever QUE ses propres
    erreurs (InvalidPdfError ou NoTextError) ou réussir.
    """
    import random

    good = build_pdf(["Le risque de credit est important.", "La liquidite reste suffisante."])
    rng = random.Random(7)
    for _ in range(400):
        data = bytearray(good)
        mode = rng.choice(["flip", "truncate", "delete", "insert"])
        if mode == "flip":
            for _ in range(rng.randint(1, 8)):
                data[rng.randrange(len(data))] = rng.randrange(256)
        elif mode == "truncate":
            data = data[: rng.randrange(1, len(data))]
        elif mode == "delete":
            start = rng.randrange(len(data))
            del data[start : start + rng.randint(1, 60)]
        else:
            start = rng.randrange(len(data))
            data[start:start] = bytes(rng.randrange(256) for _ in range(rng.randint(1, 30)))
        try:
            load_pdf(io.BytesIO(bytes(data)))
        except (InvalidPdfError, NoTextError):
            pass


# --- Erreurs d'extraction (page par page) ---------------------------------


class _FakePage:
    def __init__(self, text=None, error: Exception | None = None):
        self._text, self._error = text, error

    def extract_text(self):
        if self._error:
            raise self._error
        return self._text


class _FakePages:
    """Liste de pages dont l'ACCÈS (pas seulement l'extraction) peut échouer."""

    def __init__(self, items):
        self._items = items

    def __len__(self):
        return len(self._items)

    def __getitem__(self, index):
        item = self._items[index]
        if isinstance(item, Exception):
            raise item
        return item

    def __iter__(self):  # une itération directe lèverait au premier accès défaillant
        return iter([self[i] for i in range(len(self))])


class _FakeReader:
    is_encrypted = False

    def __init__(self, items):
        self.pages = _FakePages(items)


def use_fake_pages(monkeypatch, items):
    monkeypatch.setattr(pdf_loader, "PdfReader", lambda source: _FakeReader(items))


def test_page_whose_extraction_crashes_is_reported_and_others_are_kept(monkeypatch):
    use_fake_pages(
        monkeypatch,
        [
            _FakePage("Premiere page avec du texte."),
            _FakePage(error=ValueError("flux corrompu")),
            _FakePage("Troisieme page avec du texte."),
        ],
    )
    result = load_pdf(io.BytesIO(b""))
    assert [p.page_number for p in result.pages] == [1, 3]
    assert result.failed_pages == [2]
    assert result.empty_pages == [2]  # une page en échec n'est pas indexée


def test_page_whose_access_crashes_is_reported_and_others_are_kept(monkeypatch):
    use_fake_pages(
        monkeypatch,
        [_FakePage("Premiere page avec du texte."), KeyError("/Contents"), _FakePage("Page trois avec du texte.")],
    )
    result = load_pdf(io.BytesIO(b""))
    assert [p.page_number for p in result.pages] == [1, 3]
    assert result.failed_pages == [2]


def test_all_pages_failing_raises_no_text_error(monkeypatch):
    use_fake_pages(monkeypatch, [_FakePage(error=ValueError("x")), KeyError("y")])
    with pytest.raises(NoTextError):
        load_pdf(io.BytesIO(b""))


def test_none_text_from_a_page_is_handled(monkeypatch):
    use_fake_pages(monkeypatch, [_FakePage(None), _FakePage("Une page avec du texte.")])
    result = load_pdf(io.BytesIO(b""))
    assert result.empty_pages == [1]
    assert result.failed_pages == []


def test_dependency_error_during_page_extraction_is_not_swallowed(monkeypatch):
    # Manque d'une bibliothèque = problème du document entier, pas d'une page :
    # on ne doit PAS finir sur NoTextError (« peut-être un scan »).
    use_fake_pages(
        monkeypatch,
        [_FakePage(error=DependencyError("cryptography>=3.1 is required for AES algorithm"))],
    )
    with pytest.raises(InvalidPdfError) as info:
        load_pdf(io.BytesIO(b""))
    assert "sans le paquet" in str(info.value)


# --- Limites connues : pages courtes et scans ------------------------------


def test_short_page_threshold_is_exactly_min_chars():
    # 19 caractères : ignorée. 20 caractères : conservée.
    data = build_pdf(["Texte de 19 car.xxx", "Texte de 20 car.xxxx", "Une page suffisamment longue."])
    assert len("Texte de 19 car.xxx") == 19 and len("Texte de 20 car.xxxx") == 20
    result = load_pdf(io.BytesIO(data))
    assert result.empty_pages == [1]
    assert [p.page_number for p in result.pages] == [2, 3]


def test_min_chars_can_be_lowered_to_keep_very_short_pages():
    data = build_pdf(["Titre", "Une page suffisamment longue."])
    assert load_pdf(io.BytesIO(data)).empty_pages == [1]
    assert load_pdf(io.BytesIO(data), min_chars=3).empty_pages == []


def test_known_limit_scanned_page_with_a_text_header_is_not_detected():
    # LIMITE CONNUE : sur un scan dont seul l'en-tête courant est du texte,
    # la page est considérée comme valide ; le corps (image) est absent.
    data = build_pdf(["Rapport annuel 2025 - page 1 sur 80"])
    result = load_pdf(io.BytesIO(data))
    assert result.empty_pages == []
    assert result.pages[0].text == "Rapport annuel 2025 - page 1 sur 80"


def test_mostly_empty_document_logs_a_partial_scan_warning(caplog):
    data = build_pdf(["Une page avec du texte exploitable.", "", "", ""])
    with caplog.at_level(logging.WARNING, logger="app.pdf_loader"):
        result = load_pdf(io.BytesIO(data))
    assert result.empty_pages == [2, 3, 4]
    assert "scan partiel" in caplog.text
