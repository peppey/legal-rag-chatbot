from types import SimpleNamespace

import numpy as np
import pytest

from legal_rag_chatbot.rag import session
from legal_rag_chatbot.rag.session import SessionStore

OWNER = "user-1"


def test_embedding_normalization_preserves_valid_vectors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = SimpleNamespace(
        models=SimpleNamespace(
            embed_content=lambda **kwargs: SimpleNamespace(
                embeddings=[
                    SimpleNamespace(values=[3.0, 4.0]),
                    SimpleNamespace(values=[0.0, 5.0]),
                ]
            )
        )
    )
    monkeypatch.setattr(session, "genai_client", lambda: client)

    matrix = session.embed_texts(["leer", "normiert"], "RETRIEVAL_DOCUMENT")

    assert np.isfinite(matrix).all()
    assert matrix[0].tolist() == pytest.approx([0.6, 0.8])
    assert matrix[1].tolist() == pytest.approx([0.0, 1.0])


def test_embedding_empty_input_does_not_call_the_service(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail(**kwargs):
        raise AssertionError(
            "Embedding-Dienst darf für leere Eingabe nicht aufgerufen werden"
        )

    monkeypatch.setattr(
        session,
        "genai_client",
        lambda: SimpleNamespace(models=SimpleNamespace(embed_content=fail)),
    )

    matrix = session.embed_texts([], "RETRIEVAL_DOCUMENT")

    assert matrix.dtype == np.float32
    assert matrix.shape == (0, 0)


def test_embedding_rejects_overflowing_norm(monkeypatch: pytest.MonkeyPatch) -> None:
    client = SimpleNamespace(
        models=SimpleNamespace(
            embed_content=lambda **kwargs: SimpleNamespace(
                embeddings=[SimpleNamespace(values=[1e30, 1e30])]
            )
        )
    )
    monkeypatch.setattr(session, "genai_client", lambda: client)

    with pytest.raises(RuntimeError, match="Vektornorm ist nicht endlich"):
        session.embed_texts(["Text"], "RETRIEVAL_DOCUMENT")


@pytest.mark.parametrize(
    ("embeddings", "message"),
    [
        (None, "keine Vektorwerte"),
        ([], "Anzahl der Vektoren"),
        ([SimpleNamespace(values=None)], "keine Werte"),
        ([SimpleNamespace(values=[])], "keine Werte"),
        ([SimpleNamespace()], "keine Werte"),
    ],
)
def test_embedding_rejects_missing_or_empty_vectors(
    monkeypatch: pytest.MonkeyPatch,
    embeddings,
    message: str,
) -> None:
    client = SimpleNamespace(
        models=SimpleNamespace(
            embed_content=lambda **kwargs: SimpleNamespace(embeddings=embeddings)
        )
    )
    monkeypatch.setattr(session, "genai_client", lambda: client)

    with pytest.raises(RuntimeError, match=message):
        session.embed_texts(["Text"], "RETRIEVAL_DOCUMENT")


def test_embedding_rejects_missing_embeddings_attribute(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = SimpleNamespace(
        models=SimpleNamespace(embed_content=lambda **kwargs: SimpleNamespace())
    )
    monkeypatch.setattr(session, "genai_client", lambda: client)

    with pytest.raises(RuntimeError, match="keine Vektorwerte"):
        session.embed_texts(["Text"], "RETRIEVAL_DOCUMENT")


def test_embedding_rejects_wrong_vector_count(monkeypatch: pytest.MonkeyPatch) -> None:
    client = SimpleNamespace(
        models=SimpleNamespace(
            embed_content=lambda **kwargs: SimpleNamespace(
                embeddings=[SimpleNamespace(values=[1.0, 2.0])]
            )
        )
    )
    monkeypatch.setattr(session, "genai_client", lambda: client)

    with pytest.raises(RuntimeError, match="Anzahl der Vektoren"):
        session.embed_texts(["eins", "zwei"], "RETRIEVAL_DOCUMENT")


def test_embedding_rejects_zero_vectors(monkeypatch: pytest.MonkeyPatch) -> None:
    client = SimpleNamespace(
        models=SimpleNamespace(
            embed_content=lambda **kwargs: SimpleNamespace(
                embeddings=[SimpleNamespace(values=[0.0, 0.0])]
            )
        )
    )
    monkeypatch.setattr(session, "genai_client", lambda: client)

    with pytest.raises(RuntimeError, match="Nullvektor"):
        session.embed_texts(["Text"], "RETRIEVAL_DOCUMENT")


@pytest.mark.parametrize(
    "values",
    [
        [1.0, "nicht numerisch"],
        [float("nan"), 1.0],
        [float("inf"), 1.0],
    ],
)
def test_embedding_rejects_invalid_vector_values(
    monkeypatch: pytest.MonkeyPatch,
    values,
) -> None:
    client = SimpleNamespace(
        models=SimpleNamespace(
            embed_content=lambda **kwargs: SimpleNamespace(
                embeddings=[SimpleNamespace(values=values)]
            )
        )
    )
    monkeypatch.setattr(session, "genai_client", lambda: client)

    with pytest.raises(RuntimeError, match="Ungültige Embedding-Antwort"):
        session.embed_texts(["Text"], "RETRIEVAL_DOCUMENT")


def test_embedding_rejects_inconsistent_dimensions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = SimpleNamespace(
        models=SimpleNamespace(
            embed_content=lambda **kwargs: SimpleNamespace(
                embeddings=[
                    SimpleNamespace(values=[1.0, 2.0]),
                    SimpleNamespace(values=[3.0]),
                ]
            )
        )
    )
    monkeypatch.setattr(session, "genai_client", lambda: client)

    with pytest.raises(RuntimeError, match="inkonsistente Dimensionen"):
        session.embed_texts(["eins", "zwei"], "RETRIEVAL_DOCUMENT")


def test_search_returns_best_chunk_of_selected_documents(embedder) -> None:
    store = SessionStore(embedder=embedder)
    rent = store.add(
        "miete.txt",
        b"Die Miete betraegt 900 Euro. Miete ist monatlich faellig.",
        owner=OWNER,
    )
    notice = store.add(
        "kuendigung.txt",
        b"Die Kuendigung erfolgt schriftlich. Kuendigung per Post.",
        owner=OWNER,
    )
    store.add("urheber.txt", b"Urheberrecht des Fotografen.", owner=OWNER)

    hits = store.search(
        "Wie erfolgt die Kuendigung?", [rent.id, notice.id], top_k=2, owner=OWNER
    )

    assert [h.document_id for h in hits] == [notice.id, rent.id]
    assert hits[0].document_name == "kuendigung.txt"
    assert hits[0].page is None


def test_search_ignores_unknown_and_removed_documents(embedder) -> None:
    store = SessionStore(embedder=embedder)
    document = store.add("miete.txt", b"Die Miete betraegt 900 Euro.", owner=OWNER)

    assert store.search("Miete", ["unbekannt"], top_k=3, owner=OWNER) == []
    assert store.remove(document.id, OWNER)
    assert store.search("Miete", [document.id], top_k=3, owner=OWNER) == []
    assert not store.remove(document.id, OWNER)


def test_full_text_returns_all_chunks_only_within_word_limit(embedder) -> None:
    store = SessionStore(embedder=embedder)
    document = store.add("miete.txt", b"Die Miete betraegt 900 Euro.", owner=OWNER)

    hits = store.full_text([document.id], max_words=100, owner=OWNER)
    assert [h.text for h in hits] == ["Die Miete betraegt 900 Euro."]
    assert store.full_text([document.id], max_words=3, owner=OWNER) == []


def test_uploads_are_invisible_to_other_users(embedder) -> None:
    store = SessionStore(embedder=embedder)
    document = store.add("miete.txt", b"Die Miete betraegt 900 Euro.", owner=OWNER)

    assert store.get(document.id, "user-2") is None
    assert store.search("Miete", [document.id], top_k=3, owner="user-2") == []
    assert store.full_text([document.id], 100, owner="user-2") == []
    assert not store.remove(document.id, "user-2")
    assert store.get(document.id, OWNER) is document
