import datetime
import json
import socket
import time
from types import SimpleNamespace

import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import NameOID
from fastapi.testclient import TestClient
from google.auth import crypt, jwt

from legal_rag_chatbot import api, auth
from legal_rag_chatbot.access import GROUPS, chunk_file_name, document_groups
from legal_rag_chatbot.ingestion import upload
from legal_rag_chatbot.llm import chat
from legal_rag_chatbot.rag import corpus, query, session
from legal_rag_chatbot.rag.session import SessionStore
from legal_rag_chatbot.scripts import upload_dataset


@pytest.fixture
def tokens(monkeypatch):
    monkeypatch.delenv("AUTH_MODE", raising=False)
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "offline-test")])
    now = datetime.datetime.now(datetime.timezone.utc)
    cert = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(1)
        .not_valid_before(now - datetime.timedelta(days=1))
        .not_valid_after(now + datetime.timedelta(days=1))
        .sign(key, hashes.SHA256())
    )
    pem = key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    )
    signer = crypt.RSASigner.from_string(pem, "offline-key")
    cert_pem = cert.public_bytes(serialization.Encoding.PEM).decode()
    monkeypatch.setattr(
        auth, "_signing_certs", lambda refresh=False: {"offline-key": cert_pem}
    )

    def token(role, subject):
        issued = int(time.time())
        claims = {
            "iss": auth.ISSUER,
            "aud": auth.PROJECT_ID,
            "sub": subject,
            "iat": issued,
            "exp": issued + 3600,
            "role": role,
        }
        return {"Authorization": "Bearer " + jwt.encode(signer, claims).decode()}

    return token


@pytest.fixture
def offline_system(tmp_path, monkeypatch, embedder):
    texts = {
        "A": ("SYN-A", "Alpha vertrauliche Kuendigung."),
        "B": ("SYN-B", "Beta vertrauliche Miete."),
        "Geteilt": ("SYN-G", "Gemeinsame urheber Information."),
    }
    source = tmp_path / "source.jsonl"
    ocr = tmp_path / "ocr"
    ocr.mkdir()
    documents = []
    for group, (doc_id, text) in texts.items():
        documents.append(
            {
                "document_id": doc_id,
                "case_id": "SYN-CASE",
                "document_type": "Notiz",
                "document_title": f"Notiz {group}",
                "created_at": "2026-01-01",
                "content": "not OCR text",
                "private_field": "not indexed",
            }
        )
        (ocr / f"{doc_id}.json").write_text(
            json.dumps(
                {
                    "document_id": doc_id,
                    "access_group": group,
                    "text": text,
                    "paragraph_starts": [0],
                }
            ),
            encoding="utf-8",
        )
    source.write_text(
        "".join(json.dumps(doc) + "\n" for doc in documents), encoding="utf-8"
    )
    chunks = tmp_path / "chunks"
    uploaded = {}

    class FakeBlob:
        def __init__(self, path):
            self.path = path

        def upload_from_filename(self, filename):
            uploaded[self.path] = (chunks / filename).read_text(encoding="utf-8")

    class FakeBucket:
        def blob(self, path):
            return FakeBlob(path)

    monkeypatch.setattr(
        upload.storage, "Client", lambda: SimpleNamespace(bucket=lambda _: FakeBucket())
    )
    monkeypatch.setattr(upload_dataset, "DATASET_PATH", source)
    monkeypatch.setattr(upload_dataset, "OCR_DIR", ocr)
    monkeypatch.setattr(upload_dataset, "CHUNKS_DIR", chunks)
    upload_dataset.main()

    class FakeRag:
        def __init__(self):
            self.records = {}
            self.requests = []
            self.fail = False

        def create_corpus(self, **kwargs):
            return SimpleNamespace(name="corpora/synthetic")

        def import_files(self, *, name, import_config):
            assert name == "corpora/synthetic"
            assert import_config.gcs_source.uris == corpus.GCS_URIS
            for group in GROUPS:
                record = json.loads(uploaded[f"raw/{chunk_file_name(group)}"])
                assert record["content"] == texts[group][1]
                assert "private_field" not in record
                self.records[group] = record

        def list_files(self, **kwargs):
            return SimpleNamespace(
                rag_files=[
                    SimpleNamespace(display_name=chunk_file_name(g), name=f"files/{g}")
                    for g in self.records
                ]
            )

        def retrieve_contexts(self, *, vertex_rag_store, query, **kwargs):
            ids = list(vertex_rag_store.rag_resources[0].rag_file_ids)
            self.requests.append(ids)
            if self.fail:
                raise TimeoutError("synthetic backend detail")
            contexts = []
            for group in ids:
                record = self.records[group]
                if "leer" not in query.text.lower():
                    text = "\n".join(f"{key} {value}" for key, value in record.items())
                    contexts.append(
                        SimpleNamespace(text=text, source_uri=f"fake://{group}")
                    )
            return SimpleNamespace(contexts=SimpleNamespace(contexts=contexts))

    class FakeModel:
        def __init__(self):
            self.inputs = []
            self.models = SimpleNamespace(
                generate_content=self.generate_content,
                generate_content_stream=self.generate_content_stream,
            )

        def generate_content(self, *, model, contents, config):
            self.inputs.append(contents)
            text = (
                "Antwort aus dem Dokument [1]."
                if "[1] document_id" in contents or "Hochgeladenes Dokument" in contents
                else "Dazu liegt keine Grundlage vor."
            )
            return SimpleNamespace(text=text)

        def generate_content_stream(self, *, model, contents, config):
            return iter(
                [self.generate_content(model=model, contents=contents, config=config)]
            )

    rag = FakeRag()
    model = FakeModel()
    monkeypatch.setattr(
        corpus.agentplatform, "Client", lambda **kwargs: SimpleNamespace(rag=rag)
    )
    assert corpus.create_corpus() == "corpora/synthetic"
    assert set(rag.records) == set(GROUPS)
    monkeypatch.setattr(query, "rag_client", lambda: SimpleNamespace(rag=rag))
    monkeypatch.setattr(
        query,
        "_rag_file_index",
        lambda: query._build_rag_file_index(query.rag_client()),
    )
    monkeypatch.setattr(chat, "genai_client", lambda: model)
    monkeypatch.setattr(api, "document_titles", lambda: {})
    monkeypatch.setattr(api, "document_groups", lambda: document_groups(ocr))
    monkeypatch.setattr(session, "store", SessionStore(embedder=embedder))
    pdf_dir = tmp_path / "pdf"
    for group, (doc_id, text) in texts.items():
        (pdf_dir / group).mkdir(parents=True)
        (pdf_dir / group / f"{doc_id}.pdf").write_bytes(text.encode())
    monkeypatch.setattr(api, "PDF_DIR", pdf_dir)
    return SimpleNamespace(
        client=TestClient(api.app, raise_server_exceptions=False),
        rag=rag,
        model=model,
        texts=texts,
        ocr=ocr,
    )


def test_network_guard_blocks_connections_and_dns():
    with socket.socket() as sock, pytest.raises(AssertionError, match="network"):
        sock.connect(("127.0.0.1", 1))
    with pytest.raises(AssertionError, match="network"):
        socket.getaddrinfo("example.invalid", 443)


@pytest.mark.parametrize(
    ("role", "groups"),
    [("a", ["A", "Geteilt"]), ("b", ["B", "Geteilt"]), ("admin", list(GROUPS))],
)
def test_chat_uses_only_role_groups_and_returns_cited_sources(
    offline_system, tokens, role, groups
):
    response = offline_system.client.post(
        "/api/chat",
        headers=tokens(role, "user-" + role),
        json={"question": "Welche Information gilt?", "search_mode": "corpus"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "Antwort aus dem Dokument [1]."
    assert body["sources"][0]["documentId"] == offline_system.texts[groups[0]][0]
    assert body["sources"][0]["number"] == 1
    assert offline_system.rag.requests == [groups]
    prompt = offline_system.model.inputs[-1]
    for group, (_, text) in offline_system.texts.items():
        assert (text in prompt) == (group in groups)
        if group not in groups:
            assert text not in response.text


def test_authentication_rejections_do_not_reach_retrieval_or_model(
    offline_system, tokens
):
    client = offline_system.client
    for headers, status in [
        ({}, 401),
        ({"Authorization": "******", "X-Dev-Role": "admin"}, 401),
        (tokens("unknown", "user"), 403),
    ]:
        response = client.post("/api/chat", headers=headers, json={"question": "Frage"})
        assert response.status_code == status
        assert "vertrauliche" not in response.text
    assert offline_system.rag.requests == []
    assert offline_system.model.inputs == []


def test_empty_index_and_empty_results_do_not_search_all_or_expose_sources(
    offline_system, tokens
):
    client = offline_system.client
    headers = tokens("a", "user-a")
    response = client.post(
        "/api/chat", headers=headers, json={"question": "leer", "search_mode": "corpus"}
    )
    assert response.json() == {
        "answer": "Dazu liegt keine Grundlage vor.",
        "sources": [],
    }
    offline_system.rag.records.clear()
    offline_system.rag.requests.clear()
    response = client.post(
        "/api/chat",
        headers=headers,
        json={"question": "Frage", "search_mode": "corpus"},
    )
    assert response.json() == {
        "answer": "Dazu liegt keine Grundlage vor.",
        "sources": [],
    }
    assert offline_system.rag.requests == []


def test_upload_ownership_is_enforced_for_file_chat_and_delete(offline_system, tokens):
    client = offline_system.client
    owner = tokens("a", "owner")
    other = tokens("a", "other")
    text = "Eigene vertrauliche Kuendigung."
    upload = client.post(
        "/api/documents/upload",
        headers=owner,
        files={"file": ("synthetisch.txt", text.encode())},
    )
    assert upload.status_code == 200
    doc_id = upload.json()["id"]
    path = f"/api/documents/{doc_id}/file"
    assert client.get(path, headers=owner).text == text
    assert client.get(path, headers=other).status_code == 404
    assert client.delete(f"/api/documents/{doc_id}", headers=other).status_code == 204
    assert client.get(path, headers=owner).text == text
    request = {
        "question": "Welche Information?",
        "document_ids": [doc_id],
        "search_mode": "uploads",
    }
    owner_response = client.post("/api/chat", headers=owner, json=request)
    assert owner_response.json()["sources"][0]["documentId"] == doc_id
    assert text in offline_system.model.inputs[-1]
    other_response = client.post("/api/chat", headers=other, json=request)
    assert text not in other_response.text
    assert text not in offline_system.model.inputs[-1]
    assert all(s["documentId"] != doc_id for s in other_response.json()["sources"])
    stream = client.post("/api/chat/stream", headers=other, json=request)
    assert text not in stream.text
    assert doc_id not in stream.text
    assert text not in offline_system.model.inputs[-1]


@pytest.mark.parametrize(
    ("role", "allowed"), [("a", {"A", "Geteilt"}), ("b", {"B", "Geteilt"})]
)
def test_source_files_obey_group_permissions(offline_system, tokens, role, allowed):
    headers = tokens(role, "user-" + role)
    for group, (doc_id, text) in offline_system.texts.items():
        response = offline_system.client.get(
            f"/api/documents/{doc_id}/file", headers=headers
        )
        if group in allowed:
            assert response.status_code == 200
            assert response.content == text.encode()
        else:
            assert response.status_code == 404
            assert text not in response.text


def test_retrieval_timeout_does_not_leak_details_or_call_model(offline_system, tokens):
    offline_system.rag.fail = True
    response = offline_system.client.post(
        "/api/chat",
        headers=tokens("a", "owner"),
        json={"question": "Welche Information?", "search_mode": "corpus"},
    )
    assert response.status_code == 500
    assert "synthetic backend detail" not in response.text
    assert "vertrauliche" not in response.text
    assert offline_system.model.inputs == []
