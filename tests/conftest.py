import socket

import numpy as np
import pytest

KEYWORDS = ["kuendigung", "miete", "urheber"]


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def blocked(*args, **kwargs):
        raise AssertionError("Unexpected network access in offline test")

    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket.socket, "connect_ex", blocked)
    monkeypatch.setattr(socket, "create_connection", blocked)
    monkeypatch.setattr(socket, "getaddrinfo", blocked)


def fake_embedder(texts: list[str], task_type: str) -> np.ndarray:
    """Bag-of-keywords vectors, so similarity is predictable without Vertex AI."""
    rows = [[text.lower().count(word) + 0.01 for word in KEYWORDS] for text in texts]
    matrix = np.asarray(rows, dtype=np.float32)
    return matrix / np.linalg.norm(matrix, axis=1, keepdims=True)


@pytest.fixture
def embedder():
    return fake_embedder
