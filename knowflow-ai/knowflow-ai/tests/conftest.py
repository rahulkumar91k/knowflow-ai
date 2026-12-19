import os
import re
import tempfile
import zlib

_tmp = tempfile.mkdtemp()
os.environ["KNOWFLOW_DATA_DIR"] = os.path.join(_tmp, "data")
os.environ["KNOWFLOW_CHROMA_DIR"] = os.path.join(_tmp, "chroma")
os.environ["MIN_SCORE"] = "0.05"

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from backend import rag  # noqa: E402


def fake_embed(texts):
    """Deterministic bag-of-words embedding so tests never download a model."""
    vectors = []
    for text in texts:
        v = np.zeros(256)
        for word in re.findall(r"\w+", text.lower()):
            v[zlib.crc32(word.encode()) % 256] += 1
        norm = np.linalg.norm(v)
        vectors.append((v / norm if norm else v).tolist())
    return vectors


@pytest.fixture(autouse=True)
def fake_embeddings(monkeypatch):
    monkeypatch.setattr(rag, "embed", fake_embed)


@pytest.fixture(scope="session")
def client():
    from fastapi.testclient import TestClient

    from backend.main import app

    with TestClient(app) as c:
        yield c
