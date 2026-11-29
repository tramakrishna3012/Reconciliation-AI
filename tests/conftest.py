"""
Shared fixtures. The real sentence-transformers model is swapped for a deterministic
bag-of-words encoder so tests run offline in seconds without torch.
"""
import hashlib
import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)  # agent_config.yaml is resolved relative to the working directory

import embeddings_index  # noqa: E402
import reconcile_agent  # noqa: E402

DIM = 256


def fake_encode(self, texts, batch_size=64):
    vecs = np.zeros((len(texts), DIM), dtype="float32")
    for i, text in enumerate(texts):
        for token in text.lower().replace("|", " ").replace(":", " ").split():
            bucket = int(hashlib.md5(token.encode()).hexdigest(), 16) % DIM
            vecs[i, bucket] += 1.0
        norm = np.linalg.norm(vecs[i])
        if norm:
            vecs[i] /= norm
    return vecs


@pytest.fixture()
def agent(monkeypatch, tmp_path):
    monkeypatch.setattr(embeddings_index.EmbeddingsIndex, "encode", fake_encode)
    cfg = reconcile_agent.load_config()
    cfg.llm_backend = "simple"
    cfg.index_persist_dir = str(tmp_path / "index")
    return reconcile_agent.ReconcileAgent(cfg)
