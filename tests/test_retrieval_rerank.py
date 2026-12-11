import numpy as np
import pytest

from warehouse_agent.retrieval import rerank
from warehouse_agent.retrieval.rerank import CrossEncoderReranker


class FakeCrossEncoder:
    instances: list["FakeCrossEncoder"] = []

    def __init__(self, name, max_length=None, device=None):
        self.name, self.max_length, self.device = name, max_length, device
        self.calls = []
        FakeCrossEncoder.instances.append(self)

    def predict(self, pairs, **kwargs):
        self.calls.append((pairs, kwargs))
        return np.array([float(len(p)) for _, p in pairs], dtype=np.float32)


@pytest.fixture(autouse=True)
def fake_model(monkeypatch):
    import sentence_transformers

    FakeCrossEncoder.instances = []
    monkeypatch.setattr(sentence_transformers, "CrossEncoder", FakeCrossEncoder)
    monkeypatch.setattr(rerank, "pick_device", lambda: "cpu")


def test_empty_passages_do_not_load_model():
    assert CrossEncoderReranker("m").score("q", []) == []
    assert FakeCrossEncoder.instances == []


def test_score_returns_python_floats_in_order():
    r = CrossEncoderReranker("m", batch_size=8)
    out = r.score("q", ["a", "bbb", "cc"])
    assert out == [1.0, 3.0, 2.0]
    assert all(type(x) is float for x in out)
    pairs, kwargs = FakeCrossEncoder.instances[0].calls[0]
    assert pairs == [("q", "a"), ("q", "bbb"), ("q", "cc")]
    assert kwargs["batch_size"] == 8
    assert kwargs["show_progress_bar"] is False


def test_model_loaded_once_with_settings():
    r = CrossEncoderReranker("m", max_length=128)
    r.score("q", ["a"])
    r.score("q", ["b"])
    assert len(FakeCrossEncoder.instances) == 1
    m = FakeCrossEncoder.instances[0]
    assert (m.name, m.max_length, m.device) == ("m", 128, "cpu")


def test_explicit_device_wins():
    CrossEncoderReranker("m", device="mps").score("q", ["a"])
    assert FakeCrossEncoder.instances[0].device == "mps"
