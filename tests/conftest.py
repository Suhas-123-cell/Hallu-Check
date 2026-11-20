import json
import sys
import types
from types import SimpleNamespace

import pytest


class FakeClient:
    """Chat client returning scripted replies; records every call."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def chat_completion(self, **kwargs):
        self.calls.append(kwargs)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        if not isinstance(reply, str):
            reply = json.dumps(reply)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=reply))])


@pytest.fixture
def fake_client():
    return FakeClient


@pytest.fixture
def fake_nli(monkeypatch):
    """Install a stub `nodes.nli_model` so torch/transformers are never imported.

    Returns a function: set_probs(callable(premise, hypothesis) -> (ent, neu, con)).
    """
    state = {"fn": lambda premise, hypothesis: (0.05, 0.05, 0.9)}

    def classify_nli_batch(pairs, batch_size=16):
        out = []
        for premise, hypothesis in pairs:
            ent, neu, con = state["fn"](premise, hypothesis)
            probs = {"entailment": ent, "neutral": neu, "contradiction": con}
            label = max(probs, key=probs.get)
            verdict = {"entailment": "SUPPORTED", "neutral": "UNVERIFIABLE",
                       "contradiction": "CONTRADICTED"}[label]
            out.append({"verdict": verdict, "confidence": probs[label], "probabilities": probs})
        return out

    stub = types.ModuleType("nodes.nli_model")
    stub.classify_nli_batch = classify_nli_batch
    stub.load_model = lambda *a, **k: True
    stub.is_loaded = lambda: True
    monkeypatch.setitem(sys.modules, "nodes.nli_model", stub)

    import nodes.claim_verifier as cv
    monkeypatch.setattr(cv, "_nli_loaded", True)
    monkeypatch.setattr(cv, "USE_NLI_MODEL", True)

    def set_probs(fn):
        state["fn"] = fn

    return set_probs
