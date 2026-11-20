import pytest

import nodes.gatekeeper as gk


@pytest.fixture
def llm(monkeypatch, fake_client):
    def install(replies):
        client = fake_client(replies)
        monkeypatch.setattr(gk, "make_client", lambda timeout=120: client)
        monkeypatch.setattr(gk, "HF_API_TOKEN", "token")
        return client
    return install


@pytest.mark.parametrize("query,category", [
    ("hello", "CHITCHAT"),
    ("Who is the prime minister of India?", "FACTUAL"),
    ("Write a function to reverse a linked list", "REASONING"),
    ("def f(x):\n    return x + 1", "REASONING"),
])
def test_heuristics_decide_without_llm(monkeypatch, query, category):
    monkeypatch.setattr(gk, "make_client", lambda **k: pytest.fail("LLM must not be called"))
    assert gk.classify_query(query)["category"] == category


def test_llm_json_is_validated_and_used(llm):
    c = llm(['{"category": "reasoning", "confidence": 0.8}'])
    # lower-case category is not in the enum: needs the repair retry to succeed
    c.replies.append('{"category": "REASONING", "confidence": 0.8}')
    out = gk.classify_query("ponder the nature of vagueness")
    assert out == {"category": "REASONING", "confidence": 0.8}
    assert len(c.calls) == 2


def test_llm_valid_first_try(llm):
    llm(['{"category": "CHITCHAT", "confidence": 0.7}'])
    out = gk.classify_query("a perfectly ambiguous utterance")
    assert out["category"] == "CHITCHAT"


def test_out_of_range_confidence_rejected(llm):
    llm(['{"category": "FACTUAL", "confidence": 7}', '{"category": "FACTUAL", "confidence": 0.9}'])
    assert gk.classify_query("ambiguous thing")["confidence"] == 0.9


def test_unparseable_reply_defaults_to_factual_and_is_flagged(llm):
    llm(["I think this is CHITCHAT", "CHITCHAT"])
    out = gk.classify_query("ambiguous thing")
    # Old behaviour regex-salvaged "CHITCHAT" and skipped verification.
    assert out["category"] == "FACTUAL"
    assert out["confidence"] == 0.0
    assert out["unclassified"] is True


def test_backend_error_defaults_to_factual(llm):
    llm([RuntimeError("down"), RuntimeError("down")])
    out = gk.classify_query("ambiguous thing")
    assert out["category"] == "FACTUAL" and out["unclassified"] is True


def test_missing_token_defaults_to_factual(monkeypatch):
    monkeypatch.setattr(gk, "HF_API_TOKEN", "")
    monkeypatch.setattr(gk, "LLM_BACKEND", "hf")
    assert gk.classify_query("ambiguous thing")["category"] == "FACTUAL"


@pytest.mark.parametrize("query,sub", [
    ("def f(x): return x", "REASONING_CODE"),
    ("compute 17 * 23", "REASONING_MATH"),
    ("why is the sky blue", "REASONING_LOGIC"),
])
def test_reasoning_subtype(query, sub):
    assert gk.classify_reasoning_subtype(query) == sub
