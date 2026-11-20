import pytest
from pydantic import BaseModel

from nodes.structured import StructuredOutputError, call_structured


class Answer(BaseModel):
    label: str
    score: float


MSG = [{"role": "user", "content": "x"}]


def test_valid_reply_passes_first_time(fake_client):
    c = fake_client(['{"label": "a", "score": 0.5}'])
    out = call_structured(c, MSG, Answer)
    assert out == Answer(label="a", score=0.5)
    assert len(c.calls) == 1


def test_schema_is_sent_as_response_format(fake_client):
    c = fake_client(['{"label": "a", "score": 1}'])
    call_structured(c, MSG, Answer)
    fmt = c.calls[0]["response_format"]
    assert fmt["type"] == "json"
    assert set(fmt["value"]["properties"]) == {"label", "score"}


def test_one_repair_retry_then_success(fake_client):
    c = fake_client(["not json at all", '{"label": "b", "score": 0.1}'])
    out = call_structured(c, MSG, Answer)
    assert out.label == "b"
    assert len(c.calls) == 2
    repair_msgs = c.calls[1]["messages"]
    assert repair_msgs[-2] == {"role": "assistant", "content": "not json at all"}
    assert "Validation error" in repair_msgs[-1]["content"]


def test_two_failures_raise_not_salvage(fake_client):
    # A fenced block or text around JSON is NOT salvaged any more.
    c = fake_client(['```json\n{"label": "a", "score": 1}\n```', "Sure! label=a"])
    with pytest.raises(StructuredOutputError):
        call_structured(c, MSG, Answer)
    assert len(c.calls) == 2


def test_wrong_types_fail_validation(fake_client):
    c = fake_client(['{"label": "a", "score": "high"}', '{"label": "a"}'])
    with pytest.raises(StructuredOutputError):
        call_structured(c, MSG, Answer)


def test_backend_without_constrained_decoding_falls_back_but_still_validates(fake_client):
    c = fake_client([RuntimeError("400 response_format unsupported"), '{"label": "z", "score": 2}'])
    out = call_structured(c, MSG, Answer)
    assert out.label == "z"
    assert "response_format" in c.calls[0] and "response_format" not in c.calls[1]


def test_backend_hard_failure_raises(fake_client):
    c = fake_client([RuntimeError("boom"), RuntimeError("boom")])
    with pytest.raises(StructuredOutputError):
        call_structured(c, MSG, Answer)
