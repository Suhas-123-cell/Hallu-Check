import pytest

import nodes.code_claim_verifier as ccv
import nodes.local_llm as local_llm
from nodes.structured import StructuredOutputError

ADD = "def add(a, b):\n    return a + b\n"
BAD_ADD = "def add(a, b):\n    return a - b\n"


def make_tests(*triples):
    return ccv.GeneratedTests(tests=[
        ccv.GeneratedTest(input=i, expected=e, description=d) for i, e, d in triples
    ])


@pytest.fixture
def gen(monkeypatch):
    def install(result):
        def fake(messages, model_cls, max_tokens=1024, temperature=0.2):
            assert model_cls is ccv.GeneratedTests
            if isinstance(result, Exception):
                raise result
            return result
        monkeypatch.setattr(local_llm, "structured_completion", fake)
    return install


def test_correct_code_is_supported(gen):
    gen(make_tests(("1, 2", "3", "adds"), ("0, 0", "0", "zero")))
    out = ccv.verify_code_claim("add returns the sum", ADD)
    assert out["verdict"] == "SUPPORTED"
    assert out["tests_kept"] == 2


def test_wrong_code_is_contradicted(gen):
    gen(make_tests(("1, 2", "3", "adds")))
    out = ccv.verify_code_claim("add returns the sum", BAD_ADD)
    assert out["verdict"] == "CONTRADICTED"
    assert out["failed_tests"][0]["actual"] == "-1"


def test_generation_failure_is_unverifiable_not_supported(gen):
    gen(StructuredOutputError("bad json"))
    out = ccv.verify_code_claim("add returns the sum", ADD)
    # The old fallback ran a "does it crash" test and reported SUPPORTED.
    assert out["verdict"] == "UNVERIFIABLE"
    assert "test generation failed" in out["reason"]


def test_llm_unreachable_is_unverifiable(monkeypatch):
    def boom(*a, **k):
        raise ConnectionError("ollama down")
    monkeypatch.setattr(local_llm, "structured_completion", boom)
    assert ccv.verify_code_claim("c", ADD)["verdict"] == "UNVERIFIABLE"


def test_no_function_is_unverifiable():
    assert ccv.verify_code_claim("c", "x = 1")["verdict"] == "UNVERIFIABLE"


def test_empty_code_is_unverifiable():
    assert ccv.verify_code_claim("c", "  ")["verdict"] == "UNVERIFIABLE"


def test_sandbox_refusal_is_unverifiable_not_contradicted(gen):
    gen(make_tests(("1", "1", "x")))
    evil = "import os\ndef f(x):\n    return os.getcwd()\n"
    out = ccv.verify_code_claim("f returns x", evil)
    assert out["verdict"] == "UNVERIFIABLE"
    assert "sandbox refused" in out["reason"]


def test_every_import_alias_is_checked(gen):
    gen(make_tests(("1", "1", "x")))
    evil = "import math, os\ndef f(x):\n    return x\n"
    assert ccv.verify_code_claim("f returns x", evil)["verdict"] == "UNVERIFIABLE"


def test_hostile_test_input_is_refused(gen):
    gen(make_tests(("__import__('os').getcwd()", "1", "x")))
    assert ccv.verify_code_claim("f", "def f():\n    return 1\n")["verdict"] == "UNVERIFIABLE"


def test_runtime_error_counts_as_failed_test(gen):
    gen(make_tests(("1", "1", "x")))
    out = ccv.verify_code_claim("f returns x", "def f(x):\n    return 1 / 0\n")
    assert out["verdict"] == "CONTRADICTED"
    assert out["failed_tests"][0]["error"]


def test_differential_discards_test_when_reference_also_fails(gen):
    # Expected value is wrong for both submitted and reference code -> test dropped.
    gen(make_tests(("1, 2", "99", "bogus expectation"), ("1, 2", "3", "good")))
    out = ccv.verify_code_claim("c", ADD, ground_truth_code=ADD)
    assert out["discarded_invalid_tests"] == 1
    assert out["verdict"] == "SUPPORTED"


def test_all_tests_discarded_is_unverifiable(gen):
    gen(make_tests(("1, 2", "99", "bogus")))
    out = ccv.verify_code_claim("c", ADD, ground_truth_code=ADD)
    assert out["verdict"] == "UNVERIFIABLE"


def test_schema_rejects_empty_and_oversized_lists():
    with pytest.raises(ValueError):
        ccv.GeneratedTests(tests=[])
    with pytest.raises(ValueError):
        ccv.GeneratedTests(tests=[ccv.GeneratedTest(input="1", expected="1")] * 6)


@pytest.mark.parametrize("a,b,ok", [
    ("3", "3", True), ("'a'", "a", True), ("[1, 2]", "[1,2]", True),
    ("3.0", "3", True), ("3", "4", False),
])
def test_outputs_match(a, b, ok):
    assert ccv._outputs_match(a, b) is ok
