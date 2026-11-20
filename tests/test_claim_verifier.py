import pytest

import nodes.claim_verifier as cv

RAG = (
    "**Source:** https://example.org/india\n\n"
    "Narendra Modi has served as the Prime Minister of India since May 2014. "
    "He leads the Bharatiya Janata Party and represents Varanasi in parliament.\n\n"
    "India is a country in South Asia with its capital at New Delhi, and it is "
    "the most populous country in the world."
)
CLAIM = "Narendra Modi is the Prime Minister of India."


def verdicts(report):
    return [v.verdict for v in report.claim_verdicts]


@pytest.fixture(autouse=True)
def _egv_off(monkeypatch):
    monkeypatch.setattr(cv, "ENABLE_EGV", False)


def test_supported_claim_is_not_flagged(fake_nli):
    fake_nli(lambda p, h: (0.95, 0.03, 0.02))
    rep = cv.verify_claims(CLAIM, RAG, "Who is the PM of India?", nli_alignment_score=0.9)
    assert verdicts(rep) == ["SUPPORTED"]
    assert not rep.hallucination_detected
    assert rep.verification_method == "NLI"
    assert rep.claim_verdicts[0].source_url == "https://example.org/india"


def test_contradicted_claim_is_flagged(fake_nli):
    fake_nli(lambda p, h: (0.02, 0.03, 0.95))
    rep = cv.verify_claims("Rahul Gandhi is the Prime Minister of India.", RAG,
                           "Who is the PM of India?", nli_alignment_score=0.4)
    assert verdicts(rep) == ["CONTRADICTED"]
    assert rep.hallucination_detected
    assert rep.hallucination_score >= cv.HALLUCINATION_THRESHOLD


def test_neutral_claim_is_unverifiable_never_supported(fake_nli):
    fake_nli(lambda p, h: (0.2, 0.7, 0.1))
    rep = cv.verify_claims("The Prime Minister of India enjoys playing the violin.", RAG,
                           "Who is the PM of India?", nli_alignment_score=0.8)
    assert verdicts(rep) == ["UNVERIFIABLE"]
    assert "could not be verified" in rep.summary


def test_per_claim_verdicts_follow_the_nli_probabilities(fake_nli):
    def probs(premise, hypothesis):
        if "capital" in hypothesis:
            return (0.9, 0.05, 0.05)
        return (0.05, 0.05, 0.9)
    fake_nli(probs)
    text = ("The capital of India is New Delhi city. "
            "The capital of India is located in Mumbai city.")
    rep = cv.verify_claims(text, RAG, "Tell me about India", nli_alignment_score=0.8)
    assert len(rep.claim_verdicts) == 2
    assert set(verdicts(rep)) <= {"SUPPORTED", "CONTRADICTED"}


def test_honest_uncertainty_without_evidence_is_not_hallucination(fake_nli):
    rep = cv.verify_claims("I don't know who that is.", "No relevant context found.", "Who is Zorblax?")
    assert verdicts(rep) == ["HONEST_UNCERTAINTY"]
    assert not rep.hallucination_detected and rep.hallucination_score == 0.0


def test_uncertainty_with_good_evidence_is_contradicted(fake_nli):
    rep = cv.verify_claims("I don't know who the Prime Minister of India is.", RAG,
                           "Who is the Prime Minister of India?", nli_alignment_score=0.5)
    assert verdicts(rep) == ["CONTRADICTED"]
    assert rep.hallucination_detected


def test_code_only_output_yields_no_claims(fake_nli):
    assert cv._extract_claims("```python\ndef f():\n    return 1\n```", "q") == []


def test_short_and_meta_sentences_are_not_claims():
    out = cv._extract_claims("Sure, here is the answer. Yes. Paris is the capital city of France.", "q")
    assert out == ["Paris is the capital city of France."]


def test_validate_claims_drops_claims_not_grounded_in_llm_output():
    llm = "Paris is the capital of France."
    kept = cv._validate_claims(["Paris is the capital of France.", "Berlin hosted the 1936 Olympics."], llm)
    assert kept == ["Paris is the capital of France."]


def test_empty_output_has_no_claims_and_zero_score(fake_nli):
    rep = cv.verify_claims("", RAG, "q", nli_alignment_score=1.0)
    assert rep.claim_verdicts == [] and not rep.hallucination_detected


# ── scoring ────────────────────────────────────────────────────────────

def mk(verdict, probs=None, conf=0.9):
    return cv.ClaimVerdict(claim="c", verdict=verdict, evidence="", confidence=conf,
                           nli_probabilities=probs or {})


def test_score_ordering():
    clean = cv._compute_hallucination_score([mk("SUPPORTED", {"entailment": 1, "neutral": 0, "contradiction": 0})], 1.0)
    bad = cv._compute_hallucination_score([mk("CONTRADICTED", {"entailment": 0, "neutral": 0, "contradiction": 1})], 0.0)
    assert clean < cv.HALLUCINATION_THRESHOLD < bad


def test_score_without_probabilities_uses_verdict_weights():
    assert cv._compute_hallucination_score([mk("CONTRADICTED")], 1.0) > \
        cv._compute_hallucination_score([mk("UNVERIFIABLE")], 1.0) > \
        cv._compute_hallucination_score([mk("SUPPORTED")], 1.0)


def test_score_is_clamped():
    s = cv._compute_hallucination_score([mk("CONTRADICTED")] * 3, -5.0)
    assert 0.0 <= s <= 1.0


# ── EGV routing ────────────────────────────────────────────────────────

def test_unverifiable_code_verdict_is_not_reported_as_support(monkeypatch, fake_nli):
    import nodes.code_claim_verifier as ccv
    monkeypatch.setattr(cv, "ENABLE_EGV", True)
    monkeypatch.setattr(ccv, "verify_code_claim",
                        lambda claim, code: {"verdict": "UNVERIFIABLE", "failed_tests": [],
                                             "reason": "test generation failed: bad json"})
    monkeypatch.setattr("nodes.claim_classifier.classify_claim", lambda c: "code")
    out = cv._classify_and_verify_claims(["The function add returns the sum of a and b."],
                                         "def add(a, b):\n    return a + b", "", "q")
    assert [v.verdict for v in out] == ["UNVERIFIABLE"]
    assert "test generation failed" in out[0].evidence
    assert out[0].verification_method == "EGV_CODE"


def test_code_verifier_crash_is_unverifiable(monkeypatch, fake_nli):
    import nodes.code_claim_verifier as ccv
    monkeypatch.setattr(cv, "ENABLE_EGV", True)

    def boom(claim, code):
        raise RuntimeError("kaboom")
    monkeypatch.setattr(ccv, "verify_code_claim", boom)
    monkeypatch.setattr("nodes.claim_classifier.classify_claim", lambda c: "code")
    out = cv._classify_and_verify_claims(["The function add returns the sum of a and b."], "def add(): pass", "", "q")
    assert out[0].verdict == "UNVERIFIABLE"


def test_contradicted_code_verdict_is_passed_through(monkeypatch, fake_nli):
    import nodes.code_claim_verifier as ccv
    monkeypatch.setattr(cv, "ENABLE_EGV", True)
    monkeypatch.setattr(ccv, "verify_code_claim",
                        lambda c, code: {"verdict": "CONTRADICTED",
                                         "failed_tests": [{"description": "d", "input": "1", "expected": "2", "actual": "3"}]})
    monkeypatch.setattr("nodes.claim_classifier.classify_claim", lambda c: "code")
    out = cv._classify_and_verify_claims(["The function add returns the sum of a and b."], "def add(): pass", "", "q")
    assert out[0].verdict == "CONTRADICTED" and "expected=2" in out[0].evidence


# ── no-NLI fallback ────────────────────────────────────────────────────

def test_keyword_fallback_without_evidence_is_unverifiable(monkeypatch):
    monkeypatch.setattr(cv, "_nli_loaded", False)
    monkeypatch.setattr(cv, "USE_NLI_MODEL", False)
    rep = cv.verify_claims(CLAIM, "", "q", nli_alignment_score=0.5)
    assert verdicts(rep) == ["UNVERIFIABLE"]
    assert rep.verification_method == "keyword"
