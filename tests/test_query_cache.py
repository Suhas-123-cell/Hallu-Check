import time

import pytest

from nodes import query_cache as qc
from nodes.query_cache import QueryCache, _normalize


@pytest.fixture
def cache(tmp_path):
    return QueryCache(tmp_path / "cache.db")


def test_india_nepal_do_not_collide(cache):
    cache.store("Who is the prime minister of India?", "Narendra Modi", 0.0)
    assert cache.lookup("Who is the prime minister of Nepal?") is None
    assert cache.lookup("Who is the prime minister of India?")["final_answer"] == "Narendra Modi"


@pytest.mark.parametrize("a,b", [
    ("Who is the prime minister of India?", "Who is the prime minister of Nepal?"),
    ("What is the capital of Austria?", "What is the capital of Australia?"),
    ("Who won the 2018 world cup?", "Who won the 2022 world cup?"),
    ("capital of Niger", "capital of Nigeria"),
])
def test_pairs_the_old_fuzzy_cache_confused(cache, a, b):
    import difflib
    ratio = difflib.SequenceMatcher(None, _normalize(a), _normalize(b)).ratio()
    assert ratio >= 0.82  # the removed threshold would have returned a hit
    cache.store(a, "answer-a", 0.0)
    assert cache.lookup(b) is None
    assert cache.lookup(a)["final_answer"] == "answer-a"


@pytest.mark.parametrize("a,b", [
    ("Who is the capital of France?", "who is the capital of france"),
    ("  What IS the capital of France??? ", "what capital france"),
    ("Tell me, please: the capital of France", "capital france"),
])
def test_case_punctuation_and_stop_words_are_ignored(a, b):
    assert _normalize(a) == _normalize(b)


@pytest.mark.parametrize("a,b", [
    ("Population of India", "Population of China"),
    ("Capital of Georgia", "Capital of Gambia"),
    ("Who is the CEO of Apple?", "Who is the CEO of Apple Records?"),
])
def test_distinct_questions_have_distinct_keys(cache, a, b):
    cache.store(a, "answer-a", 0.0)
    assert cache.lookup(b) is None


def test_unicode_normalisation(cache):
    cache.store("Café opening hours", "9-5", 0.0)
    assert cache.lookup("Café opening hours")["final_answer"] == "9-5"


def test_hit_count_increments(cache):
    cache.store("capital of france", "Paris", 0.0)
    cache.lookup("capital of france")
    cache.lookup("Capital of France?")
    assert cache.stats()["total_hits"] == 2


def test_store_replaces_same_key(cache):
    cache.store("capital of france", "Lyon", 0.0)
    cache.store("Capital of France?", "Paris", 0.0)
    assert cache.stats()["total_entries"] == 1
    assert cache.lookup("capital of france")["final_answer"] == "Paris"


def test_expired_entries_are_ignored(cache, monkeypatch):
    cache.store("capital of france", "Paris", 0.0)
    real = time.time
    monkeypatch.setattr(qc.time, "time", lambda: real() + qc._CACHE_TTL_SECONDS + 10)
    assert cache.lookup("capital of france") is None


def test_empty_queries_and_answers_are_not_stored(cache):
    cache.store("???", "x", 0.0)
    cache.store("capital of france", "", 0.0)
    assert cache.stats()["total_entries"] == 0
    assert cache.lookup("   ") is None


def test_eviction_keeps_max_entries(cache, monkeypatch):
    monkeypatch.setattr(qc, "_MAX_ENTRIES", 3)
    for i in range(5):
        cache.store(f"question number {i}", f"a{i}", 0.0)
    assert cache.stats()["total_entries"] == 3
