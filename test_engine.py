"""
Tests for Sentinel's moderation decisions, with a fake scorer (no model needed).

Run:
    python -m pytest test_engine.py -q
"""

import pytest

import engine as engine_module
from engine import SentinelEngine
from policy import LABELS, resolve_policy

# Word -> label probabilities the fake scorer returns when the word is present
FAKE = {
    "idiot": {"toxic": 0.95, "insult": 0.9},
    "kill": {"toxic": 0.9, "threat": 0.8},
    "dumb": {"toxic": 0.6, "insult": 0.55},
    "slay": {"toxic": 0.6, "threat": 0.56},
}


def fake_scores(texts):
    out = []
    for t in texts:
        scores = {l: 0.01 for l in LABELS}
        for word, probs in FAKE.items():
            if word in t.lower():
                for l, p in probs.items():
                    scores[l] = max(scores[l], p)
        out.append(scores)
    return out


@pytest.fixture
def eng(monkeypatch):
    e = SentinelEngine.__new__(SentinelEngine)
    e.model, e.tokenizer, e.labels, e.engine_type = None, None, list(LABELS), "fake"
    monkeypatch.setattr(e, "_raw_probs", fake_scores)
    monkeypatch.setattr(engine_module.vector_store, "search", lambda text, k=3: [])
    return e


def policy(**overrides):
    p = resolve_policy()
    p["category_thresholds"] = {l: 0.5 for l in LABELS}
    p.update(overrides)
    return p


def test_clean_text_is_allowed(eng):
    r = eng.predict("Thanks for the help!", policy())
    assert r["recommended_action"] == "ALLOW" and not r["is_toxic"] and r["flagged_categories"] == []


def test_confident_insult_is_quarantined(eng):
    r = eng.predict("You idiot.", policy())
    assert r["recommended_action"] == "QUARANTINE" and "insult" in r["flagged_categories"]


def test_borderline_insult_goes_to_review(eng):
    r = eng.predict("That was dumb.", policy())
    assert r["recommended_action"] == "FLAG_FOR_REVIEW"


def test_threat_is_quarantined_even_when_moderate(eng):
    r = eng.predict("I will kill you", policy())
    assert r["recommended_action"] == "QUARANTINE" and "threat" in r["flagged_categories"]


def test_per_category_threshold_is_respected(eng):
    p = policy()
    p["category_thresholds"].update(toxic=0.99, insult=0.99)
    assert eng.predict("That was dumb.", p)["recommended_action"] == "ALLOW"


def test_allowlist_ignores_the_phrase_but_not_the_rest(eng):
    assert eng.predict("Kill the boss tonight!", policy(allowlist=["kill the boss"]))["recommended_action"] == "ALLOW"
    assert eng.predict("Homework time, you idiot.", policy(allowlist=["homework"]))["recommended_action"] == "QUARANTINE"


def test_low_confidence_threat_goes_to_review_not_quarantine(eng):
    r = eng.predict("We will slay the dragon", policy())
    assert r["recommended_action"] == "FLAG_FOR_REVIEW" and "threat" in r["flagged_categories"]


def test_allowlisted_phrase_cannot_hide_a_threat_at_a_person(eng):
    p = policy(allowlist=["kill the boss"])
    assert eng.predict("I will kill the boss of your family", p)["recommended_action"] == "QUARANTINE"
    assert eng.predict("Kill the boss in the final round", p)["recommended_action"] == "ALLOW"


def test_blocklist_matches_whole_words_only(eng):
    assert eng.predict("add me on snapchat", policy(blocklist=["snapchat"]))["recommended_action"] == "BLOCK"
    assert eng.predict("snapchatting is fun", policy(blocklist=["snapchat"]))["recommended_action"] == "ALLOW"


def test_explanation_points_at_the_word_that_drives_the_score(eng):
    tokens = eng.predict("You are an idiot", policy())["tokens"]
    top = max(tokens, key=lambda t: t["weight"])
    assert top["text"] == "idiot" and top["flagged"]
