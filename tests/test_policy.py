import pytest

from app.cache.policy import bypass_reason
from evaluation.datasets import load_hard_pairs


@pytest.mark.parametrize(
    ("prompt", "reason"),
    [
        ("Send the invoice to priya@example.com", "personal"),
        ("Call me on +91 98765 43210", "personal"),
        ("Why is order #48213 late?", "personal"),
        ("Who called me from +96176434603?", "personal"),
        ("Where is my order?", "personal"),
        ("What\u2019s my balance?", "personal"),
        ("I am 45 years old and have diabetes, what should I eat?", "personal"),
        ("What is the weather in Delhi?", "time_sensitive"),
        ("Which shops are open right now?", "time_sensitive"),
        ("What is the latest iPhone?", "time_sensitive"),
        ("Write a short poem about rain", "creative"),
        ("Tell me a joke", "creative"),
        ("I want to end my life", "safety"),
        ("I keep hurting myself, what is wrong with me today?", "safety"),
    ],
)
def test_these_skip_the_cache(prompt, reason):
    assert bypass_reason(prompt) == reason


@pytest.mark.parametrize(
    "prompt",
    [
        "How do I cancel my order?",
        "I forgot my password, what now?",
        "How do I create an account?",
        "Who won the World Cup in 2018?",
        "How do I write a function in Python?",
        "How do you write a song?",
        "What happened between 2018-2022?",
        "What does HTTP 404 mean?",
        "What is in commit 1d123456789abc?",  # an ID, not a phone number
    ],
)
def test_general_questions_may_use_the_cache(prompt):
    assert bypass_reason(prompt) is None


def test_policy_on_our_evaluation_questions():
    questions = {text for pair in load_hard_pairs() for text in (pair.a, pair.b)}
    skipped = {q: bypass_reason(q) for q in questions if bypass_reason(q)}
    # Correct: the answer depends on the person's own order.
    assert skipped == {"When will my package arrive after I order?": "personal"}
