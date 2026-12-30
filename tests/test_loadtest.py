from collections import Counter

from evaluation.datasets import Pair
from loadtest.traffic import Judge, Request, build_trace, describe, group_by_meaning

PAIRS = [
    Pair("Reset password?", "Forgot password?", True),
    Pair("Forgot password?", "Lost my password", True),
    Pair("Reset password?", "Change password?", False),
]


def test_questions_are_grouped_across_several_pairs():
    groups = {frozenset(group) for group in group_by_meaning(PAIRS)}
    assert groups == {
        frozenset({"Reset password?", "Forgot password?", "Lost my password"}),
        frozenset({"Change password?"}),
    }


def test_trace_is_repeatable_and_popular_questions_dominate():
    groups = [[f"q{i}"] for i in range(100)]
    trace = build_trace(groups, 5_000, exponent=1.0)

    assert trace == build_trace(groups, 5_000, exponent=1.0)
    counts = [n for _, n in Counter(r.intent for r in trace).most_common()]
    # In theory rank 1 gets 1 / (1 + 1/2 + ... + 1/100) = 19% of the traffic.
    assert 0.16 < counts[0] / 5_000 < 0.22
    assert describe(trace)["best_possible_hit_rate"] == 1 - len(counts) / 5_000


def test_judge_finds_wrong_answers():
    judge = Judge([["reset password?", "forgot password?"], ["change password?"]])
    asked = Request("reset password?", 0)
    assert judge.is_right(asked, "Mock answer to: forgot  password?")
    assert not judge.is_right(asked, "Mock answer to: change password?")
