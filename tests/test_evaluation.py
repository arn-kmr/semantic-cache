import numpy as np
import pytest

from evaluation.datasets import Pair, load_hard_pairs, split_without_overlap
from evaluation.scoring import Score, choose_threshold, confidence_interval, score_at

SIMILARITY = np.array([0.99, 0.95, 0.91, 0.85])
SAME = np.array([True, False, True, True])


def test_score_counts_right_and_wrong_hits():
    score = score_at(SIMILARITY, SAME, 0.90)

    assert (score.hits, score.wrong_hits) == (3, 1)
    assert score.precision == pytest.approx(2 / 3)
    assert score.recall == pytest.approx(2 / 3)
    assert score.false_hit_rate == pytest.approx(1 / 3)


def test_no_hits_means_no_wrong_answers():
    score = score_at(SIMILARITY, SAME, 1.0)
    assert (score.hits, score.precision, score.recall) == (0, 1.0, 0)


def fake_score(threshold, precision, hits=100):
    return Score(threshold, hits, 0, precision, 0.5, 1 - precision)


def test_choose_takes_the_lowest_threshold_that_keeps_the_target():
    scores = [fake_score(0.8, 0.7), fake_score(0.9, 0.91), fake_score(0.95, 0.95)]
    assert choose_threshold(scores, 0.90).threshold == 0.9


def test_choose_ignores_a_lucky_value_below_a_bad_one():
    scores = [fake_score(0.8, 0.92), fake_score(0.9, 0.6), fake_score(0.95, 0.95)]
    assert choose_threshold(scores, 0.90).threshold == 0.95


def test_choose_ignores_thresholds_with_few_hits():
    assert choose_threshold([fake_score(0.99, 1.0, hits=3)], 0.90) is None


def test_a_noisy_top_threshold_does_not_stop_the_search():
    """A bug we had: 58 hits with bad luck at the top hid every good threshold below."""
    scores = [fake_score(0.98, 0.91), fake_score(0.995, 0.86, hits=58)]
    assert choose_threshold(scores, 0.90).threshold == 0.98


def test_confidence_interval_is_wider_with_less_data():
    small = confidence_interval(9, 10)
    large = confidence_interval(900, 1000)
    assert small[0] < large[0] < 0.9 < large[1] < small[1]


def test_split_shares_no_question():
    pairs = [Pair(f"q{i % 40}", f"q{(i * 7 + 1) % 40}", True) for i in range(200)]
    tune, test = split_without_overlap(pairs, 5, 100)

    def questions(group):
        return {q for p in group for q in (p.a, p.b)}

    assert test
    assert not questions(tune) & questions(test)


def test_hard_pairs_are_balanced():
    pairs = load_hard_pairs()
    assert len(pairs) == 40
    assert sum(p.same for p in pairs) == 20
