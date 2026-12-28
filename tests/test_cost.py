import pytest

from app.metrics.cost import calculate_cost


def test_cost_of_a_typical_call():
    # 200 x $0.10 + 500 x $0.50, per million tokens
    assert calculate_cost("claude-haiku-5-5", 200, 500) == pytest.approx(0.00027)


def test_output_tokens_cost_more_than_input_tokens():
    only_input = calculate_cost("claude-haiku-5-5", 1000, 0)
    only_output = calculate_cost("claude-haiku-5-5", 0, 1000)
    assert only_output == pytest.approx(5 * only_input)


def test_unknown_model_is_an_error_not_a_free_call():
    with pytest.raises(KeyError):
        calculate_cost("unknown-model", 1, 1)
