"""Turn token counts into dollars."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Price:
    """US dollars per one million tokens."""

    input: float
    output: float


# Haiku 5.5 price for prompts up to 100,000 tokens, checked on 2026-12-28.
# Longer prompts cost more, but our API limits prompts far below that.
# Source: https://platform.claude.com/docs/en/about-claude/pricing
HAIKU_5_5 = Price(input=0.10, output=0.50)

PRICES = {
    "claude-haiku-5-5": HAIKU_5_5,
    # The mock costs nothing. We price it like Haiku to simulate savings.
    "mock": HAIKU_5_5,
}


def calculate_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    price = PRICES[model]
    return (input_tokens * price.input + output_tokens * price.output) / 1_000_000
