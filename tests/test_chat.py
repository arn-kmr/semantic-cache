import pytest

from app.main import app, get_provider
from app.providers.base import ProviderError


def test_chat_reports_answer_tokens_cost_and_latency(client):
    response = client.post("/v1/chat", json={"prompt": "What is Redis?"})

    assert response.status_code == 200
    data = response.json()
    assert data["answer"] == "Mock answer to: What is Redis?"
    assert data["provider"] == "mock"
    assert data["usage"] == {"input_tokens": 3, "output_tokens": 7}
    assert data["cost_usd"] == pytest.approx((3 * 0.10 + 7 * 0.50) / 1_000_000)
    assert data["latency_ms"] >= 0


@pytest.mark.parametrize("body", [{}, {"prompt": ""}, {"prompt": "x" * 8_001}])
def test_bad_requests_are_rejected_before_calling_the_llm(client, body):
    class MustNotBeCalled:
        name = "guard"
        model = "mock"

        async def complete(self, prompt, system=None):
            raise AssertionError("the LLM was called")

    app.dependency_overrides[get_provider] = lambda: MustNotBeCalled()

    assert client.post("/v1/chat", json=body).status_code == 422


def test_provider_failure_becomes_a_clean_http_error(client):
    class BrokenProvider:
        name = "broken"
        model = "mock"

        async def complete(self, prompt, system=None):
            raise ProviderError("The LLM took too long to answer", 504)

    app.dependency_overrides[get_provider] = lambda: BrokenProvider()

    response = client.post("/v1/chat", json={"prompt": "hi"})

    assert response.status_code == 504
    assert response.json() == {"detail": "The LLM took too long to answer"}
