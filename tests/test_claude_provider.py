"""Run the real Anthropic SDK against a fake network: no key, no cost."""

import asyncio
import json

import anthropic
import httpx2
import pytest

from app.providers.base import ProviderError
from app.providers.claude import ClaudeProvider


def ask(handler, system=None):
    """Make one call. `handler` plays the role of Anthropic's server."""

    async def run():
        client = anthropic.AsyncAnthropic(
            api_key="test-key",
            max_retries=0,
            http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler)),
        )
        provider = ClaudeProvider(client, "claude-haiku-5-5", max_tokens=4096)
        try:
            return await provider.complete("What is Redis?", system)
        finally:
            await provider.aclose()

    return asyncio.run(run())


def reply(content, stop_reason="end_turn"):
    return httpx2.Response(
        200,
        json={
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "claude-haiku-5-5",
            "content": content,
            "stop_reason": stop_reason,
            "stop_sequence": None,
            "usage": {"input_tokens": 12, "output_tokens": 34},
        },
    )


TEXT = {"type": "text", "text": "A data store."}


def test_thinking_block_is_not_mistaken_for_the_answer():
    thinking = {"type": "thinking", "thinking": "", "signature": "abc"}

    result = ask(lambda request: reply([thinking, TEXT]))

    assert result.text == "A data store."
    assert (result.input_tokens, result.output_tokens) == (12, 34)


def test_request_contains_what_we_expect():
    sent = {}

    def handler(request):
        sent.update(json.loads(request.content))
        return reply([TEXT])

    ask(handler)
    assert sent["model"] == "claude-haiku-5-5"
    assert sent["messages"] == [{"role": "user", "content": "What is Redis?"}]
    assert "system" not in sent

    ask(handler, system="Be brief")
    assert sent["system"] == "Be brief"


def test_refusal_is_reported():
    result = ask(lambda request: reply([], stop_reason="refusal"))
    assert (result.text, result.stop_reason) == ("", "refusal")


@pytest.mark.parametrize(
    ("llm_status", "our_status"),
    [(401, 502), (429, 503), (500, 502)],
)
def test_http_errors_are_translated(llm_status, our_status):
    error = {
        "type": "error",
        "error": {"type": "some_error", "message": "secret detail"},
    }

    with pytest.raises(ProviderError) as caught:
        ask(lambda request: httpx2.Response(llm_status, json=error))

    assert caught.value.status_code == our_status
    assert "secret detail" not in str(caught.value)


def test_timeout_is_translated():
    def handler(request):
        raise httpx2.ReadTimeout("too slow")

    with pytest.raises(ProviderError) as caught:
        ask(handler)

    assert caught.value.status_code == 504
