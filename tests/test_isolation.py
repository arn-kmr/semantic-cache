"""Tenants, invalidation and the cache policy, through the public API."""

import pytest
from pydantic import SecretStr

from app import main
from app.main import app, get_provider
from tests.fakes import CountingProvider

ACME, GLOBEX = {"X-API-Key": "acme-key"}, {"X-API-Key": "globex-key"}


@pytest.fixture
def llm():
    provider = CountingProvider()
    app.dependency_overrides[get_provider] = lambda: provider
    return provider


@pytest.fixture
def two_tenants(monkeypatch):
    keys = {"acme": SecretStr("acme-key"), "globex": SecretStr("globex-key")}
    monkeypatch.setattr(main.settings, "api_keys", keys)


def ask(client, prompt="What is the refund policy?", headers=None, **extra):
    response = client.post(
        "/v1/chat", json={"prompt": prompt, **extra}, headers=headers
    )
    assert response.status_code == 200
    return response.json()


def test_tenants_do_not_share_answers(client, llm, two_tenants):
    acme = ask(client, headers=ACME)
    globex = ask(client, headers=GLOBEX)

    assert globex["cache_status"] == "miss"
    assert globex["answer"] != acme["answer"]
    assert ask(client, headers=ACME)["answer"] == acme["answer"]


@pytest.mark.parametrize("headers", [{}, {"X-API-Key": "wrong"}, {"X-API-Key": ""}])
def test_wrong_key_is_refused_everywhere(client, llm, two_tenants, headers):
    texts = {"first": "a", "second": "b"}
    assert (
        client.post("/v1/chat", json={"prompt": "hi"}, headers=headers).status_code
        == 401
    )
    assert client.post("/v1/similarity", json=texts, headers=headers).status_code == 401
    assert client.delete("/v1/cache", headers=headers).status_code == 401
    assert llm.calls == 0


def test_tenant_in_the_body_is_ignored(client, llm, two_tenants):
    ask(client, headers=ACME)
    assert ask(client, headers=GLOBEX, tenant="acme")["cache_status"] == "miss"


def test_invalidating_one_topic_keeps_the_others(client, llm):
    ask(client, topic="refunds")
    ask(client, topic="shipping")

    assert client.delete("/v1/cache", params={"topic": "refunds"}).status_code == 200

    assert ask(client, topic="refunds")["cache_status"] == "miss"
    assert ask(client, topic="shipping")["cache_status"] == "exact_hit"


def test_invalidating_everything_only_affects_one_tenant(client, llm, two_tenants):
    for headers in (ACME, GLOBEX):
        ask(client, headers=headers)
        ask(client, headers=headers, topic="refunds")

    client.delete("/v1/cache", headers=ACME)

    assert ask(client, headers=ACME)["cache_status"] == "miss"
    assert ask(client, headers=ACME, topic="refunds")["cache_status"] == "miss"
    assert ask(client, headers=GLOBEX)["cache_status"] == "exact_hit"
    assert ask(client, headers=GLOBEX, topic="refunds")["cache_status"] == "exact_hit"


def test_failed_invalidation_is_reported(client, llm, fake_redis):
    fake_redis.is_up = False
    assert client.delete("/v1/cache").status_code == 503


def test_answer_that_was_on_its_way_during_invalidation_is_not_reused(
    client, llm, fake_redis
):
    """The LLM started with the old facts, so its answer is already outdated."""
    original = llm.complete

    async def slow_complete(prompt, system=None):
        client_sees_new_policy = main.Generations(fake_redis)
        await client_sees_new_policy.invalidate("default", None)
        return await original(prompt, system)

    llm.complete = slow_complete
    ask(client)
    llm.complete = original

    assert ask(client)["cache_status"] == "miss"


def test_bypassed_question_is_neither_read_nor_saved(client, llm, fake_redis):
    for _ in range(2):
        data = ask(client, "What is my account balance?")
        assert (data["cache_status"], data["bypass_reason"]) == ("bypass", "personal")
        assert data["cost_usd"] > 0

    assert llm.calls == 2
    assert fake_redis.calls == []


def test_client_can_switch_the_cache_off(client, llm):
    ask(client)
    data = ask(client, use_cache=False)
    assert (data["cache_status"], data["bypass_reason"]) == ("bypass", "client")


def test_bad_topic_is_refused(client, llm):
    body = {"prompt": "hi", "topic": "Not Valid!"}
    assert client.post("/v1/chat", json=body).status_code == 422
