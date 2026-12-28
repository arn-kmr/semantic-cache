import pytest

from app.cache.exact import make_key, normalize
from app.main import app, get_provider
from tests.fakes import CountingProvider


@pytest.fixture
def llm():
    provider = CountingProvider()
    app.dependency_overrides[get_provider] = lambda: provider
    return provider


def ask(client, prompt="What is Redis?", **extra):
    response = client.post("/v1/chat", json={"prompt": prompt, **extra})
    assert response.status_code == 200
    return response.json()


def test_second_identical_question_skips_the_llm(client, llm):
    first = ask(client)
    second = ask(client)

    assert llm.calls == 1
    assert (first["cache_status"], second["cache_status"]) == ("miss", "exact_hit")
    assert second["answer"] == first["answer"]


def test_a_hit_costs_nothing_and_reports_the_saving(client, llm):
    first = ask(client)
    second = ask(client)

    assert first["cost_usd"] == pytest.approx(0.00027)
    assert first["saved_usd"] == 0
    assert second["cost_usd"] == 0
    assert second["saved_usd"] == pytest.approx(0.00027)
    assert second["usage"] == {"input_tokens": 0, "output_tokens": 0}


def test_extra_spaces_still_hit(client, llm):
    ask(client, "What is Redis?")
    assert ask(client, "  What   is Redis? ")["cache_status"] == "exact_hit"


def test_different_words_miss(client, llm):
    """The weakness of an exact cache, and the reason we build the semantic one."""
    ask(client, "How do I reset my password?")
    assert ask(client, "I forgot my password, what now?")["cache_status"] == "miss"


def test_system_prompt_is_part_of_the_key(client, llm):
    ask(client, system="Answer in English")
    assert ask(client, system="Answer in Hindi")["cache_status"] == "miss"
    assert llm.calls == 2


@pytest.mark.parametrize("stop_reason", ["max_tokens", "refusal"])
def test_incomplete_answers_are_not_cached(client, llm, fake_redis, stop_reason):
    llm.stop_reason = stop_reason

    ask(client)

    assert ask(client)["cache_status"] == "miss"
    assert fake_redis.data == {}


def test_every_entry_expires(client, llm, fake_redis):
    ask(client)
    assert list(fake_redis.ttls.values()) == [3600]


def test_redis_outage_still_gives_an_answer(client, llm, fake_redis):
    fake_redis.is_up = False

    assert ask(client)["cache_status"] == "unavailable"
    # One failed read and no write, so the user waits for one timeout and not two.
    assert fake_redis.calls == ["get"]


def test_damaged_entry_is_replaced(client, llm, fake_redis):
    ask(client)
    key = next(iter(fake_redis.data))
    fake_redis.data[key] = "not json"

    assert ask(client)["cache_status"] == "miss"
    assert ask(client)["cache_status"] == "exact_hit"


def test_key_depends_on_model_and_separates_its_parts():
    assert make_key("hi", "model-a", None) != make_key("hi", "model-b", None)
    assert make_key("c", "m", "ab") != make_key("bc", "m", "a")


def test_normalize_keeps_what_can_change_the_meaning():
    assert normalize("Tell me about the US") != normalize("Tell me about the us")
    code = "Explain:\nif x:\n    a()\nb()"
    assert normalize(code) == code


def test_normalize_unifies_unicode_forms():
    assert normalize("caf\u00e9") == normalize("cafe\u0301")
