import json

import pytest
from prometheus_client import REGISTRY

from app.main import app, get_provider
from app.providers.base import ProviderError
from monitoring import build_dashboard
from tests.fakes import CountingProvider


def value(name, **labels):
    return REGISTRY.get_sample_value(name, labels) or 0


@pytest.fixture
def llm():
    provider = CountingProvider()
    app.dependency_overrides[get_provider] = lambda: provider
    return provider


def ask(client, prompt="What is Redis?"):
    return client.post("/v1/chat", json={"prompt": prompt})


def test_hits_misses_cost_and_savings_are_counted(client, llm):
    # The counters live as long as the process, so compare before and after.
    def read():
        return (
            value("chat_requests_total", status="miss"),
            value("chat_requests_total", status="exact_hit"),
            value("chat_latency_seconds_count", status="exact_hit"),
            value("llm_cost_usd_total"),
            value("cache_saved_usd_total"),
            value("llm_tokens_total", type="output"),
        )

    before = read()
    ask(client)
    ask(client)
    ask(client)
    change = [after - old for after, old in zip(read(), before, strict=True)]

    assert change == pytest.approx([1, 2, 2, 0.00027, 0.00054, 500])


def test_skipped_questions_and_errors_are_counted(client, llm):
    skipped = value("cache_bypasses_total", reason="personal")
    errors = value("chat_requests_total", status="error")

    ask(client, "Where is my order?")

    async def fail(prompt, system=None):
        raise ProviderError("down")

    llm.complete = fail
    assert ask(client, "What is Docker?").status_code == 502

    assert value("cache_bypasses_total", reason="personal") == skipped + 1
    assert value("chat_requests_total", status="error") == errors + 1


def test_metrics_page_has_zero_values_and_no_private_text(client, llm):
    ask(client, "What is a very secret project name?")
    page = client.get("/metrics").text

    assert (
        'chat_requests_total{status="unavailable"}' in page
    )  # visible before it happens
    assert "redis_paused 0.0" in page
    assert "secret" not in page


def test_redis_pause_is_visible(client, llm, fake_redis):
    fake_redis.is_up = False
    for i in range(3):
        ask(client, f"question {i}")
    assert "redis_paused 1.0" in client.get("/metrics").text


def test_dashboard_file_is_up_to_date(tmp_path, monkeypatch):
    """Fails if somebody edits build_dashboard.py and forgets to run it."""
    saved = json.loads(build_dashboard.FILE.read_text(encoding="utf-8"))
    monkeypatch.setattr(build_dashboard, "FILE", tmp_path / "new.json")
    build_dashboard.main()
    assert json.loads((tmp_path / "new.json").read_text(encoding="utf-8")) == saved
