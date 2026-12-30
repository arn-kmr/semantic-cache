import re
from typing import get_args

from app import main
from app.cache.policy import RULES
from app.main import DEMO_PAGE
from app.schemas import CacheStatus


def test_demo_page_is_served_at_the_root(client):
    response = client.get("/")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")


def test_demo_page_knows_every_status_and_reason():
    """Fails if somebody adds a status and forgets the page."""
    page = DEMO_PAGE.read_text(encoding="utf-8")
    for name in (*get_args(CacheStatus), *RULES, "client"):
        assert re.search(rf"^  {name}: ", page, re.MULTILINE), name


def test_demo_page_never_inserts_html():
    """An answer from an LLM must not be able to run code in the browser."""
    page = DEMO_PAGE.read_text(encoding="utf-8")
    assert ".innerHTML" not in page
    assert "insertAdjacentHTML" not in page


def test_metrics_can_be_switched_off(client, monkeypatch):
    monkeypatch.setattr(main.settings, "metrics_enabled", False)
    assert client.get("/metrics").status_code == 404
