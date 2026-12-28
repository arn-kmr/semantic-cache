"""Shared test setup. pytest loads this file before the tests."""

import os

# Set before importing the app, so your own .env can never cause a paid call in tests.
os.environ["LLM_PROVIDER"] = "mock"
os.environ["MOCK_LATENCY_SECONDS"] = "0"

import pytest
from fastapi.testclient import TestClient

from app.main import app, get_redis
from tests.fakes import FakeRedis


@pytest.fixture
def fake_redis():
    return FakeRedis()


@pytest.fixture
def client(fake_redis):
    app.dependency_overrides[get_redis] = lambda: fake_redis
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()
