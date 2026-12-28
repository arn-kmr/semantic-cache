"""These tests use a fake Redis, so they run without Docker."""

import pytest
from fastapi.testclient import TestClient
from redis.exceptions import ConnectionError as RedisConnectionError

from app.main import app, get_redis


class FakeRedis:
    def __init__(self, is_up: bool) -> None:
        self.is_up = is_up

    async def ping(self) -> bool:
        if not self.is_up:
            raise RedisConnectionError("Redis is down")
        return True


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


def test_health_is_ok_when_redis_is_up(client):
    app.dependency_overrides[get_redis] = lambda: FakeRedis(is_up=True)

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "api": "up", "redis": "up"}


def test_health_is_degraded_when_redis_is_down(client):
    app.dependency_overrides[get_redis] = lambda: FakeRedis(is_up=False)

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "degraded", "api": "up", "redis": "down"}
