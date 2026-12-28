def test_health_is_ok_when_redis_is_up(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "api": "up", "redis": "up"}


def test_health_is_degraded_when_redis_is_down(client, fake_redis):
    fake_redis.is_up = False

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "degraded", "api": "up", "redis": "down"}
