from uuid import uuid4

from app.services.provider_quota import mark_provider_cooldown, reserve_provider_request


def test_provider_reservations_share_a_global_spacing_queue():
    provider = f"spacing-test-{uuid4().hex}"
    first = reserve_provider_request(
        "test/first", provider=provider, limit=10, min_interval_seconds=0.25,
        max_queue_delay_seconds=1,
    )
    second = reserve_provider_request(
        "test/second", provider=provider, limit=10, min_interval_seconds=0.25,
        max_queue_delay_seconds=1,
    )
    assert first["allowed"] is True
    assert first["wait_seconds"] == 0
    assert second["allowed"] is True
    assert second["wait_seconds"] >= 0.2
    assert second["scheduled_at"] > first["scheduled_at"]


def test_provider_queue_backpressure_blocks_instead_of_building_unbounded_queue():
    provider = f"backpressure-test-{uuid4().hex}"
    reserve_provider_request(
        "test/first", provider=provider, limit=10, min_interval_seconds=2,
        max_queue_delay_seconds=0,
    )
    blocked = reserve_provider_request(
        "test/second", provider=provider, limit=10, min_interval_seconds=2,
        max_queue_delay_seconds=0.1,
    )
    assert blocked["allowed"] is False
    assert blocked["reason"] == "provider_queue_backpressure"


def test_provider_cooldown_blocks_all_new_reservations():
    provider = f"cooldown-test-{uuid4().hex}"
    mark_provider_cooldown(provider, seconds=30, reason="rate_limit_throttled")
    blocked = reserve_provider_request("test/blocked", provider=provider, limit=10)
    assert blocked["allowed"] is False
    assert blocked["reason"] == "provider_cooldown"
    assert blocked["cooldown_reason"] == "rate_limit_throttled"
    assert blocked["retry_after_seconds"] > 0
