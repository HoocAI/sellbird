"""Offline tests for OpenAI API budgeting, transport and usage settlement."""
import asyncio
import json

import httpx
import pytest
import pytest_asyncio

from sellbird.state import StateManager

from sellbird.brain import Brain
from sellbird.config import BrainConfig



@pytest_asyncio.fixture
async def state(tmp_path):
    manager = StateManager(str(tmp_path / "openai-test.db"))
    await manager.init_db()
    yield manager


MODEL = "gpt-6.1-sol"


def make_brain(state):
    brain = Brain(state, BrainConfig(provider="openai_api", model=MODEL))
    brain.openai_api_key = "sk-test-only-not-real"
    brain.openai_daily_cap_usd = 5.0
    return brain


def mock_client(monkeypatch, handler):
    real_client = httpx.AsyncClient
    calls = []

    def factory(*, timeout):
        def wrapped(request):
            calls.append(request)
            return handler(request)
        return real_client(transport=httpx.MockTransport(wrapped), timeout=timeout)

    monkeypatch.setattr(httpx, "AsyncClient", factory)
    return calls


async def reservation_rows(state):
    async with state._connect() as db:
        async with db.execute(
            "SELECT status, reserved_usd FROM openai_cost_reservations"
        ) as cursor:
            return await cursor.fetchall()


async def usage_rows(state):
    async with state._connect() as db:
        async with db.execute(
            "SELECT provider, model, input_tokens, output_tokens, "
            "cache_read_tokens, cache_creation_tokens, cost_usd "
            "FROM usage_events WHERE provider = 'openai_api'"
        ) as cursor:
            return await cursor.fetchall()


@pytest.mark.asyncio
async def test_success_records_usage_and_settles_reservation(state, monkeypatch):
    payload = {
        "usage": {
            "input_tokens": 1000,
            "output_tokens": 100,
            "input_tokens_details": {
                "cached_tokens": 100,
                "cache_write_tokens": 200,
                "cache_write_tokens_details": {
                    "ttl_30m_tokens": 200,
                    "ttl_12h_tokens": 0,
                },
            },
        },
        "output": [{"content": [{"type": "output_text", "text": "hello"}]}],
    }
    calls = mock_client(monkeypatch, lambda request: httpx.Response(200, json=payload))

    result = await make_brain(state).think("test prompt", agent="writer", task="draft")

    assert result == "hello"
    assert len(calls) == 1
    assert calls[0].url.path == "/v1/responses"
    assert calls[0].headers["authorization"] == "Bearer sk-test-only-not-real"
    body = json.loads(calls[0].content)
    assert body["model"] == MODEL
    assert body["store"] is False
    assert body["max_output_tokens"] == 8192

    rows = await usage_rows(state)
    assert len(rows) == 1
    assert rows[0][0:4] == ("openai_api", MODEL, 1000, 100)
    assert rows[0][4:6] == (100, 200)
    assert rows[0][6] == pytest.approx(0.00291)
    reservations = await reservation_rows(state)
    assert len(reservations) == 1
    assert reservations[0][0] == "settled"


@pytest.mark.asyncio
async def test_json_mode_is_sent_to_responses_api(state, monkeypatch):
    payload = {
        "usage": {
            "input_tokens": 10,
            "output_tokens": 5,
            "input_tokens_details": {
                "cached_tokens": 0,
                "cache_write_tokens": 0,
                "cache_write_tokens_details": {
                    "ttl_30m_tokens": 0,
                    "ttl_12h_tokens": 0,
                },
            },
        },
        "output": [{"content": [{"type": "output_text", "text": '{"ok":true}'}]}],
    }
    calls = mock_client(monkeypatch, lambda request: httpx.Response(200, json=payload))

    result = await make_brain(state).think_json("return JSON")

    assert json.loads(calls[0].content)["text"] == {
        "format": {"type": "json_object"}
    }
    assert result == {"ok": True}


@pytest.mark.asyncio
async def test_cap_exhaustion_blocks_http_request(state, monkeypatch):
    calls = mock_client(monkeypatch, lambda request: httpx.Response(200, json={}))
    brain = make_brain(state)
    brain.openai_daily_cap_usd = 0.50

    assert await brain.think("must not be sent") == ""
    assert calls == []
    assert await reservation_rows(state) == []


@pytest.mark.asyncio
async def test_network_uncertainty_retains_reservation_without_retry(state, monkeypatch):
    def fail(request):
        raise httpx.ConnectError("simulated connection failure", request=request)

    calls = mock_client(monkeypatch, fail)

    assert await make_brain(state).think("uncertain") == ""
    assert len(calls) == 1
    rows = await reservation_rows(state)
    assert len(rows) == 1 and rows[0][0] == "active"
    assert await usage_rows(state) == []


@pytest.mark.asyncio
async def test_malformed_usage_retains_reservation(state, monkeypatch):
    payload = {
        "usage": {"input_tokens": "unknown", "output_tokens": 1},
        "output": [],
    }
    calls = mock_client(monkeypatch, lambda request: httpx.Response(200, json=payload))

    assert await make_brain(state).think("bad usage") == ""
    assert len(calls) == 1
    rows = await reservation_rows(state)
    assert len(rows) == 1 and rows[0][0] == "active"
    assert await usage_rows(state) == []


@pytest.mark.asyncio
async def test_concurrent_reservations_cannot_exceed_cap(state):
    results = await asyncio.gather(
        state.reserve_openai_cost(0.75, 1.0),
        state.reserve_openai_cost(0.75, 1.0),
    )

    assert sum(result is not None for result in results) == 1
    rows = await reservation_rows(state)
    assert len(rows) == 1 and rows[0][0] == "active"
