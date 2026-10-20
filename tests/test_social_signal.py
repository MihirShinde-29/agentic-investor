"""Grok + Google Trends composite (features-v1 arm I).

Mocks the xAI HTTP call and the pytrends layer so no live traffic
fires. Covers:
  - divergence tagger: all four quadrants + neutral fallback
  - composite merges Grok + Trends per ticker
  - block empty when both flags off / no universe
  - block renders when only Grok is on
  - block renders when only Trends is on
  - cache round-trip (second call doesn't re-hit either axis)
  - no-xAI-key path returns None safely
  - pytrends throttle / exception is swallowed (empty block if that's
    the only axis the flag turned on)
"""

from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

from agentic_investor.orchestrator import social_signal as mod
from agentic_investor.orchestrator.social_signal import (
    SocialBatch,
    TickerSentiment,
)


@pytest.fixture(autouse=True)
def _isolate_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(mod, "CACHE_DIR", tmp_path / "social")


_NOW = datetime(2026, 10, 19, 14, 30, tzinfo=UTC)


# --- divergence tagger ---------------------------------------------------

@pytest.mark.parametrize("sent,delta,expected", [
    (0.8, 30.0, "ALIGNED_BULLISH"),
    (-0.6, 25.0, "ATTENTION_ON_BAD_NEWS"),
    (0.5, 5.0, "QUIET_POSITIVE"),
    (-0.4, -3.0, "ALIGNED_BEARISH"),
    (0.05, 40.0, "CURIOSITY_NO_OPINION"),
    (0.0, 0.0, "NEUTRAL"),
    (None, 20.0, "NEUTRAL"),
    (0.5, None, "NEUTRAL"),
])
def test_divergence_tagger(sent, delta, expected):
    assert mod._tag_divergence(sent, delta) == expected


# --- composite -----------------------------------------------------------

def test_compose_merges_both_axes():
    grok = SocialBatch(tickers=[
        TickerSentiment(ticker="NVDA", sentiment=0.6, confidence=0.8,
                        summary="bullish on earnings", citations=[]),
        TickerSentiment(ticker="AAPL", sentiment=-0.3, confidence=0.5,
                        summary="iPhone demand mixed", citations=[]),
    ])
    trends = {
        "NVDA": {"avg_7d": 72.0, "delta_24h_pct": 25.0},
        "AAPL": {"avg_7d": 55.0, "delta_24h_pct": -8.0},
        "GOOG": {"avg_7d": 40.0, "delta_24h_pct": 2.0},
    }
    out = mod._compose(grok, trends, ["NVDA", "AAPL", "GOOG"])
    by_t = {s.ticker: s for s in out}
    assert by_t["NVDA"].grok_sentiment == pytest.approx(0.6)
    assert by_t["NVDA"].trends_24h_delta_pct == pytest.approx(25.0)
    assert by_t["NVDA"].divergence_tag == "ALIGNED_BULLISH"
    assert by_t["AAPL"].divergence_tag == "ALIGNED_BEARISH"
    # GOOG has only trends, no Grok reading - still included.
    assert "GOOG" in by_t
    assert by_t["GOOG"].grok_sentiment is None


def test_compose_drops_tickers_with_no_signal():
    out = mod._compose(SocialBatch(tickers=[]), {}, ["NVDA", "AAPL"])
    assert out == []


# --- Grok fetch ----------------------------------------------------------

def test_grok_returns_none_without_key(monkeypatch):
    monkeypatch.setattr(mod, "get_settings",
                        lambda: SimpleNamespace(xai_api_key=None))
    monkeypatch.delenv("XAI_API_KEY", raising=False)
    assert mod._call_grok(["NVDA"], None) is None


def test_grok_parses_structured_response(monkeypatch):
    monkeypatch.setattr(mod, "get_settings",
                        lambda: SimpleNamespace(xai_api_key="xai-key"))

    class _FakeResp:
        status_code = 200
        def raise_for_status(self): return None
        def json(self):
            # Responses API shape: output is a list of items, we want
            # the message item's output_text content.
            return {
                "output": [
                    {"type": "reasoning", "content": []},
                    {"type": "message", "role": "assistant", "content": [
                        {"type": "output_text", "text":
                            '{"tickers": [{"ticker": "NVDA", "sentiment": 0.65, '
                            '"confidence": 0.72, "summary": "earnings tailwind", '
                            '"citations": ["https://x.com/post/1"]}]}'
                        },
                    ]},
                ],
                "usage": {"input_tokens": 120, "output_tokens": 40},
            }

    captured = {}

    def _fake_post(url, headers=None, json=None, timeout=None):
        captured["url"] = url
        captured["payload"] = json
        return _FakeResp()

    monkeypatch.setattr(mod.httpx, "post", _fake_post)
    out = mod._call_grok(["NVDA"], news_context="NVDA Q3 beat")
    assert out is not None
    assert out.tickers[0].ticker == "NVDA"
    assert out.tickers[0].sentiment == pytest.approx(0.65)
    # The request MUST hit the Responses endpoint and declare x_search
    # as a tool - live X reads are the whole reason this arm exists.
    assert captured["url"].endswith("/v1/responses")
    tools = captured["payload"]["tools"]
    xs = next((t for t in tools if t.get("type") == "x_search"), None)
    assert xs is not None
    # Cost caps on the tool: max_turns bounded (xAI bills per X item,
    # so each extra turn compounds) and a 24h date window so the tool
    # doesn't pull older posts the prompt would discard.
    assert xs["max_turns"] == 1
    assert xs["from_date"] and xs["to_date"]
    # Structured output goes under text.format with the json_schema name
    # the server will enforce.
    tf = captured["payload"]["text"]["format"]
    assert tf["type"] == "json_schema"
    assert tf["strict"] is True


def test_grok_swallows_http_error(monkeypatch):
    monkeypatch.setattr(mod, "get_settings",
                        lambda: SimpleNamespace(xai_api_key="xai-key"))

    def _boom(*a, **kw):
        raise mod.httpx.ConnectError("DNS fail")

    monkeypatch.setattr(mod.httpx, "post", _boom)
    assert mod._call_grok(["NVDA"], None) is None


# --- block renderer ------------------------------------------------------

def test_block_empty_when_both_flags_off(monkeypatch):
    monkeypatch.delenv("AGENTIC_SOCIAL_GROK_ENABLED", raising=False)
    monkeypatch.delenv("AGENTIC_SOCIAL_TRENDS_ENABLED", raising=False)
    assert mod.build_social_block(["NVDA"], now=_NOW) == ""


def test_block_empty_on_empty_universe(monkeypatch):
    monkeypatch.setenv("AGENTIC_SOCIAL_GROK_ENABLED", "1")
    assert mod.build_social_block([], now=_NOW) == ""


def test_block_renders_with_grok_only(monkeypatch):
    monkeypatch.setenv("AGENTIC_SOCIAL_GROK_ENABLED", "1")
    monkeypatch.delenv("AGENTIC_SOCIAL_TRENDS_ENABLED", raising=False)

    def _fake_grok(tickers, news_context, now=None):
        return SocialBatch(tickers=[
            TickerSentiment(ticker="NVDA", sentiment=0.7, confidence=0.9,
                            summary="X loves NVDA", citations=[]),
        ])

    monkeypatch.setattr(mod, "_call_grok", _fake_grok)
    monkeypatch.setattr(mod, "_trends_for",
                        lambda t: pytest.fail("trends should be off"))
    block = mod.build_social_block(["NVDA"], now=_NOW)
    assert "## 13. Retail-attention signal" in block
    assert "NVDA" in block
    assert "+0.70" in block


def test_block_renders_with_trends_only(monkeypatch):
    monkeypatch.delenv("AGENTIC_SOCIAL_GROK_ENABLED", raising=False)
    monkeypatch.setenv("AGENTIC_SOCIAL_TRENDS_ENABLED", "1")
    monkeypatch.setattr(
        mod, "_call_grok",
        lambda tickers, news_context: pytest.fail("grok should be off"),
    )
    monkeypatch.setattr(
        mod, "_trends_for",
        lambda t: {"avg_7d": 60.0, "delta_24h_pct": 22.0},
    )
    block = mod.build_social_block(["NVDA"], now=_NOW)
    assert "NVDA" in block
    assert "attn" in block


def test_block_cache_round_trip(monkeypatch):
    monkeypatch.setenv("AGENTIC_SOCIAL_GROK_ENABLED", "1")
    monkeypatch.setenv("AGENTIC_SOCIAL_TRENDS_ENABLED", "1")
    grok_calls = {"n": 0}

    def _fake_grok(tickers, news_context, now=None):
        grok_calls["n"] += 1
        return SocialBatch(tickers=[
            TickerSentiment(ticker="NVDA", sentiment=0.4, confidence=0.6,
                            summary="mixed", citations=[]),
        ])

    monkeypatch.setattr(mod, "_call_grok", _fake_grok)
    monkeypatch.setattr(
        mod, "_trends_for",
        lambda t: {"avg_7d": 70.0, "delta_24h_pct": 10.0},
    )
    b1 = mod.build_social_block(["NVDA"], now=_NOW)
    b2 = mod.build_social_block(["NVDA"], now=_NOW)
    assert b1 and b2
    # Second call must have hit the disk cache, not Grok.
    assert grok_calls["n"] == 1


def test_block_empty_when_pytrends_fails_and_grok_off(monkeypatch):
    monkeypatch.delenv("AGENTIC_SOCIAL_GROK_ENABLED", raising=False)
    monkeypatch.setenv("AGENTIC_SOCIAL_TRENDS_ENABLED", "1")
    monkeypatch.setattr(mod, "_trends_for", lambda t: None)
    assert mod.build_social_block(["NVDA"], now=_NOW) == ""


# --- daily spend cap ------------------------------------------------------

def test_cost_estimator_prefers_cost_in_usd_ticks():
    # Preferred source: Responses API-returned cost_in_usd_ticks,
    # scaled by 1e10 ticks per USD. 1e9 ticks = $0.10.
    assert mod._estimate_call_cost(
        {"cost_in_usd_ticks": 1_000_000_000},
    ) == pytest.approx(0.10, abs=1e-9)


def test_cost_estimator_falls_back_to_token_estimate_when_no_ticks():
    # Fallback when the field is absent (mock runs, rollback shim,
    # response-shape drift). Uses grok-4-fast token prices + the
    # worst-case flat search fee as a conservative bound.
    usage = {"input_tokens": 2000, "output_tokens": 500}
    cost = mod._estimate_call_cost(usage)
    expected = (2000 * 0.20 + 500 * 0.50) / 1_000_000 + 0.20
    assert cost == pytest.approx(expected, abs=1e-6)


def test_cost_estimator_accepts_legacy_token_field_names():
    # Rollback or mock paths may still emit prompt_tokens /
    # completion_tokens (the chat-completions names). Fallback math
    # must read both so a stale fixture doesn't zero the cost.
    usage = {"prompt_tokens": 1000, "completion_tokens": 200}
    cost = mod._estimate_call_cost(usage)
    expected = (1000 * 0.20 + 200 * 0.50) / 1_000_000 + 0.20
    assert cost == pytest.approx(expected, abs=1e-6)


def test_spend_ledger_round_trip(monkeypatch):
    mod._save_spend(_NOW, 0.42)
    assert mod._load_spend(_NOW) == pytest.approx(0.42)
    mod._save_spend(_NOW, 1.17)
    assert mod._load_spend(_NOW) == pytest.approx(1.17)


def test_call_grok_skips_when_cap_already_reached(monkeypatch):
    monkeypatch.setattr(mod, "get_settings",
                        lambda: SimpleNamespace(xai_api_key="xai-key"))
    monkeypatch.setenv("AGENTIC_SOCIAL_GROK_DAILY_CAP_USD", "2.0")
    # Pre-seed the day's ledger past the cap.
    mod._save_spend(_NOW, 2.5)

    def _should_not_fire(*a, **kw):
        pytest.fail("Grok call fired after cap was already breached")

    monkeypatch.setattr(mod.httpx, "post", _should_not_fire)
    out = mod._call_grok(["NVDA"], None, now=_NOW)
    assert out is None


def test_call_grok_accumulates_spend_after_successful_call(monkeypatch):
    monkeypatch.setattr(mod, "get_settings",
                        lambda: SimpleNamespace(xai_api_key="xai-key"))
    monkeypatch.setenv("AGENTIC_SOCIAL_GROK_DAILY_CAP_USD", "2.0")
    assert mod._load_spend(_NOW) == pytest.approx(0.0)

    class _R:
        status_code = 200
        def raise_for_status(self): return None
        def json(self):
            return {
                "output": [
                    {"type": "message", "content": [
                        {"type": "output_text",
                         "text": '{"tickers": []}'},
                    ]},
                ],
                # Preferred path: API returns authoritative cost in ticks
                # (1 USD = 1e10 ticks). 7.5e8 ticks -> $0.075 real spend.
                "usage": {
                    "input_tokens": 1000, "output_tokens": 200,
                    "cost_in_usd_ticks": 750_000_000,
                },
            }

    monkeypatch.setattr(mod.httpx, "post", lambda *a, **kw: _R())
    out = mod._call_grok(["NVDA"], None, now=_NOW)
    assert out is not None
    spend = mod._load_spend(_NOW)
    assert spend == pytest.approx(0.075, abs=1e-6)


def test_cap_zero_disables_check(monkeypatch):
    monkeypatch.setattr(mod, "get_settings",
                        lambda: SimpleNamespace(xai_api_key="xai-key"))
    monkeypatch.setenv("AGENTIC_SOCIAL_GROK_DAILY_CAP_USD", "0")
    mod._save_spend(_NOW, 999.0)
    assert mod._cap_reached(_NOW) is False
