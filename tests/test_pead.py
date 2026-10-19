"""PEAD signal + prompt block (features-v1 arm F).

Monkeypatches the Finnhub HTTP layer so no live calls fire. Covers:
  - positive + negative surprise rendering
  - events older than the 30d window are filtered out
  - a near-zero estimate -> surprise undefined -> no row
  - flag off / no key -> empty block
  - cache round-trip (second call does not re-fetch)
  - decay-factor linearity + boundary (day 30 -> 0.0)
  - clamp on huge surprises (prevents prompt-ballooning rows)
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from agentic_investor.orchestrator import pead as mod


@pytest.fixture(autouse=True)
def _isolate_cache(tmp_path, monkeypatch):
    """Point the module's disk cache at a tmp dir so parallel runs
    don't trip over each other and real .cache state isn't touched."""
    monkeypatch.setattr(mod, "CACHE_DIR", tmp_path / "pead")
    yield


@pytest.fixture
def _env(monkeypatch):
    monkeypatch.setenv("AGENTIC_PEAD_ENABLED", "1")
    monkeypatch.setenv("FINNHUB_API_KEY", "k_test")
    # get_settings is lru_cached; blow it away so .env isn't read.
    from agentic_investor import config as cfg
    cfg.get_settings.cache_clear()
    yield
    cfg.get_settings.cache_clear()


_NOW = datetime(2026, 10, 19, 14, 30, tzinfo=UTC)


def _event(ticker: str, days_ago: int,
           actual: float | None, estimate: float | None) -> dict:
    d = (_NOW.date() - timedelta(days=days_ago)).isoformat()
    return {
        "symbol": ticker, "date": d,
        "epsActual": actual, "epsEstimate": estimate,
        "revenueActual": 1.0, "revenueEstimate": 1.0,
        "quarter": 3, "year": 2026, "hour": "amc",
    }


# --- decay + surprise unit math ------------------------------------------

def test_decay_factor_boundaries():
    assert mod._decay_factor(0) == pytest.approx(1.0)
    assert mod._decay_factor(15) == pytest.approx(0.5)
    assert mod._decay_factor(30) == pytest.approx(0.0)
    assert mod._decay_factor(45) == pytest.approx(0.0)
    assert mod._decay_factor(-1) == pytest.approx(0.0)


def test_surprise_pct_signed_and_clamped():
    assert mod._surprise_pct(1.2, 1.0) == pytest.approx(20.0, abs=0.01)
    assert mod._surprise_pct(0.8, 1.0) == pytest.approx(-20.0, abs=0.01)
    # Clamp - very large surprise shouldn't produce a 20000% row.
    assert mod._surprise_pct(200.0, 1.0) == pytest.approx(100.0)
    assert mod._surprise_pct(-200.0, 1.0) == pytest.approx(-100.0)


def test_surprise_pct_undefined_on_zero_estimate():
    assert mod._surprise_pct(1.0, 0.0) is None
    assert mod._surprise_pct(1.0, None) is None
    assert mod._surprise_pct(None, 1.0) is None


# --- fetch + cache --------------------------------------------------------

def test_fetch_caches_response(_env, monkeypatch):
    calls: list[tuple[str, str, str]] = []

    def _fake_fetch(ticker, frm, to, api_key):
        calls.append((ticker, frm, to))
        return [_event(ticker, 3, 1.5, 1.2)]

    monkeypatch.setattr(mod, "_fetch_finnhub", _fake_fetch)
    sig1 = mod.compute_pead_signal("NVDA", now=_NOW)
    sig2 = mod.compute_pead_signal("NVDA", now=_NOW)
    assert sig1 is not None and sig2 is not None
    assert sig1["ticker"] == "NVDA"
    # One network round trip; the second call hit the disk cache.
    assert len(calls) == 1


def test_fetch_returns_none_without_api_key(monkeypatch):
    monkeypatch.setenv("AGENTIC_PEAD_ENABLED", "1")
    monkeypatch.delenv("FINNHUB_API_KEY", raising=False)
    # Shim get_settings to return a Settings object with no Finnhub key,
    # since pydantic-settings would otherwise re-hydrate the real one
    # from the project's .env file on cache_clear.
    from types import SimpleNamespace
    monkeypatch.setattr(
        mod, "get_settings", lambda: SimpleNamespace(finnhub_api_key=None),
    )
    monkeypatch.setattr(
        mod, "_fetch_finnhub",
        lambda *a, **kw: pytest.fail("should not hit network without key"),
    )
    assert mod.compute_pead_signal("NVDA", now=_NOW) is None


# --- signal shape --------------------------------------------------------

def test_signal_positive_surprise(_env, monkeypatch):
    monkeypatch.setattr(mod, "_fetch_finnhub",
                        lambda *a, **kw: [_event("NVDA", 3, 1.5, 1.2)])
    sig = mod.compute_pead_signal("NVDA", now=_NOW)
    assert sig is not None
    assert sig["direction"] == "POSITIVE"
    assert sig["days_since"] == 3
    assert sig["surprise_pct"] == pytest.approx(25.0, abs=0.01)
    assert sig["decay_factor"] == pytest.approx(27 / 30, abs=1e-3)


def test_signal_negative_surprise(_env, monkeypatch):
    monkeypatch.setattr(mod, "_fetch_finnhub",
                        lambda *a, **kw: [_event("AAPL", 20, 0.8, 1.0)])
    sig = mod.compute_pead_signal("AAPL", now=_NOW)
    assert sig is not None
    assert sig["direction"] == "NEGATIVE"
    assert sig["surprise_pct"] == pytest.approx(-20.0, abs=0.01)


def test_signal_older_than_30d_filtered_out(_env, monkeypatch):
    monkeypatch.setattr(mod, "_fetch_finnhub",
                        lambda *a, **kw: [_event("GOOG", 45, 1.3, 1.0)])
    assert mod.compute_pead_signal("GOOG", now=_NOW) is None


def test_signal_picks_most_recent_when_multiple(_env, monkeypatch):
    # Two events in window - we want the one closest to now (3d).
    monkeypatch.setattr(mod, "_fetch_finnhub", lambda *a, **kw: [
        _event("MSFT", 25, 2.0, 1.8),
        _event("MSFT", 3, 2.5, 2.0),
    ])
    sig = mod.compute_pead_signal("MSFT", now=_NOW)
    assert sig is not None
    assert sig["days_since"] == 3


def test_signal_skips_missing_eps(_env, monkeypatch):
    monkeypatch.setattr(mod, "_fetch_finnhub",
                        lambda *a, **kw: [_event("TSLA", 5, None, 1.0)])
    assert mod.compute_pead_signal("TSLA", now=_NOW) is None


# --- block renderer ------------------------------------------------------

def test_block_empty_when_flag_off(monkeypatch):
    monkeypatch.delenv("AGENTIC_PEAD_ENABLED", raising=False)
    assert mod.build_pead_block(["NVDA"], now=_NOW) == ""


def test_block_empty_when_no_tickers(_env):
    assert mod.build_pead_block([], now=_NOW) == ""


def test_block_renders_signals(_env, monkeypatch):
    responses = {
        "NVDA": [_event("NVDA", 3, 1.5, 1.2)],
        "AAPL": [_event("AAPL", 20, 0.8, 1.0)],
        "MSFT": [],  # no event -> no row
    }
    monkeypatch.setattr(
        mod, "_fetch_finnhub",
        lambda t, *a, **kw: responses.get(t.upper(), []),
    )
    block = mod.build_pead_block(["NVDA", "AAPL", "MSFT"], now=_NOW)
    assert "## 12. Post-earnings drift" in block
    assert "NVDA" in block and "POSITIVE" in block
    assert "AAPL" in block and "NEGATIVE" in block
    # MSFT had no event, so no row.
    assert "- MSFT:" not in block
    # Freshest first in the output.
    nv_pos = block.index("NVDA")
    ap_pos = block.index("AAPL")
    assert nv_pos < ap_pos


def test_block_dedupes_universe(_env, monkeypatch):
    calls: list[str] = []

    def _fake(t, *a, **kw):
        calls.append(t.upper())
        return [_event(t, 2, 1.1, 1.0)]

    monkeypatch.setattr(mod, "_fetch_finnhub", _fake)
    mod.build_pead_block(["NVDA", "nvda", "NVDA"], now=_NOW)
    assert calls.count("NVDA") == 1
