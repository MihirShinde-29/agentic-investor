"""Fundamentals + catalyst composite (features-v1 arm H).

Mocks the Finnhub HTTP + SEC EDGAR layers so no live traffic fires.
Covers:
  - metric fetch trims the 133-field blob to the keys we actually use
  - upcoming earnings: filters past events, picks nearest future
  - insider net value: nets buys against sells, counts insiders
  - EDGAR filings: filters to the 3 forms + 30-day lookback
  - cache round-trip (second call doesn't re-fetch)
  - catalyst_score sorting: fresh 8-K beats stale 10-K
  - flag off / no key -> empty block
  - full block renders with all four axes
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from agentic_investor.orchestrator import fundamentals_catalyst as mod


@pytest.fixture(autouse=True)
def _isolate_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(mod, "CACHE_DIR", tmp_path / "fundamentals")
    # Also reset the in-process CIK map so cross-test state doesn't
    # leak.
    monkeypatch.setattr(mod, "_ticker_cik_cache", None)
    monkeypatch.setattr(mod, "_ticker_cik_fetched", None)


_NOW = datetime(2026, 10, 19, 14, 30, tzinfo=UTC)


# --- metric fetch -------------------------------------------------------

def test_fetch_metric_trims_blob(monkeypatch):
    def _fake(url, headers=None):
        return {"metric": {
            "peTTM": 25.3, "pbQuarterly": 4.1, "psTTM": 7.2,
            "totalDebt/totalEquityQuarterly": 0.6,
            "netProfitMarginTTM": 23.5, "roeTTM": 29.0,
            "epsGrowth5Y": 18.0, "revenueGrowthTTMYoy": 14.5,
            "noise_field": 1234, "another_noise_field": "x",
        }}
    monkeypatch.setattr(mod, "_http_get_json", _fake)
    m = mod._fetch_metric("NVDA", "k")
    assert "peTTM" in m and "epsGrowth5Y" in m
    assert "noise_field" not in m and "another_noise_field" not in m


def test_metric_cache_round_trip(monkeypatch):
    monkeypatch.setattr(mod, "get_settings",
                        lambda: SimpleNamespace(finnhub_api_key="k",
                                                 sec_edgar_user_agent="ua"))
    calls = {"n": 0}

    def _fake(url, headers=None):
        calls["n"] += 1
        return {"metric": {"peTTM": 20.0}}

    monkeypatch.setattr(mod, "_http_get_json", _fake)
    assert mod._metric_for("NVDA", _NOW) == {"peTTM": 20.0}
    assert mod._metric_for("NVDA", _NOW) == {"peTTM": 20.0}
    assert calls["n"] == 1


def test_metric_returns_none_without_key(monkeypatch):
    monkeypatch.setattr(mod, "get_settings",
                        lambda: SimpleNamespace(finnhub_api_key=None,
                                                 sec_edgar_user_agent="ua"))
    monkeypatch.delenv("FINNHUB_API_KEY", raising=False)
    monkeypatch.setattr(
        mod, "_http_get_json",
        lambda *a, **kw: pytest.fail("should not fetch without key"),
    )
    assert mod._metric_for("NVDA", _NOW) is None


# --- upcoming earnings -------------------------------------------------

def test_upcoming_picks_nearest_future(monkeypatch):
    monkeypatch.setattr(mod, "get_settings",
                        lambda: SimpleNamespace(finnhub_api_key="k",
                                                 sec_edgar_user_agent="ua"))
    def _fake(url, headers=None):
        return {"earningsCalendar": [
            {"date": "2026-09-20", "epsEstimate": 2.1},  # past, drop
            {"date": "2026-11-01", "epsEstimate": 2.5},  # 13d
            {"date": "2026-10-25", "epsEstimate": 2.4},  # 6d  <- pick
        ]}

    monkeypatch.setattr(mod, "_http_get_json", _fake)
    out = mod._upcoming_earnings_for("NVDA", _NOW)
    assert out["has_event"] is True
    assert out["next"]["days_until"] == 6


def test_upcoming_returns_no_event_when_empty(monkeypatch):
    monkeypatch.setattr(mod, "get_settings",
                        lambda: SimpleNamespace(finnhub_api_key="k",
                                                 sec_edgar_user_agent="ua"))
    monkeypatch.setattr(mod, "_http_get_json",
                        lambda *a, **kw: {"earningsCalendar": []})
    out = mod._upcoming_earnings_for("NVDA", _NOW)
    assert out["has_event"] is False


# --- insider ----------------------------------------------------------

def test_insider_nets_buys_vs_sells(monkeypatch):
    monkeypatch.setattr(mod, "get_settings",
                        lambda: SimpleNamespace(finnhub_api_key="k",
                                                 sec_edgar_user_agent="ua"))

    def _fake(url, headers=None):
        return {"data": [
            {"change": 1000, "transactionPrice": 500.0, "name": "CEO"},
            {"change": -400, "transactionPrice": 510.0, "name": "CFO"},
            {"change": 200, "transactionPrice": 505.0, "name": "CEO"},
        ]}

    monkeypatch.setattr(mod, "_http_get_json", _fake)
    out = mod._insider_for("NVDA", _NOW)
    assert out["buy_usd"] == pytest.approx(1000 * 500 + 200 * 505)
    assert out["sell_usd"] == pytest.approx(400 * 510)
    assert out["n_insiders"] == 2
    assert out["n_transactions"] == 3
    assert out["net_usd"] > 0


# --- EDGAR filings ----------------------------------------------------

def test_filings_filters_to_window_and_forms(monkeypatch):
    monkeypatch.setattr(mod, "get_settings",
                        lambda: SimpleNamespace(finnhub_api_key="k",
                                                 sec_edgar_user_agent="ua"))

    # ticker->CIK map
    monkeypatch.setattr(
        mod, "_load_ticker_cik_map",
        lambda now: {"NVDA": 1045810},
    )

    # Build a response that includes:
    # - 8-K 3d ago (in-window)
    # - 10-Q 10d ago (in-window)
    # - 10-K 90d ago (out of window, skip)
    # - DEF 14A 2d ago (not in form set, skip)
    today = _NOW.date()
    def _d(delta):
        return (today - timedelta(days=delta)).isoformat()

    def _fake(url, headers=None):
        return {"filings": {"recent": {
            "form": ["8-K", "10-Q", "10-K", "DEF 14A"],
            "filingDate": [_d(3), _d(10), _d(90), _d(2)],
            "accessionNumber": ["0001-25-01", "0001-25-02",
                                "0001-25-03", "0001-25-04"],
            "primaryDocument": ["a.htm", "b.htm", "c.htm", "d.htm"],
        }}}

    monkeypatch.setattr(mod, "_http_get_json", _fake)
    filings = mod._filings_for("NVDA", _NOW)
    forms = [f["form"] for f in filings]
    assert "8-K" in forms and "10-Q" in forms
    assert "10-K" not in forms and "DEF 14A" not in forms
    # Freshest first by sort.
    assert filings[0]["form"] == "8-K"


def test_filings_empty_when_ticker_unknown(monkeypatch):
    monkeypatch.setattr(mod, "_load_ticker_cik_map", lambda now: {})
    monkeypatch.setattr(
        mod, "_fetch_recent_filings",
        lambda cik, now: pytest.fail("should not fetch unknown CIK"),
    )
    assert mod._filings_for("ZZZZ", _NOW) == []


# --- catalyst score / sort -------------------------------------------

def test_catalyst_score_prioritizes_fresh_events():
    row_hot = mod.CatalystRow(
        ticker="NVDA",
        upcoming={"has_event": True, "next": {"days_until": 2}},
        filings=[{"form": "8-K", "date": "2026-10-18", "days_ago": 1,
                  "url": "x"}],
    )
    row_cold = mod.CatalystRow(
        ticker="AAPL",
        upcoming={"has_event": False},
        filings=[{"form": "10-K", "date": "2026-09-20", "days_ago": 29,
                  "url": "x"}],
    )
    assert row_hot.catalyst_score() > row_cold.catalyst_score()


# --- block renderer --------------------------------------------------

def test_block_empty_when_flag_off(monkeypatch):
    monkeypatch.delenv("AGENTIC_FUNDAMENTALS_CATALYST_ENABLED", raising=False)
    assert mod.build_fundamentals_catalyst_block(["NVDA"], now=_NOW) == ""


def test_block_renders_full_shape(monkeypatch):
    monkeypatch.setenv("AGENTIC_FUNDAMENTALS_CATALYST_ENABLED", "1")
    monkeypatch.setattr(
        mod, "_metric_for",
        lambda t, now: {"peTTM": 25.3, "roeTTM": 29.0,
                        "netProfitMarginTTM": 23.5}
        if t == "NVDA" else None,
    )
    monkeypatch.setattr(
        mod, "_upcoming_earnings_for",
        lambda t, now: {"has_event": True,
                        "next": {"days_until": 4, "eps_estimate": 2.5}},
    )
    monkeypatch.setattr(
        mod, "_insider_for",
        lambda t, now: {"buy_usd": 2_000_000.0, "sell_usd": 500_000.0,
                        "net_usd": 1_500_000.0, "n_insiders": 3,
                        "n_transactions": 4},
    )
    monkeypatch.setattr(
        mod, "_filings_for",
        lambda t, now: [{"form": "8-K", "date": "2026-10-17",
                         "days_ago": 2, "url": "https://sec.gov/x"}],
    )
    block = mod.build_fundamentals_catalyst_block(["NVDA"], now=_NOW)
    assert "## 14. Fundamentals + near-term catalysts" in block
    assert "NVDA" in block
    assert "P/E TTM 25.3" in block
    assert "next earnings in 4d" in block
    assert "net BUY" in block
    assert "8-K" in block


def test_block_empty_when_all_lookups_blank(monkeypatch):
    monkeypatch.setenv("AGENTIC_FUNDAMENTALS_CATALYST_ENABLED", "1")
    monkeypatch.setattr(mod, "_metric_for", lambda t, now: None)
    monkeypatch.setattr(mod, "_upcoming_earnings_for", lambda t, now: None)
    monkeypatch.setattr(mod, "_insider_for", lambda t, now: None)
    monkeypatch.setattr(mod, "_filings_for", lambda t, now: None)
    assert mod.build_fundamentals_catalyst_block(["NVDA"], now=_NOW) == ""


# --- gzipped SEC response handling ---------------------------------------

def test_http_get_json_decompresses_gzip(monkeypatch):
    """SEC's edge started returning company_tickers.json with
    Content-Encoding: gzip on 2026-10. The fetcher must detect and
    gunzip, not try to decode gzipped bytes as UTF-8."""
    import gzip as _gzip
    import json as _json

    payload = {"0": {"ticker": "AAPL", "cik_str": 320193}}
    raw = _gzip.compress(_json.dumps(payload).encode("utf-8"))

    class _R:
        headers = {"Content-Encoding": "gzip"}
        def read(self): return raw
        def __enter__(self): return self
        def __exit__(self, *a): return False

    monkeypatch.setattr(mod.urllib.request, "urlopen",
                        lambda req, timeout: _R())
    got = mod._http_get_json("https://www.sec.gov/files/company_tickers.json")
    assert got == payload


def test_http_get_json_falls_back_to_magic_bytes(monkeypatch):
    """Proxies occasionally strip Content-Encoding while leaving the
    gzipped body in place. Magic-byte sniff (0x1f 0x8b) covers that
    case too."""
    import gzip as _gzip
    import json as _json

    payload = {"ok": True}
    raw = _gzip.compress(_json.dumps(payload).encode("utf-8"))

    class _R:
        headers: dict = {}  # no Content-Encoding header
        def read(self): return raw
        def __enter__(self): return self
        def __exit__(self, *a): return False

    monkeypatch.setattr(mod.urllib.request, "urlopen",
                        lambda req, timeout: _R())
    got = mod._http_get_json("https://example/thing.json")
    assert got == payload


def test_http_get_json_plain_still_works(monkeypatch):
    """Non-gzipped responses pass through unchanged."""
    import json as _json
    payload = {"a": 1}
    raw = _json.dumps(payload).encode("utf-8")

    class _R:
        headers: dict = {}
        def read(self): return raw
        def __enter__(self): return self
        def __exit__(self, *a): return False

    monkeypatch.setattr(mod.urllib.request, "urlopen",
                        lambda req, timeout: _R())
    assert mod._http_get_json("https://example/plain.json") == payload
