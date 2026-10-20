"""M10 regime agent (features-v1 arm G).

Mocks the FRED HTTP + yfinance paths so no live calls fire. Covers:
  - classifier gates: CRASH / BEAR / BULL / SIDEWAYS boundaries
  - CRASH wins over BEAR when both would fire
  - BULL requires every signal present and aligned
  - UNKNOWN only when nothing survived
  - FRED cache round-trip
  - FRED skips "." / "" / None observations
  - Posture mapping per label
  - Block empty when flag off, when no key, and on UNKNOWN classifier
  - Full pipeline shape: all signals mocked, label + posture rendered
"""

from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

from agentic_investor.orchestrator import regime_agent as mod


@pytest.fixture(autouse=True)
def _isolate_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(mod, "CACHE_DIR", tmp_path / "regime")


_NOW = datetime(2026, 10, 19, 14, 30, tzinfo=UTC)


def _snap(**over) -> mod.RegimeSnapshot:
    base = mod.RegimeSnapshot(
        label="UNKNOWN", posture="moderate", rationale="",
    )
    for k, v in over.items():
        setattr(base, k, v)
    return base


# --- classifier gates ----------------------------------------------------

def test_crash_wins_on_extreme_vix():
    snap = _snap(vix=42.0, y10=4.0, y2=4.3, baa=6.5, aaa=4.5,
                 spy_20d_pct=-1.0, sector_rs={"XLK": -1.5})
    label, _ = mod._classify(snap)
    assert label == "CRASH"


def test_crash_on_combined_vix_curve_credit():
    snap = _snap(vix=32.0, y10=3.8, y2=4.2, baa=6.8, aaa=4.2,
                 spy_20d_pct=-3.0, sector_rs={"XLK": -2.0})
    # VIX=32 > 30, curve -40bps inverted, BAA-AAA = 2.6pp > 2.0 -> CRASH.
    label, reason = mod._classify(snap)
    assert label == "CRASH"
    assert "inverted" in reason


def test_bear_on_elevated_vix_alone():
    snap = _snap(vix=28.0, y10=4.0, y2=3.8, baa=5.0, aaa=4.5,
                 spy_20d_pct=0.5, sector_rs={"XLK": 1.0})
    label, _ = mod._classify(snap)
    assert label == "BEAR"


def test_bear_on_inverted_curve_plus_weak_breadth():
    snap = _snap(vix=20.0, y10=3.8, y2=4.1,
                 spy_20d_pct=-2.0,
                 sector_rs={"XLK": -1.0, "XLF": -0.5, "XLE": 0.5})
    # VIX=20 (< bear gate), curve inverted, avg RS = -1/3, SPY 20d negative.
    label, _ = mod._classify(snap)
    assert label == "BEAR"


def test_bull_requires_full_alignment():
    rs = {t: 0.5 for t in ("XLB XLC XLE XLF XLI XLK XLP".split())}
    snap = _snap(vix=15.0, y10=4.3, y2=4.0, baa=4.9, aaa=4.5,
                 spy_20d_pct=3.0, sector_rs=rs)
    # All seven sectors beat SPY (breadth=7), curve positive, SPY positive.
    label, _ = mod._classify(snap)
    assert label == "BULL"


def test_bull_fails_without_sector_breadth():
    # Only 3/11 beating SPY -> breadth check fails -> SIDEWAYS fallback.
    rs = {"XLK": 0.5, "XLF": 0.5, "XLE": 0.5,
          "XLV": -0.2, "XLP": -0.3, "XLU": -0.4}
    snap = _snap(vix=15.0, y10=4.3, y2=4.0,
                 spy_20d_pct=1.0, sector_rs=rs)
    label, _ = mod._classify(snap)
    assert label == "SIDEWAYS"


def test_sideways_default_when_mixed():
    snap = _snap(vix=18.5, y10=4.0, y2=4.0,
                 spy_20d_pct=0.5, sector_rs={"XLK": 0.1, "XLF": -0.1})
    label, _ = mod._classify(snap)
    assert label == "SIDEWAYS"


def test_unknown_only_when_everything_missing():
    snap = _snap()
    label, _ = mod._classify(snap)
    assert label == "UNKNOWN"


# --- posture mapping -----------------------------------------------------

@pytest.mark.parametrize("label,expected", [
    ("BULL", "aggressive"),
    ("SIDEWAYS", "moderate"),
    ("UNKNOWN", "moderate"),
    ("BEAR", "conservative"),
    ("CRASH", "conservative"),
])
def test_posture_mapping(label, expected):
    assert mod._posture_for(label) == expected


# --- FRED cache ---------------------------------------------------------

def test_fred_fetch_cached_once(monkeypatch):
    monkeypatch.setattr(mod, "get_settings",
                        lambda: SimpleNamespace(fred_api_key="k"))
    calls: list[str] = []

    def _fake(series, key):
        calls.append(series)
        return 4.21

    monkeypatch.setattr(mod, "_fetch_fred", _fake)
    v1 = mod._fred_series("DGS10", _NOW)
    v2 = mod._fred_series("DGS10", _NOW)
    assert v1 == pytest.approx(4.21)
    assert v2 == pytest.approx(4.21)
    # Second call should have hit the disk cache.
    assert calls == ["DGS10"]


def test_fred_returns_none_without_key(monkeypatch):
    monkeypatch.setattr(mod, "get_settings",
                        lambda: SimpleNamespace(fred_api_key=None))
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    monkeypatch.setattr(
        mod, "_fetch_fred",
        lambda *a, **kw: pytest.fail("should not fetch without key"),
    )
    assert mod._fred_series("DGS10", _NOW) is None


def test_fetch_fred_skips_dot_observations(monkeypatch):
    """FRED returns '.' on holidays - must skip to the next real print."""
    import json as _json

    def _fake_urlopen(req, timeout=0):
        payload = {"observations": [
            {"value": "."}, {"value": None}, {"value": "4.17"},
        ]}
        return _FakeResponse(_json.dumps(payload))

    class _FakeResponse:
        def __init__(self, body):
            self._b = body
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def read(self): return self._b.encode()

    monkeypatch.setattr(mod.urllib.request, "urlopen",
                        lambda req, timeout=0: _FakeResponse(
                            _json.dumps({"observations": [
                                {"value": "."}, {"value": None},
                                {"value": "4.17"},
                            ]})))
    v = mod._fetch_fred("DGS10", "key")
    assert v == pytest.approx(4.17)


# --- top-level build + block --------------------------------------------

def test_build_regime_snapshot_assembles_signals(monkeypatch):
    monkeypatch.setattr(mod, "_last_vix", lambda: 16.0)
    monkeypatch.setattr(mod, "_twenty_day_return",
                        lambda t: 2.0 if t == "SPY" else 2.5)

    fred_vals = {
        "DGS10": 4.3, "DGS2": 4.0, "DGS3MO": 3.9,
        "DFF": 3.75, "BAA": 5.1, "AAA": 4.6,
    }
    monkeypatch.setattr(mod, "_fred_series",
                        lambda series, now: fred_vals.get(series))
    snap = mod.build_regime_snapshot(now=_NOW)
    assert snap.vix == 16.0
    assert snap.curve_10_2_bps == pytest.approx(30.0)
    assert snap.credit_spread_pp == pytest.approx(0.5, abs=1e-6)
    assert snap.sector_breadth == 11  # every sector 0.5pp above SPY
    assert snap.label == "BULL"
    assert snap.posture == "aggressive"


def test_block_empty_when_flag_off(monkeypatch):
    monkeypatch.delenv("AGENTIC_REGIME_AGENT_ENABLED", raising=False)
    assert mod.build_regime_agent_block(now=_NOW) == ""


def test_block_empty_when_classifier_returns_unknown(monkeypatch):
    monkeypatch.setenv("AGENTIC_REGIME_AGENT_ENABLED", "1")
    monkeypatch.setattr(mod, "_last_vix", lambda: None)
    monkeypatch.setattr(mod, "_twenty_day_return", lambda t: None)
    monkeypatch.setattr(mod, "_fred_series", lambda *a, **kw: None)
    assert mod.build_regime_agent_block(now=_NOW) == ""


def test_block_renders_label_and_posture(monkeypatch):
    monkeypatch.setenv("AGENTIC_REGIME_AGENT_ENABLED", "1")
    monkeypatch.setattr(mod, "_last_vix", lambda: 34.0)
    monkeypatch.setattr(mod, "_twenty_day_return",
                        lambda t: -3.0 if t == "SPY" else -1.0)
    monkeypatch.setattr(mod, "_fred_series", lambda s, now: {
        "DGS10": 3.8, "DGS2": 4.2, "DGS3MO": 4.3,
        "DFF": 4.5, "BAA": 7.0, "AAA": 4.3,
    }.get(s))
    block = mod.build_regime_agent_block(now=_NOW)
    assert "CRASH" in block
    assert "conservative" in block
    assert "VIX=34.0" in block
    assert ">=50%" in block or "50%" in block


# --- FRED retry on transient failure ----------------------------------

def test_fetch_fred_retries_on_timeout(monkeypatch):
    """FRED fetch must retry on OSError (timeout is a subclass) so a
    single-tick DGS10 blip doesn't null the regime signal for the day.
    """
    import io
    import json as _json
    calls = {"n": 0}

    def _urlopen(url, timeout):  # noqa: ARG001
        calls["n"] += 1
        if calls["n"] < 2:
            raise TimeoutError("read timed out")

        class _R:
            def read(self):
                return _json.dumps({
                    "observations": [{"value": "4.25"}],
                }).encode("utf-8")

            def __enter__(self): return self
            def __exit__(self, *a): return False
        return _R()

    monkeypatch.setattr(mod.urllib.request, "urlopen", _urlopen)
    monkeypatch.setattr(mod.time, "sleep", lambda s: None)

    v = mod._fetch_fred("DGS10", "fake-key")
    assert v == 4.25
    assert calls["n"] == 2


def test_fetch_fred_gives_up_after_retries(monkeypatch):
    calls = {"n": 0}

    def _urlopen(url, timeout):  # noqa: ARG001
        calls["n"] += 1
        raise TimeoutError("read timed out")

    monkeypatch.setattr(mod.urllib.request, "urlopen", _urlopen)
    monkeypatch.setattr(mod.time, "sleep", lambda s: None)

    v = mod._fetch_fred("DGS10", "fake-key")
    assert v is None
    # Default _FRED_RETRIES=2 means 3 total attempts (1 initial + 2 retries)
    assert calls["n"] == mod._FRED_RETRIES + 1
