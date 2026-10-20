"""Shared cross-arm disk cache for Jev materiality (features-v1).

Four behaviors we care about:
  - cold miss -> Jev called, result written
  - warm hit  -> no Jev call, cached result returned
  - different portfolio_hash -> cache miss (arm independence preserved)
  - stale (older than TTL) -> recomputes
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pytest

from agentic_investor.llm import jev_client
from agentic_investor.llm.jev_client import (
    MaterialityResult,
    _jev_cache_key,
    _jev_cache_read,
    _jev_cache_write,
    materiality_check,
)


def _mk_result(material: bool = False, conf: float = 0.8) -> MaterialityResult:
    return MaterialityResult(
        material=material, confidence=conf, from_jev=True,
        per_headline=(("h1", conf, material),),
        jev_ms_total=200.0, jev_ms_max=200.0,
    )


def test_cache_key_is_portfolio_sensitive():
    k1 = _jev_cache_key(["AAPL beats"], {"AAPL", "MSFT"})
    k2 = _jev_cache_key(["AAPL beats"], {"NVDA", "GOOG"})
    assert k1 != k2


def test_cache_key_is_order_insensitive():
    k1 = _jev_cache_key(["a", "b"], {"X", "Y"})
    k2 = _jev_cache_key(["b", "a"], {"Y", "X"})
    assert k1 == k2


def test_write_then_read_roundtrips(tmp_path, monkeypatch):
    monkeypatch.setattr(jev_client, "_JEV_CACHE_DIR", tmp_path)
    path = tmp_path / "k.json"
    src = _mk_result(material=True, conf=0.92)
    _jev_cache_write(path, src)
    got = _jev_cache_read(path)
    assert got is not None
    assert got.material is True
    assert got.confidence == pytest.approx(0.92, abs=1e-6)
    assert got.from_jev is True
    assert got.per_headline == (("h1", 0.92, True),)


def test_read_returns_none_on_miss(tmp_path):
    assert _jev_cache_read(tmp_path / "does-not-exist.json") is None


def test_read_returns_none_on_stale(tmp_path, monkeypatch):
    monkeypatch.setattr(jev_client, "_JEV_CACHE_TTL_SEC", 0.5)
    path = tmp_path / "s.json"
    _jev_cache_write(path, _mk_result())
    time.sleep(0.6)
    assert _jev_cache_read(path) is None


def test_warm_hit_skips_jev_call(tmp_path, monkeypatch):
    """When a prior arm has already cached the same (headlines,
    portfolio) within TTL, a second call must not hit Jev at all."""
    monkeypatch.setattr(jev_client, "_JEV_CACHE_DIR", tmp_path)

    class _FakeFlags:
        JEV_MATERIALITY_ENABLED = True
        JEV_MATERIALITY_MAX_WORKERS = 1

    import agentic_investor.flags as flags_mod
    monkeypatch.setattr(flags_mod, "flags", _FakeFlags())

    # Pre-seed cache the way the first arm would have.
    headlines = ["NVDA raised to Buy at Jefferies"]
    portfolio = {"NVDA", "AMD"}
    key = _jev_cache_key(headlines, portfolio)
    _jev_cache_write(tmp_path / f"{key}.json", _mk_result(material=True, conf=0.88))

    calls: list[tuple[str, set[str]]] = []

    def _fake_client():
        calls.append(("init", set()))
        return object()

    def _fake_per_headline(_client, _h, _port):  # pragma: no cover - must not be called
        calls.append(("call", set(_port)))
        return (0.5, False, 100.0)

    monkeypatch.setattr(jev_client, "_get_client", _fake_client)
    monkeypatch.setattr(jev_client, "_jev_noul_per_headline", _fake_per_headline)

    result = materiality_check(headlines, portfolio)
    assert result.material is True
    assert result.confidence == pytest.approx(0.88, abs=1e-6)
    # Zero per-headline calls because cache hit short-circuited.
    assert [c for c in calls if c[0] == "call"] == []


def test_cold_miss_writes_cache(tmp_path, monkeypatch):
    """First arm sees miss, calls Jev, writes result. Subsequent reads
    off the same hash return the written value."""
    monkeypatch.setattr(jev_client, "_JEV_CACHE_DIR", tmp_path)

    class _FakeFlags:
        JEV_MATERIALITY_ENABLED = True
        JEV_MATERIALITY_MAX_WORKERS = 1

    import agentic_investor.flags as flags_mod
    monkeypatch.setattr(flags_mod, "flags", _FakeFlags())
    monkeypatch.setattr(jev_client, "_get_client", lambda: object())
    monkeypatch.setattr(
        jev_client, "_jev_noul_per_headline",
        lambda _c, _h, _p: (0.73, True, 150.0),
    )

    headlines = ["AAPL beats"]
    portfolio = {"AAPL"}
    result = materiality_check(headlines, portfolio)
    assert result.material is True
    assert result.from_jev is True

    key = _jev_cache_key(headlines, portfolio)
    cached = _jev_cache_read(tmp_path / f"{key}.json")
    assert cached is not None
    assert cached.material is True
    assert cached.confidence == pytest.approx(0.73, abs=1e-6)


def test_different_portfolio_bypasses_cache(tmp_path, monkeypatch):
    """Arm A (portfolio=AAPL) and arm B (portfolio=NVDA) seeing the
    same headline must each hit Jev - the gate's answer legitimately
    differs by portfolio composition."""
    monkeypatch.setattr(jev_client, "_JEV_CACHE_DIR", tmp_path)

    class _FakeFlags:
        JEV_MATERIALITY_ENABLED = True
        JEV_MATERIALITY_MAX_WORKERS = 1

    import agentic_investor.flags as flags_mod
    monkeypatch.setattr(flags_mod, "flags", _FakeFlags())
    monkeypatch.setattr(jev_client, "_get_client", lambda: object())
    seen_portfolios: list[frozenset] = []

    def _fake(_c, _h, port):
        seen_portfolios.append(frozenset(port))
        # Different answer per portfolio to make sure results don't bleed.
        return (0.9, True, 100.0) if "AAPL" in port else (0.1, False, 100.0)

    monkeypatch.setattr(jev_client, "_jev_noul_per_headline", _fake)

    r1 = materiality_check(["X"], {"AAPL"})
    r2 = materiality_check(["X"], {"NVDA"})
    assert r1.material is True
    assert r2.material is False
    # Both arms independently hit the gate; no cross-contamination.
    assert len(seen_portfolios) == 2
    assert seen_portfolios[0] != seen_portfolios[1]


def test_atomic_write_leaves_no_tempfile(tmp_path, monkeypatch):
    monkeypatch.setattr(jev_client, "_JEV_CACHE_DIR", tmp_path)
    path = tmp_path / "atomic.json"
    _jev_cache_write(path, _mk_result())
    # Only the final file, no .tmp residue.
    entries = sorted(p.name for p in tmp_path.iterdir())
    assert entries == ["atomic.json"]
