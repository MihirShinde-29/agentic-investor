"""Cross-model ensemble blend (features-v1 arm E).

Tests the pure blend logic in isolation - no LLM calls. The parallel
fan-out path is exercised separately via a monkey-patched
`structured_complete` that records which worker thread executed each
call, so we can prove both models were queried in parallel without
needing live keys.
"""

from __future__ import annotations

import threading
import time

import pytest

from agentic_investor.orchestrator.graph import (
    _attenuation_factor,
    _blend_cross_model,
    _ensemble_allocate,
)
from agentic_investor.orchestrator.state import Allocation, Position


def _alloc(positions: dict[str, float], cash_pct: float,
           rationale: str = "test") -> Allocation:
    equity = 100_000.0
    return Allocation(
        reasoning=None,
        portfolio_rationale=rationale,
        positions=[
            Position(
                ticker=t, weight_pct=w,
                dollars=round(w / 100 * equity, 2),
                rationale="",
            )
            for t, w in positions.items()
        ],
        cash_pct=cash_pct,
        cash_dollars=round(cash_pct / 100 * equity, 2),
    )


# --- _attenuation_factor --------------------------------------------------

def test_attenuation_full_signal_at_small_spread():
    assert _attenuation_factor(0.0) == 1.0
    assert _attenuation_factor(5.0) == 1.0
    assert _attenuation_factor(10.0) == 1.0


def test_attenuation_zero_at_max_spread():
    assert _attenuation_factor(50.0) == 0.0
    assert _attenuation_factor(99.0) == 0.0


def test_attenuation_linear_in_between():
    # Spread 30 = midpoint of [10, 50] -> factor 0.5
    assert _attenuation_factor(30.0) == pytest.approx(0.5, abs=1e-6)


# --- _blend_cross_model ---------------------------------------------------

def test_blend_agreement_averages_weights():
    """Both models agree within 10pp - no attenuation, pure mean."""
    a = _alloc({"NVDA": 25.0, "AAPL": 20.0}, 55.0)
    b = _alloc({"NVDA": 23.0, "AAPL": 24.0}, 53.0)
    blended, meta = _blend_cross_model([a, b])
    w = {p.ticker: p.weight_pct for p in blended.positions}
    assert w["NVDA"] == pytest.approx(24.0, abs=0.01)
    assert w["AAPL"] == pytest.approx(22.0, abs=0.01)
    # Sum of positions + cash == 100 (allocation invariant)
    total = sum(w.values()) + blended.cash_pct
    assert 99.5 <= total <= 100.5


def test_blend_wide_disagreement_attenuates_to_cash():
    """One model wants 40% NVDA, the other wants 0%. Spread = 40pp
    (midpoint of taper) -> ~0.25 factor. Mass should flow to cash."""
    a = _alloc({"NVDA": 40.0}, 60.0)
    b = _alloc({"AAPL": 40.0}, 60.0)
    blended, meta = _blend_cross_model([a, b])
    w = {p.ticker: p.weight_pct for p in blended.positions}
    # Both tickers have 40pp spread (one model 40%, other 0%).
    # Mean 20%, factor 0.25 => weight 5% each.
    assert w.get("NVDA", 0.0) == pytest.approx(5.0, abs=0.1)
    assert w.get("AAPL", 0.0) == pytest.approx(5.0, abs=0.1)
    assert blended.cash_pct == pytest.approx(90.0, abs=0.5)
    assert meta["attenuated_pp"] > 20.0  # most of mass redirected


def test_blend_full_disagreement_zeros_ticker():
    """One model wants 55% NVDA, the other 0%. Spread = 55pp >= max
    taper -> ticker goes to zero and the whole mass to cash."""
    a = _alloc({"NVDA": 55.0}, 45.0)
    b = _alloc({"AAPL": 55.0}, 45.0)
    blended, meta = _blend_cross_model([a, b])
    tickers = {p.ticker for p in blended.positions}
    assert tickers == set()  # both attenuated to zero
    assert blended.cash_pct == pytest.approx(100.0, abs=0.5)


def test_blend_single_sample_returns_input():
    a = _alloc({"NVDA": 25.0}, 75.0)
    blended, meta = _blend_cross_model([a])
    assert blended is a
    assert meta == {"ticker_spreads": {}, "attenuated_pp": 0.0}


def test_blend_preserves_triggering_news_ids():
    """A blended position carries the median-sample's news attribution
    so downstream order_submitted still joins to news IDs."""
    e1 = 100_000.0
    a = Allocation(
        reasoning=None,
        portfolio_rationale="a",
        positions=[Position(
            ticker="NVDA", weight_pct=25.0, dollars=25000.0,
            rationale="r", triggering_news_ids=["N1abc"],
        )],
        cash_pct=75.0, cash_dollars=75000.0,
    )
    b = Allocation(
        reasoning=None,
        portfolio_rationale="b",
        positions=[Position(
            ticker="NVDA", weight_pct=23.0, dollars=23000.0,
            rationale="r2", triggering_news_ids=["N1abc", "N2def"],
        )],
        cash_pct=77.0, cash_dollars=77000.0,
    )
    blended, _ = _blend_cross_model([a, b])
    assert blended.positions[0].triggering_news_ids
    # Must be a subset of what the samples cited (nothing invented).
    cited = set(blended.positions[0].triggering_news_ids)
    assert cited.issubset({"N1abc", "N2def"})


# --- _ensemble_allocate parallel fan-out ----------------------------------

def test_ensemble_arm_e_fans_out_in_parallel(monkeypatch):
    """When the arm-E flag is on, both model calls fire concurrently
    (wall time ≈ max(t_model), not sum). Observable via thread id and
    a controlled sleep."""
    monkeypatch.setenv("AGENTIC_CROSS_MODEL_ENSEMBLE_ENABLED", "1")
    monkeypatch.setenv("AGENTIC_ENSEMBLE_MODELS", "")
    monkeypatch.setenv("AGENTIC_SELF_CONSISTENCY_N", "0")

    thread_ids: list[int] = []

    def _fake_complete(_rm, _messages, *, model=None, **_kw):
        thread_ids.append(threading.get_ident())
        time.sleep(0.25)
        # Return a model-specific allocation so the blend has something
        # to average over.
        if "haiku" in (model or ""):
            return _alloc({"NVDA": 22.0}, 78.0)
        return _alloc({"NVDA": 28.0}, 72.0)

    monkeypatch.setattr(
        "agentic_investor.orchestrator.graph.structured_complete",
        _fake_complete,
    )

    start = time.perf_counter()
    alloc, meta = _ensemble_allocate(state={}, messages=[])  # type: ignore[arg-type]
    elapsed = time.perf_counter() - start

    # Both calls happened on distinct threads
    assert len(set(thread_ids)) == 2
    # Wall time well under 2 x the per-call sleep (0.5s)
    assert elapsed < 0.45
    assert meta is not None
    assert meta["kind"] == "cross_model_arm_e"
    assert sorted(meta["models"]) == sorted((
        "gpt-4o-mini", "anthropic/claude-haiku-4-5",
    ))
    # Blend of 22 and 28 (spread 6, no attenuation) = 25
    w = {p.ticker: p.weight_pct for p in alloc.positions}
    assert w["NVDA"] == pytest.approx(25.0, abs=0.5)


def test_ensemble_falls_back_to_single_call_when_cap_reached(
    monkeypatch, tmp_path,
):
    """When arm E has already blown through today's spend cap, the
    allocate path returns a single-model call rather than firing the
    parallel two-model fan-out."""
    monkeypatch.setenv("AGENTIC_CROSS_MODEL_ENSEMBLE_ENABLED", "1")
    monkeypatch.setenv("AGENTIC_ENSEMBLE_MODELS", "")
    monkeypatch.setenv("AGENTIC_SELF_CONSISTENCY_N", "0")
    monkeypatch.setenv("AGENTIC_ENSEMBLE_DAILY_CAP_USD", "5.00")

    import agentic_investor.orchestrator.graph as graph_mod
    # Point the ledger at a tmpdir and pre-seed it past the cap.
    monkeypatch.setattr(graph_mod, "_ENSEMBLE_SPEND_DIR", tmp_path / "ens")
    graph_mod._save_ensemble_spend(
        __import__("datetime").datetime.now(__import__("datetime").UTC),
        9.99,
    )

    calls = {"n": 0}

    def _fake_complete(_rm, _messages, *, model=None, **_kw):
        calls["n"] += 1
        return _alloc({"NVDA": 25.0}, 75.0)

    monkeypatch.setattr(
        "agentic_investor.orchestrator.graph.structured_complete",
        _fake_complete,
    )

    _, meta = _ensemble_allocate(state={}, messages=[])  # type: ignore[arg-type]
    # Exactly ONE call fired, not two - fan-out was skipped.
    assert calls["n"] == 1
    assert meta is not None
    assert meta["kind"] == "cross_model_arm_e_capped"


def test_ensemble_arm_e_degrades_on_one_failure(monkeypatch):
    """One model raises -> blend path falls back to the surviving
    sample unchanged (schema stays stable)."""
    monkeypatch.setenv("AGENTIC_CROSS_MODEL_ENSEMBLE_ENABLED", "1")
    monkeypatch.setenv("AGENTIC_ENSEMBLE_MODELS", "")
    monkeypatch.setenv("AGENTIC_SELF_CONSISTENCY_N", "0")

    def _fake_complete(_rm, _messages, *, model=None, **_kw):
        if "haiku" in (model or ""):
            raise RuntimeError("anthropic 429")
        return _alloc({"NVDA": 28.0}, 72.0)

    monkeypatch.setattr(
        "agentic_investor.orchestrator.graph.structured_complete",
        _fake_complete,
    )
    alloc, meta = _ensemble_allocate(state={}, messages=[])  # type: ignore[arg-type]
    w = {p.ticker: p.weight_pct for p in alloc.positions}
    assert w["NVDA"] == pytest.approx(28.0, abs=0.5)
    assert meta is not None
    assert meta["n_ok"] == 1
