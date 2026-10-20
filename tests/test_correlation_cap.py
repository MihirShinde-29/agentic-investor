"""Correlation-aware joint-exposure cap (arm D, features-v1)."""

from __future__ import annotations

from agentic_investor.orchestrator.correlation_cap import (
    apply_correlation_cap,
    pairwise_correlation,
)
from agentic_investor.orchestrator.state import Allocation, Position

# --- pairwise_correlation --------------------------------------------------

def test_correlation_perfect_positive():
    xs = [0.01 * i for i in range(40)]
    ys = [0.01 * i for i in range(40)]
    rho = pairwise_correlation(xs, ys)
    assert rho is not None
    assert rho > 0.999


def test_correlation_perfect_negative():
    xs = [0.01 * i for i in range(40)]
    ys = [-0.01 * i for i in range(40)]
    rho = pairwise_correlation(xs, ys)
    assert rho is not None
    assert rho < -0.999


def test_correlation_too_few_bars_returns_none():
    assert pairwise_correlation([0.1] * 10, [0.2] * 10) is None


def test_correlation_constant_series_returns_none():
    """Zero variance -> correlation undefined."""
    assert pairwise_correlation([0.0] * 40, [0.0] * 40) is None


# --- apply_correlation_cap -------------------------------------------------

def _alloc(positions: dict[str, float], cash_pct: float) -> Allocation:
    equity = 100_000.0
    return Allocation(
        reasoning=None,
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
        portfolio_rationale="",
    )


def test_cap_untouched_when_pair_below_joint_threshold(monkeypatch):
    """NVDA+MSFT at 15+15=30 is under the 35pp cap - leave both alone."""
    monkeypatch.setattr(
        "agentic_investor.orchestrator.correlation_cap.get_daily_returns",
        lambda t, now=None: [0.01 * i for i in range(40)],
    )
    alloc = _alloc({"NVDA": 15.0, "MSFT": 15.0, "AAPL": 20.0}, 50.0)
    out, notes, events = apply_correlation_cap(alloc, 0.6, 35.0)
    weights = {p.ticker: p.weight_pct for p in out.positions}
    assert weights == {"NVDA": 15.0, "MSFT": 15.0, "AAPL": 20.0}
    assert out.cash_pct == 50.0
    assert notes == []
    assert events == []


def test_cap_fires_on_correlated_pair_over_joint(monkeypatch):
    """NVDA+MSFT at 25+20=45 > 35 with perfect correlation -> scale to 35."""
    monkeypatch.setattr(
        "agentic_investor.orchestrator.correlation_cap.get_daily_returns",
        lambda t, now=None: [0.01 * i for i in range(40)],
    )
    alloc = _alloc({"NVDA": 25.0, "MSFT": 20.0}, 55.0)
    out, notes, events = apply_correlation_cap(alloc, 0.6, 35.0)
    weights = {p.ticker: p.weight_pct for p in out.positions}
    # Proportional scale: 25 * 35/45 = 19.44, 20 * 35/45 = 15.56
    assert abs(weights["NVDA"] - 19.44) < 0.05
    assert abs(weights["MSFT"] - 15.56) < 0.05
    assert abs(weights["NVDA"] + weights["MSFT"] - 35.0) < 0.1
    # Excess 10pp flows to cash
    assert abs(out.cash_pct - 65.0) < 0.1
    assert len(events) == 1
    assert events[0]["action"] == "correlation_cap"
    assert sorted(events[0]["pair"]) == ["MSFT", "NVDA"]


def test_cap_leaves_antí_correlated_pair_alone(monkeypatch):
    """Anti-correlated series (rho ~-1) is a diversifier, not a
    concentration risk - the cap must NOT fire on it."""
    def _fake(t, now=None):
        if t == "NVDA":
            return [0.01 * i for i in range(40)]
        return [-0.01 * i for i in range(40)]
    monkeypatch.setattr(
        "agentic_investor.orchestrator.correlation_cap.get_daily_returns",
        _fake,
    )
    alloc = _alloc({"NVDA": 25.0, "KO": 20.0}, 55.0)
    out, _, events = apply_correlation_cap(alloc, 0.6, 35.0)
    weights = {p.ticker: p.weight_pct for p in out.positions}
    assert weights == {"NVDA": 25.0, "KO": 20.0}
    assert events == []


def test_cap_leaves_uncorrelated_pair_alone(monkeypatch):
    """Zero-correlation (independent) series -> no cap."""
    def _fake(t, now=None):
        # Deterministic pseudo-random (modulo-based) so rho is ~0
        # without any numpy dependence inside the test.
        if t == "NVDA":
            return [((i * 7 + 3) % 11) / 100 - 0.05 for i in range(40)]
        return [((i * 13 + 5) % 11) / 100 - 0.05 for i in range(40)]
    monkeypatch.setattr(
        "agentic_investor.orchestrator.correlation_cap.get_daily_returns",
        _fake,
    )
    alloc = _alloc({"NVDA": 25.0, "KO": 20.0}, 55.0)
    out, _, events = apply_correlation_cap(alloc, 0.6, 35.0)
    weights = {p.ticker: p.weight_pct for p in out.positions}
    assert weights == {"NVDA": 25.0, "KO": 20.0}
    assert events == []


def test_cap_three_way_cluster_sequential(monkeypatch):
    """NVDA/MSFT/AVGO all pairwise correlated and oversized - the
    sort-by-abs(rho)-desc loop should resolve each pair in turn so
    the final allocation respects the cap on all three pairings."""
    monkeypatch.setattr(
        "agentic_investor.orchestrator.correlation_cap.get_daily_returns",
        lambda t, now=None: [0.01 * i for i in range(40)],
    )
    alloc = _alloc({"NVDA": 25.0, "MSFT": 20.0, "AVGO": 18.0}, 37.0)
    out, _, events = apply_correlation_cap(alloc, 0.6, 35.0)
    weights = {p.ticker: p.weight_pct for p in out.positions}
    # Every pair now under 35pp
    for a in weights:
        for b in weights:
            if a >= b:
                continue
            assert weights[a] + weights[b] <= 35.0 + 0.1
    # Multiple events fired (one per cap operation)
    assert len(events) >= 1


def test_cap_single_position_passes_through(monkeypatch):
    monkeypatch.setattr(
        "agentic_investor.orchestrator.correlation_cap.get_daily_returns",
        lambda t, now=None: [0.01 * i for i in range(40)],
    )
    alloc = _alloc({"NVDA": 25.0}, 75.0)
    out, notes, events = apply_correlation_cap(alloc, 0.6, 35.0)
    assert out.positions[0].weight_pct == 25.0
    assert notes == []
    assert events == []


# --- single-ticker concentration cap (pass 1) -----------------------------

def test_single_cap_trims_mega_concentration(monkeypatch):
    """85% in one ticker is the real arm D failure mode - no pair,
    so the pair-cap can't help. Single-cap must bring it down to the
    cap and move the excess to cash."""
    monkeypatch.setattr(
        "agentic_investor.orchestrator.correlation_cap.get_daily_returns",
        lambda t, now=None: [0.01 * i for i in range(40)],
    )
    alloc = _alloc({"CRM": 85.0}, 15.0)
    out, notes, events = apply_correlation_cap(
        alloc, 0.5, 35.0, single_cap_pct=40.0,
    )
    weights = {p.ticker: p.weight_pct for p in out.positions}
    assert abs(weights["CRM"] - 40.0) < 0.05
    # 45pp excess flows to cash: 15 + 45 = 60
    assert abs(out.cash_pct - 60.0) < 0.1
    assert any(e["action"] == "concentration_cap" for e in events)
    cc = next(e for e in events if e["action"] == "concentration_cap")
    assert cc["ticker"] == "CRM"
    assert cc["weight_before_pct"] == 85.0
    assert cc["weight_after_pct"] == 40.0


def test_single_cap_disabled_when_none(monkeypatch):
    """Legacy callers that pass single_cap_pct=None keep the old pair-
    only behavior - a single 85% position stays at 85%."""
    monkeypatch.setattr(
        "agentic_investor.orchestrator.correlation_cap.get_daily_returns",
        lambda t, now=None: [0.01 * i for i in range(40)],
    )
    alloc = _alloc({"CRM": 85.0}, 15.0)
    out, _, events = apply_correlation_cap(alloc, 0.5, 35.0)
    assert out.positions[0].weight_pct == 85.0
    assert events == []


def test_single_cap_runs_before_pair_cap(monkeypatch):
    """Concentration cap fires first so the pair-cap sees reduced
    weights. Here CRM 70 + RTX 30 would both be oversized together,
    but single-cap first trims CRM to 40, so the pair joint is 70pp
    on the second pass."""
    monkeypatch.setattr(
        "agentic_investor.orchestrator.correlation_cap.get_daily_returns",
        lambda t, now=None: [0.01 * i for i in range(40)],
    )
    alloc = _alloc({"CRM": 70.0, "RTX": 30.0}, 0.0)
    out, _, events = apply_correlation_cap(
        alloc, 0.5, 35.0, single_cap_pct=40.0,
    )
    weights = {p.ticker: p.weight_pct for p in out.positions}
    # CRM trimmed first (70 -> 40), then pair cap on joint 70 -> 35.
    # 40 + 30 = 70, scale 35/70 = 0.5, so CRM -> 20, RTX -> 15.
    assert abs(weights["CRM"] - 20.0) < 0.1
    assert abs(weights["RTX"] - 15.0) < 0.1
    # Both passes fired an event
    kinds = sorted(e["action"] for e in events)
    assert kinds == ["concentration_cap", "correlation_cap"]


def test_single_cap_leaves_below_cap_alone(monkeypatch):
    """A 35% position with single-cap=40 stays at 35."""
    monkeypatch.setattr(
        "agentic_investor.orchestrator.correlation_cap.get_daily_returns",
        lambda t, now=None: [0.01 * i for i in range(40)],
    )
    alloc = _alloc({"CRM": 35.0}, 65.0)
    out, _, events = apply_correlation_cap(
        alloc, 0.5, 35.0, single_cap_pct=40.0,
    )
    assert out.positions[0].weight_pct == 35.0
    assert out.cash_pct == 65.0
    assert events == []


def test_zero_positions_pass_through(monkeypatch):
    """All-cash allocation - no pass should raise."""
    alloc = _alloc({}, 100.0)
    out, notes, events = apply_correlation_cap(
        alloc, 0.5, 35.0, single_cap_pct=40.0,
    )
    assert out.cash_pct == 100.0
    assert notes == []
    assert events == []


def test_cap_handles_short_history_pair(monkeypatch):
    """Ticker with <30 bars should silently drop its pairs rather
    than raise or produce a bogus correlation."""
    def _fake(t, now=None):
        return [0.01] * 10 if t == "NVIPO" else [0.01 * i for i in range(40)]
    monkeypatch.setattr(
        "agentic_investor.orchestrator.correlation_cap.get_daily_returns",
        _fake,
    )
    alloc = _alloc({"NVIPO": 25.0, "MSFT": 20.0}, 55.0)
    out, _, events = apply_correlation_cap(alloc, 0.6, 35.0)
    weights = {p.ticker: p.weight_pct for p in out.positions}
    assert weights == {"NVIPO": 25.0, "MSFT": 20.0}
    assert events == []
