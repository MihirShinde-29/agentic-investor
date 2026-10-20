"""Correlation-aware joint-exposure cap for features-v1 arm D.

If any two held tickers have a 60-day return correlation above
`AGENTIC_CORRELATION_CAP_RHO` (default 0.6), scale both down so their
joint weight sits at `AGENTIC_CORRELATION_CAP_JOINT_PCT` (default 35pp),
with the excess flowing into cash. Repeat for every flagged pair in
decreasing-correlation order so the tightest clusters get resolved
first.

Daily returns come from yfinance (same source as the dashboard
benchmark overlay); fetches are cached on disk per (ticker, date) to
keep allocator latency flat on the common hot-cache path. A cache
miss on an infrequently-held ticker costs one yfinance round trip at
regen time - acceptable at the 15-minute cooldown cadence, measured
~800ms per ticker on a cold Fri 2026-10-16 start.

When a ticker has <30 bars in the window (recent IPO, suspended, bad
symbol) its pairs are skipped silently - "no data" is not a signal to
block an allocation.
"""

from __future__ import annotations

import json
import logging
import math
from datetime import UTC, datetime
from pathlib import Path

from agentic_investor.orchestrator.state import Allocation

logger = logging.getLogger(__name__)

CACHE_DIR = Path(".cache") / "correlation"
_MIN_BARS = 30
_YF_LOOKBACK_DAYS = 90  # pull more than we need; yfinance pads weekends anyway


def _cache_path(ticker: str, day: str) -> Path:
    safe = ticker.upper().replace("/", "_")
    return CACHE_DIR / f"{safe}_{day}.json"


def _load_cached_returns(ticker: str, day: str) -> list[float] | None:
    p = _cache_path(ticker, day)
    if not p.exists():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, list):
        return None
    return [float(x) for x in data if isinstance(x, (int, float))]


def _save_cached_returns(ticker: str, day: str, returns: list[float]) -> None:
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        _cache_path(ticker, day).write_text(
            json.dumps(returns), encoding="utf-8",
        )
    except OSError as e:
        logger.debug("correlation cache write failed for %s: %s", ticker, e)


def _fetch_returns_from_yfinance(ticker: str) -> list[float]:
    """Return daily log returns for the last ~60 trading days. Empty
    list on any fetch error - correlation cap just skips that ticker's
    pairs rather than raising.
    """
    try:
        import yfinance as yf
    except ImportError:
        return []
    try:
        hist = yf.Ticker(ticker).history(
            period=f"{_YF_LOOKBACK_DAYS}d", interval="1d",
            auto_adjust=True,
        )
    except Exception as e:  # noqa: BLE001
        logger.debug("yfinance fetch failed for %s: %s", ticker, e)
        return []
    if hist is None or hist.empty:
        return []
    closes = [float(x) for x in hist["Close"].tolist() if x and x > 0]
    if len(closes) < 2:
        return []
    rets: list[float] = []
    for i in range(1, len(closes)):
        rets.append(math.log(closes[i] / closes[i - 1]))
    # Keep the trailing 60 bars at most - older samples add noise.
    return rets[-60:]


def get_daily_returns(ticker: str, *, now: datetime | None = None) -> list[float]:
    """Return cached-or-fetched daily log returns for a ticker.

    Cache is keyed by (ticker, today-UTC-date), so a fresh pull happens
    at most once per ticker per calendar day across all arms running
    on this box.
    """
    now = now or datetime.now(UTC)
    day = now.strftime("%Y-%m-%d")
    cached = _load_cached_returns(ticker, day)
    if cached is not None:
        return cached
    fetched = _fetch_returns_from_yfinance(ticker)
    if fetched:
        _save_cached_returns(ticker, day, fetched)
    return fetched


def pairwise_correlation(a: list[float], b: list[float]) -> float | None:
    """Pearson correlation on the common-length tail of two return
    series. Returns None when either series is too short (<_MIN_BARS)
    or when a variance is zero (constant series)."""
    n = min(len(a), len(b))
    if n < _MIN_BARS:
        return None
    xs = a[-n:]
    ys = b[-n:]
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    if sxx <= 0 or syy <= 0:
        return None
    sxy = sum((xs[i] - mx) * (ys[i] - my) for i in range(n))
    return sxy / math.sqrt(sxx * syy)


def apply_correlation_cap(
    allocation: Allocation,
    rho_threshold: float,
    joint_cap_pct: float,
    *,
    single_cap_pct: float | None = None,
    now: datetime | None = None,
) -> tuple[Allocation, list[str], list[dict]]:
    """Return (adjusted_allocation, notes, events).

    Two passes, in order:

      1. Single-ticker concentration cap. Any position whose weight
         exceeds `single_cap_pct` is trimmed down to that cap; the
         excess flows to cash. Skipped when `single_cap_pct` is None,
         which keeps the legacy pair-only behavior for callers that
         haven't opted in. A single position at 85% in one name is
         maximally correlated with itself (rho=1.0 trivially), so
         capping concentration fits the feature's intent even though
         there is no "pair" involved.

      2. Pair-wise correlation cap. Walk every unordered pair, pull
         cached daily returns, and for any pair whose correlation
         exceeds `rho_threshold` AND whose joint weight exceeds
         `joint_cap_pct`, scale both weights down proportionally so
         their sum lands at the cap. Excess flows to cash.

    Events feed the session recorder so cap firings are grep-able.

    Order of resolution within pass 2: highest-correlation pair first.
    A ticker already clipped by a previous pair (or by pass 1) is
    re-evaluated at its new weight on the next iteration, so a
    three-way cluster collapses correctly through sequential fixes.
    """
    positions = list(allocation.positions)
    if not positions:
        return allocation, [], []

    notes: list[str] = []
    events: list[dict] = []
    cash_pct = float(allocation.cash_pct)
    cash_dollars = float(allocation.cash_dollars)

    # Pass 1: single-ticker concentration cap.
    if single_cap_pct is not None and single_cap_pct > 0:
        for p in positions:
            if p.weight_pct <= single_cap_pct:
                continue
            before_pct = p.weight_pct
            before_dollars = p.dollars
            scale = single_cap_pct / before_pct
            new_pct = round(before_pct * scale, 2)
            new_dollars = round(before_dollars * scale, 2)
            pp_to_cash = round(before_pct - new_pct, 2)
            dollars_to_cash = round(before_dollars - new_dollars, 2)
            p.weight_pct = new_pct
            p.dollars = new_dollars
            cash_pct = round(cash_pct + pp_to_cash, 2)
            cash_dollars = round(cash_dollars + dollars_to_cash, 2)
            notes.append(
                f"concentration-cap: {p.ticker} {before_pct:.1f}pp "
                f"-> {single_cap_pct:.1f}pp; {pp_to_cash:.1f}pp to cash"
            )
            events.append({
                "action": "concentration_cap",
                "ticker": p.ticker,
                "weight_before_pct": round(before_pct, 2),
                "weight_after_pct": new_pct,
                "pp_to_cash": pp_to_cash,
                "cap_single_pct": single_cap_pct,
            })

    if len(positions) < 2:
        # Pass 2 is pair-wise; skip the yfinance fetches entirely when
        # there's no pair to score.
        _sweep_cash_residual(positions, cash_pct)
        return _rebuild(allocation, positions, cash_pct, cash_dollars), notes, events

    returns = {p.ticker: get_daily_returns(p.ticker, now=now) for p in positions}

    # Only cap on POSITIVE correlation above threshold. Highly anti-
    # correlated pairs diversify drawdown risk - capping them would
    # defeat the point of holding both.
    pairs: list[tuple[float, int, int]] = []
    for i in range(len(positions)):
        for j in range(i + 1, len(positions)):
            rho = pairwise_correlation(
                returns.get(positions[i].ticker, []),
                returns.get(positions[j].ticker, []),
            )
            if rho is None:
                continue
            if rho > rho_threshold:
                pairs.append((rho, i, j))
    pairs.sort(reverse=True)

    for _rho, i, j in pairs:
        a, b = positions[i], positions[j]
        joint = a.weight_pct + b.weight_pct
        if joint <= joint_cap_pct:
            continue
        scale = joint_cap_pct / joint
        a_new = round(a.weight_pct * scale, 2)
        b_new = round(b.weight_pct * scale, 2)
        pp_to_cash = round((a.weight_pct - a_new) + (b.weight_pct - b_new), 2)
        # Convert pp to dollars via each position's current notional,
        # mirroring the way repair_allocation() reclaims trimmed dollars.
        a_dollars_new = round(a.dollars * scale, 2)
        b_dollars_new = round(b.dollars * scale, 2)
        dollars_to_cash = round(
            (a.dollars - a_dollars_new) + (b.dollars - b_dollars_new), 2,
        )
        a.weight_pct = a_new
        a.dollars = a_dollars_new
        b.weight_pct = b_new
        b.dollars = b_dollars_new
        cash_pct = round(cash_pct + pp_to_cash, 2)
        cash_dollars = round(cash_dollars + dollars_to_cash, 2)
        notes.append(
            f"correlation-cap: {a.ticker}+{b.ticker} joint {joint:.1f}pp "
            f"-> {joint_cap_pct:.1f}pp (rho>{rho_threshold:.2f}); "
            f"{pp_to_cash:.1f}pp to cash"
        )
        events.append({
            "action": "correlation_cap",
            "pair": [a.ticker, b.ticker],
            "rho": round(_rho, 3),
            "joint_before_pct": round(joint, 2),
            "joint_after_pct": round(a_new + b_new, 2),
            "pp_to_cash": pp_to_cash,
            "threshold_rho": rho_threshold,
            "cap_joint_pct": joint_cap_pct,
        })

    cash_pct = _sweep_cash_residual(positions, cash_pct)
    return _rebuild(allocation, positions, cash_pct, cash_dollars), notes, events


def _sweep_cash_residual(positions, cash_pct: float) -> float:
    """Fold any sub-cent rounding leftover into cash so weights sum to 100."""
    total = sum(p.weight_pct for p in positions) + cash_pct
    residual = round(100.0 - total, 2)
    if abs(residual) > 0.01:
        return round(cash_pct + residual, 2)
    return cash_pct


def _rebuild(allocation: Allocation, positions, cash_pct: float,
             cash_dollars: float) -> Allocation:
    return Allocation(
        reasoning=allocation.reasoning,
        positions=positions,
        cash_pct=cash_pct,
        cash_dollars=cash_dollars,
        portfolio_rationale=allocation.portfolio_rationale,
        on_deck_purge=allocation.on_deck_purge,
    )
