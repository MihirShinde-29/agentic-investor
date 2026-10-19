"""Pre-market cache primer for the features-v1 arms.

Run it ~5-10 minutes before market open so the first live regen hits
warm disk cache for every signal source. Cold caches would otherwise
cost ~15-30s on the first regen (yfinance for VIX + 11 sector ETFs,
FRED for 6 Treasury/credit series, Finnhub for metric + earnings +
insider per ticker, SEC EDGAR for the ticker->CIK map + per-ticker
filings). Warm cache = ~1s per regen on the hot path.

What it primes:
  - Correlation cap (yfinance daily log returns, 60d window)
  - PEAD (Finnhub earnings calendar last 30d, per ticker)
  - Regime agent (FRED series, cached in-process; also VIX + 11 SPDR
    ETFs via yfinance)
  - Fundamentals + catalyst (Finnhub metric + upcoming earnings +
    insider; EDGAR CIK map + per-ticker recent filings)
  - Social is NOT primed - it costs money per fetch and the Grok call
    is batched per news-batch anyway, so a warm cache from pre-market
    would be stale by first regen

Universe: by default a baseline S&P-500-ish set so the dashboard's
usual top-N candidates are covered. --tickers overrides.

Usage:
    python scripts/warm_caches.py
    python scripts/warm_caches.py --tickers NVDA,AAPL,MSFT,SPY
    python scripts/warm_caches.py --skip social --skip fundamentals
"""

import argparse
import sys
import time
from datetime import UTC, datetime

_DEFAULT_UNIVERSE = (
    # Mega-cap tech + indices (SPY is also the correlation benchmark).
    "SPY", "QQQ", "NVDA", "AAPL", "MSFT", "GOOGL", "META", "AMZN", "TSLA",
    # Finance + energy + staples + health - a reasonable sector spread
    # so arm G sector-RS has data for the first regen.
    "JPM", "WMT", "XOM", "JNJ", "UNH", "PG", "KO",
    # SPDR sector ETFs so the regime agent's per-sector RS reads warm.
    "XLB", "XLC", "XLE", "XLF", "XLI", "XLK", "XLP", "XLRE",
    "XLU", "XLV", "XLY",
)


def _warm_correlation(tickers: list[str]) -> dict:
    """One yfinance round-trip per ticker (daily log returns, 60 bars).
    Cached at .cache/correlation/<ticker>_<today>.json."""
    from agentic_investor.orchestrator import correlation_cap
    hits = 0
    errs = 0
    for t in tickers:
        try:
            r = correlation_cap.get_daily_returns(t)
            if r:
                hits += 1
            else:
                errs += 1
        except Exception:  # noqa: BLE001
            errs += 1
    return {"primed": hits, "missed": errs}


def _warm_pead(tickers: list[str]) -> dict:
    """Finnhub earnings calendar per ticker. Cached at
    .cache/pead/<ticker>_<today>.json."""
    from agentic_investor.orchestrator import pead
    now = datetime.now(UTC)
    hits = 0
    errs = 0
    for t in tickers:
        try:
            events = pead._recent_earnings_events(t, now)
            if events is not None:
                hits += 1
            else:
                errs += 1
        except Exception:  # noqa: BLE001
            errs += 1
    return {"primed": hits, "missed": errs}


def _warm_regime(tickers: list[str]) -> dict:
    """Full regime snapshot (VIX + 6 FRED series + SPY 20d + per-sector
    RS). One snapshot build loads every disk-cached file we need."""
    from agentic_investor.orchestrator import regime_agent
    try:
        snap = regime_agent.build_regime_snapshot(now=datetime.now(UTC))
        return {
            "label": snap.label,
            "posture": snap.posture,
            "sectors_pulled": len(snap.sector_rs),
            "fred_hits": sum(1 for v in (
                snap.y10, snap.y2, snap.y3m, snap.fed_funds,
                snap.baa, snap.aaa,
            ) if v is not None),
        }
    except Exception as e:  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}"}


def _warm_fundamentals(tickers: list[str]) -> dict:
    """Per-ticker Finnhub metric + upcoming earnings + insider +
    SEC EDGAR filings. Four daily caches at .cache/fundamentals/."""
    from agentic_investor.orchestrator import fundamentals_catalyst as fc
    now = datetime.now(UTC)
    counts = {"metric": 0, "upcoming": 0, "insider": 0, "filings": 0,
              "errs": 0}
    for t in tickers:
        try:
            if fc._metric_for(t, now) is not None:
                counts["metric"] += 1
            if fc._upcoming_earnings_for(t, now) is not None:
                counts["upcoming"] += 1
            if fc._insider_for(t, now) is not None:
                counts["insider"] += 1
            if fc._filings_for(t, now) is not None:
                counts["filings"] += 1
        except Exception:  # noqa: BLE001
            counts["errs"] += 1
    return counts


_WARMERS = {
    "correlation": _warm_correlation,
    "pead": _warm_pead,
    "regime": _warm_regime,
    "fundamentals": _warm_fundamentals,
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tickers", default="",
                    help="CSV universe. Default is a 32-name mega-cap + "
                         "sector-ETF set.")
    ap.add_argument("--skip", action="append", default=[],
                    choices=list(_WARMERS.keys()),
                    help="Signal paths to skip. Repeatable.")
    args = ap.parse_args()

    universe = (
        [t.strip().upper() for t in args.tickers.split(",") if t.strip()]
        if args.tickers else list(_DEFAULT_UNIVERSE)
    )
    print(f"warming {len(universe)} tickers across "
          f"{len(_WARMERS) - len(args.skip)} signal paths", file=sys.stderr)

    results: dict[str, dict] = {}
    for name, fn in _WARMERS.items():
        if name in args.skip:
            print(f"[{name}] skipped", file=sys.stderr)
            continue
        t0 = time.perf_counter()
        results[name] = fn(universe)
        dt = time.perf_counter() - t0
        print(f"[{name}] {dt:.1f}s  {results[name]}", file=sys.stderr)

    import json
    print(json.dumps({
        "warmed_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "universe": universe,
        "results": results,
    }, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
