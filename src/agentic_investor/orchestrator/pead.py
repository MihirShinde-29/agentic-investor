"""Post-earnings announcement drift (arm F).

Classic Ball+Brown 1968 / Bernard+Thomas 1989 anomaly: price keeps
drifting in the direction of an earnings surprise for ~30 days
after the event-day move. Still persistent, so worth running live.

Mechanics:
  - For each ticker in the universe, pull last 30 days of earnings
    via Finnhub /calendar/earnings.
  - Surprise = (actual - estimate) / abs(estimate), clamped +/-100%
    so a tiny estimate can't produce a 20000% row.
  - Decay linear 1.0 at day 0 -> 0.0 at day 30. Fits the textbook
    shape well enough without pretending we tuned a curve.

Empty block on no key / HTTP error / missing EPS. Per-ticker daily
cache at .cache/pead/<ticker>_<day>.json since earnings don't
rewrite retroactively.

Flag: AGENTIC_PEAD_ENABLED (off by default; features-v1 arm F flips it).
"""

from __future__ import annotations

import json
import logging
import os
import urllib.parse
import urllib.request
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

from agentic_investor.config import get_settings
from agentic_investor.flags import flags

logger = logging.getLogger(__name__)

CACHE_DIR = Path(".cache") / "pead"
_FINNHUB_URL = "https://finnhub.io/api/v1/calendar/earnings"
_LOOKBACK_DAYS = 30          # drift window per Bernard+Thomas-ish shape
_SURPRISE_CLAMP_PCT = 100.0  # clamp |surprise| so tiny estimates don't explode
_RENDER_CAP = 12             # max rows in the prompt block
_HTTP_TIMEOUT_SEC = 5.0


# --- data fetch -----------------------------------------------------------


def _cache_path(ticker: str, day: str) -> Path:
    safe = ticker.upper().replace("/", "_")
    return CACHE_DIR / f"{safe}_{day}.json"


def _load_cached(ticker: str, day: str) -> list[dict] | None:
    p = _cache_path(ticker, day)
    if not p.exists():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, list):
        return None
    return [d for d in data if isinstance(d, dict)]


def _save_cached(ticker: str, day: str, events: list[dict]) -> None:
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        _cache_path(ticker, day).write_text(
            json.dumps(events), encoding="utf-8",
        )
    except OSError as e:
        logger.debug("pead cache write failed for %s: %s", ticker, e)


def _fetch_finnhub(ticker: str, frm: str, to: str, api_key: str
                   ) -> list[dict] | None:
    """One HTTP round trip to Finnhub. None on any error path.

    Finnhub returns {"earningsCalendar": [{symbol, date, epsActual,
    epsEstimate, revenueActual, revenueEstimate, quarter, year, hour},
    ...]} even for a single-symbol query, so we always unwrap.
    """
    qs = urllib.parse.urlencode({
        "from": frm, "to": to, "symbol": ticker.upper(), "token": api_key,
    })
    url = f"{_FINNHUB_URL}?{qs}"
    try:
        with urllib.request.urlopen(url, timeout=_HTTP_TIMEOUT_SEC) as r:  # noqa: S310
            payload = json.loads(r.read().decode("utf-8"))
    except (OSError, json.JSONDecodeError, ValueError) as e:
        # Promoted to warning on 2026-10-19 so a persistent Finnhub
        # outage shows up in experiment.out instead of silently
        # rendering empty arm-F blocks all day.
        logger.warning("finnhub earnings fetch failed for %s: %s", ticker, e)
        return None
    events = payload.get("earningsCalendar") if isinstance(payload, dict) else None
    if not isinstance(events, list):
        return None
    return [e for e in events if isinstance(e, dict)]


def _recent_earnings_events(ticker: str, now: datetime
                             ) -> list[dict] | None:
    """Return earnings events for ticker in [now-30d, now]. None when no
    key is set OR the fetch failed; empty list when the ticker has
    no events in the 30d window.
    """
    s = get_settings()
    api_key = s.finnhub_api_key or os.environ.get("FINNHUB_API_KEY")
    if not api_key:
        return None
    today = now.date().isoformat()
    cached = _load_cached(ticker, today)
    if cached is not None:
        return cached
    frm = (now.date() - timedelta(days=_LOOKBACK_DAYS)).isoformat()
    events = _fetch_finnhub(ticker, frm, today, api_key)
    if events is None:
        return None
    _save_cached(ticker, today, events)
    return events


# --- signal computation ---------------------------------------------------


def _parse_event_date(raw: str) -> date | None:
    try:
        return date.fromisoformat(raw[:10])
    except (ValueError, TypeError):
        return None


def _surprise_pct(actual: float | None, estimate: float | None
                  ) -> float | None:
    """Signed percent surprise, clamped. None when either side is missing
    or the estimate is a hard zero (undefined denominator).
    """
    if actual is None or estimate is None:
        return None
    try:
        a = float(actual)
        e = float(estimate)
    except (TypeError, ValueError):
        return None
    denom = abs(e)
    if denom < 1e-9:
        return None
    pct = (a - e) / denom * 100.0
    if pct > _SURPRISE_CLAMP_PCT:
        return _SURPRISE_CLAMP_PCT
    if pct < -_SURPRISE_CLAMP_PCT:
        return -_SURPRISE_CLAMP_PCT
    return pct


def _decay_factor(days_since: int) -> float:
    """Linear decay 1.0 at day 0 -> 0.0 at day 30. Negative days (future
    earnings leaking into the window from a timezone edge case) get 0."""
    if days_since < 0:
        return 0.0
    if days_since >= _LOOKBACK_DAYS:
        return 0.0
    return (_LOOKBACK_DAYS - days_since) / _LOOKBACK_DAYS


def _pick_most_recent(events: list[dict], now: datetime) -> dict | None:
    """Of the events in the 30-day window, return the one closest to
    now. Events in the future (sometimes Finnhub schedules the next
    quarter inside the response) are ignored.
    """
    today = now.date()
    best: tuple[int, dict] | None = None
    for ev in events:
        d = _parse_event_date(str(ev.get("date") or ""))
        if d is None:
            continue
        days_since = (today - d).days
        if days_since < 0 or days_since > _LOOKBACK_DAYS:
            continue
        if best is None or days_since < best[0]:
            best = (days_since, ev)
    return best[1] if best else None


def compute_pead_signal(ticker: str, now: datetime | None = None
                        ) -> dict | None:
    """Return a dict per ticker, or None when there's no usable event.

    Shape: {ticker, event_date, days_since, surprise_pct, direction,
            decay_factor}. direction is "POSITIVE" | "NEGATIVE".
    """
    now = now or datetime.now(UTC)
    events = _recent_earnings_events(ticker, now)
    if not events:
        return None
    ev = _pick_most_recent(events, now)
    if ev is None:
        return None
    surprise = _surprise_pct(ev.get("epsActual"), ev.get("epsEstimate"))
    if surprise is None:
        return None
    d = _parse_event_date(str(ev.get("date") or ""))
    if d is None:
        return None
    days_since = (now.date() - d).days
    return {
        "ticker": ticker.upper(),
        "event_date": d.isoformat(),
        "days_since": days_since,
        "surprise_pct": round(surprise, 2),
        "direction": "POSITIVE" if surprise >= 0 else "NEGATIVE",
        "decay_factor": round(_decay_factor(days_since), 3),
    }


# --- prompt block ---------------------------------------------------------


def _render_row(sig: dict) -> str:
    sign = "+" if sig["surprise_pct"] >= 0 else ""
    decay_pct = int(round(sig["decay_factor"] * 100))
    strength = (
        "strong" if sig["decay_factor"] >= 0.67
        else "moderate" if sig["decay_factor"] >= 0.33
        else "weak"
    )
    return (
        f"  - {sig['ticker']}: EPS surprise {sign}{sig['surprise_pct']}% on "
        f"{sig['event_date']} ({sig['days_since']}d ago) — PEAD {strength} "
        f"{sig['direction']} (decay {decay_pct}%)"
    )


def build_pead_block(tickers: list[str], now: datetime | None = None) -> str:
    """Render the PEAD prompt block for the universe. Empty string when
    the flag is off, no key is set, or no ticker has a usable event in
    the window.
    """
    if not flags.PEAD_ENABLED:
        return ""
    if not tickers:
        return ""
    now = now or datetime.now(UTC)
    seen: set[str] = set()
    signals: list[dict] = []
    for t in tickers:
        key = (t or "").upper()
        if not key or key in seen:
            continue
        seen.add(key)
        sig = compute_pead_signal(key, now=now)
        if sig is not None:
            signals.append(sig)
    if not signals:
        logger.info("pead_scan: tickers=%d, with_events=0 (empty block)",
                    len(seen))
        return ""
    # Freshest first, so the strongest-decay rows surface above the fold.
    signals.sort(key=lambda s: s["days_since"])
    rows = [_render_row(s) for s in signals[:_RENDER_CAP]]
    header = (
        "## 12. Post-earnings drift (30-day window)\n"
        + "\n".join(rows)
        + "\n\nPEAD is the slow drift in the direction of an earnings "
        "surprise after the event-day move. Tilt UP on POSITIVE rows and "
        "DOWN on NEGATIVE rows, scaled by the decay% - a 90%-decay row "
        "should move the weight more than a 10%-decay row. Signal is "
        "zero past day 30. This is additive to your news-driven thesis, "
        "not a replacement for it."
    )
    logger.info("pead_block rendered: tickers=%d rows=%d",
                len(tickers), len(rows))
    return header
