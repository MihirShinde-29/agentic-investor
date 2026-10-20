"""Fundamentals + catalyst (arm H).

Scope note: the flag docstring originally promised a full SEC EDGAR
10-K/10-Q/8-K RAG with HyDE retrieval. That's 1-2 weeks of tuning
(chunking, embeddings, retrieval depth) and shipping it half-done
adds noise, not signal. This module ships the signal-source half
without the retrieval half - the full-text RAG is a follow-up.

Four axes, all daily-cached under .cache/fundamentals/:
  1. Finnhub /stock/metric - P/E TTM, D/E, net margin, ROE, EPS 5y
     growth. Trimmed to the keys we actually use.
  2. Finnhub /calendar/earnings next 30 days - picks nearest future
     event. Pairs with arm F's post-event PEAD read.
  3. Finnhub /stock/insider-transactions last 30 days - nets buy
     value against sell value + insider count.
  4. SEC EDGAR 10-K / 10-Q / 8-K listing (last 30 days) - form,
     date, URL. No full-text retrieval; listing alone is a signal.

Flag: AGENTIC_FUNDAMENTALS_CATALYST_ENABLED (off by default).
"""

import gzip
import json
import logging
import os
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

from agentic_investor.config import get_settings
from agentic_investor.flags import flags

logger = logging.getLogger(__name__)

CACHE_DIR = Path(".cache") / "fundamentals"
_FINNHUB_METRIC_URL = "https://finnhub.io/api/v1/stock/metric"
_FINNHUB_EARNINGS_URL = "https://finnhub.io/api/v1/calendar/earnings"
_FINNHUB_INSIDER_URL = "https://finnhub.io/api/v1/stock/insider-transactions"
_EDGAR_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
_EDGAR_SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
_UPCOMING_EARNINGS_LOOKAHEAD_DAYS = 30
_INSIDER_LOOKBACK_DAYS = 30
_EDGAR_LOOKBACK_DAYS = 30
_EDGAR_FORMS = {"10-K", "10-Q", "8-K"}
_HTTP_TIMEOUT_SEC = 6.0
_EDGAR_MIN_INTERVAL_SEC = 0.11  # SEC asks for <= 10 req/sec
_RENDER_CAP = 10


# --- caching helpers --------------------------------------------------


def _cache_path(kind: str, ticker: str, day: str) -> Path:
    safe = ticker.upper().replace("/", "_")
    return CACHE_DIR / f"{kind}_{safe}_{day}.json"


def _load_cached(kind: str, ticker: str, day: str):
    p = _cache_path(kind, ticker, day)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _save_cached(kind: str, ticker: str, day: str, payload) -> None:
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        _cache_path(kind, ticker, day).write_text(
            json.dumps(payload), encoding="utf-8",
        )
    except OSError as e:
        logger.debug("fundamentals cache write failed for %s: %s", ticker, e)


def _http_get_json(url: str, headers: dict | None = None):
    req = urllib.request.Request(url, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=_HTTP_TIMEOUT_SEC) as r:  # noqa: S310
            raw = r.read()
            # SEC's edge started returning company_tickers.json with
            # Content-Encoding: gzip on 2026-10. urllib does not
            # auto-decompress, so decoding the gzipped bytes as UTF-8
            # fails on the 0x1f 0x8b magic. Detect the magic (reliable
            # across proxies that may strip the header) and gunzip.
            enc = (r.headers.get("Content-Encoding") or "").lower()
            if enc == "gzip" or raw[:2] == b"\x1f\x8b":
                raw = gzip.decompress(raw)
            return json.loads(raw.decode("utf-8"))
    except (OSError, json.JSONDecodeError, ValueError) as e:
        # Warn so a persistent Finnhub/EDGAR outage shows up in
        # experiment.out instead of silently rendering empty arm-H
        # blocks all day.
        logger.warning("http fetch failed for %s: %s", url, e)
        return None


# --- Finnhub metric ---------------------------------------------------


_METRIC_KEYS: tuple[tuple[str, str, str], ...] = (
    ("peTTM", "P/E TTM", "{:.1f}"),
    ("pbQuarterly", "P/B", "{:.2f}"),
    ("psTTM", "P/S TTM", "{:.2f}"),
    ("totalDebt/totalEquityQuarterly", "D/E", "{:.2f}"),
    ("netProfitMarginTTM", "net margin", "{:.1f}%"),
    ("roeTTM", "ROE TTM", "{:.1f}%"),
    ("epsGrowth5Y", "EPS growth 5y", "{:.1f}%"),
    ("revenueGrowthTTMYoy", "rev growth YoY", "{:.1f}%"),
)


def _fetch_metric(ticker: str, api_key: str) -> dict | None:
    """One Finnhub call per ticker. Returns the trimmed metric dict,
    not the whole 133-field blob."""
    qs = urllib.parse.urlencode({
        "symbol": ticker.upper(), "metric": "all", "token": api_key,
    })
    payload = _http_get_json(f"{_FINNHUB_METRIC_URL}?{qs}")
    if not payload:
        return None
    metric = payload.get("metric") if isinstance(payload, dict) else None
    if not isinstance(metric, dict):
        return None
    trimmed: dict[str, float] = {}
    for key, _label, _fmt in _METRIC_KEYS:
        v = metric.get(key)
        if isinstance(v, (int, float)):
            trimmed[key] = float(v)
    return trimmed


def _metric_for(ticker: str, now: datetime) -> dict | None:
    s = get_settings()
    api_key = s.finnhub_api_key or os.environ.get("FINNHUB_API_KEY")
    if not api_key:
        return None
    day = now.date().isoformat()
    cached = _load_cached("metric", ticker, day)
    if cached is not None:
        return cached if cached else None
    trimmed = _fetch_metric(ticker, api_key)
    if trimmed is None:
        return None
    _save_cached("metric", ticker, day, trimmed)
    return trimmed


# --- upcoming earnings -----------------------------------------------


def _fetch_upcoming_earnings(ticker: str, api_key: str, now: datetime
                              ) -> dict | None:
    frm = now.date().isoformat()
    to = (now.date() + timedelta(days=_UPCOMING_EARNINGS_LOOKAHEAD_DAYS)
          ).isoformat()
    qs = urllib.parse.urlencode({
        "from": frm, "to": to, "symbol": ticker.upper(), "token": api_key,
    })
    payload = _http_get_json(f"{_FINNHUB_EARNINGS_URL}?{qs}")
    if not payload:
        return None
    events = payload.get("earningsCalendar") if isinstance(payload, dict) else None
    if not isinstance(events, list) or not events:
        return {"has_event": False}
    future_events: list[dict] = []
    for ev in events:
        if not isinstance(ev, dict):
            continue
        d_raw = ev.get("date")
        try:
            d = date.fromisoformat(str(d_raw)[:10])
        except (ValueError, TypeError):
            continue
        if d < now.date():
            continue
        future_events.append({
            "date": d.isoformat(),
            "days_until": (d - now.date()).days,
            "eps_estimate": ev.get("epsEstimate"),
            "revenue_estimate": ev.get("revenueEstimate"),
            "hour": ev.get("hour"),
        })
    if not future_events:
        return {"has_event": False}
    future_events.sort(key=lambda e: e["days_until"])
    return {"has_event": True, "next": future_events[0]}


def _upcoming_earnings_for(ticker: str, now: datetime) -> dict | None:
    s = get_settings()
    api_key = s.finnhub_api_key or os.environ.get("FINNHUB_API_KEY")
    if not api_key:
        return None
    day = now.date().isoformat()
    cached = _load_cached("upcoming", ticker, day)
    if cached is not None:
        return cached
    out = _fetch_upcoming_earnings(ticker, api_key, now)
    if out is not None:
        _save_cached("upcoming", ticker, day, out)
    return out


# --- insider transactions --------------------------------------------


def _fetch_insider(ticker: str, api_key: str, now: datetime) -> dict | None:
    frm = (now.date() - timedelta(days=_INSIDER_LOOKBACK_DAYS)).isoformat()
    to = now.date().isoformat()
    qs = urllib.parse.urlencode({
        "symbol": ticker.upper(), "from": frm, "to": to, "token": api_key,
    })
    payload = _http_get_json(f"{_FINNHUB_INSIDER_URL}?{qs}")
    if not payload:
        return None
    data = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(data, list):
        return None
    buy_value = 0.0
    sell_value = 0.0
    insiders: set[str] = set()
    for row in data:
        if not isinstance(row, dict):
            continue
        change = row.get("change")
        price = row.get("transactionPrice") or row.get("transactionCode")
        try:
            qty = float(change)
            px = float(price) if isinstance(price, (int, float)) else 0.0
        except (TypeError, ValueError):
            continue
        value = qty * px
        if qty > 0 and px > 0:
            buy_value += value
        elif qty < 0 and px > 0:
            sell_value += abs(value)
        name = row.get("name")
        if isinstance(name, str) and name:
            insiders.add(name)
    net = buy_value - sell_value
    return {
        "buy_usd": round(buy_value, 2),
        "sell_usd": round(sell_value, 2),
        "net_usd": round(net, 2),
        "n_insiders": len(insiders),
        "n_transactions": len(data),
    }


def _insider_for(ticker: str, now: datetime) -> dict | None:
    s = get_settings()
    api_key = s.finnhub_api_key or os.environ.get("FINNHUB_API_KEY")
    if not api_key:
        return None
    day = now.date().isoformat()
    cached = _load_cached("insider", ticker, day)
    if cached is not None:
        return cached
    out = _fetch_insider(ticker, api_key, now)
    if out is not None:
        _save_cached("insider", ticker, day, out)
    return out


# --- SEC EDGAR filings listing ---------------------------------------
# Shared ticker->CIK map, fetched once per day. EDGAR requires a
# descriptive User-Agent per their fair-access policy; we read it
# from settings.sec_edgar_user_agent.


_ticker_cik_cache: dict[str, int] | None = None
_ticker_cik_fetched: date | None = None
_last_edgar_call = 0.0


def _edgar_headers() -> dict:
    return {"User-Agent": get_settings().sec_edgar_user_agent,
            "Accept-Encoding": "gzip, deflate"}


def _edgar_rate_limit() -> None:
    """SEC asks for <= 10 req/sec. Honor it per-process."""
    global _last_edgar_call
    now = time.monotonic()
    elapsed = now - _last_edgar_call
    if elapsed < _EDGAR_MIN_INTERVAL_SEC:
        time.sleep(_EDGAR_MIN_INTERVAL_SEC - elapsed)
    _last_edgar_call = time.monotonic()


def _load_ticker_cik_map(now: datetime) -> dict[str, int]:
    """Returns {TICKER: cik_int}. One daily SEC round-trip, then
    cached in-process for the rest of the day."""
    global _ticker_cik_cache, _ticker_cik_fetched
    today = now.date()
    if _ticker_cik_cache and _ticker_cik_fetched == today:
        return _ticker_cik_cache
    _edgar_rate_limit()
    payload = _http_get_json(_EDGAR_TICKERS_URL, headers=_edgar_headers())
    if not isinstance(payload, dict):
        return {}
    out: dict[str, int] = {}
    for row in payload.values():
        if not isinstance(row, dict):
            continue
        t = str(row.get("ticker", "")).upper()
        c = row.get("cik_str")
        if not t or not isinstance(c, int):
            continue
        out[t] = c
    _ticker_cik_cache = out
    _ticker_cik_fetched = today
    return out


def _fetch_recent_filings(cik: int, now: datetime) -> list[dict]:
    """Return 10-K/10-Q/8-K filings in the last 30 days for this CIK."""
    _edgar_rate_limit()
    url = _EDGAR_SUBMISSIONS_URL.format(cik=cik)
    payload = _http_get_json(url, headers=_edgar_headers())
    if not isinstance(payload, dict):
        return []
    recent = payload.get("filings", {}).get("recent", {}) or {}
    forms = recent.get("form") or []
    dates = recent.get("filingDate") or []
    accs = recent.get("accessionNumber") or []
    docs = recent.get("primaryDocument") or []
    out: list[dict] = []
    cutoff = now.date() - timedelta(days=_EDGAR_LOOKBACK_DAYS)
    for i, form in enumerate(forms):
        if form not in _EDGAR_FORMS:
            continue
        try:
            fd = date.fromisoformat(dates[i])
        except (ValueError, IndexError, TypeError):
            continue
        if fd < cutoff:
            continue
        acc = str(accs[i]).replace("-", "") if i < len(accs) else ""
        doc = docs[i] if i < len(docs) else ""
        url_f = (
            f"https://www.sec.gov/Archives/edgar/data/{cik}/"
            f"{acc}/{doc}" if acc and doc else ""
        )
        out.append({
            "form": form,
            "date": fd.isoformat(),
            "days_ago": (now.date() - fd).days,
            "url": url_f,
        })
    out.sort(key=lambda f: f["days_ago"])
    return out


def _filings_for(ticker: str, now: datetime) -> list[dict] | None:
    day = now.date().isoformat()
    cached = _load_cached("filings", ticker, day)
    if cached is not None:
        return cached if isinstance(cached, list) else None
    cik_map = _load_ticker_cik_map(now)
    cik = cik_map.get(ticker.upper())
    if cik is None:
        _save_cached("filings", ticker, day, [])
        return []
    filings = _fetch_recent_filings(cik, now)
    _save_cached("filings", ticker, day, filings)
    return filings


# --- composite per-ticker view ---------------------------------------


@dataclass
class CatalystRow:
    ticker: str
    metric: dict[str, float] = field(default_factory=dict)
    upcoming: dict | None = None
    insider: dict | None = None
    filings: list[dict] = field(default_factory=list)

    def catalyst_score(self) -> int:
        """How hot is this ticker right now? Used only for sorting the
        prompt-block rows so the strongest catalysts surface first.
        Not shown to the LLM."""
        score = 0
        if self.upcoming and self.upcoming.get("has_event"):
            days = (self.upcoming.get("next") or {}).get("days_until", 999)
            if days <= 7:
                score += 10
            elif days <= 14:
                score += 5
        for f in self.filings:
            if f["form"] == "8-K":
                score += 3 if f["days_ago"] <= 3 else 1
            elif f["form"] in ("10-K", "10-Q"):
                score += 2 if f["days_ago"] <= 7 else 1
        if self.insider:
            net = self.insider.get("net_usd") or 0.0
            if abs(net) > 1_000_000:
                score += 2
        return score


def _collect_row(ticker: str, now: datetime) -> CatalystRow:
    row = CatalystRow(ticker=ticker.upper())
    m = _metric_for(ticker, now)
    if m is not None:
        row.metric = m
    u = _upcoming_earnings_for(ticker, now)
    if u is not None:
        row.upcoming = u
    i = _insider_for(ticker, now)
    if i is not None:
        row.insider = i
    f = _filings_for(ticker, now)
    if f is not None:
        row.filings = f
    return row


# --- prompt block renderer -------------------------------------------


def _format_metric(metric: dict[str, float]) -> str:
    parts: list[str] = []
    for key, label, fmt in _METRIC_KEYS:
        v = metric.get(key)
        if v is None:
            continue
        parts.append(f"{label} {fmt.format(v)}")
    return ", ".join(parts) if parts else "(no metric data)"


def _format_upcoming(upcoming: dict | None) -> str:
    if not upcoming or not upcoming.get("has_event"):
        return ""
    nxt = upcoming.get("next") or {}
    days = nxt.get("days_until")
    est = nxt.get("eps_estimate")
    tail = f"EPS est {est}" if est is not None else "no est"
    return f"next earnings in {days}d ({tail})"


def _format_insider(insider: dict | None) -> str:
    if not insider or insider.get("n_transactions", 0) == 0:
        return ""
    net = insider.get("net_usd") or 0.0
    direction = "net BUY" if net > 0 else "net SELL" if net < 0 else "flat"
    return (
        f"insider 30d: {direction} "
        f"${abs(net):,.0f} across {insider.get('n_insiders', 0)} insiders"
    )


def _format_filings(filings: list[dict]) -> str:
    if not filings:
        return ""
    recent = filings[:3]
    parts = [f"{f['form']} {f['date']} ({f['days_ago']}d ago)"
             for f in recent]
    tail = ""
    if len(filings) > len(recent):
        tail = f" +{len(filings) - len(recent)} more"
    return "recent filings: " + "; ".join(parts) + tail


def _render_row(row: CatalystRow) -> str:
    lines = [f"  - {row.ticker}"]
    bits: list[str] = []
    bits.append(_format_metric(row.metric))
    for extra in (_format_upcoming(row.upcoming),
                  _format_insider(row.insider),
                  _format_filings(row.filings)):
        if extra:
            bits.append(extra)
    body = " | ".join(bits)
    return f"{lines[0]}: {body}"


def build_fundamentals_catalyst_block(tickers: list[str],
                                       now: datetime | None = None) -> str:
    """Prompt entry point for arm H. Empty when flag off, no Finnhub
    key, or every lookup produced zero signal."""
    if not flags.FUNDAMENTALS_CATALYST_ENABLED:
        return ""
    universe = sorted({(t or "").upper() for t in tickers if t})
    universe = [t for t in universe if t]
    if not universe:
        return ""
    now = now or datetime.now(UTC)
    rows: list[CatalystRow] = []
    for t in universe:
        row = _collect_row(t, now)
        # Skip the row if literally nothing came back - saves prompt
        # tokens for tickers Finnhub+EDGAR had no data on.
        if (not row.metric and not row.upcoming
                and not row.insider and not row.filings):
            continue
        rows.append(row)
    if not rows:
        return ""
    rows.sort(key=lambda r: r.catalyst_score(), reverse=True)
    body = [_render_row(r) for r in rows[:_RENDER_CAP]]
    header = (
        "## 14. Fundamentals + near-term catalysts (arm H)\n"
        + "\n".join(body)
        + "\n\nFundamentals set the baseline (quality / leverage / margin). "
        "Catalysts are the near-term drivers: imminent earnings, fresh "
        "8-K filings, and clustered insider buying/selling. SEC filings "
        "are listed with their primary-doc URL; the full-text RAG path "
        "is deferred. Weigh fundamentals as a slow-moving background "
        "and catalysts as event-driven overlays."
    )
    logger.info("fundamentals_catalyst rendered: tickers=%d rows=%d",
                len(universe), len(rows))
    return header
