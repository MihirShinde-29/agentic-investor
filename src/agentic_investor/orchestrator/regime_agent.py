"""M10 regime agent (arm G).

Rules-based 4-class classifier bolted on top of the baseline
regime.py. Behind AGENTIC_REGIME_AGENT_ENABLED=1 it adds a second
block to the allocator fast tail with a BULL/SIDEWAYS/BEAR/CRASH
label and a suggested risk posture. Doesn't mutate StrategyProfile
- the nudge is prompt-side only so arm-level replay stays clean
with the flag off.

Signals:
  - VIX (yfinance ^VIX)
  - 10Y / 2Y / 3M Treasury yields (FRED DGS10, DGS2, DGS3MO)
  - Fed funds (FRED DFF)
  - Moody's BAA + AAA -> BAA-AAA spread (credit-stress gauge)
  - 11 SPDR sector ETFs, 20d return minus SPY 20d = relative strength

Classifier (first match wins; crash and bear check before bull so
missing signals can't accidentally land in BULL):
  CRASH    VIX>40 OR (VIX>30 AND 10Y-2Y inverted AND BAA-AAA>2.0pp)
  BEAR     VIX>25 OR (10Y-2Y inverted AND avg RS<0 AND SPY 20d<0)
  BULL     VIX<18 AND 10Y-2Y>0 AND avg RS>0 AND SPY 20d>0 AND
           >=7/11 sectors beating SPY
  SIDEWAYS fallback
  UNKNOWN  nothing fetched -> empty block

Posture (prompt-only hint): BULL -> aggressive, SIDEWAYS/UNKNOWN ->
moderate, BEAR -> conservative, CRASH -> conservative with a cash
floor >=50% line.

Daily cache for every FRED series at .cache/regime/.
"""

import json
import logging
import os
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Literal

from agentic_investor.config import get_settings
from agentic_investor.flags import flags

logger = logging.getLogger(__name__)

CACHE_DIR = Path(".cache") / "regime"
_FRED_URL = "https://api.stlouisfed.org/fred/series/observations"
# FRED timeouts went from occasional to daily when the api.stlouisfed.org
# edge got slower on 2026-10. 6s was tight even on a cold DNS. 15s plus
# two short retries covers the recurring tail while still bounding the
# regime fetch under a minute even if every series times out.
_HTTP_TIMEOUT_SEC = 15.0
_FRED_RETRIES = 2
_FRED_BACKOFF_SEC = 1.5

RegimeLabel = Literal["BULL", "SIDEWAYS", "BEAR", "CRASH", "UNKNOWN"]

_SPDR_SECTORS: tuple[str, ...] = (
    "XLB", "XLC", "XLE", "XLF", "XLI", "XLK",
    "XLP", "XLRE", "XLU", "XLV", "XLY",
)

# Classifier thresholds. Promoted here so each one is a knob the dial
# can be nudged on without hunting through code. If any of these turn
# out to under- or over-fire during the Mon-Fri launch window, this is
# where to look first.
_CRASH_VIX = 40.0
_CRASH_VIX_SECONDARY = 30.0
_CRASH_CREDIT_SPREAD_PP = 2.0
_BEAR_VIX = 25.0
_BULL_VIX_MAX = 18.0
_BULL_SECTOR_BREADTH_MIN = 7  # of 11


@dataclass
class RegimeSnapshot:
    """Everything the classifier saw, so the prompt block can show its
    work. All fields optional - a failing fetch becomes None, and the
    classifier reads None as "no vote" (not as zero)."""

    label: RegimeLabel
    posture: Literal["aggressive", "moderate", "conservative"]
    rationale: str

    vix: float | None = None
    y10: float | None = None
    y2: float | None = None
    y3m: float | None = None
    fed_funds: float | None = None
    baa: float | None = None
    aaa: float | None = None
    spy_20d_pct: float | None = None
    sector_rs: dict[str, float] = field(default_factory=dict)

    @property
    def curve_10_2_bps(self) -> float | None:
        if self.y10 is None or self.y2 is None:
            return None
        return (self.y10 - self.y2) * 100.0

    @property
    def curve_10_3m_bps(self) -> float | None:
        if self.y10 is None or self.y3m is None:
            return None
        return (self.y10 - self.y3m) * 100.0

    @property
    def credit_spread_pp(self) -> float | None:
        if self.baa is None or self.aaa is None:
            return None
        return self.baa - self.aaa

    @property
    def sector_breadth(self) -> int:
        return sum(1 for v in self.sector_rs.values() if v > 0)


# --- FRED --------------------------------------------------------------


def _fred_cache_path(series: str, day: str) -> Path:
    return CACHE_DIR / f"fred_{series}_{day}.json"


def _load_cached_fred(series: str, day: str) -> float | None:
    p = _fred_cache_path(series, day)
    if not p.exists():
        return None
    try:
        payload = json.loads(p.read_text(encoding="utf-8"))
        val = payload.get("value")
        return float(val) if val is not None else None
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        return None


def _save_cached_fred(series: str, day: str, value: float) -> None:
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        _fred_cache_path(series, day).write_text(
            json.dumps({"value": value}), encoding="utf-8",
        )
    except OSError as e:
        logger.debug("fred cache write failed for %s: %s", series, e)


def _fetch_fred(series: str, api_key: str) -> float | None:
    """Most recent observation for `series`. FRED sometimes returns
    "." for missing days, which we skip over so the response is the
    most recent *real* print, not a hole.

    Retries once on timeout/OSError with a short linear backoff - the
    api.stlouisfed.org edge recovers within a second or two, and a
    second attempt on the same tick saves having to wait for the next
    regime regen with stale cached data.
    """
    qs = urllib.parse.urlencode({
        "series_id": series, "api_key": api_key, "file_type": "json",
        "sort_order": "desc", "limit": 7,
    })
    url = f"{_FRED_URL}?{qs}"
    payload = None
    last_err: Exception | None = None
    for attempt in range(_FRED_RETRIES + 1):
        try:
            with urllib.request.urlopen(url, timeout=_HTTP_TIMEOUT_SEC) as r:  # noqa: S310
                payload = json.loads(r.read().decode("utf-8"))
            break
        except (OSError, json.JSONDecodeError, ValueError) as e:
            last_err = e
            if attempt < _FRED_RETRIES:
                time.sleep(_FRED_BACKOFF_SEC * (attempt + 1))
                continue
    if payload is None:
        # Promoted to warning on 2026-10-19 so a FRED outage surfaces
        # in experiment.out; UNKNOWN regime labels alone are too easy
        # to miss on a scan.
        logger.warning(
            "fred fetch failed for %s (after %d attempts): %s",
            series, _FRED_RETRIES + 1, last_err,
        )
        return None
    for obs in payload.get("observations", []) or []:
        v = obs.get("value")
        if v in (None, "", "."):
            continue
        try:
            return float(v)
        except (TypeError, ValueError):
            continue
    return None


def _fred_series(series: str, now: datetime) -> float | None:
    """Cached FRED-series read. None when no key is set or every
    retrieval path failed."""
    s = get_settings()
    api_key = s.fred_api_key or os.environ.get("FRED_API_KEY")
    if not api_key:
        return None
    day = now.date().isoformat()
    cached = _load_cached_fred(series, day)
    if cached is not None:
        return cached
    val = _fetch_fred(series, api_key)
    if val is not None:
        _save_cached_fred(series, day, val)
    return val


# --- market data (yfinance via existing wrapper) ----------------------


def _last_vix() -> float | None:
    try:
        from agentic_investor.tools.market import fetch_ohlcv
        df = fetch_ohlcv("^VIX", period="1mo", interval="1d")
        if df is None or df.empty:
            return None
        return float(df["Close"].iloc[-1])
    except Exception as e:  # noqa: BLE001
        logger.debug("regime_agent: vix fetch failed: %s", e)
        return None


def _twenty_day_return(ticker: str) -> float | None:
    try:
        from agentic_investor.tools.market import fetch_ohlcv
        df = fetch_ohlcv(ticker, period="2mo", interval="1d")
        if df is None or df.empty or len(df) < 20:
            return None
        close = df["Close"].astype(float)
        return float((close.iloc[-1] / close.iloc[-20] - 1.0) * 100.0)
    except Exception as e:  # noqa: BLE001
        logger.debug("regime_agent: %s 20d return failed: %s", ticker, e)
        return None


def _sector_relative_strength(spy_20d: float | None) -> dict[str, float]:
    """Per-sector 20-day return minus SPY's 20-day return. Sectors that
    yfinance can't fetch are dropped silently - "no data" is not a
    bearish vote."""
    if spy_20d is None:
        return {}
    rs: dict[str, float] = {}
    for etf in _SPDR_SECTORS:
        r = _twenty_day_return(etf)
        if r is not None:
            rs[etf] = round(r - spy_20d, 2)
    return rs


# --- classifier ---------------------------------------------------------


def _classify(snap: RegimeSnapshot) -> tuple[RegimeLabel, str]:
    """Returns (label, rationale). Order matters: crash and bear gates
    are checked first so a panic market can never land in BULL just
    because a few signals are missing."""
    reasons: list[str] = []
    vix = snap.vix
    curve = snap.curve_10_2_bps
    credit = snap.credit_spread_pp
    breadth = snap.sector_breadth
    spy_20d = snap.spy_20d_pct
    avg_rs = (
        sum(snap.sector_rs.values()) / len(snap.sector_rs)
        if snap.sector_rs else None
    )

    # CRASH
    if vix is not None and vix > _CRASH_VIX:
        return "CRASH", f"VIX {vix:.1f} > {_CRASH_VIX} - panic signal"
    if (vix is not None and vix > _CRASH_VIX_SECONDARY
            and curve is not None and curve < 0
            and credit is not None and credit > _CRASH_CREDIT_SPREAD_PP):
        return (
            "CRASH",
            f"VIX {vix:.1f}>{_CRASH_VIX_SECONDARY} + curve "
            f"{curve:+.0f}bps inverted + BAA-AAA {credit:.2f}pp > "
            f"{_CRASH_CREDIT_SPREAD_PP}pp",
        )

    # BEAR
    if vix is not None and vix > _BEAR_VIX:
        return "BEAR", f"VIX {vix:.1f} > {_BEAR_VIX} - elevated vol"
    if (curve is not None and curve < 0
            and avg_rs is not None and avg_rs < 0
            and spy_20d is not None and spy_20d < 0):
        return (
            "BEAR",
            f"curve {curve:+.0f}bps inverted + avg sector RS "
            f"{avg_rs:+.2f}% + SPY 20d {spy_20d:+.1f}%",
        )

    # BULL (all signals must be present AND aligned)
    all_present = (vix is not None and curve is not None
                   and avg_rs is not None and spy_20d is not None
                   and bool(snap.sector_rs))
    if all_present and (vix < _BULL_VIX_MAX and curve > 0
                        and avg_rs > 0 and spy_20d > 0
                        and breadth >= _BULL_SECTOR_BREADTH_MIN):
        return (
            "BULL",
            f"VIX {vix:.1f}<{_BULL_VIX_MAX}, curve {curve:+.0f}bps, "
            f"avg RS {avg_rs:+.2f}%, SPY 20d {spy_20d:+.1f}%, "
            f"{breadth}/11 sectors beating SPY",
        )

    # SIDEWAYS fallback. Only degrade to UNKNOWN when nothing survived.
    survived = [x for x in (vix, curve, avg_rs, spy_20d) if x is not None]
    if not survived and not snap.sector_rs:
        return "UNKNOWN", "no macro signals available"
    reasons.append("mixed / no clear regime signal")
    return "SIDEWAYS", "; ".join(reasons)


def _posture_for(label: RegimeLabel) -> Literal[
        "aggressive", "moderate", "conservative"]:
    if label == "BULL":
        return "aggressive"
    if label in ("BEAR", "CRASH"):
        return "conservative"
    return "moderate"  # SIDEWAYS and UNKNOWN


# --- top-level fetch + render ------------------------------------------


def build_regime_snapshot(now: datetime | None = None) -> RegimeSnapshot:
    """Pull every signal, classify, return the snapshot. Pure data +
    classifier; prompt rendering is separate so EOD / dashboards can
    read the structured fields without parsing text."""
    now = now or datetime.now(UTC)
    snap = RegimeSnapshot(label="UNKNOWN", posture="moderate", rationale="")
    snap.vix = _last_vix()
    snap.y10 = _fred_series("DGS10", now)
    snap.y2 = _fred_series("DGS2", now)
    snap.y3m = _fred_series("DGS3MO", now)
    snap.fed_funds = _fred_series("DFF", now)
    snap.baa = _fred_series("BAA", now)
    snap.aaa = _fred_series("AAA", now)
    snap.spy_20d_pct = _twenty_day_return("SPY")
    snap.sector_rs = _sector_relative_strength(snap.spy_20d_pct)
    label, rationale = _classify(snap)
    snap.label = label
    snap.rationale = rationale
    snap.posture = _posture_for(label)
    return snap


def _render_snapshot(snap: RegimeSnapshot) -> str:
    lines = [
        "## 2b. Macro regime classifier (M10, arm G)",
        f"- regime: **{snap.label}** -> suggested posture: **{snap.posture}**",
        f"- rationale: {snap.rationale}",
    ]
    detail: list[str] = []
    if snap.vix is not None:
        detail.append(f"VIX={snap.vix:.1f}")
    if snap.curve_10_2_bps is not None:
        detail.append(f"10Y-2Y={snap.curve_10_2_bps:+.0f}bps")
    if snap.curve_10_3m_bps is not None:
        detail.append(f"10Y-3M={snap.curve_10_3m_bps:+.0f}bps")
    if snap.fed_funds is not None:
        detail.append(f"FedFunds={snap.fed_funds:.2f}%")
    if snap.credit_spread_pp is not None:
        detail.append(f"BAA-AAA={snap.credit_spread_pp:.2f}pp")
    if snap.spy_20d_pct is not None:
        detail.append(f"SPY20d={snap.spy_20d_pct:+.1f}%")
    if snap.sector_rs:
        detail.append(f"sector breadth={snap.sector_breadth}/11")
    if detail:
        lines.append("- signals: " + ", ".join(detail))
    if snap.sector_rs:
        top = sorted(snap.sector_rs.items(), key=lambda kv: kv[1], reverse=True)
        strong = ", ".join(f"{t} {v:+.1f}%" for t, v in top[:3])
        weak = ", ".join(f"{t} {v:+.1f}%" for t, v in top[-3:])
        lines.append(f"- strongest sectors (vs SPY): {strong}")
        lines.append(f"- weakest sectors (vs SPY): {weak}")
    # Posture guidance tacked on so the LLM sees the suggested bias
    # without us having to mutate the StrategyProfile.
    if snap.label == "CRASH":
        lines.append(
            "- posture guidance: raise cash to >=50%, prefer defensives "
            "(XLP/XLU/XLV) + short-duration Treasuries; AVOID high-beta."
        )
    elif snap.label == "BEAR":
        lines.append(
            "- posture guidance: trim beta, raise cash toward 40%, "
            "prefer quality balance-sheet names and defensives."
        )
    elif snap.label == "BULL":
        lines.append(
            "- posture guidance: lean risk-on, cash to profile floor, "
            "overweight sectors with positive relative strength above."
        )
    else:
        lines.append(
            "- posture guidance: hold profile default; "
            "watch VIX for a regime flip."
        )
    return "\n".join(lines)


def build_regime_agent_block(now: datetime | None = None) -> str:
    """The prompt-side entry point graph.py calls. Empty string when
    the flag is off or nothing meaningful was fetched."""
    if not flags.REGIME_AGENT_ENABLED:
        return ""
    try:
        snap = build_regime_snapshot(now=now)
    except Exception as e:  # noqa: BLE001
        logger.debug("regime_agent snapshot failed: %s", e)
        return ""
    if snap.label == "UNKNOWN":
        return ""
    logger.info(
        "regime_agent rendered: label=%s posture=%s breadth=%d/11",
        snap.label, snap.posture, snap.sector_breadth,
    )
    return _render_snapshot(snap)


def date_from_now(now: datetime) -> date:
    """Exposed for tests; kept small so the test module doesn't have
    to re-derive the date-key the cache uses."""
    return now.date()
