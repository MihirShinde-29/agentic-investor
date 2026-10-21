"""Grok + Google Trends composite (arm I).

Two axes, each ablatable via its own flag:
  - Grok (xAI) native X search for per-ticker sentiment + citations.
    One typed call per batch replaces the Reddit/PRAW path entirely.
  - Google Trends (pytrends) for raw search attention. 7-day mean
    + 24h-vs-prior-24h delta. 429s a lot - all failures degrade silently.

Point of running both: platform DIVERGENCE. Four quadrants on
(sentiment, attention):
    + / +   crowd long AND looking - mania risk, not edge
    + / 0   quiet positive - possibly the real signal
    - / +   attention on bad news - avoid
    0 / +   rising attention, no opinion - volatile tape

Flags: AGENTIC_SOCIAL_GROK_ENABLED, AGENTIC_SOCIAL_TRENDS_ENABLED.
Either off -> that axis skipped. Both off -> empty block. Grok also
has a per-UTC-day USD spend cap (AGENTIC_SOCIAL_GROK_DAILY_CAP_USD,
default $2) so a stuck retry loop can't drain the balance.

Cache: 15-min bucket on (sorted tickers, bucket) at
.cache/social/<hash>_<day>.json. The regen hot path within a news
batch reuses one Grok call.
"""

import hashlib
import json
import logging
import os
import time
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta as _timedelta
from pathlib import Path
from typing import Literal

import httpx
from pydantic import BaseModel, Field

from agentic_investor.config import get_settings
from agentic_investor.flags import flags

logger = logging.getLogger(__name__)

CACHE_DIR = Path(".cache") / "social"
# Responses endpoint - xAI retired `search_parameters` on chat/completions
# in Oct 2026 (returns 410 Gone). Live X search is now a tool on the
# Responses API: tools=[{type: "x_search", ...}] with structured output
# via text.format json_schema. See docs.x.ai/developers/tools/x-search.
_GROK_URL = "https://api.x.ai/v1/responses"
# grok-4-fast is the cheap-tier model with 128k context and $0.20 /
# $0.50 per 1M tokens - 10x cheaper than grok-4.7 for per-ticker
# sentiment classification, which doesn't need frontier reasoning.
# Tokens are already a rounding error next to the x_search tool fee;
# the model switch is defensive, the real spend knob is max_turns.
_GROK_MODEL = "grok-4-fast"
_GROK_TIMEOUT_SEC = 120.0
# Cap x_search's internal search iterations. The tool is billed per
# X item retrieved ($5 / 1k posts), not per call, so each extra
# search round compounds cost. 1 turn is enough for sentiment reads
# on 20+ tickers in a single-batch window; the previous unbounded
# default was pulling ~200 posts per call at ~$1.00/call.
_GROK_X_SEARCH_MAX_TURNS = 1
# Hard cap on posts the x_search tool retrieves per call. The $5/1k
# post billing meant an unconstrained 24h search on 15+ tickers was
# pulling ~300 posts/call = ~$1.50 real cost - unobservable in the
# ledger (cost_in_usd_ticks absent) and burned $13 on 2026-10-21
# before anyone noticed. 15 is enough for a top-of-day sentiment
# read; the model will cite the strongest 3 per ticker anyway.
_GROK_X_SEARCH_MAX_RESULTS = 15
_TRENDS_TIMEFRAME = "now 7-d"
_TRENDS_RETRIES = 2
_CACHE_TTL_MIN = 15
_RENDER_CAP = 12

# Token prices for grok-4-fast base tier (<128k context prompt). Only
# consulted when the API response omits cost_in_usd_ticks; the
# authoritative cost accounting reads that field directly. Verify at
# docs.x.ai/developers/models/grok-4-fast when migrating again.
_GROK_PRICE_IN_PER_M = 0.20
_GROK_PRICE_OUT_PER_M = 0.50
# Per-call fallback for the x_search tool fee when the response omits
# cost accounting. $0.20 was the original estimate (40 posts * $5/1k)
# but the 2026-10-21 reconciliation vs. the xAI billing dashboard
# showed real fetch volume averaged ~300 posts/call at the 24h/no-cap
# config, so the actual cost was ~$1.50/call and the daily cap was
# never biting. With max_results=15 the realistic cost drops back to
# $0.075/call, but we keep the fallback pessimistic so the cap bites
# early rather than late when cost_in_usd_ticks still can't be read.
_GROK_PRICE_SEARCH_PER_CALL = 1.50

# `cost_in_usd_ticks` is scaled by 10^10 - 1 USD = 10,000,000,000 ticks
# per docs.x.ai/developers/cost-tracking. Divide the field value by
# this to get real dollars.
_GROK_TICKS_PER_USD = 10_000_000_000

# JSON schema for the typed Grok response. Hand-rolled with
# additionalProperties: false so xAI's strict mode accepts it; mirrors
# SocialBatch / TickerSentiment above.
_GROK_RESPONSE_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["tickers"],
    "properties": {
        "tickers": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["ticker", "sentiment", "confidence",
                             "summary", "citations"],
                "properties": {
                    "ticker": {"type": "string"},
                    "sentiment": {"type": "number",
                                   "minimum": -1.0, "maximum": 1.0},
                    "confidence": {"type": "number",
                                    "minimum": 0.0, "maximum": 1.0},
                    "summary": {"type": "string", "maxLength": 240},
                    "citations": {"type": "array",
                                   "items": {"type": "string"}},
                },
            },
        },
    },
}


# --- schemas -----------------------------------------------------------


class TickerSentiment(BaseModel):
    ticker: str
    sentiment: float = Field(..., ge=-1.0, le=1.0,
                             description="Signed sentiment in [-1, +1]. "
                             "-1 = heavily bearish, +1 = heavily bullish, "
                             "0 = no clear read.")
    confidence: float = Field(..., ge=0.0, le=1.0,
                              description="How much the model trusts the "
                              "sentiment reading. Low confidence should "
                              "not be treated as 0.")
    summary: str = Field(..., max_length=240,
                         description="One sentence on what X posts are "
                         "saying about this ticker.")
    citations: list[str] = Field(default_factory=list,
                                 description="X post URLs supporting the "
                                 "read, up to 3.")


class SocialBatch(BaseModel):
    """Grok's typed response per batch of tickers."""
    tickers: list[TickerSentiment] = Field(default_factory=list)


@dataclass
class CompositeSignal:
    """Merged per-ticker view for the prompt block renderer."""
    ticker: str
    grok_sentiment: float | None = None
    grok_confidence: float | None = None
    grok_summary: str = ""
    trends_7d_avg: float | None = None
    trends_24h_delta_pct: float | None = None
    divergence_tag: Literal[
        "ALIGNED_BULLISH", "ALIGNED_BEARISH", "QUIET_POSITIVE",
        "ATTENTION_ON_BAD_NEWS", "CURIOSITY_NO_OPINION", "NEUTRAL",
    ] = "NEUTRAL"


# --- caching -----------------------------------------------------------


def _cache_key(tickers: tuple[str, ...], now: datetime) -> str:
    bucket = (now.replace(second=0, microsecond=0, tzinfo=UTC)
              .timestamp()) // (_CACHE_TTL_MIN * 60)
    raw = f"{int(bucket)}|{'|'.join(tickers)}"
    return hashlib.sha1(raw.encode()).hexdigest()[:16]  # noqa: S324


def _cache_path(key: str, now: datetime) -> Path:
    return CACHE_DIR / f"{key}_{now.date().isoformat()}.json"


def _load_cached(key: str, now: datetime) -> dict | None:
    p = _cache_path(key, now)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _save_cached(key: str, now: datetime, payload: dict) -> None:
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        _cache_path(key, now).write_text(json.dumps(payload),
                                          encoding="utf-8")
    except OSError as e:
        logger.debug("social cache write failed: %s", e)


# --- xAI daily spend cap ---------------------------------------------
# One file per UTC day under the social cache dir. The cap check runs
# BEFORE every Grok call so a runaway retry loop can't drain the
# balance between regens; the actual usage from each response is
# appended AFTER so the next check reflects what was really spent.


def _spend_path(now: datetime) -> Path:
    return CACHE_DIR / f"xai_spend_{now.date().isoformat()}.json"


def _load_spend(now: datetime) -> float:
    p = _spend_path(now)
    if not p.exists():
        return 0.0
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return float(data.get("usd", 0.0))
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        return 0.0


def _save_spend(now: datetime, usd: float) -> None:
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        _spend_path(now).write_text(
            json.dumps({"usd": round(usd, 6),
                        "updated_at": now.isoformat()}),
            encoding="utf-8",
        )
    except OSError as e:
        logger.debug("xai spend ledger write failed: %s", e)


def _estimate_call_cost(usage: dict) -> float:
    """Price one Grok call in USD. Preferred source is the API-returned
    `cost_in_usd_ticks` which covers tokens AND tool fees in one
    authoritative number (1 USD = 1e10 ticks). Falls back to a token+
    search estimate from the counts if the field is absent (e.g. mock
    runs, rollback shim, response-shape drift). Keeps the fallback
    tolerant of both Responses-API (`input_tokens`) and legacy chat/
    completions (`prompt_tokens`) field names."""
    try:
        ticks = usage.get("cost_in_usd_ticks")
        if ticks is not None:
            return float(ticks) / _GROK_TICKS_PER_USD
    except (TypeError, ValueError):
        pass
    try:
        inp = int(usage.get("input_tokens",
                            usage.get("prompt_tokens", 0)) or 0)
        out = int(usage.get("output_tokens",
                            usage.get("completion_tokens", 0)) or 0)
    except (TypeError, ValueError):
        inp = out = 0
    tokens_cost = (inp * _GROK_PRICE_IN_PER_M
                   + out * _GROK_PRICE_OUT_PER_M) / 1_000_000
    return tokens_cost + _GROK_PRICE_SEARCH_PER_CALL


def _cap_reached(now: datetime) -> bool:
    """True iff the running day spend has hit or exceeded the cap. A
    cap of 0 disables the check entirely (opt-out for debugging)."""
    cap = flags.SOCIAL_GROK_DAILY_CAP_USD
    if cap <= 0:
        return False
    return _load_spend(now) >= cap


# --- Grok (xAI native X search) ---------------------------------------


def _grok_system() -> str:
    return (
        "You are a market social-sentiment reader. For each ticker in "
        "the user's list, search X for the last 24 hours of posts and "
        "return a typed JSON object matching the SocialBatch schema. "
        "Keep summaries one sentence. Prefer high-engagement posts; "
        "flag coordination / meme-driven activity in the summary. "
        "Return at most 3 citation URLs per ticker. Return a confidence "
        "near 0 when fewer than 3 relevant posts were found - do not "
        "fabricate confidence."
    )


def _grok_user(tickers: list[str], news_context: str | None) -> str:
    body = (
        f"Tickers to score: {', '.join(tickers)}\n\n"
        "For each one, return {ticker, sentiment, confidence, summary, "
        "citations}. Sentiment is in [-1, +1]; confidence is in [0, 1]. "
        "Output a single JSON object with a `tickers` array matching "
        "the SocialBatch schema. No extra prose."
    )
    if news_context:
        body += (
            f"\n\nCurrent news context (for disambiguation only, do NOT "
            f"let it leak into the sentiment score):\n{news_context[:1500]}"
        )
    return body


def _extract_output_text(body: dict) -> str | None:
    """Walk the Responses API `output` array and return the first
    assistant message's output_text. The array may also contain
    reasoning items (and tool_call items when tools fire), so filter
    by type rather than index."""
    for item in body.get("output", []) or []:
        if item.get("type") != "message":
            continue
        for c in item.get("content", []) or []:
            if c.get("type") == "output_text" and c.get("text"):
                return c["text"]
    return None


def _call_grok(tickers: list[str], news_context: str | None,
               now: datetime | None = None) -> SocialBatch | None:
    """Grok direct via the Responses API. Bypasses LiteLLM so we can
    pass the x_search tool and text.format json_schema in one shot.
    Returns None on any error, and also returns None without firing
    when the day's spend cap has already been reached."""
    s = get_settings()
    key = s.xai_api_key or os.environ.get("XAI_API_KEY")
    if not key:
        return None
    now = now or datetime.now(UTC)
    if _cap_reached(now):
        logger.info(
            "knob_fired name=xai_daily_cap arm=social spend=%.4f cap=%.2f",
            _load_spend(now), flags.SOCIAL_GROK_DAILY_CAP_USD,
        )
        return None
    # Cap x_search cost: one internal search turn, 24h window ending
    # now. xAI bills per X item retrieved (not per call), so letting
    # the tool take multiple rounds is where cost compounds. The 24h
    # window matches what the system prompt already asks the model
    # for ("last 24 hours of posts"); passing it as a tool filter
    # saves the model from pulling older posts the prompt would
    # anyway discard.
    # Same-day window: the x_search date filter is day-granular, so a
    # 24h window on an intraday regen is really "yesterday + today"
    # which drags in stale overnight chatter. Today-only still covers
    # pre-market via the morning hours and is half the search surface.
    _to_date = now.date().isoformat()
    _from_date = now.date().isoformat()
    payload = {
        "model": _GROK_MODEL,
        "input": [
            {"role": "system", "content": _grok_system()},
            {"role": "user", "content": _grok_user(tickers, news_context)},
        ],
        "tools": [{
            "type": "x_search",
            "max_turns": _GROK_X_SEARCH_MAX_TURNS,
            "max_search_results": _GROK_X_SEARCH_MAX_RESULTS,
            "from_date": _from_date,
            "to_date": _to_date,
        }],
        "text": {
            "format": {
                "type": "json_schema",
                "name": "SocialBatch",
                "schema": _GROK_RESPONSE_SCHEMA,
                "strict": True,
            },
        },
        "temperature": 0.1,
    }
    try:
        r = httpx.post(
            _GROK_URL,
            headers={"Authorization": f"Bearer {key}",
                     "Content-Type": "application/json"},
            json=payload,
            timeout=_GROK_TIMEOUT_SEC,
        )
        r.raise_for_status()
    except (httpx.HTTPError, httpx.TimeoutException) as e:
        # Warn on persistent xAI/Grok outage so EOD scanner picks it
        # up rather than silently rendering empty arm-I blocks.
        logger.warning("grok call failed: %s", e)
        return None
    try:
        body = r.json()
        content = _extract_output_text(body)
        if content is None:
            logger.debug("grok response had no output_text item")
            return None
        parsed = SocialBatch.model_validate_json(content)
    except (KeyError, ValueError, Exception) as e:  # noqa: BLE001
        logger.debug("grok response parse failed: %s", e)
        return None
    # Append the call's billed cost onto the daily spend ledger. Done
    # after the parse so a malformed response doesn't inflate spend
    # tracking against a payload we're not going to use.
    try:
        usage = body.get("usage", {}) if isinstance(body, dict) else {}
        cost = _estimate_call_cost(usage)
        _save_spend(now, _load_spend(now) + cost)
    except Exception as e:  # noqa: BLE001 - never block signal path on bookkeeping
        logger.debug("xai spend bookkeeping failed: %s", e)
    logger.info("grok social: %d tickers scored", len(parsed.tickers))
    return parsed


# --- Google Trends (pytrends) -----------------------------------------


def _trends_for(ticker: str) -> dict | None:
    """Return {avg_7d, delta_24h_pct} or None on any failure."""
    try:
        from pytrends.request import TrendReq
    except ImportError:
        logger.debug("pytrends not installed; skipping trends axis")
        return None
    for attempt in range(_TRENDS_RETRIES + 1):
        try:
            pt = TrendReq(hl="en-US", tz=0)
            pt.build_payload([ticker], timeframe=_TRENDS_TIMEFRAME)
            df = pt.interest_over_time()
            if df is None or df.empty or ticker not in df:
                return None
            series = df[ticker].astype(float)
            if len(series) < 48:
                return None
            avg_7d = float(series.mean())
            last_24h = float(series.tail(24).mean())
            prior_24h = float(series.iloc[-48:-24].mean())
            if prior_24h < 1.0:
                delta_pct = 0.0  # avoid blow-up on near-zero baseline
            else:
                delta_pct = (last_24h - prior_24h) / prior_24h * 100.0
            return {"avg_7d": round(avg_7d, 1),
                    "delta_24h_pct": round(delta_pct, 1)}
        except Exception as e:  # noqa: BLE001
            logger.debug("trends attempt %d for %s failed: %s",
                         attempt + 1, ticker, e)
            if attempt < _TRENDS_RETRIES:
                time.sleep(1.0 * (attempt + 1))  # polite backoff
    return None


# --- composite + divergence ------------------------------------------


def _tag_divergence(sent: float | None, delta: float | None) -> str:
    """Four-quadrant tagger plus "no opinion" fallback. Thresholds
    picked loose on purpose - the LLM reads the raw numbers too,
    so this tag is a hint not a verdict. Return type is one of the
    literal strings in CompositeSignal.divergence_tag; keeping it a
    plain `str` here instead of a Literal-via-__annotations__ hack
    that ruff can't trace."""
    if sent is None or delta is None:
        return "NEUTRAL"
    bullish = sent > 0.2
    bearish = sent < -0.2
    quiet = abs(sent) <= 0.2
    attention_up = delta > 15.0
    attention_flat = abs(delta) <= 15.0
    if bullish and attention_up:
        return "ALIGNED_BULLISH"
    if bearish and attention_up:
        return "ATTENTION_ON_BAD_NEWS"
    if bullish and attention_flat:
        return "QUIET_POSITIVE"
    if bearish and attention_flat:
        return "ALIGNED_BEARISH"
    if quiet and attention_up:
        return "CURIOSITY_NO_OPINION"
    return "NEUTRAL"


def _compose(grok: SocialBatch | None,
             trends: dict[str, dict | None],
             tickers: list[str]) -> list[CompositeSignal]:
    grok_by_tkr: dict[str, TickerSentiment] = {}
    if grok:
        for row in grok.tickers:
            grok_by_tkr[row.ticker.upper()] = row
    out: list[CompositeSignal] = []
    for t in tickers:
        key = t.upper()
        sig = CompositeSignal(ticker=key)
        g = grok_by_tkr.get(key)
        if g is not None:
            sig.grok_sentiment = g.sentiment
            sig.grok_confidence = g.confidence
            sig.grok_summary = g.summary
        tr = trends.get(key)
        if tr is not None:
            sig.trends_7d_avg = tr.get("avg_7d")
            sig.trends_24h_delta_pct = tr.get("delta_24h_pct")
        sig.divergence_tag = _tag_divergence(
            sig.grok_sentiment, sig.trends_24h_delta_pct,
        )
        if (sig.grok_sentiment is not None
                or sig.trends_7d_avg is not None):
            out.append(sig)
    return out


# --- prompt block ----------------------------------------------------


def _format_row(sig: CompositeSignal) -> str:
    parts = [f"  - {sig.ticker}"]
    tail: list[str] = []
    if sig.grok_sentiment is not None:
        sign = "+" if sig.grok_sentiment >= 0 else ""
        conf = sig.grok_confidence or 0.0
        tail.append(f"X sent={sign}{sig.grok_sentiment:.2f} (conf {conf:.2f})")
    if sig.trends_24h_delta_pct is not None:
        delta = sig.trends_24h_delta_pct
        sign = "+" if delta >= 0 else ""
        tail.append(f"attn Δ24h={sign}{delta:.1f}%")
    if sig.divergence_tag != "NEUTRAL":
        tail.append(f"tag={sig.divergence_tag}")
    if tail:
        parts.append(" | ".join(tail))
    if sig.grok_summary:
        parts.append(f"\n      \"{sig.grok_summary}\"")
    return " · ".join(parts)


def build_social_block(tickers: list[str], news_context: str | None = None,
                       now: datetime | None = None) -> str:
    """Prompt-side entry point for arm I. Empty string when both axis
    flags are off, no key, or no ticker got a readable signal."""
    want_grok = flags.SOCIAL_GROK_ENABLED
    want_trends = flags.SOCIAL_TRENDS_ENABLED
    if not (want_grok or want_trends):
        return ""
    universe = sorted({(t or "").upper() for t in tickers if t})
    universe = [t for t in universe if t]
    if not universe:
        return ""
    now = now or datetime.now(UTC)
    key = _cache_key(tuple(universe), now)
    cached = _load_cached(key, now)
    if cached is not None:
        logger.debug("social cache hit (key=%s)", key)
        signals = [CompositeSignal(**row) for row in cached.get("signals", [])]
    else:
        grok = _call_grok(universe, news_context, now=now) if want_grok else None
        trends: dict[str, dict | None] = {}
        if want_trends:
            for t in universe:
                trends[t] = _trends_for(t)
        signals = _compose(grok, trends, universe)
        _save_cached(key, now,
                     {"signals": [vars(s) for s in signals]})
    if not signals:
        return ""
    signals.sort(
        key=lambda s: (
            0 if s.divergence_tag != "NEUTRAL" else 1,
            -(abs(s.grok_sentiment or 0.0)),
        ),
    )
    rows = [_format_row(s) for s in signals[:_RENDER_CAP]]
    header = (
        "## 13. Retail-attention signal (Grok X-native + Google Trends)\n"
        + "\n".join(rows)
        + "\n\nDivergence tags: ALIGNED_BULLISH (crowd long AND looking - "
        "mania risk, not edge); QUIET_POSITIVE (long without crowd "
        "attention - possible edge); ATTENTION_ON_BAD_NEWS (crowd "
        "looking at the fire); CURIOSITY_NO_OPINION (rising attention, "
        "no clear sentiment - volatile tape ahead). Weight this axis "
        "lightly against your news/fundamentals thesis - social is "
        "noisy."
    )
    logger.info("social_block rendered: tickers=%d rows=%d",
                len(universe), len(rows))
    return header
