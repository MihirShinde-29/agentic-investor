"""Central feature-flag registry.

One source of truth for every `AGENTIC_*` env var. Consolidates the
scattered inline `os.environ.get("AGENTIC_...", "default")` reads that
grew organically across ~15 files. Each flag has a name, type, default,
one-line help, and optional choices/range validation.

Design:

- Descriptors read from `os.environ` at every access, so
  `monkeypatch.setenv` in tests still works without any test changes.
- Zero dependencies on `agentic_investor` modules - stdlib only, so
  this module can be imported from anywhere without circular-import
  hazards. Enforced by test.
- Env var names are unchanged from before the registry - external
  launchers (docker-compose, CI, shell) keep working.
- Introspection: `agentic_investor.flags.all_flags()` yields Flag
  objects; the CLI's `agentic-investor flags` subcommand renders them
  as a table for docs + on-console lookup.

Usage:

    from agentic_investor.flags import flags
    if flags.MEMORY_RAG:
        results = retrieve_similar(...)
    threshold = flags.MEM_RECYCLE_MB
    for m in flags.ENSEMBLE_MODELS:
        ...
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Flag:
    """One env-var flag. Read via `read()` (or via the module-level
    `flags.<NAME>` accessor which does the same thing).
    """

    name: str          # full env var name, e.g. "AGENTIC_MEMORY_RAG"
    default: Any
    kind: str          # 'str' | 'str_opt' | 'int' | 'float' | 'bool_01' | 'csv'
    help: str
    choices: tuple[str, ...] | None = None

    def read(self) -> Any:
        raw = os.environ.get(self.name)
        if raw is None or (raw == "" and self.kind != "str_opt"):
            return self.default
        return _coerce(raw, self.kind, self.default, self.name, self.choices)


def _coerce(raw: str, kind: str, default: Any, name: str,
            choices: tuple[str, ...] | None) -> Any:
    if kind == "str_opt":
        # Empty string coerces to None so `AGENTIC_ML_SERVICE_URL=` clears
        # a previously-set value cleanly.
        return raw if raw else None
    if kind == "str":
        if choices and raw not in choices:
            logger.warning(
                "%s=%r not in %s; using default %r",
                name, raw, choices, default,
            )
            return default
        return raw
    if kind == "int":
        try:
            return int(raw)
        except ValueError:
            logger.warning("%s=%r is not int; using default %r", name, raw, default)
            return default
    if kind == "float":
        try:
            return float(raw)
        except ValueError:
            logger.warning("%s=%r is not float; using default %r", name, raw, default)
            return default
    if kind == "bool_01":
        # "1" -> True, "0" -> False, anything else -> default. Chose "1"/"0"
        # over the pydantic-style "true/false/yes/no" because every existing
        # call site already uses "1"/"0" and I don't want to break docker/CI
        # configs that rely on that literal shape.
        if raw == "1":
            return True
        if raw == "0":
            return False
        logger.warning(
            "%s=%r is not 0/1; using default %r", name, raw, default,
        )
        return default
    if kind == "csv":
        return [t.strip() for t in raw.split(",") if t.strip()]
    raise ValueError(f"unknown flag kind {kind!r} for {name}")


# --- registry --------------------------------------------------------------
#
# Order matters only for the `agentic-investor flags` output; alpha-sorted
# there anyway. Group related flags for reading here.

_FLAGS: dict[str, Flag] = {}


def _register(name: str, default: Any, kind: str, help_: str,
              choices: tuple[str, ...] | None = None) -> None:
    if name in _FLAGS:
        raise RuntimeError(f"flag {name!r} already registered")
    _FLAGS[name] = Flag(name=name, default=default, kind=kind,
                        help=help_, choices=choices)


# Arm identity + experiment routing --------------------------------------

_register(
    "AGENTIC_ARM_ID", "solo", "str",
    "Which arm this process is (used to scope M17 retrieval, tag session "
    "events, etc.). 'solo' when running as a single-arm paper-loop; "
    "'A'/'B'/'C' etc. in a paper-experiment run.",
)
_register(
    "AGENTIC_NEWS_BUS", None, "str_opt",
    "sqlite:/// URL of the shared news bus. Set by paper-experiment "
    "supervisor; unset arms fall through to a direct Alpaca websocket.",
)
_register(
    "AGENTIC_PRICE_BUS", None, "str_opt",
    "sqlite:/// URL of the shared price bus (same pattern as news bus).",
)
_register(
    "AGENTIC_ML_SERVICE_URL", None, "str_opt",
    "HTTP URL of the shared paper-ml-service (task #145). When set, arms "
    "route finBERT + embed calls through the service instead of loading "
    "the models locally. Unset = local fallback.",
)


# Memory / M17 retrieval -------------------------------------------------

_register(
    "AGENTIC_MEMORY_RAG", True, "bool_01",
    "Whether the allocator prompt includes retrieved past decisions "
    "(M17). '1' enables, '0' disables. Kill-switch for A/B tests.",
)
_register(
    "AGENTIC_MEMORY_RAG_K", 4, "int",
    "How many past-decision precedents to retrieve on each regen.",
)


# Memory watchdog (task #144/#145 defensive) -----------------------------

_register(
    "AGENTIC_MEM_RECYCLE_MB", 0, "int",
    "Watchdog threshold in MB. When this process's PrivateUsage crosses "
    "the threshold, the arm exits 42 for supervisor respawn. 0 disables "
    "the watchdog (default outside paper-experiment supervisor).",
)


# LLM ensemble / reasoning-quality experiments ---------------------------

_register(
    "AGENTIC_ENSEMBLE_MODELS", [], "csv",
    "Cross-family ensemble models (CSV of LiteLLM model strings). Empty "
    "= single-model. Example: 'gpt-4o-mini,anthropic/claude-haiku-4-5'.",
)
_register(
    "AGENTIC_SELF_CONSISTENCY_N", 0, "int",
    "Number of self-consistency samples for the allocator. 0/1 = single "
    "call. Overridden by AGENTIC_ENSEMBLE_MODELS when both set.",
)
_register(
    "AGENTIC_MAX_PROMPT_TOKENS", 100000, "int",
    "Soft cap on total allocator prompt tokens. When exceeded, the regen "
    "raises PromptTooLargeError and the tick is skipped rather than "
    "letting the provider 400 us.",
)
_register(
    "AGENTIC_CITE_TO_TRADE", True, "bool_01",
    "Trade-gate: '1' requires news citations for order-flow; '0' opens "
    "the gate (arm A in the reasoning-quality experiment).",
)


# Bus / store TTLs (task #147) -------------------------------------------

_register(
    "AGENTIC_NEWS_BUS_TTL_HOURS", 4.0, "float",
    "Retention window for news_bus.db bus_events rows. Sweeper drops "
    "rows older than this every 5 min. 4h = 4x the STALE cutoff.",
)
_register(
    "AGENTIC_PRICE_BUS_TTL_HOURS", 2.0, "float",
    "Retention window for price_bus.db price_ticks rows. Pinned symbols "
    "(see AGENTIC_PRICE_BUS_PINNED_SYMBOLS) get a longer retention window "
    "controlled by AGENTIC_PRICE_BUS_PINNED_TTL_HOURS so the dashboard "
    "benchmark endpoint has a full session worth of bars to render.",
)
_register(
    "AGENTIC_PRICE_BUS_PINNED_SYMBOLS", "SPY", "str_opt",
    "Comma-separated tickers that the price-bus always subscribes to "
    "regardless of arm registrations, and that bypass the "
    "AGENTIC_PRICE_BUS_MAX_SYMBOLS cap. Default 'SPY' so the dashboard's "
    "benchmark overlay reads from the local sqlite rather than yfinance, "
    "whose public endpoint 429s under the dashboard's polling and blanks "
    "the SPY line for minutes at a time. Empty disables pinning.",
)
_register(
    "AGENTIC_PRICE_BUS_PINNED_TTL_HOURS", 24.0, "float",
    "Retention window for pinned-symbol ticks. 24h covers a full "
    "trading day plus post-market without having to raise the general "
    "AGENTIC_PRICE_BUS_TTL_HOURS (which would bloat storage for every "
    "arm-held ticker). SPY alone at ~1 tick/sec * 6.5h is ~23k rows/day "
    "- trivial.",
)
_register(
    "AGENTIC_NEWS_STORE_TTL_DAYS", 30.0, "float",
    "Retention window for the news-article sqlite-vec store (news_articles "
    "+ vec_news tables). Older rows are dropped from both tables in "
    "lockstep every hour.",
)
_register(
    "AGENTIC_NEWS_REST_POLL_SEC", 30, "int",
    "Interval for the REST news-bus poller that supplements the Alpaca "
    "news websocket. Our paper account's ws tier only vends fiscal.ai; "
    "REST serves Benzinga too, so this poller fills the gap. 0 disables.",
)
_register(
    "AGENTIC_NEWS_REST_LOOKBACK_SEC", 300, "int",
    "Each REST poll pulls news from (now - lookback) to now. Overlapping "
    "windows let us tolerate a missed poll without losing items; dedup "
    "on (headline, ts_published) at insert handles the overlap.",
)
_register(
    "AGENTIC_NEWS_FINNHUB_POLL_SEC", 0, "int",
    "Interval for the Finnhub /news poller - optional third source on "
    "the bus alongside the Alpaca ws (fiscal.ai) and Alpaca REST "
    "(Benzinga). Finnhub's `category=general` feed is a Benzinga + "
    "SeekingAlpha + GlobeNewsWire + Reuters wire mix. In practice "
    "the overlap with Alpaca-Benzinga is total: on 2026-10-21 every "
    "heartbeat window reported inserted=0, 100% dedup. Default 0 "
    "(disabled). Set to 45 (one poll every 45s, 80 req/hour, well "
    "inside the 60 req/min free tier) to re-enable as a fallback "
    "when Alpaca goes fully dark.",
)
_register(
    "AGENTIC_NEWS_FINNHUB_LOOKBACK_SEC", 600, "int",
    "Each Finnhub /news poll filters client-side to items from the "
    "last N seconds. Window wider than the Alpaca poll (300s) because "
    "Finnhub's endpoint has no server-side time filter - we always "
    "get the full feed, then filter.",
)
_register(
    "AGENTIC_NEWS_WS_STALE_WARN_SEC", 600, "int",
    "Watchdog threshold: if the Alpaca news ws has delivered zero frames "
    "for this many seconds, log a WARNING. 10 min default - the fiscal.ai "
    "paper tier has gone fully silent on us before and we had no telemetry "
    "to tell silent-ws apart from quiet-market until REST poller inserts "
    "proved news existed. 0 disables.",
)
_register(
    "AGENTIC_NEWS_WS_KEY_SUFFIX", "I", "str",
    "Which Alpaca key the news-bus websocket writer authenticates with. "
    "Empty string = ALPACA_API_KEY (primary, historical default); a single "
    "letter B..I = ALPACA_API_KEY_<letter> / ALPACA_API_SECRET_<letter>. "
    "Defaults to I because the primary key's ws went silent for an hour "
    "at a stretch while REST polls on the arm keys kept returning fresh "
    "rows the same minute, which points at per-key ws degradation rather "
    "than a client bug. This is the first key in a rotation pool; the "
    "watchdog moves to the next one on prolonged silence. The REST poll "
    "rotation skips whichever key the ws is on.",
)
_register(
    "AGENTIC_PRE_MARKET_PLAN_ENABLED", True, "bool_01",
    "When '1', replaces the pre-market force-regen cadence (currently "
    "~3 LLM calls per arm during the 30-min lead window) with exactly "
    "two scheduled calls: 'pre-market-plan' at PLAN_LEAD_MIN before "
    "open (ingest overnight backlog + any pre-market news, produce a "
    "planning allocation, orders suppressed) and 'market-open' at the "
    "first tick after clock.is_open goes True (take the plan as prior "
    "intent + any news that arrived during the final PLAN_LEAD_MIN, "
    "produce the day's first live allocation). All other pre-market "
    "triggers are suppressed once today's plan has fired. Default on; "
    "set to '0' to restore the pre-2026-10-21 behavior.",
)
_register(
    "AGENTIC_PRE_MARKET_PLAN_LEAD_MIN", 10, "int",
    "How many minutes before market open the pre-market-plan call "
    "fires. Default 10 min = 09:20 ET. The window between the plan "
    "and open (10 min at default) is when late-breaking pre-market "
    "news accumulates for the market-open call's context, so the plan "
    "benefits from most of the overnight backlog + half the pre-market "
    "window, and the open call benefits from the plan + the final 10 "
    "min of fresher news. Must be <= pre_market_lead_min (30 default); "
    "if larger, the plan effectively fires at lead-window start.",
)


# Price-bus subscription cap ---------------------------------------------

_register(
    "AGENTIC_PRICE_BUS_MAX_SYMBOLS", 15, "int",
    "Max concurrent Alpaca websocket trade-subscriptions the shared "
    "price bus will hold. Alpaca paper returns "
    "'symbol limit exceeded (405)' on the whole subscribe call once "
    "the cap is exceeded. Nominal documented cap is 30 but paper "
    "accounts on IEX-only feeds hit 405 at lower thresholds in "
    "practice - 15 is the safe default confirmed against a live "
    "paper-experiment run. Freshness-based eviction: newest "
    "updated_at wins. Bump if you upgrade to a data plan with a "
    "higher cap.",
)


# Jev (TypeSafe AI System-One model) integration --------------------------
#
# Per-arm feature-flagged use of Jev's typed-decision API for the two
# spots in our stack that are typed classification (not text generation).
# Motivated by 2026-09-21 spike: swapping the LLM's materiality gate for
# Jev on arm C is projected to cut C's ~$2.80/day spend by ~65% because
# Jev's typed calls are ~$0.042/M input tokens with free output vs
# gpt-4o-mini's ~$0.15/M in + ~$0.60/M out on those same decisions.

_register(
    "AGENTIC_JEV_VERDICT_ENABLED", False, "bool_01",
    "When '1', an arm renders verdict labels (WORKING/WRONG/UNCLEAR/"
    "TOO-EARLY) on its own recent fills + drift-skips into the "
    "allocator prompt's fast_tail so the LLM sees which of its own "
    "recent decisions worked. Backed by Jev (Choice primitive). Falls "
    "back to a deterministic threshold heuristic if the Jev call "
    "fails. Arm B in the current 3-arm A/B enables this; A stays "
    "off as control.",
)
_register(
    "AGENTIC_JEV_MATERIALITY_ENABLED", False, "bool_01",
    "When '1', an arm routes the news-materiality prefilter decision "
    "through Jev's Noul primitive instead of the finBERT + threshold "
    "stack. Cheaper AND typed - no hallucination possible. Arm C in "
    "the current 3-arm A/B enables this; A stays off as control. "
    "Falls back to the existing finBERT prefilter path if Jev fails.",
)
_register(
    "AGENTIC_JEV_MATERIALITY_MAX_WORKERS", 8, "int",
    "How many per-headline Jev noul calls to run concurrently in "
    "materiality_check. 1 = serial (old behaviour). 8 collapses the "
    "per-headline wall-clock from sum(latencies) to ~max(latencies) "
    "when Jev's tail latency spikes (2026-09-28 open: single batches "
    "hitting 63s total from 5-15 x 2-8s calls; parallel drops the "
    "same batch to the slowest single call). Threading is safe here "
    "because the Jev SDK's HTTP client is a plain requests.Session "
    "and every call is I/O-bound - GIL releases during the round-"
    "trip. Cap: keep <= 16 to stay under typesafe-sdk's connection "
    "pool default. Values <=0 also fall back to serial.",
)
_register(
    "AGENTIC_LAYA_MATERIALITY_ENABLED", False, "bool_01",
    "When '1', an arm routes the news-materiality prefilter through "
    "the open-source Laya (ConvAI Innovations) System-One model "
    "instead of finBERT or Jev. Same typed noul primitive as Jev but "
    "runs locally (no API dependency, no rate limits) with different "
    "calibration priors - the 2026-09-28 A/B tests whether Laya's "
    "more-conservative bias helps or hurts P&L vs Jev at the same "
    "insertion point. Model auto-loads on first call (~5s GPU / ~15s "
    "CPU cold start); falls back to deterministic ticker-mention on "
    "load or SDK failure.",
)


# features-v1 experiment arm toggles --------------------------------------
# One flag per arm C..I in experiments/features-v1.yaml. Each arm layers
# exactly one feature on top of the Jev-materiality baseline (arm B) so
# pairwise comparisons stay interpretable. Default off everywhere.

_register(
    "AGENTIC_VERDICT_FEEDBACK_ENABLED", False, "bool_01",
    "features-v1 arm C. When '1', an aggregator reads news_id / "
    "triggering_news_ids / proposed_intents (opinion_drift_skip) from "
    "the arm's session store and renders ~280 tokens of verdicts on "
    "the LLM's own recent fills (cap 8) and drift-skipped proposals "
    "(cap 6) into the allocator prompt's fast_tail. Verdict labels: "
    "WORKING / WRONG / UNCLEAR / TOO-EARLY. Rationale: closed-loop "
    "self-attribution — the LLM sees which of its own recent decisions "
    "worked and which of its blocked decisions would have.",
)
_register(
    "AGENTIC_CORRELATION_AWARE_ENABLED", False, "bool_01",
    "features-v1 arm D. When '1', the allocator applies a covariance "
    "cap: for any two held tickers with 60-day return correlation "
    "> AGENTIC_CORRELATION_CAP_RHO (default 0.6), the sum of their "
    "weights is capped at AGENTIC_CORRELATION_CAP_JOINT_PCT (default "
    "35pp). Prevents accidental sector concentration (e.g. NVDA+MSFT "
    "both at 25% while 70% correlated). Covariances computed from "
    "cached daily returns on the trailing window; fallback to "
    "unconstrained if any ticker has <30 bars.",
)
_register(
    "AGENTIC_CORRELATION_CAP_RHO", 0.5, "float",
    "Correlation threshold at which the joint-weight cap kicks in. "
    "Only consulted when AGENTIC_CORRELATION_AWARE_ENABLED=1. Dropped "
    "from 0.6 on 2026-10-20 after seeing the arm D holding universe "
    "run with max pairwise correlation ~0.50 (DIS+V) over the trailing "
    "60-day window, so the 0.6 default never bound.",
)
_register(
    "AGENTIC_CORRELATION_CAP_JOINT_PCT", 35.0, "float",
    "Max joint weight (percentage points) for a pair of tickers whose "
    "correlation exceeds AGENTIC_CORRELATION_CAP_RHO. Only consulted "
    "when AGENTIC_CORRELATION_AWARE_ENABLED=1.",
)
_register(
    "AGENTIC_CORRELATION_SINGLE_CAP_PCT", 40.0, "float",
    "Max single-ticker weight (percentage points) under the correlation "
    "feature. Any position above this is scaled down and the excess "
    "flows to cash. Added 2026-10-20 after arm D proposed 85% in CRM; "
    "the pair-cap can't help when there's no pair. 0 disables. Only "
    "consulted when AGENTIC_CORRELATION_AWARE_ENABLED=1.",
)
_register(
    "AGENTIC_CROSS_MODEL_ENSEMBLE_ENABLED", False, "bool_01",
    "features-v1 arm E. When '1', the allocator fires both gpt-4o-mini "
    "and Anthropic Haiku in parallel on the same prompt, then blends "
    "the two Allocation outputs: per-ticker weight = mean(weights), "
    "confidence = mean(conf) * agreement_factor where agreement_factor "
    "attenuates on large weight disagreements (|w1 - w2| > 10pp). "
    "On any single-model failure, uses the surviving model's output "
    "unchanged. Doubles LLM cost per regen; cuts single-model-bias "
    "risk.",
)
_register(
    "AGENTIC_ENSEMBLE_DAILY_CAP_USD", 20.0, "float",
    "Hard per-UTC-day spend cap for arm E's two-model ensemble path. "
    "Normal spend sits ~$5-7/day at 60-80 regens; the cap is the "
    "runaway-loop stop, not a budget. On cap: the ensemble path "
    "falls back to a single-model structured_complete so the arm "
    "still produces an allocation, and knob_fired "
    "name=ensemble_daily_cap is logged. Set to 0 to disable. Raised "
    "from $10 to $20 on 2026-10-21 for symmetry with the Grok cap "
    "bump that landed in the same turn; current spend sits at $0.75 "
    "today so this is pure headroom, not a response to pressure.",
)
_register(
    "AGENTIC_PEAD_ENABLED", False, "bool_01",
    "features-v1 arm F. When '1', the signal snapshot gets a PEAD "
    "(post-earnings-announcement-drift) column: for each held / "
    "candidate ticker within 30 days of its most recent earnings "
    "(Finnhub earnings-calendar), tag with the EPS surprise sign and "
    "magnitude. Allocator prompt gets a short block instructing it to "
    "up-weight positive-surprise names and down-weight negative-"
    "surprise names, decaying linearly to zero at day 30 post-event. "
    "Most durable anomaly in academic finance.",
)
_register(
    "AGENTIC_REGIME_AGENT_ENABLED", False, "bool_01",
    "features-v1 arm G (M10 proper). When '1', a regime agent fetches "
    "VIX + yield curve (10Y-2Y, 10Y-3M via FRED) + Fed funds + credit "
    "spreads (BAA-AAA via FRED) + 11 SPDR sector-ETF relative strength "
    "and runs a rules-based classifier -> {bull, bear, sideways, "
    "crash}. Classification refreshes once per morning + on any VIX "
    "> 25 intraday. Feeds the allocator prompt as a regime block AND "
    "nudges the StrategyProfile risk tier (bull -> aggressive, "
    "sideways -> balanced, bear -> conservative, crash -> defensive).",
)
_register(
    "AGENTIC_FUNDAMENTALS_CATALYST_ENABLED", False, "bool_01",
    "features-v1 arm H (M11 proper). When '1', the allocator receives "
    "fundamentals (Finnhub /stock/metric: P/E, debt/equity, margins, "
    "ROE, EPS growth) + catalysts (upcoming earnings dates, insider "
    "transactions /stock/insider-transactions, recent 8-K filings). "
    "SEC EDGAR 10-K/10-Q/8-K filings are chunked + embedded into a "
    "ChromaDB collection; the retrieval step uses HyDE on the current "
    "news batch to pull the most relevant filing passages into "
    "allocator context.",
)
_register(
    "AGENTIC_SOCIAL_GROK_ENABLED", False, "bool_01",
    "features-v1 arm I. When '1', an xAI Grok client is called per "
    "news batch for native X (Twitter) retail sentiment on each ticker "
    "in the batch, returning per-ticker {sentiment, confidence, "
    "citations}. Replaces the Reddit PRAW path entirely — Grok's "
    "native X access collapses fetch + composite into a single typed "
    "call. Falls back to no-op (zero social signal) on API failure.",
)
_register(
    "AGENTIC_SOCIAL_TRENDS_ENABLED", False, "bool_01",
    "features-v1 arm I companion flag. When '1', pytrends fetches "
    "Google Trends interest-over-time (7-day window) + 24h delta per "
    "ticker. Composited with the Grok signal in the allocator prompt "
    "to give both a sentiment axis (Grok/X) and an attention axis "
    "(Trends search volume). Platform divergence (sentiment+ but "
    "attention-, or attention+ but sentiment silent) is the alpha-"
    "shaped read. Falls back to no-op on pytrends throttle.",
)
_register(
    "AGENTIC_SOCIAL_GROK_DAILY_CAP_USD", 5.0, "float",
    "Hard per-UTC-day spend cap for arm I's Grok calls. Tracked in "
    ".cache/social/xai_spend_<day>.json; before every Grok call the "
    "running total is checked against this cap and the call is "
    "skipped (returning no social signal) once it would push over. "
    "Set to 0 to disable the cap entirely (dangerous - a stuck retry "
    "loop could drain the xAI balance in a few hours). Lived at $20 "
    "for the one day (2026-10-21) that the fix for the x_search "
    "burn was still being proven out; EOD numbers that day showed "
    "real spend was $2.44 across 48 calls (max_search_results=15 "
    "cap holds; `cost_in_usd_ticks` is present in every response so "
    "the $1.50 fallback never fired). Reverted to $5 the same evening "
    "- 2x headroom over observed, bites early rather than late.",
)


# Trade guardrails --------------------------------------------------------

_register(
    "AGENTIC_WHIPSAW_GUARD_WINDOW_MIN", 15, "int",
    "Minutes of look-back for the whipsaw guard. When a fresh order "
    "on ticker T would reverse the direction of the last trade on T "
    "within this window AND T isn't in the current news batch's "
    "trigger_tickers (i.e. no fresh news to justify the flip), the "
    "order is dropped and a knob_fired name=whipsaw_guard event is "
    "logged. Motivated by the 2026-09-14/18 A/B: arm C flipped CRM "
    "6+ times/day and B's best-hit-rate arm still net-lost from "
    "asymmetric single-tick reversals. 0 disables (arm A baseline).",
)


# Deterministic replay ---------------------------------------------------

_register(
    "AGENTIC_REPLAY_NEWS_SPEED", 1.0, "float",
    "News-replay playback multiplier. 1.0 = real-time (respects "
    "recorded inter-event gaps), 2.0 = twice as fast, 0 = fire "
    "everything as fast as the queue drains. Only consulted when "
    "AGENTIC_REPLAY_FROM is set.",
)


# Session-log rotation (task #147) ---------------------------------------

_register(
    "AGENTIC_LOG_ROTATE_MB", 20, "int",
    "Per-arm log file max size in MB before rotation. On rotate, the "
    "current file is renamed .1, prior .1 becomes .2, etc.",
)
_register(
    "AGENTIC_LOG_ROTATE_KEEP", 5, "int",
    "How many rotated log backups to keep. Total per-arm on-disk log "
    "budget = ROTATE_MB * (ROTATE_KEEP + 1).",
)


# --- ergonomic accessor -------------------------------------------------
#
# `flags.MEMORY_RAG` -> reads AGENTIC_MEMORY_RAG at each access.
# Fresh read every time so `monkeypatch.setenv` works in tests.


@dataclass(frozen=True)
class _FlagsAccessor:
    """Namespace for flag reads. Do not instantiate directly; import
    `flags` from this module.
    """

    # Present as a field for repr / help; not used internally.
    _registered: tuple[str, ...] = field(
        default_factory=lambda: tuple(sorted(_FLAGS.keys())),
    )

    def __getattr__(self, attr: str) -> Any:
        env_name = f"AGENTIC_{attr}"
        flag = _FLAGS.get(env_name)
        if flag is None:
            raise AttributeError(
                f"unknown flag {attr!r} (looked for env {env_name!r}); "
                f"registered flags: {sorted(f[len('AGENTIC_'):] for f in _FLAGS)}"
            )
        return flag.read()


flags = _FlagsAccessor()


# --- introspection ------------------------------------------------------

def all_flags() -> list[Flag]:
    """Return every registered Flag, alphabetized by env-var name."""
    return sorted(_FLAGS.values(), key=lambda f: f.name)


def _fmt_default(f: Flag) -> str:
    if f.default is None:
        return "(unset)"
    if f.kind == "csv":
        return "(empty)" if not f.default else ",".join(f.default)
    if f.kind == "bool_01":
        return "1" if f.default else "0"
    return str(f.default)


def format_flags_table() -> str:
    """Render every flag as a markdown table string. Used by the CLI's
    `agentic-investor flags` subcommand and can be piped into docs.
    """
    rows = all_flags()
    header = "| Env var | Kind | Default | Description |"
    sep = "| --- | --- | --- | --- |"
    lines = [header, sep]
    for f in rows:
        # Trim any pipes inside help to keep the table valid.
        help_ = f.help.replace("|", "\\|").replace("\n", " ")
        lines.append(
            f"| `{f.name}` | {f.kind} | `{_fmt_default(f)}` | {help_} |"
        )
    return "\n".join(lines)
