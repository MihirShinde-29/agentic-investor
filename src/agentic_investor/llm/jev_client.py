"""TypeSafe AI Jev wrapper — typed decisions for the two spots in our
stack that are classification, not text generation.

Two public functions, each feature-flagged and each with a
deterministic fallback:

- `verdict_for_trade(trade, trajectory)` returns one of
  WORKING / WRONG / UNCLEAR / TOO-EARLY with calibrated probability.
  Used by the allocator prompt's fast_tail to feed the LLM its own
  recent decision quality (arm B in the current A/B).

- `materiality_check(headlines, portfolio_tickers)` returns a
  Noul (bool) + confidence for "is this news batch material to the
  current portfolio". Used by the finBERT prefilter path as a
  swap-in replacement (arm C in the current A/B).

Design notes:

- SDK is `typesafe-sdk` under an optional pyproject extra (`jev` group).
  A fresh clone without the group installs cleanly; both functions
  fall back to the deterministic path when the import fails.
- Auth is `TYPESAFE_API_KEY` from the environment, read by the SDK
  automatically.
- Each function is gated by its own env flag (AGENTIC_JEV_VERDICT_ENABLED
  / AGENTIC_JEV_MATERIALITY_ENABLED). When off, the fallback path runs
  directly — no Jev call, no network hop.
- Failures always fall back rather than raise. Loop resilience matters
  more than Jev availability; a Jev outage should degrade to today's
  behavior, not wedge the arm.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
import threading
import time as _time_module
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Cross-arm disk cache for materiality decisions. Each arm runs in
# its own subprocess, so the filesystem is the only free IPC. Two
# tiers:
#
# 1. Per-headline "market-moving" tier (sub-dir "mm/"). Portfolio-
#    FREE prompt - "does this headline meaningfully move any public
#    company's outlook?" - so the key is just the headline text.
#    All 9 arms share hits here, since the same news bus feeds them
#    the same headlines. 30-min TTL - a headline's market-moving-
#    ness is stable on that horizon.
# 2. Legacy batch-level tier (parent dir). Key includes portfolio
#    because the stored decision was "material to this portfolio".
#    5-min TTL. Rarely hits in production (portfolios diverge
#    across arms) but kept for the "same batch arrives twice" edge
#    case and so existing tests don't need churn.
_JEV_CACHE_DIR = Path(".cache") / "jev"
_JEV_CACHE_TTL_SEC = 300.0
_JEV_CACHE_VERSION = "v1"

_JEV_MM_CACHE_DIR = _JEV_CACHE_DIR / "mm"
_JEV_MM_CACHE_TTL_SEC = 1800.0
_JEV_MM_CACHE_VERSION = "v1"


def _jev_mm_cache_key(headline: str) -> str:
    """Headline-only cache key. The market-moving tier asks a
    portfolio-free question, so the key must not depend on portfolio."""
    norm = (headline or "").strip()
    payload = json.dumps(
        {"v": _JEV_MM_CACHE_VERSION, "h": norm},
        separators=(",", ":"), ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _jev_mm_cache_read(path: Path) -> tuple[float, float] | None:
    """Return (prob, elapsed_ms) or None on miss / stale / corrupt."""
    try:
        if not path.exists():
            return None
        age = _time_module.time() - path.stat().st_mtime
        if age > _JEV_MM_CACHE_TTL_SEC:
            return None
        with path.open(encoding="utf-8") as f:
            d = json.load(f)
        return float(d["prob"]), float(d.get("ms", 0.0))
    except (OSError, ValueError, KeyError) as e:
        logger.debug("jev mm cache read failed for %s: %s", path.name, e)
        return None


def _jev_mm_cache_write(path: Path, prob: float, ms: float) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(
            dir=str(path.parent), prefix=path.name + ".", suffix=".tmp",
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump({"v": _JEV_MM_CACHE_VERSION,
                           "prob": float(prob), "ms": float(ms)}, f)
            os.replace(tmp, path)
        except Exception:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise
    except OSError as e:
        logger.debug("jev mm cache write failed for %s: %s", path.name, e)


def _jev_cache_key(
    headlines: list[str], portfolio_tickers: set[str],
) -> str:
    norm_h = sorted((h or "").strip() for h in headlines)
    norm_p = sorted(t.upper() for t in portfolio_tickers)
    payload = json.dumps(
        {"v": _JEV_CACHE_VERSION, "h": norm_h, "p": norm_p},
        separators=(",", ":"), ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _jev_cache_read(path: Path) -> MaterialityResult | None:
    try:
        if not path.exists():
            return None
        age = _time_module.time() - path.stat().st_mtime
        if age > _JEV_CACHE_TTL_SEC:
            return None
        with path.open(encoding="utf-8") as f:
            d = json.load(f)
        per = tuple(tuple(x) for x in d.get("per_headline", ()))
        return MaterialityResult(
            material=bool(d["material"]),
            confidence=float(d["confidence"]),
            from_jev=bool(d.get("from_jev", True)),
            per_headline=per,
            jev_ms_total=float(d.get("jev_ms_total", 0.0)),
            jev_ms_max=float(d.get("jev_ms_max", 0.0)),
        )
    except (OSError, ValueError, KeyError) as e:
        logger.debug("jev cache read failed for %s: %s", path.name, e)
        return None


def _jev_cache_write(path: Path, result: MaterialityResult) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        d = asdict(result)
        # tuples -> lists for json
        d["per_headline"] = [list(x) for x in result.per_headline]
        # Atomic rename so a concurrent reader never sees a half-written file.
        fd, tmp = tempfile.mkstemp(
            dir=str(path.parent), prefix=path.name + ".", suffix=".tmp",
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(d, f, ensure_ascii=False)
            os.replace(tmp, path)
        except Exception:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise
    except OSError as e:
        logger.debug("jev cache write failed for %s: %s", path.name, e)


# ---------------------------------------------------------------------------
# SDK availability — optional import; module works either way.
# ---------------------------------------------------------------------------

try:
    from typesafe_sdk import Choice, Noul, TypeSafeClient  # type: ignore[import-not-found]
    _JEV_IMPORTABLE = True
except ImportError:  # pragma: no cover — depends on optional dep group
    Choice = None  # type: ignore[assignment]
    Noul = None  # type: ignore[assignment]
    TypeSafeClient = None  # type: ignore[assignment]
    _JEV_IMPORTABLE = False


# Cached client — TypeSafeClient() is cheap to construct but there's
# no reason to build one per call. Thread-safe first-touch pattern
# mirrors what we already do for the news_store connection.
_client_lock = threading.Lock()
_client: Any = None
_client_fatal_error: Exception | None = None


def _get_client():
    """Return a cached TypeSafeClient or None when unavailable.

    None triggers the deterministic fallback path. A once-per-process
    warning fires on the first failure so operators know the flag is
    on but Jev isn't reachable; subsequent calls stay silent so a
    persistent outage doesn't flood the log.
    """
    global _client, _client_fatal_error
    if not _JEV_IMPORTABLE:
        return None
    if _client_fatal_error is not None:
        return None
    with _client_lock:
        if _client is not None:
            return _client
        if not os.environ.get("TYPESAFE_API_KEY"):
            logger.warning(
                "jev_client: TYPESAFE_API_KEY unset; falling back to "
                "deterministic path for this process",
            )
            _client_fatal_error = RuntimeError("TYPESAFE_API_KEY unset")
            return None
        try:
            _client = TypeSafeClient()
        except Exception as e:  # noqa: BLE001 — never let init break the loop
            logger.warning(
                "jev_client: TypeSafeClient() init failed: %s; falling "
                "back to deterministic path for this process", e,
            )
            _client_fatal_error = e
            _client = None
    return _client


# ---------------------------------------------------------------------------
# 1. Verdict labels for recent trades (arm B).
# ---------------------------------------------------------------------------

VERDICT_LABELS = ("WORKING", "WRONG", "UNCLEAR", "TOO_EARLY")


@dataclass(frozen=True)
class VerdictResult:
    label: str          # one of VERDICT_LABELS
    confidence: float   # [0, 1]; 1.0 for deterministic fallback labels
    from_jev: bool      # True when Jev returned it, False when fallback


def _deterministic_verdict(trade: dict, trajectory: list[dict]) -> VerdictResult:
    """Fallback labeller when Jev is off or unavailable.

    Thresholds pinned intentionally simple so the fallback is
    predictable + auditable. Tuned against the 5-day A/B (2026-09-14
    through 2026-09-18) - most fills either settled within +/-0.5%
    of entry after 30-60 min or bounced enough to justify UNCLEAR.
    """
    age_min = float(trade.get("age_min") or 0)
    side = (trade.get("side") or "").lower()
    if age_min < 30:
        return VerdictResult("TOO_EARLY", 1.0, from_jev=False)
    # trajectory: list of {"minutes": int, "pnl_pct": float}, sorted by minutes
    pnl_60m = None
    for row in trajectory:
        if int(row.get("minutes") or 0) >= 60:
            pnl_60m = float(row.get("pnl_pct") or 0.0)
            break
    if pnl_60m is None and trajectory:
        pnl_60m = float(trajectory[-1].get("pnl_pct") or 0.0)
    if pnl_60m is None:
        return VerdictResult("UNCLEAR", 1.0, from_jev=False)
    # Sign convention: for a BUY, positive pnl = WORKING. For a SELL
    # (position exit / trim), positive underlying-price move after the
    # exit = we sold too early = WRONG. Symmetric for the negative
    # direction. Simplest form that preserves side-awareness.
    signed = pnl_60m if side == "buy" else -pnl_60m
    if signed >= 0.5:
        return VerdictResult("WORKING", 1.0, from_jev=False)
    if signed <= -0.5:
        return VerdictResult("WRONG", 1.0, from_jev=False)
    return VerdictResult("UNCLEAR", 1.0, from_jev=False)


def verdict_for_trade(
    trade: dict, trajectory: list[dict],
) -> VerdictResult:
    """Return a typed verdict on one recent trade.

    `trade`: {"ticker", "side" ("buy"|"sell"), "qty", "price",
              "filled_at", "news_ids", "age_min"}.
    `trajectory`: sorted list of {"minutes": int, "pnl_pct": float}
                  samples of the position's P&L since fill.

    Gated on AGENTIC_JEV_VERDICT_ENABLED=1. When off, or when the
    SDK is unavailable, or on any Jev API failure, falls back to the
    deterministic threshold labeller.
    """
    from agentic_investor.flags import flags
    if not flags.JEV_VERDICT_ENABLED:
        return _deterministic_verdict(trade, trajectory)
    client = _get_client()
    if client is None:
        return _deterministic_verdict(trade, trajectory)
    try:
        state = _render_trade_state(trade, trajectory)
        resp = client.system_one(
            state=state,
            questions={
                "verdict": Choice(
                    instructions="Classify the recent trade's outcome",
                    criteria={
                        "WORKING": "The trade's thesis is validated by "
                                   "the price trajectory after entry",
                        "WRONG": "The trade's thesis is contradicted by "
                                 "the price trajectory after entry",
                        "UNCLEAR": "The price hasn't moved meaningfully "
                                   "in either direction yet",
                        "TOO_EARLY": "Less than 30 minutes have passed "
                                     "since entry; too early to judge",
                    },
                ),
            },
        )
        answer = resp.answers["verdict"]
        label = str(answer.choice)
        if label not in VERDICT_LABELS:
            logger.warning(
                "jev_client: verdict returned unknown label %r; "
                "falling back", label,
            )
            return _deterministic_verdict(trade, trajectory)
        conf = _extract_confidence(answer)
        return VerdictResult(label=label, confidence=conf, from_jev=True)
    except Exception as e:  # noqa: BLE001
        logger.warning(
            "jev_client.verdict_for_trade failed (%s); falling back", e,
        )
        return _deterministic_verdict(trade, trajectory)


def _render_trade_state(trade: dict, trajectory: list[dict]) -> str:
    """Compact human-readable state string for Jev.

    Kept plain-text so a future model swap doesn't force a schema
    rewrite. Jev consumes the string and evaluates typed questions
    against it in a single parallel pass.
    """
    lines = [
        f"trade: {trade.get('side', '?').upper()} "
        f"{trade.get('qty', '?')} {trade.get('ticker', '?')} "
        f"at ${trade.get('price', 0):.2f} "
        f"{trade.get('age_min', 0):.0f} minutes ago",
    ]
    news_ids = trade.get("news_ids") or []
    if news_ids:
        lines.append(f"cited news_ids: {', '.join(str(n) for n in news_ids)}")
    if trajectory:
        pts = ", ".join(
            f"{int(t.get('minutes', 0))}m: {float(t.get('pnl_pct', 0)):+.2f}%"
            for t in trajectory
        )
        lines.append(f"trajectory: {pts}")
    else:
        lines.append("trajectory: (no samples yet)")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 2. Materiality check for news batches (arm C).
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class MaterialityResult:
    material: bool             # True = worth firing a regen on
    confidence: float          # [0, 1] - max per-headline in per-headline mode
    from_jev: bool
    # Per-headline breakdown (populated in per-headline mode; empty in
    # batch mode + deterministic fallback). Each entry is
    # (headline, probability, material_bool). Callers can log this
    # for audit so we see which specific headline flipped the batch.
    per_headline: tuple = ()   # tuple[tuple[str, float, bool], ...]
    # Aggregate Jev wall-clock across the per-headline calls. 0.0 when
    # from_jev=False (deterministic fallback). Lets the audit script
    # answer "how much of a regen tick did the gate cost?"
    jev_ms_total: float = 0.0
    jev_ms_max: float = 0.0


def _deterministic_materiality(
    headlines: list[str], portfolio_tickers: set[str],
) -> MaterialityResult:
    """Fallback: any headline mentioning any held ticker is material.
    Coarse but honest — matches the pre-finBERT baseline behaviour.
    """
    up_port = {t.upper() for t in portfolio_tickers}
    for h in headlines:
        u = (h or "").upper()
        if any(t in u for t in up_port):
            return MaterialityResult(material=True, confidence=1.0, from_jev=False)
    return MaterialityResult(material=False, confidence=1.0, from_jev=False)


def _jev_noul_market_moving(
    client: object, headline: str,
) -> tuple[float, float] | None:
    """One portfolio-free Jev call. Returns (probability, elapsed_ms)
    or None on any error. The question is deliberately independent
    of any arm's holdings so the result can be shared across every
    arm's cache."""
    import time as _time
    try:
        state = f"headline: {(headline or '').strip()[:400]}"
        _t0 = _time.perf_counter()
        resp = client.system_one(
            state=state,
            questions={
                "market_moving": Noul(
                    instructions=(
                        "This headline would meaningfully change the "
                        "risk or return outlook for at least one "
                        "publicly-traded company - any publicly-traded "
                        "company, not restricted to any specific "
                        "portfolio"
                    ),
                ),
            },
        )
        elapsed_ms = (_time.perf_counter() - _t0) * 1000.0
        prob = float(getattr(resp.answers["market_moving"], "noul", 0.5) or 0.0)
        return prob, elapsed_ms
    except Exception as e:  # noqa: BLE001
        logger.debug("jev market-moving noul failed: %s", e)
        return None


def _get_market_moving(
    client: object, headline: str,
) -> tuple[float, float] | None:
    """Read-through cache for the market-moving tier. Emits the same
    jev_cache_hit / jev_cache_store log lines the dashboard tile reads
    so hits accrue to its hit-rate counter."""
    key = _jev_mm_cache_key(headline)
    path = _JEV_MM_CACHE_DIR / f"{key}.json"
    cached = _jev_mm_cache_read(path)
    if cached is not None:
        prob, ms = cached
        logger.info(
            "jev_cache_hit key=%s material=%s confidence=%.2f",
            key[:12], prob >= 0.5, prob,
        )
        return prob, 0.0  # cached: no fresh elapsed-ms contribution
    r = _jev_noul_market_moving(client, headline)
    if r is None:
        return None
    prob, ms = r
    _jev_mm_cache_write(path, prob, ms)
    logger.info(
        "jev_cache_store key=%s material=%s confidence=%.2f ms_total=%.0f",
        key[:12], prob >= 0.5, prob, ms,
    )
    return prob, ms


def _jev_noul_per_headline(
    client: object,
    headline: str,
    portfolio_tickers: set[str],
) -> tuple[float, bool, float] | None:
    """One Jev call for one headline. Returns (probability, material_bool,
    elapsed_ms) or None on any error (caller falls back for this
    specific headline).
    """
    import time as _time
    try:
        port = ", ".join(sorted(t.upper() for t in portfolio_tickers)) or "(empty)"
        state = (
            f"portfolio: {port}\n"
            f"headline: {(headline or '').strip()[:400]}"
        )
        _t0 = _time.perf_counter()
        resp = client.system_one(
            state=state,
            questions={
                "material": Noul(
                    instructions=(
                        "This single headline would change the risk or "
                        "return outlook for at least one ticker in the "
                        "current portfolio at a magnitude worth "
                        "re-evaluating positions for"
                    ),
                ),
            },
        )
        elapsed_ms = (_time.perf_counter() - _t0) * 1000.0
        prob = float(getattr(resp.answers["material"], "noul", 0.5) or 0.0)
        return prob, prob >= 0.5, elapsed_ms
    except Exception as e:  # noqa: BLE001
        logger.debug("jev per-headline noul failed: %s", e)
        return None


def materiality_check(
    headlines: list[str], portfolio_tickers: set[str],
) -> MaterialityResult:
    """Per-headline typed materiality decision.

    Loops each headline through Jev individually and marks the batch
    material if ANY headline is material. Preserves signal in the
    "1 good headline + N noise headlines" case that the older batch-
    level call would dilute into False.

    Cost: N Jev calls per batch instead of 1. Jev is $0.042/M input
    with free output and typical headlines are ~50 tokens each, so a
    batch of 10 headlines costs ~$0.00002 — negligible next to the
    ~$0.005 LLM regen we're deciding whether to skip.

    Latency: the N per-headline round-trips run through a
    ThreadPoolExecutor (AGENTIC_JEV_MATERIALITY_MAX_WORKERS, default
    8). Wall-clock becomes max(latencies) rather than sum(latencies)
    on days when Jev's tail spikes. Set the flag to 1 to force serial
    if the SDK ever turns out not to be thread-safe.

    Gated on AGENTIC_JEV_MATERIALITY_ENABLED=1. When off, or on any
    Jev failure, falls back to the deterministic ticker-mention
    check above. Individual per-headline failures degrade gracefully
    to the deterministic check for that headline only.
    """
    from agentic_investor.flags import flags
    if not flags.JEV_MATERIALITY_ENABLED:
        return _deterministic_materiality(headlines, portfolio_tickers)
    client = _get_client()
    if client is None:
        return _deterministic_materiality(headlines, portfolio_tickers)
    if not headlines:
        return MaterialityResult(material=False, confidence=1.0, from_jev=False)

    # Shared cross-arm cache. Portfolio-dependent key, 5-min TTL.
    cache_key = _jev_cache_key(headlines, portfolio_tickers)
    cache_path = _JEV_CACHE_DIR / f"{cache_key}.json"
    cached = _jev_cache_read(cache_path)
    if cached is not None:
        logger.info(
            "jev_cache_hit key=%s material=%s confidence=%.2f",
            cache_key[:12], cached.material, cached.confidence,
        )
        return cached
    try:
        max_workers = max(1, int(flags.JEV_MATERIALITY_MAX_WORKERS or 1))
        up_port = {t.upper() for t in portfolio_tickers}

        def _one(h: str) -> tuple[float, bool, float]:
            # Stage 1: coarse market-moving (portfolio-free, cross-arm
            # cache). One Jev call per headline on cold miss; free on
            # warm hit from any other arm's prior lookup.
            mm = _get_market_moving(client, h)
            if mm is None:
                # Stage 1 unavailable (SDK transient / network). Fall
                # back to the old per-arm path so a flaky mm call
                # doesn't silently coarsen the gate verdict.
                r = _jev_noul_per_headline(client, h, portfolio_tickers)
                if r is not None:
                    return r
                u = (h or "").upper()
                mentioned = any(t in u for t in up_port)
                return (1.0 if mentioned else 0.0, mentioned, 0.0)
            mm_prob, mm_ms = mm
            # Non-market-moving headlines short-circuit here - no need
            # to reason about per-arm exposure if nobody cares.
            if mm_prob < 0.5:
                return (mm_prob, False, mm_ms)
            # Stage 2: cheap deterministic filter. Market-moving + a
            # held ticker named -> material at the mm probability, no
            # extra LLM call.
            u = (h or "").upper()
            if any(t in u for t in up_port):
                return (mm_prob, True, mm_ms)
            # Stage 2b: sector-contagion reserve. Market-moving but no
            # held ticker named explicitly - sector / correlation
            # effects can still make this material to a given
            # portfolio. The per-arm Jev call carries the portfolio
            # into the LLM state so the model can judge contagion
            # ("CRM slides on Braze acquisition" is material to a
            # holder of MSFT via software-sector read-through, even
            # though "MSFT" doesn't appear in the headline). Cost: one
            # Jev call per headline on this branch, token-only (NO
            # x_search), so a few cents per batch at most. Caught arm
            # B's low-trade-count regression after the first refactor
            # cut this out.
            r = _jev_noul_per_headline(client, h, portfolio_tickers)
            if r is None:
                return (mm_prob, False, mm_ms)
            p2, mat2, ms2 = r
            return (p2, mat2, mm_ms + ms2)

        if max_workers == 1 or len(headlines) == 1:
            results = [_one(h) for h in headlines]
        else:
            from concurrent.futures import ThreadPoolExecutor
            workers = min(max_workers, len(headlines))
            with ThreadPoolExecutor(
                max_workers=workers, thread_name_prefix="jev-mat",
            ) as ex:
                # executor.map preserves input order so per_headline
                # stays aligned to the caller's headline list.
                results = list(ex.map(_one, headlines))

        per: list[tuple[str, float, bool]] = []
        any_material = False
        max_prob = 0.0
        ms_total = 0.0
        ms_max = 0.0
        for h, (prob, mat, ms) in zip(headlines, results, strict=True):
            ms_total += ms
            if ms > ms_max:
                ms_max = ms
            per.append((h[:200], prob, mat))
            if mat:
                any_material = True
            if prob > max_prob:
                max_prob = prob
        # Confidence: max per-headline probability when material=True,
        # distance-from-ambiguity of the max otherwise.
        if any_material:
            conf = max_prob
        else:
            conf = min(1.0, abs(max_prob - 0.5) * 2.0)
        result = MaterialityResult(
            material=any_material,
            confidence=conf,
            from_jev=True,
            per_headline=tuple(per),
            jev_ms_total=ms_total,
            jev_ms_max=ms_max,
        )
        # Only cache clean Jev results. The deterministic fallback is
        # not cached so a transient Jev outage can't pin it for 5 min.
        _jev_cache_write(cache_path, result)
        logger.info(
            "jev_cache_store key=%s material=%s confidence=%.2f ms_total=%.0f",
            cache_key[:12], result.material, result.confidence,
            result.jev_ms_total,
        )
        return result
    except Exception as e:  # noqa: BLE001
        logger.warning(
            "jev_client.materiality_check unexpected failure (%s); "
            "falling back", e,
        )
        return _deterministic_materiality(headlines, portfolio_tickers)


def _materiality_check_batch_deprecated(
    headlines: list[str], portfolio_tickers: set[str],
) -> MaterialityResult:
    """Legacy batch-mode Jev call. Kept for reference / rollback but
    not on the code path anymore. Batch mode was found to dilute a
    single good headline hiding in a batch of noise, so we moved
    per-headline in the arm-C launch on 2026-09-22.
    """
    client = _get_client()
    if client is None:
        return _deterministic_materiality(headlines, portfolio_tickers)
    try:
        state = _render_materiality_state(headlines, portfolio_tickers)
        resp = client.system_one(
            state=state,
            questions={
                "material": Noul(
                    instructions=(
                        "The news batch contains at least one item that "
                        "would change the risk or return outlook for "
                        "any ticker in the current portfolio, at a "
                        "magnitude worth re-evaluating positions for"
                    ),
                ),
            },
        )
        answer = resp.answers["material"]
        # NoulAnswer.noul is a *calibrated probability* that the
        # assertion is true, not a bool. Bucket at 0.5 to get the
        # yes/no; keep the probability as the confidence field so
        # downstream logging can grade calibration over time. The
        # SDK docstring and earlier docs implied bool - this bit us
        # in the live smoke test where every batch came back True
        # regardless of content because bool(0.02) == True.
        noul_prob = float(getattr(answer, "noul", 0.5) or 0.0)
        is_material = noul_prob >= 0.5
        # Distance-from-ambiguity as confidence: 0.5 -> 0, 0.02 or
        # 0.98 -> ~1.0. Matches how a Bernoulli-like output should
        # be scored.
        conf = min(1.0, abs(noul_prob - 0.5) * 2.0)
        return MaterialityResult(
            material=is_material, confidence=conf, from_jev=True,
        )
    except Exception as e:  # noqa: BLE001
        logger.warning(
            "jev_client.materiality_check failed (%s); falling back", e,
        )
        return _deterministic_materiality(headlines, portfolio_tickers)


def _render_materiality_state(
    headlines: list[str], portfolio_tickers: set[str],
) -> str:
    port = ", ".join(sorted(t.upper() for t in portfolio_tickers)) or "(empty)"
    lines = [f"portfolio: {port}", "news batch:"]
    for h in headlines[:20]:  # bound the token count on huge batches
        lines.append(f"- {h.strip()[:200]}")
    if len(headlines) > 20:
        lines.append(f"... and {len(headlines) - 20} more headlines")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _extract_confidence(answer: Any) -> float:
    """Best-effort read of the calibrated probability off a Jev answer.
    SDK versions have moved this field around (probability, confidence,
    scores dict). Return 0.5 as a safe neutral when we can't find it.
    """
    for attr in ("probability", "confidence"):
        v = getattr(answer, attr, None)
        if isinstance(v, int | float):
            return max(0.0, min(1.0, float(v)))
    scores = getattr(answer, "scores", None) or getattr(answer, "probabilities", None)
    if isinstance(scores, dict) and scores:
        try:
            return max(0.0, min(1.0, float(max(scores.values()))))
        except (TypeError, ValueError):
            pass
    return 0.5


def _reset_client_for_tests() -> None:
    """Test helper: drop the cached client so a monkeypatched SDK
    is picked up on next call. Not used at runtime."""
    global _client, _client_fatal_error
    with _client_lock:
        _client = None
        _client_fatal_error = None
