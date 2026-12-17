"""FastAPI + WebSocket server for the live paper-loop dashboard.

Runs alongside the loop on a background thread so a single `paper-loop
--serve-dashboard` invocation gives the operator a live view without a
second process.

REST endpoints hydrate the initial page state; the WebSocket streams every
subsequent session event so the UI updates in real time. Static files (the
built Vite bundle) are served from `dashboard/dist/` when present, giving
you a single production URL to hit.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import mimetypes
import os
import re
import secrets
import threading
import time
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from agentic_investor.dashboard.arm_context import ExperimentContext
from agentic_investor.dashboard.events import get_bus

logger = logging.getLogger(__name__)


_TICK_COST_RE = re.compile(
    r"\[tick_cost\].*prompt_tokens=(\d+).*cached_tokens=(\d+)"
    r".*cost_usd=\$([\d.]+)"
)


def _parse_tick_cost_stats(exp_name: str, arm_id: str) -> dict | None:
    """Read the arm's session log and aggregate its tick_cost rows.

    Runs on every compare-summary request; on 5 days of ticks the log is
    still small enough to whole-file scan under the SWR poll interval.
    If perf becomes an issue we can memo by mtime.
    """
    path = Path("out/experiments") / exp_name / f"{arm_id}.log"
    if not path.exists():
        return None
    costs: list[float] = []
    tot_prompt = 0
    tot_cached = 0
    try:
        with path.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                m = _TICK_COST_RE.search(line)
                if m:
                    tot_prompt += int(m.group(1))
                    tot_cached += int(m.group(2))
                    costs.append(float(m.group(3)))
    except OSError:
        return None
    if not costs:
        return {}
    last5 = costs[-5:]
    return {
        "ticks": len(costs),
        "regen_cost_total": round(sum(costs), 4),
        "regen_cost_avg": round(sum(costs) / len(costs), 4),
        "regen_cost_last5_avg": round(sum(last5) / len(last5), 4),
        "cache_hit_pct": round(
            (tot_cached / tot_prompt) * 100, 1
        ) if tot_prompt > 0 else 0.0,
    }

# On Windows, Python's mimetypes.guess_type reads from the registry and
# sometimes returns 'text/plain' for .js files. Browsers refuse to execute
# scripts with that MIME type. Force the correct types before StaticFiles
# resolves them.
mimetypes.add_type("application/javascript", ".js")
mimetypes.add_type("application/javascript", ".mjs")
mimetypes.add_type("text/css", ".css")
mimetypes.add_type("image/svg+xml", ".svg")

_DIST = Path(__file__).parent.parent.parent.parent / "dashboard" / "dist"


def _read_spend_ledger(path: str) -> float:
    """Dollar-spend ledger reader for the daily caps that back arms E
    and I. Shape mirrors what social_signal / graph write: a JSON
    object with a 'usd' field. Missing or malformed file -> 0.0 so
    the status endpoint can't crash on a cold start."""
    try:
        p = Path(path)
        if not p.exists():
            return 0.0
        return float(json.loads(p.read_text(encoding="utf-8")).get("usd", 0.0))
    except (OSError, ValueError, TypeError):
        return 0.0

# arm_id -> (session_dir, cached_at_epoch). Refreshed lazily every
# _ARM_SESSION_CACHE_TTL seconds since arms can (in principle) rotate
# session dirs mid-run (e.g. streamer restart).
_ARM_SESSION_DIRS: dict[str, tuple[Path, float]] = {}
# arm_id -> (all today's dirs oldest-first, cached_at_epoch). Separate
# from _ARM_SESSION_DIRS because that one tracks only the newest; this
# one is what the history-replay readers want when the supervisor was
# restarted mid-day.
_ARM_SESSION_DIRS_ALL: dict[str, tuple[list[Path], float]] = {}
_ARM_SESSION_CACHE_TTL = 60.0


def _resolve_arm_session_dir(arm_id: str) -> Path | None:
    """Find the most-recent session dir whose events are tagged arm_id."""
    cached = _ARM_SESSION_DIRS.get(arm_id)
    if cached and (time.time() - cached[1]) < _ARM_SESSION_CACHE_TTL:
        if cached[0].exists():
            return cached[0]
    root = Path("out/sessions")
    if not root.exists():
        return None
    # Newest first — first hit wins.
    for d in sorted(root.iterdir(), key=lambda p: p.name, reverse=True):
        jl = d / "session.jsonl"
        if not jl.exists():
            continue
        try:
            with jl.open("r", encoding="utf-8", errors="replace") as f:
                # Peek up to 5 lines; session_start may not have arm_id
                # but subsequent events will (arm_id is stamped in the
                # SessionRecorder.log path, so anything after startup is
                # tagged).
                for _ in range(5):
                    line = f.readline()
                    if not line:
                        break
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if row.get("arm_id") == arm_id:
                        _ARM_SESSION_DIRS[arm_id] = (d, time.time())
                        return d
        except OSError:
            continue
    return None


def _resolve_arm_session_dirs(arm_id: str) -> list[Path]:
    """All of today's session dirs for arm_id, oldest-first.

    Supervisor restarts spawn a fresh dir each time, so a day's events
    for one arm can be split across several dirs. Readers that want the
    full day (news-reactions, divergence history, hydration tail) need
    all of them concatenated; only the live file-tail websocket wants
    just the newest, which keeps using `_resolve_arm_session_dir`.
    """
    cached = _ARM_SESSION_DIRS_ALL.get(arm_id)
    if cached and (time.time() - cached[1]) < _ARM_SESSION_CACHE_TTL:
        if all(p.exists() for p in cached[0]):
            return cached[0]
    root = Path("out/sessions")
    if not root.exists():
        return []
    # "Today" is the current ET trading day. Session dir names are UTC
    # timestamps, so a dir launched 20:00 ET lives under tomorrow's UTC
    # date; filtering by UTC-date prefix drops it from today's view.
    # Use the session.jsonl mtime in ET instead, which is naturally
    # anchored to when the arm is actually writing events.
    from datetime import datetime as _dt
    from zoneinfo import ZoneInfo
    _ET = ZoneInfo("America/New_York")
    today_et = _dt.now(_ET).date()
    hits: list[Path] = []
    for d in sorted(root.iterdir(), key=lambda p: p.name):
        jl = d / "session.jsonl"
        if not jl.exists():
            continue
        try:
            mtime_et = _dt.fromtimestamp(jl.stat().st_mtime, _ET).date()
        except OSError:
            continue
        if mtime_et != today_et:
            continue
        # Match arm by directory suffix first (fast); fall back to
        # peeking the first few lines if the naming convention changes.
        matches = d.name.endswith(f"_{arm_id}")
        if not matches:
            try:
                with jl.open("r", encoding="utf-8", errors="replace") as f:
                    for _ in range(5):
                        line = f.readline()
                        if not line:
                            break
                        try:
                            row = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        if row.get("arm_id") == arm_id:
                            matches = True
                            break
            except OSError:
                continue
        if matches:
            hits.append(d)
    _ARM_SESSION_DIRS_ALL[arm_id] = (hits, time.time())
    return hits


def _tail_arm_session_events(arm_id: str, limit: int) -> list[dict]:
    """Return the last `limit` events from arm's session.jsonl on disk.

    Walks every session dir for this arm today (oldest-first) and keeps
    the tail across the concatenation, so a supervisor restart doesn't
    orphan the morning's events.
    """
    dirs = _resolve_arm_session_dirs(arm_id)
    if not dirs:
        return []
    # deque(maxlen=limit) keeps only the tail without loading everything.
    buf: deque[dict] = deque(maxlen=limit)
    for d in dirs:
        jl = d / "session.jsonl"
        if not jl.exists():
            continue
        try:
            with jl.open("r", encoding="utf-8", errors="replace") as f:
                for line in f:
                    try:
                        buf.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
        except OSError:
            continue
    return list(buf)


@asynccontextmanager
async def _lifespan(app: FastAPI):
    # Bind the running loop to the bus so cross-thread publishes work.
    get_bus().bind_loop(asyncio.get_running_loop())
    logger.info("dashboard event bus bound to loop")
    yield


def _check_basic_creds(authorization_header: str) -> bool:
    """Match the Basic-auth header against DASHBOARD_USER / DASHBOARD_PASS.

    Returns True when creds match, False otherwise. Returns True when the
    env vars aren't set (dev mode — no auth). Uses constant-time compare
    so it doesn't leak timing info about which of user/pass was wrong.
    """
    user = os.getenv("DASHBOARD_USER")
    pw = os.getenv("DASHBOARD_PASS")
    if not user or not pw:
        return True
    if not authorization_header.startswith("Basic "):
        return False
    try:
        decoded = base64.b64decode(authorization_header[6:]).decode("utf-8", "ignore")
    except Exception:  # noqa: BLE001
        return False
    got_user, _, got_pw = decoded.partition(":")
    return secrets.compare_digest(got_user, user) and secrets.compare_digest(
        got_pw, pw
    )


def _basic_auth_guard(request: Request) -> Response | None:
    """HTTP middleware helper: 401 on bad creds, None to let request through.
    Health endpoint stays open so uptime pings don't need creds.
    """
    if request.url.path == "/api/health":
        return None
    if _check_basic_creds(request.headers.get("authorization", "")):
        return None
    return Response(
        status_code=401,
        headers={"WWW-Authenticate": 'Basic realm="agentic-investor"'},
    )


def _period_cutoff(period: str):
    """UTC cutoff timestamp for a dashboard period selector.

    `1d` means "since today's market open (9:30 ET)", not "24 hours
    ago". The compare chart and summary table use this so the baseline
    doesn't drift leftward as the trading day progresses - before this
    helper, a rolling 24h window moved the chart's leftmost point and
    the summary's delta baseline forward with wall-clock time, which
    looked like "the chart is moving on its own".

    Called before today's 9:30 ET open, rolls back to yesterday's open
    so there's always some data to render.

    Longer periods (`3d`, `1w`, `1mo`, `3mo`, `1y`) stay on a plain
    calendar-rolling cutoff - the session-alignment only matters when
    the question is "is this today's data".
    """
    import zoneinfo
    from datetime import UTC as _UTC
    from datetime import datetime as _dt
    from datetime import timedelta as _td

    p = (period or "").lower()
    now = _dt.now(_UTC)
    if p == "1d":
        et = zoneinfo.ZoneInfo("America/New_York")
        now_et = now.astimezone(et)
        open_et = now_et.replace(hour=9, minute=30, second=0, microsecond=0)
        if now_et < open_et:
            open_et = open_et - _td(days=1)
        return open_et.astimezone(_UTC)
    days_map = {"3d": 3, "1w": 7, "1mo": 31, "3mo": 93, "1y": 366}
    n = days_map.get(p, 1)
    return now - _td(days=n)


def create_app(
    experiment: ExperimentContext | None = None,
) -> FastAPI:
    app = FastAPI(
        title="Agentic Investor dashboard",
        version="0.1.0",
        lifespan=_lifespan,
    )
    app.state.experiment = experiment  # None => legacy single-arm mode
    app.state._div_last_fp = 0.0
    # Dev-mode CORS so `npm run dev` on :5173 can hit the API on :8000.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def _auth(request: Request, call_next):
        blocked = _basic_auth_guard(request)
        if blocked is not None:
            return blocked
        return await call_next(request)

    @app.middleware("http")
    async def _arm_ctx(request: Request, call_next):
        exp = app.state.experiment
        if exp is None:
            return await call_next(request)
        arm_id = request.query_params.get("arm")
        arm = exp.arm(arm_id) if arm_id else exp.default_arm()
        if arm is None:
            return await call_next(request)
        from agentic_investor.runtime_context import (
            reset_arm_context,
            set_arm_context,
        )
        tokens = set_arm_context(arm.db_url, arm.alpaca_account)
        try:
            return await call_next(request)
        finally:
            reset_arm_context(tokens)

    @app.get("/api/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.get("/api/experiment/status")
    def experiment_status() -> dict:
        """Per-arm liveness + cache snapshot. Lets me glance at a URL
        on Monday morning instead of grepping experiment.out for every
        arm. Each per-arm block:
          - last_snapshot_ts, last_order_ts: freshest timestamps the
            paper SQLite file knows about (None if arm hasn't fired
            yet this run)
          - n_snapshots_today, n_orders_today
          - cache_counts: how many fresh daily cache files landed per
            signal source (PEAD / correlation / regime / fundamentals
            / social). Zero across the board = cold start; dropping to
            zero mid-day = cache dir wiped
        """
        import glob
        import sqlite3 as _sqlite3
        from datetime import UTC as _UTC
        from datetime import date as _date
        from datetime import datetime as _dt

        from agentic_investor.flags import flags
        exp = app.state.experiment
        if exp is None:
            return {"mode": "single",
                    "note": "no experiment loaded; /api/portfolio for single-arm state"}

        today = _date.today().isoformat()

        def _probe_arm(arm) -> dict:
            db_path = arm.db_url.removeprefix("sqlite:///") if arm.db_url else ""
            out: dict = {
                "arm_id": arm.arm_id,
                "account": arm.alpaca_account,
                "last_snapshot_ts": None,
                "last_order_ts": None,
                "n_snapshots_today": 0,
                "n_orders_today": 0,
            }
            if db_path and Path(db_path).exists():
                try:
                    with _sqlite3.connect(db_path) as c:
                        row = c.execute(
                            "SELECT MAX(captured_at), SUM(CASE WHEN "
                            "captured_at LIKE ? THEN 1 ELSE 0 END) FROM "
                            "paper_snapshots",
                            (f"{today}%",),
                        ).fetchone()
                        if row:
                            out["last_snapshot_ts"] = row[0]
                            out["n_snapshots_today"] = int(row[1] or 0)
                        row2 = c.execute(
                            "SELECT MAX(submitted_at), SUM(CASE WHEN "
                            "submitted_at LIKE ? THEN 1 ELSE 0 END) FROM "
                            "paper_orders",
                            (f"{today}%",),
                        ).fetchone()
                        if row2:
                            out["last_order_ts"] = row2[0]
                            out["n_orders_today"] = int(row2[1] or 0)
                except _sqlite3.Error:
                    pass
            return out

        return {
            "mode": "experiment",
            "name": exp.name,
            "as_of": _dt.now(_UTC).isoformat(timespec="seconds"),
            "arms": [_probe_arm(a) for a in exp.arms],
            "cache_counts": {
                "pead_today": len(glob.glob(f".cache/pead/*_{today}.json")),
                "correlation_today": len(glob.glob(
                    f".cache/correlation/*_{today}.json")),
                "regime_fred_today": len(glob.glob(
                    f".cache/regime/fred_*_{today}.json")),
                "fundamentals_today": len(glob.glob(
                    f".cache/fundamentals/*_{today}.json")),
                "social_today": len(glob.glob(
                    f".cache/social/*_{today}.json")),
                "xai_spend_usd": _read_spend_ledger(
                    f".cache/social/xai_spend_{today}.json"),
                "ensemble_spend_usd": _read_spend_ledger(
                    f".cache/ensemble/arm_e_spend_{today}.json"),
                # Cap values live in flags.py; serve them alongside the
                # spend so the frontend doesn't have to mirror them in
                # a second place. Change the backend flag, dashboard
                # follows on next poll (15s).
                "xai_cap_usd": float(flags.SOCIAL_GROK_DAILY_CAP_USD),
                "ensemble_cap_usd": float(flags.ENSEMBLE_DAILY_CAP_USD),
            },
        }

    @app.get("/api/experiment/meta")
    def experiment_meta() -> dict:
        exp = app.state.experiment
        if exp is None:
            return {"mode": "single"}
        return {
            "mode": "experiment",
            "name": exp.name,
            "arms": [
                {"id": a.arm_id, "account": a.alpaca_account}
                for a in exp.arms
            ],
            "default_arm": exp.default_arm().arm_id,
        }

    @app.get("/api/experiment/compare/summary")
    def experiment_compare_summary(period: str | None = None) -> dict:
        """Per-arm summary + P&L delta.

        `period` matches the equity chart's period selector (1d/3d/1w/
        1mo/3mo/1y). When set, delta_dollars/delta_pct are computed
        against the FIRST snapshot inside the window, so the table
        agrees with what the chart is showing instead of always
        reporting session-lifetime P&L. Unset -> session baseline
        (behaviour before this change).
        """
        exp = app.state.experiment
        if exp is None:
            return JSONResponse(
                {"error": "not in experiment mode"}, status_code=400,
            )
        from agentic_investor.runtime_context import (
            reset_arm_context,
            set_arm_context,
        )
        from agentic_investor.tools.paper_broker import get_broker
        from agentic_investor.tools.paper_store import (
            list_orders,
            list_snapshots,
        )

        rows = []
        for arm in exp.arms:
            tokens = set_arm_context(arm.db_url, arm.alpaca_account)
            try:
                summary: dict = {
                    "arm_id": arm.arm_id,
                    "account": arm.alpaca_account,
                }
                try:
                    broker = get_broker()
                    acct = broker.get_account()
                    summary["equity"] = float(acct.equity)
                    summary["cash"] = float(acct.cash)
                    summary["portfolio_value"] = float(acct.portfolio_value)
                    positions = broker.get_positions()
                    summary["positions_count"] = len(positions)
                    summary["positions"] = [
                        {
                            "ticker": p.ticker,
                            "qty": p.qty,
                            "market_value": p.market_value,
                            "unrealized_pl_pct": p.unrealized_pl_pct,
                        }
                        for p in positions
                    ]
                    summary["cash_pct"] = round(
                        (float(acct.cash) / float(acct.equity)) * 100, 2
                    ) if float(acct.equity) > 0 else None
                except Exception as e:  # noqa: BLE001
                    summary["broker_error"] = str(e)
                try:
                    orders = list_orders(limit=1000)
                    summary["n_orders"] = len(orders)
                    filled = [
                        o for o in orders
                        if o.get("status") in ("filled", "partially_filled")
                    ]
                    buys = sum(
                        float(o.get("qty") or 0)
                        * float(o.get("filled_avg_price") or 0)
                        for o in filled if o.get("side") == "buy"
                    )
                    sells = sum(
                        float(o.get("qty") or 0)
                        * float(o.get("filled_avg_price") or 0)
                        for o in filled if o.get("side") == "sell"
                    )
                    summary["buys_notional"] = round(buys, 2)
                    summary["sells_notional"] = round(sells, 2)
                    summary["turnover"] = round(buys + sells, 2)
                except Exception as e:  # noqa: BLE001
                    summary["orders_error"] = str(e)
                try:
                    snaps = list_snapshots(limit=5000)
                    if snaps:
                        summary["last_snapshot_at"] = snaps[0]["captured_at"]
                        # snaps is newest-first. Baseline = oldest inside
                        # `period` when set (so the table's delta aligns
                        # with what the equity chart is showing), else
                        # the arm's session-open (snaps[-1]).
                        baseline_snap = snaps[-1]
                        if period:
                            from datetime import datetime as _dt
                            cutoff = _period_cutoff(period)

                            def _fresh(iso: str, _cut=cutoff) -> bool:
                                # `cutoff` bound as a default arg (not a
                                # free var) so B023 doesn't flag a
                                # closure-in-loop capture -- this fn
                                # only lives for the current iteration.
                                try:
                                    ts = _dt.fromisoformat(
                                        iso.replace("Z", "+00:00")
                                    )
                                    return ts >= _cut
                                except ValueError:
                                    return True

                            in_window = [
                                s for s in snaps if _fresh(s["captured_at"])
                            ]
                            if in_window:
                                baseline_snap = in_window[-1]  # oldest in window
                        open_equity = float(baseline_snap["account"]["equity"])
                        summary["opening_equity"] = round(open_equity, 2)
                        summary["baseline_at"] = baseline_snap["captured_at"]
                        if "equity" in summary and open_equity > 0:
                            delta = summary["equity"] - open_equity
                            summary["delta_dollars"] = round(delta, 2)
                            summary["delta_pct"] = round(
                                (delta / open_equity) * 100, 4
                            )
                except Exception:  # noqa: BLE001
                    pass
                # Regen cost + cache hit: parsed from the arm's session log.
                # Written by paper-loop tick_cost events, aggregated live so
                # A/B compare shows the ensemble-vs-single cost gap directly.
                stats = _parse_tick_cost_stats(exp.name, arm.arm_id)
                if stats:
                    summary.update(stats)
            finally:
                reset_arm_context(tokens)
            rows.append(summary)
        return {"experiment": exp.name, "arms": rows}

    @app.get("/api/experiment/compare/news-reactions")
    def experiment_compare_news_reactions(
        limit: int = 30,
        scan_limit: int = 500,
        only_matched: bool = True,
        window_sec: int = 300,
    ) -> dict:
        """For each recent news event, show which arms fired a regen
        within a lookahead window after it.

        All arms share the same news bus so news_received events are
        identical across arm logs. We pick arm A's log as the canonical
        news list, then correlate each news_ts against per-arm regen_done
        events. Not a causal claim - a regen firing shortly after a news
        event might be triggered by other news / price / interval - but a
        useful "reactivity" signal for A/B comparison at a glance. The
        `window_sec` query param lets the caller choose how loose the
        correlation is (default 5 min; pass 86400 for a full day).
        """
        exp = app.state.experiment
        if exp is None:
            return JSONResponse(
                {"error": "not in experiment mode"}, status_code=400,
            )
        from datetime import datetime as _dt

        WINDOW_SEC = max(1, int(window_sec))

        def _parse_ts(s: str) -> _dt | None:
            try:
                return _dt.fromisoformat(s.replace("Z", "+00:00"))
            except (ValueError, AttributeError):
                return None

        def _load_events(arm_id: str, wanted: set[str]) -> list[dict]:
            # Walk every session dir for this arm today (oldest-first)
            # so a supervisor restart doesn't orphan the morning's news
            # reactions into a stale dir the resolver skips.
            out: list[dict] = []
            for d in _resolve_arm_session_dirs(arm_id):
                jl = d / "session.jsonl"
                if not jl.exists():
                    continue
                try:
                    with jl.open(
                        "r", encoding="utf-8", errors="replace",
                    ) as f:
                        for line in f:
                            try:
                                row = json.loads(line)
                            except json.JSONDecodeError:
                                continue
                            if row.get("event") in wanted:
                                out.append(row)
                except OSError:
                    continue
            return out

        first_arm = exp.arms[0].arm_id
        news = _load_events(first_arm, {"news_received"})
        if not news:
            return {"experiment": exp.name, "news_reactions": []}

        # Per-arm indexes: regens (for rec metadata lookup) + attribution
        # rows (the actual trade-burst anchors) + skips + order
        # submissions + hot signals. Two paths fire orders in the loop:
        #
        # 1. Fresh regen: regen_start -> regen_done -> trade_plan ->
        #    regen_attribution -> order_submitted x N.
        # 2. Drift-band on stale rec: regen_start -> opinion_drift_skip
        #    -> trade_plan -> regen_attribution -> order_submitted x N
        #    (no regen_done - the LLM said "barely moved", but prices
        #    drifted enough that the existing rec's targets warrant
        #    trades).
        #
        # Both paths emit regen_attribution ~150ms before the orders.
        # So we anchor trade buckets on regen_attribution, not
        # regen_done. Pre-fix we bucketed on regen_done + a 5s grace
        # window and lost all drift-band trades (their originating rec's
        # regen_done was minutes/hours earlier, way outside the grace).
        per_arm_regens: dict[str, list[tuple[_dt, dict]]] = {}
        per_arm_skips: dict[str, list[tuple[_dt, dict]]] = {}
        per_arm_orders: dict[str, list[tuple[_dt, dict]]] = {}
        per_arm_hot_signals: dict[str, list[tuple[_dt, dict]]] = {}
        per_arm_attributions: dict[str, list[tuple[_dt, dict]]] = {}
        for arm in exp.arms:
            evs = _load_events(
                arm.arm_id,
                {
                    "regen_done",
                    "materiality_skip",
                    "materiality_bypass_promoted",
                    "order_submitted",
                    "finbert_hot_signal",
                    "regen_attribution",
                },
            )
            regens: list[tuple[_dt, dict]] = []
            skips: list[tuple[_dt, dict]] = []
            orders: list[tuple[_dt, dict]] = []
            hots: list[tuple[_dt, dict]] = []
            attrs: list[tuple[_dt, dict]] = []
            for ev in evs:
                ts = _parse_ts(ev.get("ts", ""))
                if ts is None:
                    continue
                if ev["event"] == "regen_done":
                    regens.append((ts, ev))
                elif ev["event"] == "order_submitted":
                    orders.append((ts, ev))
                elif ev["event"] == "finbert_hot_signal":
                    hots.append((ts, ev))
                elif ev["event"] == "regen_attribution":
                    attrs.append((ts, ev))
                else:
                    skips.append((ts, ev))
            per_arm_regens[arm.arm_id] = regens
            per_arm_skips[arm.arm_id] = skips
            per_arm_orders[arm.arm_id] = orders
            per_arm_hot_signals[arm.arm_id] = hots
            per_arm_attributions[arm.arm_id] = sorted(attrs)

        # rec_id -> most-recent regen_done metadata, for looking up
        # targets_count + cash_pct + trigger on drift-band bursts that
        # trade against a stale rec.
        per_arm_rec_meta: dict[str, dict[int, dict]] = {
            a.arm_id: {} for a in exp.arms
        }
        for arm in exp.arms:
            for _r_ts, r in per_arm_regens.get(arm.arm_id, []):
                rid = r.get("rec_id")
                if rid is None:
                    continue
                per_arm_rec_meta[arm.arm_id][int(rid)] = r

        # A regen counts as "reacting to news" only if its trigger came
        # from the news pipeline. Startup regens (no-unprocessed-news),
        # price-move triggers, etc. would dump their orders under
        # whatever news happened to arrive nearby - noise, not signal.
        from agentic_investor.orchestrator.decision_engine import (
            NEWS_DRIVEN_TRIGGERS as news_driven_triggers,
        )
        # Broad ETFs: macro news often tags SPY/QQQ but the LLM might
        # act on any held name (Fed rate change -> trim tech). Allow
        # attribution when the news is one of these even if the traded
        # tickers don't match by name.
        macro_news_tickers = {
            "SPY", "QQQ", "DIA", "IWM", "VOO", "VTI", "VGK", "EEM",
        }
        # Bursts are the attribution anchor now (not regen_done), so a
        # single rec_id can produce multiple bursts (fresh regen + N
        # drift-band trades). Track claimed by (rec_id, attribution_ts)
        # so the "first news wins" rule still holds per-burst.
        claimed_bursts: dict[str, set[tuple[int, float]]] = {
            a.arm_id: set() for a in exp.arms
        }

        # For each attribution, collect orders in the window
        # [attribution_ts, next_attribution_ts) capped at ORDER_GRACE.
        # ORDER_GRACE is per-burst, not per-rec, so the drift-band
        # trades that fire 17 min after their rec's regen_done still
        # get bucketed correctly - their attribution row landed ~150ms
        # before the orders regardless of how stale the rec is.
        ORDER_GRACE = 5.0

        # Per-arm bursts: list of dicts anchored on regen_attribution.
        # Each entry has attribution ts, rec_id, trigger (from the
        # attribution row itself), trigger_tickers (news tickers the
        # loop attributed to this burst), and the orders bucket.
        per_arm_bursts: dict[str, list[dict]] = {a.arm_id: [] for a in exp.arms}
        for arm in exp.arms:
            attribs = per_arm_attributions.get(arm.arm_id, [])
            orders_all = sorted(per_arm_orders.get(arm.arm_id, []))
            for i, (a_ts, a) in enumerate(attribs):
                rec_id = a.get("rec_id")
                if rec_id is None:
                    continue
                cutoff = attribs[i + 1][0] if i + 1 < len(attribs) else None
                bucket: list[dict] = []
                for o_ts, o in orders_all:
                    delta = (o_ts - a_ts).total_seconds()
                    if delta < 0 or delta > ORDER_GRACE:
                        continue
                    if cutoff is not None and o_ts >= cutoff:
                        continue
                    try:
                        qty = float(o.get("qty") or 0)
                    except (TypeError, ValueError):
                        qty = 0.0
                    bucket.append({
                        "ticker": (o.get("ticker") or "?").upper(),
                        "side": (o.get("side") or "?").lower(),
                        "qty": round(qty, 4),
                    })
                per_arm_bursts[arm.arm_id].append({
                    "attribution_ts": a_ts,
                    "rec_id": int(rec_id),
                    "trigger": a.get("trigger") or "",
                    "trigger_tickers": {
                        t.upper() for t in (a.get("trigger_tickers") or [])
                    },
                    "orders": bucket,
                })

        # Scan a wider window of news than we return so we don't miss
        # older-but-matched events (news arrives faster than reactions
        # log, so a fresh limit=20 window can push out a matched news
        # from 3 min ago that has an arm reaction).
        news = news[-scan_limit:]

        # Pre-pass: pick each burst's nearest matching news event. With
        # a 5 min window a burst rarely has more than one candidate, so
        # "first news wins" was fine. With a full-day window every
        # morning headline is a candidate for every afternoon burst and
        # the earliest one claimed them all, leaving matches only in
        # the first hour of the day. News is walked chronologically and
        # the assignment overwritten on every match, so the last write
        # is the nearest news.
        HOT_LOOKBACK_SEC = 90.0
        nearest_news_idx: dict[str, dict[tuple[int, float], int]] = {
            a.arm_id: {} for a in exp.arms
        }
        for pre_n_idx, pre_n in enumerate(news):
            pre_n_ts = _parse_ts(pre_n.get("ts", ""))
            if pre_n_ts is None:
                continue
            pre_news_ticker = (pre_n.get("ticker") or "").upper() or None
            pre_is_macro = (
                pre_news_ticker in macro_news_tickers if pre_news_ticker else False
            )
            for pre_arm in exp.arms:
                pre_arm_hots = per_arm_hot_signals.get(pre_arm.arm_id, [])
                for pre_burst in per_arm_bursts.get(pre_arm.arm_id, []):
                    pre_b_ts = pre_burst["attribution_ts"]
                    pre_delta = (pre_b_ts - pre_n_ts).total_seconds()
                    if pre_delta < 0 or pre_delta > WINDOW_SEC:
                        continue
                    if pre_burst["trigger"] not in news_driven_triggers:
                        continue
                    pre_order_tickers = {
                        (o.get("ticker") or "").upper()
                        for o in pre_burst["orders"]
                    }
                    pre_matches = bool(
                        pre_news_ticker
                        and pre_news_ticker in pre_order_tickers
                    )
                    if not pre_matches and pre_news_ticker:
                        for ph_ts, ph in pre_arm_hots:
                            pre_gap = (pre_b_ts - ph_ts).total_seconds()
                            if pre_gap < 0 or pre_gap > HOT_LOOKBACK_SEC:
                                continue
                            if (
                                (ph.get("ticker") or "").upper()
                                == pre_news_ticker
                            ):
                                pre_matches = True
                                break
                    if not pre_matches and pre_is_macro:
                        pre_matches = True
                    if (
                        not pre_matches
                        and pre_news_ticker
                        and pre_news_ticker in pre_burst["trigger_tickers"]
                    ):
                        pre_matches = True
                    if not pre_matches:
                        continue
                    pre_burst_key = (
                        pre_burst["rec_id"], pre_b_ts.timestamp(),
                    )
                    nearest_news_idx[pre_arm.arm_id][pre_burst_key] = pre_n_idx

        reactions: list[dict] = []
        for current_n_idx, n in enumerate(news):
            n_ts = _parse_ts(n.get("ts", ""))
            if n_ts is None:
                continue
            news_ticker = (n.get("ticker") or "").upper() or None
            is_macro = news_ticker in macro_news_tickers if news_ticker else False
            per_arm: dict[str, dict] = {}
            for arm in exp.arms:
                # A burst B attributes to news N if either N.ticker is
                # in B's orders (direct trade), OR an arm-local
                # finbert_hot_signal for N.ticker fired within ~90s
                # before B (causal trigger, even if B rotated to a peer
                # instead), OR N is a broad-market macro ticker, OR
                # the loop's own regen_attribution.trigger_tickers on
                # B lists N.ticker. On match, all orders in B are
                # shown so rotations count as reactions, not just the
                # ticker-matching leg.
                matching_orders: list[dict] = []
                matched_regen: dict | None = None
                arm_hots = per_arm_hot_signals.get(arm.arm_id, [])
                for burst in per_arm_bursts.get(arm.arm_id, []):
                    b_ts = burst["attribution_ts"]
                    delta = (b_ts - n_ts).total_seconds()
                    if delta < 0 or delta > WINDOW_SEC:
                        continue
                    trigger = burst["trigger"]
                    if trigger not in news_driven_triggers:
                        continue
                    rec_id = burst["rec_id"]
                    candidate_orders = burst["orders"]
                    order_tickers = {
                        (o.get("ticker") or "").upper() for o in candidate_orders
                    }
                    # Rule (a): direct order-ticker match.
                    matches = bool(news_ticker and news_ticker in order_tickers)
                    # Rule (b): news ticker triggered a hot-signal within
                    # the ~90s before the burst.
                    if not matches and news_ticker:
                        for h_ts, h in arm_hots:
                            gap = (b_ts - h_ts).total_seconds()
                            if gap < 0 or gap > HOT_LOOKBACK_SEC:
                                continue
                            if (h.get("ticker") or "").upper() == news_ticker:
                                matches = True
                                break
                    # Rule (c): broad-market macro news.
                    if not matches and is_macro:
                        matches = True
                    # Rule (d): loop's own attribution. If the burst's
                    # regen_attribution.trigger_tickers lists this news
                    # ticker, count it as attributed even if the LLM
                    # rotated away to a different name.
                    if not matches and news_ticker:
                        if news_ticker in burst["trigger_tickers"]:
                            matches = True
                    if not matches:
                        continue
                    burst_key = (rec_id, b_ts.timestamp())
                    # Nearest-news gating: only emit this (burst, news)
                    # pair if the pre-pass picked `current_n_idx` as the
                    # burst's nearest matching news. Replaces the old
                    # "first news wins" rule, which collapsed every
                    # burst onto the earliest news in a wide window.
                    if nearest_news_idx[arm.arm_id].get(burst_key) != current_n_idx:
                        continue
                    matching_orders = candidate_orders
                    rec_meta = per_arm_rec_meta[arm.arm_id].get(rec_id) or {}
                    matched_regen = {
                        "seconds": round(delta, 1),
                        "rec_id": rec_id,
                        "targets_count": len(rec_meta.get("targets") or {}),
                        "cash_pct": rec_meta.get("cash_pct"),
                        # Prefer burst's own trigger (may differ from
                        # the rec's original regen_done trigger when
                        # this is a drift-band re-attribution).
                        "trigger": trigger,
                    }
                    claimed_bursts[arm.arm_id].add(burst_key)
                    break
                regen_info = matched_regen
                orders_list = matching_orders
                # Skip only counts when there's no matched regen.
                skip_info: dict | None = None
                if regen_info is None:
                    for s_ts, s in per_arm_skips.get(arm.arm_id, []):
                        delta = (s_ts - n_ts).total_seconds()
                        if 0 <= delta <= 30:
                            skip_info = {
                                "seconds": round(delta, 1),
                                "kind": s.get("event"),
                            }
                            break
                if regen_info:
                    per_arm[arm.arm_id] = {
                        "reacted": "regen",
                        "regen": regen_info,
                        "orders": orders_list,
                    }
                elif skip_info:
                    per_arm[arm.arm_id] = {"reacted": "skip", **skip_info}
                else:
                    per_arm[arm.arm_id] = {"reacted": "none"}
            reactions.append({
                "ts": n.get("ts"),
                "ticker": n.get("ticker"),
                "headline": (n.get("headline") or "")[:140],
                "per_arm": per_arm,
            })
        if only_matched:
            reactions = [
                r for r in reactions
                if any(
                    a.get("reacted") in ("regen", "orders")
                    for a in r["per_arm"].values()
                )
            ]

        # Post-boot backlog attribution: on any restart, each arm's
        # first force-regen fires against ~N hours of overnight news
        # accumulated in the shared news_bus (SQLite), not the arm's
        # own live-streamer session log. So the news_received rows the
        # main loop above matches against don't exist for that batch,
        # and 8-20 orders per arm land in a black hole from the UI's
        # perspective. Synthesise one pseudo-row per arm whose burst
        # went unclaimed so those orders are visible somewhere.
        pseudo_rows: list[dict] = []
        for arm in exp.arms:
            for burst in per_arm_bursts.get(arm.arm_id, []):
                if burst["trigger"] != "force-regen":
                    continue
                burst_key = (burst["rec_id"], burst["attribution_ts"].timestamp())
                if burst_key in claimed_bursts[arm.arm_id]:
                    continue
                if not burst["orders"]:
                    continue
                rec_meta = per_arm_rec_meta[arm.arm_id].get(
                    burst["rec_id"],
                ) or {}
                pseudo_rows.append({
                    "ts": burst["attribution_ts"].isoformat(),
                    "ticker": "__POST_BOOT_BACKLOG__",
                    "headline": (
                        f"[{arm.arm_id}] post-boot backlog: "
                        f"force-regen rec {burst['rec_id']} shipped "
                        f"{len(burst['orders'])} orders against "
                        "news_bus content from before this arm booted"
                    ),
                    "per_arm": {
                        arm.arm_id: {
                            "reacted": "regen",
                            "regen": {
                                "seconds": 0.0,
                                "rec_id": burst["rec_id"],
                                "targets_count": len(
                                    rec_meta.get("targets") or {},
                                ),
                                "cash_pct": rec_meta.get("cash_pct"),
                                "trigger": "force-regen",
                            },
                            "orders": burst["orders"],
                        },
                    },
                })
        if pseudo_rows:
            reactions = pseudo_rows + reactions

        reactions = reactions[-limit:]
        return {"experiment": exp.name, "news_reactions": list(reversed(reactions))}

    @app.get("/api/experiment/compare/equity")
    def experiment_compare_equity(period: str = "1d") -> dict:
        exp = app.state.experiment
        if exp is None:
            return JSONResponse(
                {"error": "not in experiment mode"}, status_code=400,
            )
        from datetime import datetime as _dt

        from agentic_investor.runtime_context import (
            reset_arm_context,
            set_arm_context,
        )
        from agentic_investor.tools.paper_store import list_snapshots

        cutoff = _period_cutoff(period)

        def _fresh(iso: str) -> bool:
            try:
                return _dt.fromisoformat(iso.replace("Z", "+00:00")) >= cutoff
            except ValueError:
                return True

        series = []
        for arm in exp.arms:
            tokens = set_arm_context(arm.db_url, arm.alpaca_account)
            try:
                raw = list_snapshots(limit=5000)
                pts = [
                    {"ts": s["captured_at"],
                     "equity": float(s["account"]["equity"])}
                    for s in raw if _fresh(s["captured_at"])
                ]
                # oldest first for time-series rendering
                pts.reverse()
            except Exception:  # noqa: BLE001
                pts = []
            finally:
                reset_arm_context(tokens)
            series.append({"arm_id": arm.arm_id, "points": pts})
        return {"experiment": exp.name, "period": period, "arms": series}

    @app.get("/api/experiment/significance")
    def experiment_significance(since: str = "2026-09-22") -> dict:
        """Current A-vs-B / A-vs-C / B-vs-C paired-delta stats.
        Subprocesses scripts/ab_significance.py so we don't duplicate the
        bootstrap/Wilcoxon math; parses its stdout. Cached for 5 min
        since the inputs (close postmortems) only change at EOD.
        """
        import re as _re
        import subprocess as _sp
        import sys as _sys
        import time as _time

        cache_key = f"sig::{since}"
        cache = app.state.__dict__.setdefault("_sig_cache", {})
        hit = cache.get(cache_key)
        if hit and (_time.time() - hit["at"]) < 300:
            return hit["value"]

        try:
            result = _sp.run(
                [_sys.executable, "scripts/ab_significance.py",
                 "--since", since],
                cwd=Path(__file__).resolve().parents[3],
                capture_output=True, text=True,
                encoding="utf-8", errors="replace", timeout=30,
            )
        except Exception as exc:  # noqa: BLE001
            return {"error": f"significance subprocess failed: {exc}"}
        text = (result.stdout or "") + (result.stderr or "")
        # Grab the three pair blocks via block-level regex.
        pairs: list[dict] = []
        block_re = _re.compile(
            r"=== (\w+) vs (\w+) ===\s*\n"
            r"  n paired \(ticker,day\): (\d+)\s*\n"
            r"  mean delta:\s+\$([-+]?[0-9.]+)\s+\(median \$([-+]?[0-9.]+)\)\s*\n"
            r"  bootstrap 95% CI:\s+\[\$([-+]?[0-9.]+), \$([-+]?[0-9.]+)\]\s*\n"
            r"  Wilcoxon p-value:\s+([0-9.]+|N/A)",
        )
        for m in block_re.finditer(text):
            lhs, rhs, n, mean, median, ci_lo, ci_hi, p = m.groups()
            try:
                p_val = float(p) if p != "N/A" else None
            except ValueError:
                p_val = None
            pairs.append({
                "lhs": lhs, "rhs": rhs, "n": int(n),
                "mean_delta_usd": float(mean),
                "median_delta_usd": float(median),
                "ci_low_usd": float(ci_lo),
                "ci_high_usd": float(ci_hi),
                "p_value": p_val,
                "significant": p_val is not None and p_val < 0.05,
            })
        days_header = _re.search(r"loaded (\d+) days: (\S+) \.\. (\S+)", text)
        payload = {
            "since": since,
            "n_days": int(days_header.group(1)) if days_header else 0,
            "first_day": days_header.group(2) if days_header else None,
            "last_day": days_header.group(3) if days_header else None,
            "pairs": pairs,
        }
        cache[cache_key] = {"at": _time.time(), "value": payload}
        return payload

    @app.get("/api/experiment/divergences")
    def experiment_divergences(date_str: str | None = None,
                               limit: int = 50) -> dict:
        """Today's gate divergences + aggregate stats. Reads the JSONL
        gate_divergences.py writes; regenerates it mid-session if it's
        missing or stale (>60s old) so the live view stays fresh. The
        EOD run later adds forward-P&L enrichment to the same file."""
        import json as _json
        import subprocess as _sp
        import sys as _sys
        import time as _time
        from datetime import date as _date

        day = date_str or _date.today().isoformat()
        today = _date.today().isoformat()
        path = (Path(__file__).resolve().parents[3]
                / "out" / "analytics" / f"gate_divergences_{day}.jsonl")
        if day == today:
            now_t = _time.time()
            # Single async / fire-and-forget regen with --with-forward-pnl
            # on a 90s cadence. The script takes 30-60s because it hits
            # Alpaca bar data for each divergence, but we never block
            # the request. We always run with --with-forward-pnl so the
            # written JSONL always has ticker + pnl columns - never a
            # stripped-down version that would make the UI flash empty.
            # Use the project's venv python explicitly - the dashboard
            # itself may be launched by uv's system python which lacks
            # alpaca-py; if that python runs the script, the fetcher
            # fails to init and the JSONL comes out without forward-pnl.
            last_fp = app.state._div_last_fp  # type: ignore[attr-defined]
            if (not path.exists()) or now_t - last_fp > 90:
                try:
                    repo_root = Path(__file__).resolve().parents[3]
                    venv_py = repo_root / ".venv" / "Scripts" / "python.exe"
                    py = str(venv_py) if venv_py.exists() else _sys.executable
                    _sp.Popen(
                        [py,
                         str(repo_root / "scripts" / "gate_divergences.py"),
                         "--with-forward-pnl",
                         # Jev baseline (B) vs Jev + regime (G).
                         "--pair", "B,G"],
                        stdout=_sp.DEVNULL, stderr=_sp.DEVNULL,
                        cwd=str(repo_root),
                    )
                    app.state._div_last_fp = now_t  # type: ignore[attr-defined]
                except OSError:
                    pass
        rows: list[dict] = []
        if path.exists():
            with path.open(encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rows.append(_json.loads(line))
                    except _json.JSONDecodeError:
                        continue
        rows.sort(key=lambda r: r.get("ts", ""), reverse=True)
        # Count fires per acting-arm so the summary tracks whichever
        # pair gate_divergences.py was last run against. Legacy keys
        # `b_fires_c_abstains` / `c_fires_b_abstains` stay populated so
        # the current frontend keeps rendering on reasoning-quality
        # (pair=B,C); for other pairs the per-arm dict is the truth.
        pair_fires: dict[str, int] = {}
        for r in rows:
            arm = r.get("acting_arm")
            if arm:
                pair_fires[arm] = pair_fires.get(arm, 0) + 1
        b_fires = pair_fires.get("B", 0)
        c_fires = pair_fires.get("C", 0)

        def _agg(window_min: int) -> tuple[int, float]:
            key = f"acting_arm_pnl_{window_min}min_usd"
            scored = [r.get(key) for r in rows if r.get(key) is not None]
            return len(scored), round(sum(scored), 2)  # type: ignore[arg-type]

        n5, net5 = _agg(5)
        n15, net15 = _agg(15)
        n30, net30 = _agg(30)
        return {
            "date": day,
            "total": len(rows),
            "b_fires_c_abstains": b_fires,
            "c_fires_b_abstains": c_fires,
            "pair_fires": pair_fires,
            "with_forward_pnl": n15,
            "net_forward_pnl_usd": net15,
            "with_forward_pnl_5min": n5,
            "net_forward_pnl_5min_usd": net5,
            "with_forward_pnl_30min": n30,
            "net_forward_pnl_30min_usd": net30,
            "rows": rows[:limit],
        }

    @app.get("/api/experiment/jev-cache")
    def experiment_jev_cache() -> dict:
        """Aggregate Jev shared disk-cache metrics for today.

        Reads `jev_cache_hit` and `jev_cache_store` log lines emitted
        by `agentic_investor.llm.jev_client` (shipped 2026-10-20).
        Returns totals + hit rate so the UI can show if the cross-arm
        cache is actually saving work.
        """
        from datetime import date as _date

        day = _date.today().isoformat()
        log_path = (Path(__file__).resolve().parents[3]
                    / "out" / "logs" / "experiment.out")
        hits = 0
        stores = 0
        per_arm: dict[str, dict[str, int]] = {}
        if log_path.exists():
            try:
                with log_path.open(encoding="utf-8", errors="replace") as f:
                    for line in f:
                        if day not in line:
                            continue
                        if "jev_cache_hit" in line:
                            kind = "hit"
                        elif "jev_cache_store" in line:
                            kind = "store"
                        else:
                            continue
                        # Line prefix is "[X] 2026-10-19 10:14:23,730 ..."
                        if len(line) >= 3 and line[0] == "[" and line[2] == "]":
                            arm = line[1]
                        else:
                            arm = "?"
                        row = per_arm.setdefault(arm, {"hits": 0, "stores": 0})
                        if kind == "hit":
                            hits += 1
                            row["hits"] += 1
                        else:
                            stores += 1
                            row["stores"] += 1
            except OSError:
                pass
        total = hits + stores
        hit_rate = (hits / total * 100.0) if total else 0.0
        return {
            "date": day,
            "hits": hits,
            "stores": stores,
            "total": total,
            "hit_rate_pct": round(hit_rate, 1),
            "per_arm": per_arm,
        }

    @app.get("/api/experiment/positions")
    def experiment_positions() -> dict:
        """Current positions per arm. Fans out across all 9 Alpaca paper
        accounts (one AlpacaPaperBroker per arm.alpaca_account slot) so
        the UI makes one HTTP request instead of nine."""
        exp = getattr(app.state, "experiment", None)
        if exp is None or getattr(exp, "arms", None) is None:
            return {"arms": []}
        from agentic_investor.tools.paper_broker import AlpacaPaperBroker

        out: list[dict] = []
        for arm in exp.arms:
            arm_id = arm.arm_id
            positions: list[dict] = []
            try:
                b = AlpacaPaperBroker(account=arm.alpaca_account)
                acct = b.get_account()
                equity = float(getattr(acct, "equity", 0.0) or 0.0)
                for p in b.get_positions():
                    mv = float(getattr(p, "market_value", 0.0) or 0.0)
                    weight_pct = (mv / equity * 100.0) if equity > 0 else 0.0
                    positions.append({
                        "ticker": p.ticker,
                        "weight_pct": round(weight_pct, 2),
                        "dollars": round(mv, 2),
                    })
            except Exception:  # noqa: BLE001
                # Keep the arm row even if its broker call failed, so
                # the UI shows "0 positions" rather than dropping the row.
                pass
            out.append({"arm_id": arm_id, "positions": positions})
        return {"arms": out}

    # Pricing per 1M tokens (prompt, completion, cached-prompt). Public
    # list prices as of 2026-01; approximate but close enough for a
    # header-badge "today total" readout. xAI runs through its own
    # ledger (cost_in_usd_ticks) so it isn't modeled here.
    _MODEL_PRICING: dict[str, tuple[str, float, float, float]] = {
        # (provider, prompt_$/MTok, completion_$/MTok, cached_$/MTok)
        "gpt-4o-mini":   ("openai", 0.15, 0.60, 0.075),
        "gpt-4o":        ("openai", 2.50, 10.00, 1.25),
        "gpt-4.1-mini":  ("openai", 0.40, 1.60, 0.10),
        "gpt-4.1":       ("openai", 2.00, 8.00, 0.50),
        "claude-haiku-5-5": ("anthropic", 0.80, 4.00, 0.08),
        "claude-haiku-4-5": ("anthropic", 0.80, 4.00, 0.08),
        "claude-haiku-3-5": ("anthropic", 0.80, 4.00, 0.08),
        "claude-sonnet-5-5": ("anthropic", 3.00, 15.00, 0.30),
        "claude-opus-5-5":   ("anthropic", 15.00, 75.00, 1.50),
    }

    def _price_for_model(model: str) -> tuple[str, float, float, float] | None:
        """Resolve a logged model string to (provider, prices). Match
        on prefix so dated variants (claude-haiku-5-5-20260110) still
        map to the base entry; unknown models return None so they
        don't inflate totals under a bad guess."""
        m = (model or "").lower()
        if not m:
            return None
        for key, p in _MODEL_PRICING.items():
            if m == key or m.startswith(key):
                return p
        # Family-prefix fallback for models not listed above.
        if m.startswith("gpt-"):
            return ("openai", 0.15, 0.60, 0.075)
        if m.startswith("claude-haiku"):
            return ("anthropic", 0.80, 4.00, 0.08)
        if m.startswith("claude-sonnet"):
            return ("anthropic", 3.00, 15.00, 0.30)
        if m.startswith("claude-opus"):
            return ("anthropic", 15.00, 75.00, 1.50)
        return None

    @app.get("/api/experiment/llm-cost/providers")
    def experiment_llm_cost_providers() -> dict:
        """Aggregate LLM spend today split by provider.

        Scans today's `llm_call` log lines for (model, prompt_tokens,
        completion_tokens, cached_tokens) and applies the pricing map
        above. xAI/Grok comes from its own dedicated spend ledger
        (`.cache/social/xai_spend_<day>.json`) which uses the real
        cost_in_usd_ticks field, not an estimate.

        Rendered in the Compare chart header as a running total so
        the operator can see today's burn without opening /costs.
        """
        import re as _re
        from datetime import date as _date

        day = _date.today().isoformat()
        log_path = (Path(__file__).resolve().parents[3]
                    / "out" / "logs" / "experiment.out")
        totals: dict[str, dict[str, float | int]] = {
            "openai":    {"calls": 0, "cost_usd": 0.0,
                          "prompt_tokens": 0, "completion_tokens": 0},
            "anthropic": {"calls": 0, "cost_usd": 0.0,
                          "prompt_tokens": 0, "completion_tokens": 0},
            "xai":       {"calls": 0, "cost_usd": 0.0,
                          "prompt_tokens": 0, "completion_tokens": 0},
        }
        rx = _re.compile(
            r"\[llm_call\].*?model=(\S+).*?"
            r"prompt_tokens=(\d+).*?"
            r"completion_tokens=(\d+).*?"
            r"cached_tokens=(\d+)"
        )
        if log_path.exists():
            try:
                with log_path.open(encoding="utf-8", errors="replace") as f:
                    for line in f:
                        if day not in line or "llm_call" not in line:
                            continue
                        m = rx.search(line)
                        if not m:
                            continue
                        model, pt, ct, cached = m.groups()
                        price = _price_for_model(model)
                        if price is None:
                            continue
                        provider, p_in, p_out, p_cache = price
                        pt_i = int(pt)
                        ct_i = int(ct)
                        cached_i = int(cached)
                        uncached = max(pt_i - cached_i, 0)
                        cost = (
                            uncached * p_in / 1_000_000
                            + cached_i * p_cache / 1_000_000
                            + ct_i * p_out / 1_000_000
                        )
                        bucket = totals[provider]
                        bucket["calls"] = int(bucket["calls"]) + 1
                        bucket["cost_usd"] = (
                            float(bucket["cost_usd"]) + cost
                        )
                        bucket["prompt_tokens"] = (
                            int(bucket["prompt_tokens"]) + pt_i
                        )
                        bucket["completion_tokens"] = (
                            int(bucket["completion_tokens"]) + ct_i
                        )
            except OSError:
                pass

        # xAI from its dedicated ledger (real cost_in_usd_ticks, not
        # an estimate - we don't apply the pricing map).
        try:
            root = Path(__file__).resolve().parents[3]
            ledger = root / ".cache" / "social" / f"xai_spend_{day}.json"
            if ledger.exists():
                import json as _json
                with ledger.open(encoding="utf-8") as f:
                    data = _json.load(f)
                # Ledger schema: {"usd": <float>, "updated_at": iso};
                # calls count isn't tracked in this file - leave at 0.
                totals["xai"]["cost_usd"] = float(
                    data.get("usd", 0.0) or 0.0,
                )
        except Exception:  # noqa: BLE001
            pass

        total_usd = sum(float(t["cost_usd"]) for t in totals.values())
        return {
            "date": day,
            "providers": {
                k: {
                    "calls": int(v["calls"]),
                    "cost_usd": round(float(v["cost_usd"]), 4),
                    "prompt_tokens": int(v["prompt_tokens"]),
                    "completion_tokens": int(v["completion_tokens"]),
                }
                for k, v in totals.items()
            },
            "total_usd": round(total_usd, 4),
        }

    @app.get("/api/experiment/llm-cost")
    def experiment_llm_cost() -> dict:
        """Per-arm cost rollup from `tick_cost` events today.

        Each tick_cost line has prompt_tokens, completion_tokens,
        cached_tokens, and cost_usd. Summed per arm here so the UI
        can show which arms are most expensive (expect E > others
        because of the cross-model fan-out)."""
        import re as _re
        from datetime import date as _date

        day = _date.today().isoformat()
        log_path = (Path(__file__).resolve().parents[3]
                    / "out" / "logs" / "experiment.out")
        per_arm: dict[str, dict[str, float]] = {}
        rx = _re.compile(
            r"\[([A-I])\].*\[tick_cost\].*"
            r"llm_calls=(\d+).*"
            r"prompt_tokens=(\d+).*"
            r"cached_tokens=(\d+).*"
            r"completion_tokens=(\d+).*"
            r"cost_usd=\$?([0-9.]+)"
        )
        if log_path.exists():
            try:
                with log_path.open(encoding="utf-8", errors="replace") as f:
                    for line in f:
                        if day not in line or "tick_cost" not in line:
                            continue
                        m = rx.search(line)
                        if not m:
                            continue
                        arm, calls, prompt, cached, comp, cost = m.groups()
                        row = per_arm.setdefault(arm, {
                            "calls": 0, "prompt_tokens": 0,
                            "completion_tokens": 0, "cached_tokens": 0,
                            "cost_usd": 0.0,
                        })
                        row["calls"] += int(calls)
                        row["prompt_tokens"] += int(prompt)
                        row["completion_tokens"] += int(comp)
                        row["cached_tokens"] += int(cached)
                        row["cost_usd"] += float(cost)
            except OSError:
                pass
        return {"date": day, "per_arm": per_arm}

    @app.get("/api/experiment/regen-rate")
    def experiment_regen_rate() -> dict:
        """Regen attempts per arm, bucketed into 10-min windows today.
        Lets the UI render a sparkline of pace per arm."""
        import re as _re
        from datetime import date as _date

        day = _date.today().isoformat()
        log_path = (Path(__file__).resolve().parents[3]
                    / "out" / "logs" / "experiment.out")
        bucket_sec = 600
        # per_arm[arm][bucket_hhmm_label] = count
        per_arm: dict[str, dict[str, int]] = {}
        rx = _re.compile(
            r"\[([A-I])\] (\d{4}-\d{2}-\d{2}) (\d{2}):(\d{2}):\d{2},\d+ "
            r"INFO session: \[regen_start\]"
        )
        if log_path.exists():
            try:
                with log_path.open(encoding="utf-8", errors="replace") as f:
                    for line in f:
                        if day not in line or "regen_start" not in line:
                            continue
                        m = rx.search(line)
                        if not m:
                            continue
                        arm, _d, hh, mm = m.groups()
                        bucket_m = (int(mm) // 10) * 10
                        label = f"{hh}:{bucket_m:02d}"
                        row = per_arm.setdefault(arm, {})
                        row[label] = row.get(label, 0) + 1
            except OSError:
                pass
        # Flatten so UI gets a sorted series per arm.
        series = {
            arm: sorted(buckets.items())
            for arm, buckets in per_arm.items()
        }
        return {"date": day, "bucket_sec": bucket_sec, "per_arm": series}

    @app.get("/api/experiment/order-attribution")
    def experiment_order_attribution(limit: int = 50) -> dict:
        """Last N orders today with the news headline(s) that triggered
        them. order_submitted events carry triggering_news_ids; we join
        against the most recent news_received lines by news_id."""
        import re as _re
        from datetime import date as _date

        day = _date.today().isoformat()
        log_path = (Path(__file__).resolve().parents[3]
                    / "out" / "logs" / "experiment.out")
        news_by_id: dict[str, dict] = {}
        orders: list[dict] = []
        news_rx = _re.compile(
            r"\[news_received\] news_id=(\S+) ticker=(\S+) headline=(.+?)(?:\s+from=|$)"
        )
        order_rx = _re.compile(
            r"\[([A-I])\] (\d{4}-\d{2}-\d{2}) (\d{2}:\d{2}:\d{2}),\d+ "
            r"INFO session: \[order_submitted\] "
            r"(?:[^=]+=\S+ )*?ticker=(\S+)"
            r"(?:.*?triggering_news_ids=\[([^\]]*)\])?"
        )
        if log_path.exists():
            try:
                with log_path.open(encoding="utf-8", errors="replace") as f:
                    for line in f:
                        if day not in line:
                            continue
                        nm = news_rx.search(line)
                        if nm:
                            nid, tkr, head = nm.groups()
                            news_by_id[nid] = {
                                "ticker": tkr, "headline": head.strip()[:200],
                            }
                            continue
                        om = order_rx.search(line)
                        if om:
                            arm, _d, hhmmss, tkr, nids_blob = om.groups()
                            nids: list[str] = []
                            if nids_blob:
                                # strip quotes and whitespace
                                nids = [x.strip().strip("'\"")
                                        for x in nids_blob.split(",")
                                        if x.strip()]
                            orders.append({
                                "ts": hhmmss, "arm": arm, "ticker": tkr,
                                "news_ids": nids,
                                "headlines": [
                                    news_by_id[nid]["headline"]
                                    for nid in nids if nid in news_by_id
                                ],
                            })
            except OSError:
                pass
        orders.sort(key=lambda r: r["ts"], reverse=True)
        return {"date": day, "orders": orders[:limit]}

    @app.get("/api/experiment/first-trade")
    def experiment_first_trade() -> dict:
        """First order_submitted timestamp per arm today. Launch-day
        leaderboard: who got to market fastest, who's still stuck."""
        import re as _re
        from datetime import date as _date

        day = _date.today().isoformat()
        log_path = (Path(__file__).resolve().parents[3]
                    / "out" / "logs" / "experiment.out")
        rx = _re.compile(
            r"\[([A-I])\] (\d{4}-\d{2}-\d{2}) (\d{2}:\d{2}:\d{2}),\d+ "
            r"INFO session: \[order_submitted\]"
        )
        first: dict[str, str] = {}
        if log_path.exists():
            try:
                with log_path.open(encoding="utf-8", errors="replace") as f:
                    for line in f:
                        if day not in line or "order_submitted" not in line:
                            continue
                        m = rx.search(line)
                        if not m:
                            continue
                        arm, _d, hhmmss = m.groups()
                        if arm not in first:
                            first[arm] = hhmmss
            except OSError:
                pass
        return {"date": day, "first_trade_ts": first}

    @app.get("/api/experiment/gate-waterfall")
    def experiment_gate_waterfall() -> dict:
        """Per-arm counts of batches rejected at each pipeline gate
        today. Lets the UI explain WHY an arm is quiet - which specific
        gate is stopping its news from becoming trades."""
        from datetime import date as _date

        day = _date.today().isoformat()
        log_path = (Path(__file__).resolve().parents[3]
                    / "out" / "logs" / "experiment.out")
        gate_keys = ("materiality", "drift", "pre_check", "trade_plan",
                     "order_submitted")
        per_arm: dict[str, dict[str, int]] = {}
        if log_path.exists():
            try:
                with log_path.open(encoding="utf-8", errors="replace") as f:
                    for line in f:
                        if day not in line:
                            continue
                        if len(line) < 3 or line[0] != "[" or line[2] != "]":
                            continue
                        arm = line[1]
                        if arm not in "ABCDEFGHI":
                            continue
                        row = per_arm.setdefault(
                            arm, {k: 0 for k in gate_keys},
                        )
                        if "[materiality_skip]" in line:
                            row["materiality"] += 1
                        elif "[opinion_drift_skip]" in line:
                            row["drift"] += 1
                        elif "[pre_check_skip]" in line:
                            row["pre_check"] += 1
                        elif "[trade_plan]" in line:
                            row["trade_plan"] += 1
                        elif "[order_submitted]" in line:
                            row["order_submitted"] += 1
            except OSError:
                pass
        return {
            "date": day,
            "gates": list(gate_keys),
            "per_arm": per_arm,
        }

    @app.get("/api/experiment/news-feed")
    def experiment_news_feed(limit: int = 20) -> dict:
        """Last N news events with per-arm materiality decisions. The
        UI uses this to answer 'why did arm X trade and arm Y skip the
        same headline?'"""
        import re as _re
        from datetime import date as _date

        day = _date.today().isoformat()
        log_path = (Path(__file__).resolve().parents[3]
                    / "out" / "logs" / "experiment.out")
        # Each entry: {ts, ticker, headline, decisions: {A: 'skip'|'pass'|None}}
        feed: list[dict] = []
        headline_rx = _re.compile(
            r"\[([A-I])\] (\d{4}-\d{2}-\d{2}) "
            r"(\d{2}:\d{2}:\d{2}),\d+ INFO session: "
            r"\[news_received\] ticker=(\S+) headline=(.+)$"
        )
        decision_rx = _re.compile(
            r"\[([A-I])\] (\d{4}-\d{2}-\d{2}) "
            r"(\d{2}:\d{2}:\d{2}),\d+ INFO session: "
            r"\[(materiality_skip|materiality_bypass_promoted)\]"
        )
        seen: dict[str, dict] = {}
        if log_path.exists():
            try:
                with log_path.open(encoding="utf-8", errors="replace") as f:
                    for line in f:
                        if day not in line:
                            continue
                        m = headline_rx.search(line)
                        if m:
                            arm, _d, hhmmss, ticker, head = m.groups()
                            # Key by headline so N arms sharing the same
                            # news fan-out collapse into one row.
                            key = head.strip()[:200]
                            row = seen.get(key)
                            if not row:
                                row = {
                                    "ts": hhmmss,
                                    "ticker": ticker,
                                    "headline": key,
                                    "decisions": {a: None
                                                  for a in "ABCDEFGHI"},
                                }
                                seen[key] = row
                                feed.append(row)
                            continue
                        dm = decision_rx.search(line)
                        if dm:
                            # Decision log lines lack the headline; record
                            # the latest decision on the most recent news
                            # row that still has None for this arm.
                            arm, _d, _hh, event = dm.groups()
                            kind = ("pass"
                                    if event == "materiality_bypass_promoted"
                                    else "skip")
                            for row in feed[-5:]:
                                if row["decisions"][arm] is None:
                                    row["decisions"][arm] = kind
                                    break
            except OSError:
                pass
        feed.sort(key=lambda r: r["ts"], reverse=True)
        return {"date": day, "rows": feed[:limit]}

    @app.get("/api/experiment/memory")
    def experiment_memory() -> dict:
        """Latest memory_watchdog heartbeat per arm, plus the threshold
        each arm is running against. Lets the frontend render a strip
        bar that goes red when an arm is <200MB from recycle."""
        import re as _re
        from datetime import date as _date

        day = _date.today().isoformat()
        log_path = (Path(__file__).resolve().parents[3]
                    / "out" / "logs" / "experiment.out")
        if not log_path.exists():
            return {"arms": []}
        _, arm_ids = _active_exp_scope()
        arm_cls = "[" + "".join(sorted(set(arm_ids))) + "]"
        hb_re = _re.compile(
            r"\[(" + arm_cls + r")\] " + day + r" (\d{2}:\d{2}:\d{2}),\d+ .*"
            r"memory_watchdog heartbeat: private=(\d+) MB / threshold=(\d+) MB"
        )
        latest: dict[str, dict] = {}
        with log_path.open(encoding="utf-8", errors="ignore") as f:
            for line in f:
                m = hb_re.search(line)
                if not m:
                    continue
                arm, hms, mb, thr = m.groups()
                latest[arm] = {
                    "arm": arm, "ts": hms,
                    "private_mb": int(mb),
                    "threshold_mb": int(thr),
                    "pct": round(100 * int(mb) / int(thr), 1),
                    "headroom_mb": int(thr) - int(mb),
                }
        return {"date": day, "arms": sorted(latest.values(),
                                            key=lambda a: a["arm"])}

    # Module-level cache keyed by (symbol, period). Protects yfinance
    # from the dashboard's 30s SWR polls across 9 arms worth of shared
    # Yahoo quota. TTL is short so the line stays live; stale-OK
    # fallback keeps the SPY line visible across the ~5-15min 429
    # cooldown windows yfinance hits during busy sessions. Also used
    # for the longer-period request shapes (3d/1w/...) that the price
    # bus doesn't retain enough history to cover.
    _BENCHMARK_FRESH_TTL_SEC = 60.0
    _BENCHMARK_STALE_TTL_SEC = 1800.0  # 30 min: better old data than no line
    _benchmark_cache: dict[tuple[str, str], tuple[float, dict]] = {}

    def _price_bus_series(sym: str, cutoff) -> list[dict] | None:
        """Pull a (ts, pct) series for `sym` from the local price-bus
        sqlite. Pinned tickers (SPY by default) always have a full
        session worth of ticks, so this is the authoritative 1d
        source. Returns None when the bus has no usable data (ticker
        not pinned, bus not reachable, <2 ticks in window).
        """
        import sqlite3 as _sq
        root = Path(__file__).resolve().parents[3]
        bus = root / "out" / "experiments"
        if app.state.experiment is not None:
            bus = bus / app.state.experiment.name
        bus_db = bus / "price_bus.db"
        if not bus_db.exists():
            return None
        try:
            with _sq.connect(str(bus_db)) as conn:
                # ts_recv is writer-side ISO (sortable); ts_event is
                # Alpaca's native "YYYY-MM-DD HH:MM..." with a space
                # separator - string-comparing it against a Python
                # cutoff.isoformat() (T separator) rejects every row.
                # ts_recv is the right field for the window clip; the
                # <1s gap between recv and event is negligible for a
                # chart that already samples at 1-min buckets.
                rows = conn.execute(
                    "SELECT ts_recv, price FROM price_ticks "
                    "WHERE ticker = ? AND ts_recv >= ? "
                    "ORDER BY id ASC",
                    (sym, cutoff.isoformat()),
                ).fetchall()
        except Exception:  # noqa: BLE001
            return None
        if len(rows) < 2:
            return None
        baseline = float(rows[0][1])
        if baseline <= 0:
            return None
        return [{"ts": r[0], "pct": (float(r[1]) / baseline - 1) * 100}
                for r in rows]

    @app.get("/api/experiment/compare/benchmark")
    def experiment_compare_benchmark(
        symbol: str = "SPY", period: str = "1d",
    ) -> dict:
        """Benchmark price series normalised to % change from the first
        bar in the window. Rendered as a dashed overlay on the compare
        chart so arm lines can be read against the market.

        Source priority:
          1. Local price-bus sqlite (Alpaca stream, pinned ticker).
             Used for the 1d intraday chart - no external calls, no
             rate limits, sub-second freshness.
          2. yfinance (cached) fallback. Used for periods longer than
             the price-bus retention window, and as a safety net if
             the price-bus has no data for this ticker (not pinned,
             or just-restarted).
        """
        import time as _time
        sym = (symbol or "SPY").upper()
        cutoff = _period_cutoff(period)
        cache_key = (sym, period)
        now = _time.monotonic()

        # Price-bus path for intraday. The bus holds pinned-symbol
        # ticks for the full session (PRICE_BUS_PINNED_TTL_HOURS), so
        # 1d queries never need yfinance when SPY is pinned.
        if period == "1d":
            series = _price_bus_series(sym, cutoff)
            if series:
                return {"symbol": sym, "period": period, "points": series,
                        "baseline": None, "source": "price_bus"}

        cached = _benchmark_cache.get(cache_key)
        if cached is not None:
            cached_at, cached_resp = cached
            if now - cached_at < _BENCHMARK_FRESH_TTL_SEC:
                return cached_resp

        try:
            import yfinance as yf
            # Map our period vocab to yfinance's. 1d wants 1-min bars
            # for a clean intraday line; 3d/1w get 5-min to keep the
            # payload small; monthly+ falls through to native with
            # hourly/daily. yfinance has no "3d", so 3d -> 5d.
            if period == "1d":
                yf_period, yf_interval = "1d", "1m"
            elif period in ("3d", "1w"):
                yf_period, yf_interval = "5d", "5m"
            elif period in ("1mo", "3mo", "6mo", "1y", "2y", "5y", "10y", "ytd", "max"):
                yf_period, yf_interval = period, "1h" if period in ("1mo", "3mo") else "1d"
            else:
                yf_period, yf_interval = "1d", "1m"
            df = yf.Ticker(sym).history(
                period=yf_period, interval=yf_interval, auto_adjust=False,
            )
            if df is None or df.empty:
                raise RuntimeError("yfinance returned empty frame")
            idx = df.index.tz_convert("UTC") if df.index.tz is not None else df.index
            mask = idx >= cutoff
            df = df.loc[mask]
            if df.empty:
                raise RuntimeError("no bars after cutoff clip")
            baseline = float(df["Close"].iloc[0])
            if baseline <= 0:
                raise RuntimeError(f"non-positive baseline {baseline}")
            points = []
            for ts, close in zip(df.index, df["Close"], strict=False):
                try:
                    iso = ts.isoformat() if hasattr(ts, "isoformat") else str(ts)
                except Exception:  # noqa: BLE001
                    iso = str(ts)
                points.append({"ts": iso,
                               "pct": (float(close) / baseline - 1) * 100})
            resp = {"symbol": sym, "period": period, "points": points,
                    "baseline": baseline}
            _benchmark_cache[cache_key] = (now, resp)
            return resp
        except Exception as e:  # noqa: BLE001
            # yfinance is throttle-prone; keep serving the last-good
            # response for a longer stale window so the chart's SPY
            # line doesn't vanish on every 429. Only return the empty
            # error payload once the stale window itself expires.
            if cached is not None:
                cached_at, cached_resp = cached
                if now - cached_at < _BENCHMARK_STALE_TTL_SEC:
                    out = dict(cached_resp)
                    out["stale"] = True
                    out["last_error"] = str(e)
                    return out
            return {"symbol": sym, "period": period, "points": [],
                    "error": str(e)}

    _overnight_cache: dict[tuple[str, str], tuple[float, dict]] = {}

    @app.get("/api/experiment/compare/overnight")
    def experiment_compare_overnight(
        symbol: str = "SPY", period: str = "1d",
    ) -> dict:
        """Cumulative return of a hypothetical close-to-open hold on
        `symbol` across the requested window - the overnight-only
        strategy from Cliff/Cooper/Gulen 2008 and the NIGHT ETF.

        Each daily bar contributes `open_t / close_{t-1} - 1`. We
        chain these multiplicatively and timestamp each point at the
        bar's open-of-day, so on the compare chart the line steps up
        or down at each 09:30 ET and sits flat intraday - which is
        the strategy's actual shape (no intraday trades).

        Only used as a comparison overlay, not a tradeable arm. If the
        LLM arms cannot beat a mechanical MOC->MOO cycle on SPY, that
        is worth knowing.
        """
        import time as _time
        sym = (symbol or "SPY").upper()
        cutoff = _period_cutoff(period)
        cache_key = (sym, period)
        now = _time.monotonic()
        cached = _overnight_cache.get(cache_key)
        if cached is not None:
            cached_at, cached_resp = cached
            # Daily bars change at most once a day (when a new open
            # prints), so a longer TTL than the intraday chart is
            # fine. 10 min keeps it snappy if the user flips periods.
            if now - cached_at < 600.0:
                return cached_resp
        try:
            import yfinance as yf
            # Daily bars for the window plus one preceding day so the
            # first `open_t / close_{t-1}` has a `close_{t-1}` to
            # reference. yfinance's "5d" / "1mo" period deliver this
            # natively; "1d" needs an explicit 2d lookback window.
            if period == "1d":
                yf_period = "5d"
            elif period in ("3d", "1w"):
                yf_period = "1mo"
            elif period in ("1mo", "3mo", "6mo", "1y", "2y", "5y", "10y", "ytd", "max"):
                yf_period = period
            else:
                yf_period = "5d"
            df = yf.Ticker(sym).history(
                period=yf_period, interval="1d", auto_adjust=False,
            )
            if df is None or len(df) < 2:
                raise RuntimeError("yfinance returned <2 daily bars")
            # Compute overnight return per day. The window-start
            # cutoff clip happens AFTER computing returns so the first
            # bar inside the window has a prior close to compare to.
            # yfinance daily bars are stamped at midnight ET (04:00
            # UTC), so comparing them against a 09:30 ET cutoff would
            # drop today's bar. Clip by calendar date instead.
            cutoff_date = cutoff.date()
            opens = df["Open"].tolist()
            closes = df["Close"].tolist()
            idx = (df.index.tz_convert("UTC")
                   if df.index.tz is not None else df.index)
            cum = 1.0
            points: list[dict] = []
            for i in range(1, len(df)):
                ts = idx[i]
                bar_date = ts.date() if hasattr(ts, "date") else None
                if bar_date is not None and bar_date < cutoff_date:
                    # Still chain the return so cum reflects pre-
                    # window overnight accumulation, but don't emit
                    # a point for it.
                    try:
                        cum *= float(opens[i]) / float(closes[i - 1])
                    except Exception:  # noqa: BLE001
                        pass
                    continue
                try:
                    cum *= float(opens[i]) / float(closes[i - 1])
                except Exception:  # noqa: BLE001
                    continue
                try:
                    iso = ts.isoformat() if hasattr(ts, "isoformat") else str(ts)
                except Exception:  # noqa: BLE001
                    iso = str(ts)
                points.append({"ts": iso, "pct": (cum - 1) * 100})
            # Normalize: subtract the first in-window point's pct so
            # the line starts at 0% at window-open, matching how the
            # arm lines are baselined.
            if points:
                base = points[0]["pct"]
                for p in points:
                    p["pct"] = p["pct"] - base
            resp = {"symbol": sym, "period": period, "points": points,
                    "source": "yfinance_daily"}
            _overnight_cache[cache_key] = (now, resp)
            return resp
        except Exception as e:  # noqa: BLE001
            if cached is not None:
                cached_at, cached_resp = cached
                # 2h stale window - overnight data is slow-moving.
                if now - cached_at < 7200.0:
                    out = dict(cached_resp)
                    out["stale"] = True
                    out["last_error"] = str(e)
                    return out
            return {"symbol": sym, "period": period, "points": [],
                    "error": str(e)}

    def _active_exp_scope() -> tuple[Path, list[str]]:
        """Resolve (exp_dir, arm_ids) for the running experiment.

        Falls back to the three-arm reasoning-quality lineup when no
        experiment is attached - preserves the old dashboard behavior
        from before features-v1 so stale URLs still render.
        """
        root = Path(__file__).resolve().parents[3]
        exp = app.state.experiment
        if exp is None:
            exp_dir = root / "out" / "experiments" / "reasoning-quality"
            return exp_dir, ["A", "B", "C"]
        exp_dir = root / "out" / "experiments" / exp.name
        return exp_dir, [a.arm_id for a in exp.arms]

    @app.get("/api/experiment/compare/orders")
    def experiment_compare_orders(date_str: str | None = None) -> dict:
        """Today's filled orders across all arms, flat list. Used by
        the compare equity chart to pin buy/sell markers at the exact
        timestamp an order happened. Reads each arm's paper_orders
        SQLite (same source as the whipsaws endpoint)."""
        import sqlite3 as _sql
        from datetime import date as _date

        day = date_str or _date.today().isoformat()
        exp_dir, arm_ids = _active_exp_scope()
        orders: list[dict] = []
        for arm in arm_ids:
            db = exp_dir / f"{arm}.db"
            if not db.exists():
                continue
            try:
                conn = _sql.connect(str(db))
                rows = conn.execute(
                    "SELECT ticker, side, qty, filled_avg_price, submitted_at "
                    "FROM paper_orders "
                    "WHERE status='filled' "
                    "AND substr(submitted_at,1,10)=? "
                    "ORDER BY submitted_at ASC",
                    (day,),
                ).fetchall()
                conn.close()
            except _sql.Error:
                continue
            for t, side, qty, px, sub in rows:
                orders.append({
                    "arm_id": arm, "ticker": t, "side": side,
                    "qty": float(qty) if qty else 0.0,
                    "price": float(px) if px else None,
                    "ts": sub,
                })
        orders.sort(key=lambda o: o["ts"])
        return {"date": day, "orders": orders}

    @app.get("/api/experiment/whipsaws")
    def experiment_whipsaws(date_str: str | None = None,
                            min_flips: int = 1) -> dict:
        """Same-ticker buy/sell flips per arm today, with realized
        FIFO P&L on the matched round-trip quantity. Pulls fills from
        each arm's paper_orders SQLite - the live log doesn't carry
        fill price. Default min_flips=1 so a single BS/SB reversal
        shows up mid-session."""
        import sqlite3 as _sql
        from collections import deque
        from datetime import date as _date

        day = date_str or _date.today().isoformat()
        exp_dir, arm_ids = _active_exp_scope()
        rows: list[dict] = []
        for arm in arm_ids:
            db = exp_dir / f"{arm}.db"
            if not db.exists():
                continue
            try:
                conn = _sql.connect(str(db))
                fills = conn.execute(
                    "SELECT ticker, side, qty, filled_avg_price, submitted_at "
                    "FROM paper_orders "
                    "WHERE status='filled' "
                    "AND substr(submitted_at,1,10)=? "
                    "ORDER BY submitted_at ASC",
                    (day,),
                ).fetchall()
                conn.close()
            except _sql.Error:
                continue
            by_ticker: dict[str, list[tuple]] = {}
            for t, side, qty, px, _sub in fills:
                if px is None or qty is None:
                    continue
                by_ticker.setdefault(t, []).append(
                    (side, float(qty), float(px))
                )
            for ticker, orders in by_ticker.items():
                sides = [o[0] for o in orders]
                flips = sum(1 for i in range(1, len(sides))
                            if sides[i] != sides[i - 1])
                if flips < min_flips:
                    continue
                # FIFO match on the opposite-direction lots. Each closing
                # fill eats from the oldest open lot; realized P&L on
                # that chunk = (sell_px - buy_px) * matched_qty.
                longs: deque = deque()
                shorts: deque = deque()
                realized = 0.0
                for side, qty, px in orders:
                    if side == "buy":
                        q = qty
                        while q > 0 and shorts:
                            s_qty, s_px = shorts[0]
                            m = min(q, s_qty)
                            realized += (s_px - px) * m
                            q -= m
                            s_qty -= m
                            if s_qty <= 1e-9:
                                shorts.popleft()
                            else:
                                shorts[0] = (s_qty, s_px)
                        if q > 0:
                            longs.append((q, px))
                    else:
                        q = qty
                        while q > 0 and longs:
                            l_qty, l_px = longs[0]
                            m = min(q, l_qty)
                            realized += (px - l_px) * m
                            q -= m
                            l_qty -= m
                            if l_qty <= 1e-9:
                                longs.popleft()
                            else:
                                longs[0] = (l_qty, l_px)
                        if q > 0:
                            shorts.append((q, px))
                rows.append({
                    "arm": arm, "ticker": ticker,
                    "flips": flips,
                    "n_orders": len(orders),
                    "pattern": "".join(
                        "B" if s == "buy" else "S" for s in sides
                    ),
                    "realized_pnl_usd": round(realized, 2),
                })
        rows.sort(key=lambda r: (-r["flips"], -abs(r["realized_pnl_usd"]),
                                 r["arm"], r["ticker"]))
        return {"date": day, "rows": rows}

    @app.get("/api/experiment/jev-latency")
    def experiment_jev_latency(date_str: str | None = None,
                               limit: int = 200) -> dict:
        """Recent (ts, max_ms, n_headlines) tuples from Jev gates.
        Powers the Jev tail-latency sparkline. Also returns the Laya
        counterpart so the chart can overlay both."""
        import re as _re
        from datetime import date as _date

        day = date_str or _date.today().isoformat()
        log_path = (Path(__file__).resolve().parents[3]
                    / "out" / "logs" / "experiment.out")
        if not log_path.exists():
            return {"date": day, "jev": [], "laya": []}
        _, arm_ids = _active_exp_scope()
        # Narrow the arm character class to the gated arms. A is the
        # finBERT-only baseline today and never emits a laya/jev line;
        # keeping it out of the class prevents false positives on any
        # future bracketed tag that happens to start with "A".
        gated = [a for a in arm_ids if a != "A"] or arm_ids
        arm_cls = "[" + "".join(sorted(set(gated))) + "]"
        gate_re = _re.compile(
            r"\[(" + arm_cls + r")\] " + day + r" (\d{2}:\d{2}:\d{2}),\d+ .*"
            r"\[(laya|jev)_materiality_gate\] .* "
            r"n_headlines=(\d+) .*"
            r"\w+_ms_total=([0-9.]+) \w+_ms_max=([0-9.]+)"
        )
        jev: list[dict] = []
        laya: list[dict] = []
        with log_path.open(encoding="utf-8", errors="ignore") as f:
            for line in f:
                m = gate_re.search(line)
                if not m:
                    continue
                _arm, hms, kind, nh, total, max_ms = m.groups()
                row = {
                    "ts": hms,
                    "n_headlines": int(nh),
                    "ms_total": float(total),
                    "ms_max": float(max_ms),
                }
                (jev if kind == "jev" else laya).append(row)
        return {
            "date": day,
            "jev": jev[-limit:],
            "laya": laya[-limit:],
        }

    @app.get("/api/experiment/eod")
    def experiment_eod(date_str: str | None = None) -> dict:
        """Serve the Markdown EOD report body + metadata. date_str
        defaults to today; if today isn't written yet, falls back to
        the most recent report."""
        from datetime import date as _date

        eod_dir = Path(__file__).resolve().parents[3] / "out" / "eod"
        if not eod_dir.exists():
            return {"date": None, "markdown": None}
        day = date_str or _date.today().isoformat()
        target = eod_dir / f"{day}_eod.md"
        if not target.exists():
            # Fall back to most recent report so the tab is never empty.
            candidates = sorted(eod_dir.glob("*_eod.md"), reverse=True)
            if not candidates:
                return {"date": None, "markdown": None}
            target = candidates[0]
            day = target.stem.replace("_eod", "")
        return {
            "date": day,
            "markdown": target.read_text(encoding="utf-8"),
        }

    @app.get("/api/portfolio")
    def portfolio() -> dict:
        from agentic_investor.tools.paper_broker import get_broker

        try:
            broker = get_broker()
            acct = broker.get_account()
            return {
                "equity": acct.equity,
                "cash": acct.cash,
                "buying_power": acct.buying_power,
                "portfolio_value": acct.portfolio_value,
                "account_number": acct.account_number,
            }
        except Exception as e:  # noqa: BLE001
            return {"error": str(e)}

    @app.get("/api/positions")
    def positions() -> list[dict]:
        from agentic_investor.tools.paper_broker import get_broker

        try:
            broker = get_broker()
            return [
                {
                    "ticker": p.ticker,
                    "qty": p.qty,
                    "avg_entry_price": p.avg_entry_price,
                    "market_value": p.market_value,
                    "unrealized_pl": p.unrealized_pl,
                    "unrealized_pl_pct": p.unrealized_pl_pct,
                }
                for p in broker.get_positions()
            ]
        except Exception as e:  # noqa: BLE001
            return JSONResponse({"error": str(e)}, status_code=500)

    @app.get("/api/trades")
    def trades(limit: int = 50) -> list[dict]:
        from agentic_investor.tools.paper_store import list_orders

        return list_orders(limit=limit)

    @app.get("/api/events")
    def events(limit: int = 200, arm: str | None = None) -> list[dict]:
        """Recent buffered events (used by the frontend on initial load).

        In experiment mode, `?arm=X` tails the corresponding arm's
        session.jsonl from disk (each arm subprocess writes its own file,
        tagged with `arm_id` via AGENTIC_ARM_ID). The dashboard subprocess
        can't see the arms' in-process event bus, so disk-tail is the only
        way to feed the live event panel per-arm.
        """
        exp = app.state.experiment
        if exp is not None and arm is not None:
            return _tail_arm_session_events(arm, limit)
        return get_bus().recent(limit=limit)

    @app.get("/api/sessions")
    def sessions() -> list[dict]:
        """List past session directories for the session-picker."""
        root = Path("out/sessions")
        if not root.exists():
            return []
        out = []
        for p in sorted(root.iterdir(), reverse=True):
            if p.is_dir() and (p / "session.jsonl").exists():
                out.append({
                    "id": p.name,
                    "started_at": p.stat().st_mtime,
                })
        return out

    @app.get("/api/snapshots")
    def snapshots(
        limit: int = 500,
        session: str | None = None,
        period: str | None = None,
    ) -> list[dict]:
        """Portfolio equity snapshots for the equity-curve chart.

        When ?session=<id> is passed, restrict to snapshots captured within
        that session's start..end window (parsed from session.jsonl).

        When ?period=1d|1mo|3mo|1y is passed (and no session), restrict to
        snapshots within that lookback window from now.
        """
        from datetime import UTC as _UTC
        from datetime import datetime as _dt
        from datetime import timedelta as _td

        from agentic_investor.tools.paper_store import list_snapshots

        raw = list_snapshots(limit=max(limit, 5000))
        window: tuple[_dt, _dt] | None = None
        if session:
            jsonl = Path("out/sessions") / session / "session.jsonl"
            if jsonl.exists():
                import json as _json

                first: str | None = None
                last: str | None = None
                for line in jsonl.read_text(encoding="utf-8").splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = _json.loads(line)
                    except _json.JSONDecodeError:
                        continue
                    ts = obj.get("ts")
                    if ts:
                        if first is None:
                            first = ts
                        last = ts
                if first and last:
                    window = (
                        _dt.fromisoformat(first.replace("Z", "+00:00")),
                        _dt.fromisoformat(last.replace("Z", "+00:00")),
                    )
        elif period:
            p = period.lower()
            now = _dt.now(_UTC)
            if p == "1d":
                # "Today's session" = since today's market open (9:30 ET).
                # If we're before today's open, roll back to yesterday's open
                # so the chart still shows something.
                import zoneinfo

                et = zoneinfo.ZoneInfo("America/New_York")
                now_et = now.astimezone(et)
                open_et = now_et.replace(hour=9, minute=30, second=0, microsecond=0)
                if now_et < open_et:
                    open_et = open_et - _td(days=1)
                window = (open_et.astimezone(_UTC), now)
            else:
                days_map = {"3d": 3, "1w": 7, "1mo": 31, "3mo": 93, "1y": 366}
                n = days_map.get(p)
                if n:
                    window = (now - _td(days=n), now)

        def _in_window(iso_ts: str) -> bool:
            if window is None:
                return True
            try:
                ts = _dt.fromisoformat(iso_ts.replace("Z", "+00:00"))
            except ValueError:
                return True
            return window[0] <= ts <= window[1]

        filtered = [s for s in raw if _in_window(s["captured_at"])]
        return [
            {
                "ts": s["captured_at"],
                "equity": float(s["account"]["equity"]),
                "cash": float(s["account"]["cash"]),
                "portfolio_value": float(s["account"]["portfolio_value"]),
            }
            for s in reversed(filtered)  # oldest first for time series
        ][:limit]

    @app.get("/api/bars/{ticker}")
    def bars(
        ticker: str,
        period: str = "1d",
        interval: str = "5m",
        session: str | None = None,
    ) -> dict:
        """OHLCV bars for a ticker; used by per-ticker charts + SPY overlay.

        When ?session=<id> is passed, ignore `period` and instead fetch bars
        for the calendar day(s) that the session ran (parsed from JSONL).
        This lets the SPY overlay match the equity curve for past-session
        replays instead of always showing today's bars.
        """
        from datetime import datetime as _dt
        from datetime import timedelta as _td

        import yfinance as _yf

        try:
            df = None
            if session:
                jsonl = Path("out/sessions") / session / "session.jsonl"
                if jsonl.exists():
                    import json as _json

                    first_ts: str | None = None
                    last_ts: str | None = None
                    for line in jsonl.read_text(encoding="utf-8").splitlines():
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            obj = _json.loads(line)
                        except _json.JSONDecodeError:
                            continue
                        ts = obj.get("ts")
                        if ts:
                            if first_ts is None:
                                first_ts = ts
                            last_ts = ts
                    if first_ts and last_ts:
                        first_dt = _dt.fromisoformat(first_ts.replace("Z", "+00:00"))
                        last_dt = _dt.fromisoformat(last_ts.replace("Z", "+00:00"))
                        # yfinance 'end' is exclusive; pad by a day to include
                        # the last bar. 1m bars only work for last 7 days; use
                        # 5m for anything older to stay within the 60-day cap.
                        age_days = (_dt.now(first_dt.tzinfo) - first_dt).days
                        chosen_interval = (
                            "1m" if age_days <= 6 else "5m"
                            if age_days <= 55 else "1d"
                        )
                        df = _yf.download(
                            ticker.upper(),
                            start=first_dt.date().isoformat(),
                            end=(last_dt.date() + _td(days=1)).isoformat(),
                            interval=chosen_interval,
                            progress=False,
                            auto_adjust=False,
                            timeout=15,
                        )
                        if df is not None and not df.empty and isinstance(
                            df.columns, __import__("pandas").MultiIndex
                        ):
                            df.columns = df.columns.get_level_values(0)

            if df is None:
                from agentic_investor.tools.market import fetch_ohlcv

                # yfinance doesn't accept "3d" / "1w" directly - the Alpaca
                # path handles them via _period_to_days, but the yfinance
                # fallback needs the nearest keyword it does recognise.
                yf_period_alias = {"3d": "5d", "1w": "5d"}.get(period, period)
                df = fetch_ohlcv(
                    ticker.upper(), period=yf_period_alias, interval=interval,
                )

            if df is None or df.empty:
                return {"ticker": ticker.upper(), "bars": []}
            close = df["Close"].astype(float)
            sma20 = close.rolling(20).mean()
            bars_out = []
            for ts, row in df.iterrows():
                bars_out.append({
                    "t": ts.isoformat() if hasattr(ts, "isoformat") else str(ts),
                    "o": float(row["Open"]),
                    "h": float(row["High"]),
                    "l": float(row["Low"]),
                    "c": float(row["Close"]),
                    "v": float(row["Volume"]),
                    "sma20": (
                        float(sma20.loc[ts])
                        if not (sma20.loc[ts] != sma20.loc[ts])
                        else None
                    ),
                })
            return {"ticker": ticker.upper(), "bars": bars_out}
        except Exception as e:  # noqa: BLE001
            return JSONResponse(
                {"ticker": ticker.upper(), "error": str(e)}, status_code=500
            )

    @app.get("/api/latest/{ticker}")
    def latest_price(ticker: str) -> dict:
        """Current last-trade price for one ticker; Alpaca first, yfinance
        fallback. Feeds the per-ticker chart's live-price overlay so the
        chart doesn't look frozen between 5-minute bar rolls."""
        from datetime import UTC as _UTC
        from datetime import datetime as _dt

        from agentic_investor.tools.paper_broker import get_latest_price

        try:
            price = get_latest_price(ticker.upper())
            return {
                "ticker": ticker.upper(),
                "price": float(price) if price is not None else None,
                "ts": _dt.now(_UTC).isoformat(),
            }
        except Exception as e:  # noqa: BLE001
            return JSONResponse(
                {"ticker": ticker.upper(), "price": None, "error": str(e)},
                status_code=500,
            )

    @app.get("/api/watchlist")
    def watchlist() -> dict:
        """Shadow book: held / recent_exits / on_deck.

        held        - current Alpaca positions
        recent_exits - tickers we sold to zero in the last 24h
        on_deck     - tickers in the latest rec's target that aren't held
        """
        from datetime import UTC as _UTC
        from datetime import datetime as _dt
        from datetime import timedelta as _td

        from agentic_investor.orchestrator.store import (
            list_recommendations,
            load_recommendation,
        )
        from agentic_investor.tools.paper_broker import (
            get_broker,
            get_latest_price,
        )
        from agentic_investor.tools.paper_store import (
            recent_sold_tickers,
        )

        broker = get_broker()
        try:
            positions = broker.get_positions()
        except Exception as e:  # noqa: BLE001
            return JSONResponse({"error": str(e)}, status_code=500)
        held_set = {p.ticker.upper() for p in positions}
        held = [
            {
                "ticker": p.ticker,
                "qty": p.qty,
                "market_value": p.market_value,
                "unrealized_pl_pct": p.unrealized_pl_pct,
            }
            for p in positions
        ]

        since = str(_dt.now(_UTC) - _td(hours=2))
        exit_tickers = [
            t for t in recent_sold_tickers(since_iso=since) if t not in held_set
        ]
        recent_exits = []
        for t in exit_tickers[:20]:
            price = None
            try:
                price = float(get_latest_price(t))
            except Exception:  # noqa: BLE001
                pass
            recent_exits.append({"ticker": t, "current_price": price})

        # On-deck = picker's frozen candidate set minus what we already
        # hold. Was previously "latest rec's positions minus held", but the
        # loop executes trades immediately so that gap was almost always
        # empty. The picker's top-N is the real "considered but not
        # deployed" set - the true watchlist meaning.
        on_deck = []
        latest = None
        recs = list_recommendations(limit=1)
        if recs:
            latest = load_recommendation(recs[0][0])
        target_by_ticker = {}
        if latest is not None:
            target_by_ticker = {
                p.ticker.upper(): p for p in latest.allocation.positions
            }
        try:
            from agentic_investor.tools.paper_store import (
                load_loop_state as _load_state,
            )
            loop_state = _load_state() or {}
        except Exception:  # noqa: BLE001
            loop_state = {}
        picker_tickers = [
            t.upper() for t in (loop_state.get("frozen_picker_tickers") or [])
        ]
        # Same-session dedup: if a ticker shows in recent_exits it means we
        # tried it and dropped it; don't also list it on-deck. Matches the
        # loop-side picker_exit_suppress behavior (task #109).
        exit_set = {t.upper() for t in exit_tickers}
        # Promotion metadata for enrichment: same signals the LLM sees.
        promoted_at = loop_state.get("promoted_at") or {}
        last_news_price = loop_state.get("last_news_price") or {}
        now_utc = _dt.now(_UTC)
        for tk in picker_tickers:
            if tk in held_set or tk in exit_set:
                continue
            price = None
            try:
                price = float(get_latest_price(tk))
            except Exception:  # noqa: BLE001
                pass
            p = target_by_ticker.get(tk)
            entry: dict = {
                "ticker": tk,
                "target_weight_pct": p.weight_pct if p else 0.0,
                "target_dollars": p.dollars if p else 0.0,
                "confidence": p.confidence if p else None,
                "current_price": price,
            }
            promoted_iso = promoted_at.get(tk)
            if promoted_iso:
                try:
                    p_dt = _dt.fromisoformat(promoted_iso)
                    if p_dt.tzinfo is None:
                        p_dt = p_dt.replace(tzinfo=_UTC)
                    entry["promoted_min_ago"] = int(
                        (now_utc - p_dt).total_seconds() / 60
                    )
                except Exception:  # noqa: BLE001
                    pass
            news_px = last_news_price.get(tk)
            if news_px and price:
                entry["news_price"] = round(float(news_px), 2)
                entry["price_change_pct"] = round(
                    (price / float(news_px) - 1) * 100, 2
                )
            on_deck.append(entry)

        return {"held": held, "recent_exits": recent_exits, "on_deck": on_deck}

    @app.get("/api/rec/{rec_id}")
    def rec(rec_id: int) -> dict:
        """Recommendation details for the trade drill-down: allocation +
        per-ticker technical/news signals + violations. All the reasoning
        the LLM used, so the frontend can show 'why did we trade?'"""
        from agentic_investor.orchestrator.store import load_recommendation

        r = load_recommendation(rec_id)
        if r is None:
            return JSONResponse({"error": "not found"}, status_code=404)
        return {
            "rec_id": rec_id,
            "amount": r.request.amount,
            "risk": r.request.risk,
            "tickers": r.request.tickers,
            "target": r.request.target,
            "positions": [
                {
                    "ticker": p.ticker,
                    "weight_pct": p.weight_pct,
                    "dollars": p.dollars,
                    "confidence": p.confidence,
                    "rationale": p.rationale,
                }
                for p in r.allocation.positions
            ],
            "cash_pct": r.allocation.cash_pct,
            "cash_dollars": r.allocation.cash_dollars,
            "portfolio_rationale": r.allocation.portfolio_rationale,
            "technical_signals": [
                {
                    "ticker": s.ticker,
                    "stance": s.stance,
                    "confidence": s.confidence,
                    "reasoning": s.reasoning,
                    "key_drivers": list(getattr(s, "key_drivers", []) or []),
                }
                for s in (r.technical_signals or [])
            ],
            "news_signals": [
                {
                    "ticker": s.ticker,
                    "stance": s.stance,
                    "confidence": s.confidence,
                    "reasoning": s.reasoning,
                }
                for s in (r.news_signals or [])
            ],
            "violations": list(r.violations or []),
        }

    @app.get("/api/rec/{rec_id}/precedents")
    def rec_precedents(rec_id: int, k: int = 4) -> dict:
        """Top-k past recs the LLM would consult when regenerating rec_id.

        Arm scoping via ?arm=X flows through runtime_context, so the
        A/B isolation invariant is enforced in the UI path too.
        """
        from agentic_investor.orchestrator.store import load_recommendation

        r = load_recommendation(rec_id)
        if r is None:
            return JSONResponse({"error": "not found"}, status_code=404)

        query_parts: list[str] = []
        portfolio_rationale = (r.allocation.portfolio_rationale or "").strip()
        if portfolio_rationale:
            query_parts.append(portfolio_rationale)
        held = sorted({p.ticker.upper() for p in r.allocation.positions})
        if held:
            query_parts.append(f"Currently holding: {', '.join(held)}")
        query_parts.append(
            f"Risk profile: {r.request.risk}, target {r.request.target}"
        )
        query_text = "\n".join(query_parts).strip()

        exp = app.state.experiment
        arm_id = "solo"
        if exp is not None:
            from agentic_investor.runtime_context import (
                get_active_alpaca_account,
            )
            for a in exp.arms:
                if a.alpaca_account == get_active_alpaca_account():
                    arm_id = a.arm_id
                    break

        try:
            from agentic_investor.memory.retrieval import retrieve_similar

            results = retrieve_similar(query_text, arm_id=arm_id, k=k)
        except Exception as e:  # noqa: BLE001
            return {"rec_id": rec_id, "arm_id": arm_id, "precedents": [],
                    "error": str(e)}
        return {
            "rec_id": rec_id,
            "arm_id": arm_id,
            "query": query_text[:400],
            "precedents": [
                {
                    "rec_id": p.rec_id,
                    "source": p.source,
                    "created_at": p.created_at,
                    "tickers": p.tickers,
                    "similarity": p.similarity,
                    "text": p.text,
                    "outcome_pl_pct_15m": p.outcome_pl_pct_15m,
                    "outcome_pl_pct_60m": p.outcome_pl_pct_60m,
                    "outcome_pl_pct_1d": p.outcome_pl_pct_1d,
                    "outcome_pl_pct_1w": p.outcome_pl_pct_1w,
                    "prompt_line": p.to_prompt_line(),
                }
                for p in results
            ],
        }

    @app.get("/api/filter-skips")
    def filter_skips(limit: int = 50) -> list[dict]:
        """Recent opinion-drift-filter skips for the attribution counter."""
        from agentic_investor.tools.paper_store import list_filter_skips

        return list_filter_skips(limit=limit)

    @app.get("/api/calibration")
    def calibration(horizon_minutes: int = 60, n_buckets: int = 5) -> dict:
        """Bucketed confidence-vs-win-rate for the calibration mini-widget."""
        from agentic_investor.ops.calibration import (
            bucket_outcomes,
            compute_trade_outcomes,
        )

        try:
            outcomes = compute_trade_outcomes(horizon_minutes=horizon_minutes)
            buckets = bucket_outcomes(outcomes, n_buckets=n_buckets)
            return {
                "horizon_minutes": horizon_minutes,
                "n_trades": len(outcomes),
                "overall_win_rate": (
                    sum(o.win for o in outcomes) / len(outcomes)
                    if outcomes else 0.0
                ),
                "buckets": [
                    {
                        "lo": b.lo,
                        "hi": b.hi,
                        "n_trades": b.n_trades,
                        "mean_confidence": b.mean_confidence,
                        "win_rate": b.win_rate,
                    }
                    for b in buckets
                ],
            }
        except Exception as e:  # noqa: BLE001
            return JSONResponse(
                {"error": str(e), "buckets": [], "n_trades": 0},
                status_code=500,
            )

    @app.get("/api/broker/status")
    def broker_status() -> dict:
        """Live health of Alpaca connection (clock + market state)."""
        from agentic_investor.tools.paper_broker import get_broker

        try:
            broker = get_broker()
            clock = broker.get_clock()
            return {
                "connected": True,
                "market_open": bool(getattr(clock, "is_open", False)),
                "next_open": str(getattr(clock, "next_open", None)),
                "next_close": str(getattr(clock, "next_close", None)),
                "server_time": str(getattr(clock, "timestamp", None)),
            }
        except Exception as e:  # noqa: BLE001
            return {"connected": False, "error": str(e)}

    @app.get("/api/correlation")
    def correlation(
        tickers: str | None = None, window_days: int = 60
    ) -> dict:
        """Pairwise 60-day return correlation matrix for the heatmap widget.

        When ?tickers=... isn't given, unions four sets so the heatmap shows
        the whole shadow book the allocator considers:
          held  ∪  picker on-deck (frozen top-N)  ∪  latest-rec targets
                ∪  recent exits (24h)
        Trades execute immediately so "latest-rec targets minus held" is
        usually empty; the picker's frozen top-N is what actually keeps
        the on-deck candidates visible on the heatmap.
        """
        from agentic_investor.orchestrator.correlation import (
            compute_correlation_matrix,
        )

        if tickers:
            symbols = [t.strip().upper() for t in tickers.split(",") if t.strip()]
        else:
            symbol_set: set[str] = set()
            try:
                from agentic_investor.tools.paper_broker import get_broker

                for p in get_broker().get_positions():
                    symbol_set.add(p.ticker.upper())
            except Exception:  # noqa: BLE001
                pass
            try:
                from agentic_investor.orchestrator.store import (
                    list_recommendations,
                    load_recommendation,
                )

                recs = list_recommendations(limit=1)
                if recs:
                    latest = load_recommendation(recs[0][0])
                    if latest:
                        for p in latest.allocation.positions:
                            symbol_set.add(p.ticker.upper())
            except Exception:  # noqa: BLE001
                pass
            try:
                from agentic_investor.tools.paper_store import (
                    load_loop_state as _load_state,
                )

                loop_state = _load_state() or {}
                for t in (loop_state.get("frozen_picker_tickers") or []):
                    symbol_set.add(t.upper())
            except Exception:  # noqa: BLE001
                pass
            try:
                from datetime import UTC as _UTC
                from datetime import datetime as _dt
                from datetime import timedelta as _td

                from agentic_investor.tools.paper_store import (
                    recent_sold_tickers,
                )

                since = str(_dt.now(_UTC) - _td(hours=2))
                for t in recent_sold_tickers(since_iso=since):
                    symbol_set.add(t)
            except Exception:  # noqa: BLE001
                pass
            symbols = sorted(symbol_set)
        if len(symbols) < 2:
            return {"tickers": symbols, "matrix": [], "window_days": window_days}
        try:
            df = compute_correlation_matrix(symbols, window_days=window_days)
            if df is None:
                return {
                    "tickers": symbols, "matrix": [], "window_days": window_days,
                }
            ordered = list(df.columns)
            matrix = [
                [float(df.loc[a, b]) for b in ordered] for a in ordered
            ]
            return {
                "tickers": ordered,
                "matrix": matrix,
                "window_days": window_days,
            }
        except Exception as e:  # noqa: BLE001
            return JSONResponse({"error": str(e)}, status_code=500)

    @app.get("/api/session/{session_id}/events")
    def session_events(session_id: str, limit: int = 5000) -> list[dict]:
        """Replay events from a past session's JSONL for the session picker."""
        import json as _json

        jsonl = Path("out/sessions") / session_id / "session.jsonl"
        if not jsonl.exists():
            return JSONResponse({"error": "session not found"}, status_code=404)
        out: list[dict] = []
        for line in jsonl.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                out.append(_json.loads(line))
            except _json.JSONDecodeError:
                continue
            if len(out) >= limit:
                break
        return out

    @app.websocket("/ws/live")
    async def live(ws: WebSocket) -> None:
        # WebSocket upgrades bypass the HTTP middleware; re-check the same
        # Basic creds the browser sends on the upgrade request.
        if not _check_basic_creds(ws.headers.get("authorization", "")):
            await ws.close(code=1008)
            return
        await ws.accept()
        q = get_bus().subscribe()
        try:
            while True:
                event = await q.get()
                await ws.send_json(event)
        except WebSocketDisconnect:
            pass
        finally:
            get_bus().unsubscribe(q)

    @app.websocket("/ws/session/{arm_id}/events")
    async def session_events_ws(ws: WebSocket, arm_id: str) -> None:
        """Live-tail an arm's session.jsonl on disk (task #156).

        Complements /ws/live (which serves the in-process EventBus, only
        useful when publisher + dashboard share a process). This one
        works across subprocess boundaries: dashboard is its own
        subprocess in paper-experiment mode and doesn't share the arm's
        bus, so disk-tail is the only cross-process live feed.

        Sends an initial hydration of the last ~200 events, then polls
        the file every 500 ms and pushes new lines as they land. No
        server-side buffer of clients (each WS keeps its own file
        cursor), so N connected dashboards is O(N) file reads.
        """
        if not _check_basic_creds(ws.headers.get("authorization", "")):
            await ws.close(code=1008)
            return
        await ws.accept()
        try:
            d = _resolve_arm_session_dir(arm_id)
            if d is None:
                await ws.send_json({
                    "event": "_error",
                    "message": f"no session dir found for arm {arm_id!r}",
                })
                return
            jl = d / "session.jsonl"
            if not jl.exists():
                await ws.send_json({
                    "event": "_error",
                    "message": f"session.jsonl missing under {d}",
                })
                return
            # Initial hydration: last 200 rows.
            initial = _tail_arm_session_events(arm_id, limit=200)
            for row in initial:
                await ws.send_json(row)
            # Now tail. Seek to end so subsequent reads only see new lines.
            f = jl.open("r", encoding="utf-8", errors="replace")
            try:
                f.seek(0, os.SEEK_END)
                while True:
                    line = f.readline()
                    if not line:
                        await asyncio.sleep(0.5)
                        continue
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        # Partial write at file tail; wait for the writer
                        # to finish the line and try again next tick.
                        f.seek(-len(line), os.SEEK_CUR)
                        await asyncio.sleep(0.5)
                        continue
                    await ws.send_json(row)
            finally:
                f.close()
        except WebSocketDisconnect:
            pass

    # Static frontend (Vite build output). Only mounts if built.
    if _DIST.exists():
        app.mount("/", StaticFiles(directory=_DIST, html=True), name="dashboard")

    return app


def serve_in_thread(
    port: int = 8000,
    experiment: ExperimentContext | None = None,
) -> threading.Thread:
    """Start uvicorn in a daemon thread. Returns the thread handle."""
    import uvicorn

    app = create_app(experiment=experiment)
    config = uvicorn.Config(
        app, host="0.0.0.0", port=port, log_level="warning",
        access_log=False,
    )
    server = uvicorn.Server(config)
    # Prevent uvicorn from installing signal handlers off the main thread.
    server.install_signal_handlers = lambda: None  # type: ignore[assignment]

    def _run() -> None:
        asyncio.run(server.serve())

    t = threading.Thread(target=_run, name="dashboard-server", daemon=True)
    t.start()
    logger.info("dashboard listening on http://localhost:%d", port)
    return t


def serve_forever(
    port: int = 8000,
    experiment: ExperimentContext | None = None,
) -> int:
    """Blocking uvicorn.run for the standalone `paper-dashboard` subprocess."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        force=True,
    )
    import uvicorn

    app = create_app(experiment=experiment)
    if experiment is not None:
        logger.info(
            "experiment dashboard: name=%s arms=%s -> http://localhost:%d",
            experiment.name,
            [a.arm_id for a in experiment.arms],
            port,
        )
    else:
        logger.info(
            "single-arm dashboard -> http://localhost:%d", port,
        )
    uvicorn.run(
        app, host="0.0.0.0", port=port, log_level="warning",
        access_log=False,
    )
    return 0
