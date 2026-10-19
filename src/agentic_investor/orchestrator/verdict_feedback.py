"""Recent-decision verdict-feedback block for the allocator prompt.

Renders one line per recent fill: `SIDE qty TICKER Nm ago @ $entry ->
+X.YY% now: VERDICT`. Fed into `fast_sections` (post-cache-marker)
so it doesn't invalidate the M14 prefix cache.

Scope for MVP:
- Only OPEN positions get verdicts (closed round-trips need post-exit
  price history that we don't have easy access to at render time; add
  in a follow-up).
- Aggregate cap of `AGENTIC_VERDICT_FEEDBACK_MAX_FILLS` (default 8)
  matching the memory design (2026-09-15 arm-D plan).
- Empty output (no held positions, or flag off) returns "" so the
  caller can `if verdict_block:` around the append.

Two flags gate this module:
- `AGENTIC_VERDICT_FEEDBACK_ENABLED` (new, features-v1 arm C): the
  dedicated render switch. Turning it on uses the deterministic
  labeller in `jev_client._deterministic_verdict` - no Jev API cost.
- `AGENTIC_JEV_VERDICT_ENABLED` (legacy): also activates rendering AND
  swaps the labeller to a Jev call. More nuanced labels, ~$0.001 per
  fill per regen. Either flag alone is enough to render; both on =
  Jev-labeled verdicts.
"""

from __future__ import annotations

import glob
import json
import logging
import os
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

logger = logging.getLogger(__name__)

# Drift-skip rendering caps - tight so the block stays under its
# ~280-token budget alongside up to 8 fill verdicts.
_DRIFT_SKIP_LOOKBACK_MIN = 60
_DRIFT_SKIP_RENDER_LIMIT = 6


def _fetch_open_position_fills(
    db_path: Path, held_tickers: set[str], limit: int,
) -> list[dict]:
    """Return the most recent BUY fills for tickers we still hold.

    Uses the arm's own paper_orders DB. Filters to buys (opening
    trades) on tickers currently in the portfolio so we don't emit
    verdicts on positions the arm has since fully exited.
    """
    if not held_tickers or not db_path.exists():
        return []
    up = ",".join("?" for _ in held_tickers)
    with sqlite3.connect(str(db_path)) as c:
        rows = c.execute(
            f"""SELECT client_order_id, ticker, side, qty, filled_avg_price,
                       filled_at, rec_id, triggering_news_ids
                FROM paper_orders
                WHERE filled_at IS NOT NULL
                  AND side = 'buy'
                  AND upper(ticker) IN ({up})
                ORDER BY filled_at DESC
                LIMIT ?""",
            (*sorted(t.upper() for t in held_tickers), limit),
        ).fetchall()
    out = []
    for r in rows:
        cid, tk, side, qty, price, filled_at, rec_id, news_ids_json = r
        news_ids: list = []
        if news_ids_json:
            try:
                import json as _j
                parsed = _j.loads(news_ids_json)
                if isinstance(parsed, list):
                    news_ids = parsed
            except Exception:  # noqa: BLE001
                pass
        out.append({
            "client_order_id": cid,
            "ticker": tk,
            "side": side,
            "qty": float(qty or 0),
            "price": float(price or 0),
            "filled_at": filled_at,
            "rec_id": rec_id,
            "news_ids": news_ids,
        })
    return out


def _age_min(iso_ts: str, now: datetime) -> float:
    try:
        t = datetime.fromisoformat(iso_ts.replace("Z", "+00:00"))
    except (ValueError, AttributeError):
        return 0.0
    return max(0.0, (now - t).total_seconds() / 60.0)


def _latest_positions_from_snapshots(db_path: Path) -> list[dict]:
    """Read the most recent paper_snapshots row and return its positions
    list. Each element is a dict with keys `ticker`, `qty`,
    `avg_entry_price`, `market_value`, `unrealized_pl_pct`.

    Self-serving from the arm's own DB means the prompt builder doesn't
    need a broker in scope. Snapshots update every tick, so the data is
    at most one tick stale which is fine for verdict-attribution.
    """
    if not db_path.exists():
        return []
    import json as _j
    with sqlite3.connect(str(db_path)) as c:
        row = c.execute(
            "SELECT positions_json FROM paper_snapshots "
            "ORDER BY captured_at DESC LIMIT 1",
        ).fetchone()
    if not row or not row[0]:
        return []
    try:
        parsed = _j.loads(row[0])
    except Exception:  # noqa: BLE001
        return []
    return parsed if isinstance(parsed, list) else []


def _load_recent_drift_skips(arm_id: str, now: datetime) -> list[dict]:
    """Walk today's session.jsonl files for this arm, return
    opinion_drift_skip events in the last _DRIFT_SKIP_LOOKBACK_MIN
    minutes (oldest first).

    Session dirs follow the opening_intent convention
    `out/sessions/<today>T*_<arm_id>/session.jsonl`; a session can
    be split across dirs if the arm restarted mid-day, so we read
    all of them in time order.
    """
    today = now.strftime("%Y-%m-%d")
    cutoff_s = _DRIFT_SKIP_LOOKBACK_MIN * 60
    skips: list[dict] = []
    for d in sorted(glob.glob(f"out/sessions/{today}T*_{arm_id}/")):
        path = os.path.join(d, "session.jsonl")
        if not os.path.exists(path):
            continue
        try:
            with open(path, encoding="utf-8", errors="replace") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        r = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if r.get("event") != "opinion_drift_skip":
                        continue
                    ts_raw = r.get("ts") or ""
                    try:
                        ts = datetime.fromisoformat(
                            ts_raw.replace("Z", "+00:00"),
                        )
                    except (ValueError, AttributeError):
                        continue
                    if (now - ts).total_seconds() > cutoff_s:
                        continue
                    skips.append({**r, "_ts": ts})
        except OSError:
            continue
    skips.sort(key=lambda r: r.get("ts", ""))
    return skips


def _render_drift_skip_lines(
    skips: list[dict],
    unrealized_by_ticker: dict[str, float],
    now: datetime,
) -> list[str]:
    """Render up to _DRIFT_SKIP_RENDER_LIMIT one-liners.

    For each skip picks the ticker with the biggest proposed delta
    (max_delta_ticker if the event carried one, else argmax of
    deltas). Only renders when that ticker is currently held - no
    held position means no cheap "where did price go" lookup.
    """
    lines: list[str] = []
    for s in reversed(skips):
        if len(lines) >= _DRIFT_SKIP_RENDER_LIMIT:
            break
        deltas = s.get("deltas") or {}
        pick = s.get("max_delta_ticker") or ""
        if not pick or pick == "?":
            if not deltas:
                continue
            pick = max(deltas, key=lambda t: abs(float(deltas[t] or 0)))
        pick_u = str(pick).upper()
        if pick_u not in unrealized_by_ticker:
            continue
        delta_pp = float(deltas.get(pick, 0) or 0)
        pnl_pct = unrealized_by_ticker[pick_u]
        age_min = max(0.0, (now - s["_ts"]).total_seconds() / 60.0)
        # Verdict: skip is WORKING if the direction we blocked would
        # have moved against us, WRONG if it would have paid off.
        # Positive delta_pp = you wanted to add; held is now up =
        # the skip cost you returns.
        skip_label = "UNCLEAR"
        if delta_pp > 0 and pnl_pct >= 0.5:
            skip_label = "WRONG"       # should have added
        elif delta_pp > 0 and pnl_pct <= -0.5:
            skip_label = "WORKING"     # add would have bled
        elif delta_pp < 0 and pnl_pct <= -0.5:
            skip_label = "WRONG"       # should have trimmed
        elif delta_pp < 0 and pnl_pct >= 0.5:
            skip_label = "WORKING"     # trim would have missed upside
        lines.append(
            f"- SKIPPED {delta_pp:+.1f}pp on {pick_u} {age_min:.0f}m ago "
            f"-> {pnl_pct:+.2f}% now: {skip_label}"
        )
    return lines


def build_verdict_feedback_block(
    db_path: Path,
    limit_fills: int = 8,
) -> str:
    """Return a markdown block for the allocator prompt.

    `db_path`: path to the arm's paper SQLite (paper_orders +
               paper_snapshots). Both positions and recent fills come
               from here so the caller doesn't need a broker in scope.

    Emits "" when there's nothing to show (empty portfolio, no fills
    on held names within the DB history, verdict flag off entirely).
    """
    from agentic_investor.flags import flags
    if not (flags.VERDICT_FEEDBACK_ENABLED or flags.JEV_VERDICT_ENABLED):
        # No block at all unless at least one of the two gates is on.
        # Features-v1 arm C flips VERDICT_FEEDBACK_ENABLED (cheap
        # deterministic labels); legacy JEV_VERDICT_ENABLED still works
        # and additionally swaps labels to Jev.
        return ""
    positions = _latest_positions_from_snapshots(db_path)
    if not positions:
        return ""
    from agentic_investor.llm.jev_client import verdict_for_trade

    held = {str(p.get("ticker", "")).upper() for p in positions
            if float(p.get("qty") or 0) != 0}
    if not held:
        return ""

    # Fills may be empty on a thin-news day where the arm placed no
    # new trades but has still drift-skipped - don't bail yet, let
    # the drift-skip renderer have its shot too.
    fills = _fetch_open_position_fills(db_path, held, limit_fills)

    unrealized_by_ticker = {
        str(p.get("ticker", "")).upper():
            float(p.get("unrealized_pl_pct") or 0)
        for p in positions
    }
    now = datetime.now(UTC)
    lines: list[str] = []
    for f in fills:
        tk = str(f["ticker"]).upper()
        pnl_pct = unrealized_by_ticker.get(tk, 0.0)
        age_min = _age_min(f["filled_at"] or "", now)
        trade = {
            "ticker": tk,
            "side": f["side"],
            "qty": f["qty"],
            "price": f["price"],
            "filled_at": f["filled_at"],
            "age_min": age_min,
            "news_ids": f["news_ids"],
        }
        trajectory = [{"minutes": int(age_min), "pnl_pct": pnl_pct}]
        try:
            v = verdict_for_trade(trade, trajectory)
        except Exception as e:  # noqa: BLE001 — never break the prompt
            logger.debug("verdict_for_trade failed for %s: %s", tk, e)
            continue
        news_hint = ""
        if f["news_ids"]:
            first = str(f["news_ids"][0])[:12]
            news_hint = f" (cited {first})"
        lines.append(
            f"- {f['side'].upper()} {f['qty']:.2f} {tk} "
            f"{age_min:.0f}m ago @ ${f['price']:.2f} "
            f"-> {pnl_pct:+.2f}% now: {v.label}{news_hint}"
        )

    # Drift-skip verdicts: proposals the LLM made but opinion_drift
    # blocked. Only tickers we currently hold get a verdict (free
    # price lookup via unrealized P&L); non-held picks are dropped.
    arm_id = os.environ.get("AGENTIC_ARM_ID") or "solo"
    skip_lines: list[str] = []
    try:
        skips = _load_recent_drift_skips(arm_id, now)
        skip_lines = _render_drift_skip_lines(
            skips, unrealized_by_ticker, now,
        )
    except Exception as e:  # noqa: BLE001
        logger.debug("drift-skip rendering failed: %s", e)

    if not lines and not skip_lines:
        return ""

    # Compact per-regen summary of which labels the LLM will see -
    # the day-1 A/B showed 99% of B's losses were on tickers B also
    # whipsawed, and this log lets us line up "block said WRONG on
    # X" against "LLM proposed reversal on X next regen." Info-level
    # so it lands in experiment.out; no session in scope here.
    from collections import Counter
    all_lines = lines + skip_lines
    label_counts = Counter(line.rsplit(": ", 1)[-1].split(" ")[0]
                           for line in all_lines)
    logger.info(
        "verdict_feedback_block rendered: fills=%d skips=%d labels=%s",
        len(lines), len(skip_lines), dict(label_counts),
    )

    body = (
        "## 12. Recent decision verdicts (self-attribution feedback)\n"
        "Your recent fills + drift-skipped proposals, scored against "
        "current P&L. WORKING = thesis validated, WRONG = thesis "
        "contradicted, UNCLEAR = chop, TOO_EARLY = <30 min elapsed. "
        "For SKIPPED rows: WORKING = the skip saved you from a loss, "
        "WRONG = the skip cost you a gain. Use this to update your "
        "conviction on similar current calls.\n"
    )
    if lines:
        body += "\n".join(lines)
    if skip_lines:
        if lines:
            body += "\n"
        body += "\n".join(skip_lines)
    return body
