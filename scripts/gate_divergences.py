"""Emit a JSONL log of per-arm-pair materiality-gate divergences.

Parses `out/logs/experiment.out` for two arms' materiality gate events,
pairs them by (n_headlines, timestamp proximity <=15s), and writes one
JSONL row per divergent pair to
`out/analytics/gate_divergences_<date>.jsonl`.

Default pair is the reasoning-quality lineup: arm B's laya gate against
arm C's jev gate. Pass `--pair X,Y` (or `--experiment features-v1`) to
compare any two Jev arms in the 9-arm features-v1 run - the parser is
gate-kind agnostic, so (e.g.) B vs G compares plain Jev against Jev +
regime-agent gating and the structure of the output stays the same.

Roadmap item #11 from docs/INTERVIEW_NOTES.md, promoted after Mon
2026-09-28 open showed ~30% B/C disagreement rate on shared batches
- data that only surfaced by tailing the log by line. This is the
offline / add-only version of the recorder (no arm-code changes,
respects the mid-week freeze rule).

Usage:
    python scripts/gate_divergences.py                       # today, B vs C
    python scripts/gate_divergences.py --date 2026-09-28
    python scripts/gate_divergences.py --stdout              # skip file
    python scripts/gate_divergences.py --with-forward-pnl    # ex-post score
    python scripts/gate_divergences.py --pair B,G            # Jev vs regime
    python scripts/gate_divergences.py --experiment features-v1 --pair B,G

With `--with-forward-pnl`, each divergence is additionally scored by
pulling Alpaca 1-min bars for the tickers the acting arm actually
traded within 5 min of the gate, then marking P&L to T+15 min from
the gate. Alpaca creds (.env) required; silently skipped per-row if
a fetch fails.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import defaultdict
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

LOG = Path("out/logs/experiment.out")
OUT_DIR = Path("out/analytics")

def _gate_re(pair: tuple[str, str]) -> re.Pattern[str]:
    cls = "[" + "".join(sorted(set(pair))) + "]"
    return re.compile(
        r"^\[(" + cls + r")\] (\d{4}-\d{2}-\d{2}) (\d{2}:\d{2}:\d{2}),\d{3} .*"
        r"\[(laya_materiality_gate|jev_materiality_gate)\] "
        r"material=(True|False) confidence=([0-9.]+) "
        r"from_(?:laya|jev)=(?:True|False) n_headlines=(\d+)"
    )


def _order_re(pair: tuple[str, str]) -> re.Pattern[str]:
    cls = "[" + "".join(sorted(set(pair))) + "]"
    return re.compile(
        r"^\[(" + cls + r")\] (\d{4}-\d{2}-\d{2}) (\d{2}:\d{2}:\d{2}),\d{3} .*"
        r"\[order_submitted\] ticker=([A-Z][A-Z0-9.\-]+) side=(buy|sell) "
        r"qty=([0-9.]+)"
    )

# Batches close within a few seconds across arms; 15s is generous
# enough to survive news-bus jitter but tight enough that we don't
# accidentally pair adjacent unrelated batches.
PAIR_WINDOW_SEC = 15.0

# Window after the gate in which we attribute order_submitted events
# to the gate's regen. 5 min is the longest regen tail we see.
ORDER_WINDOW_SEC = 300

# How far forward from the gate we mark the price. Multiple windows:
# 5m catches fast news reactions; 15m is the main "did this trade
# work" line; 30m lets slower rotations develop. 15m stays the
# primary number for net P&L totals and the dashboard default.
FORWARD_WINDOW_MIN = 15
EXTRA_FORWARD_WINDOWS_MIN = (5, 30)


def _parse_events(path: Path, day: str,
                  pair: tuple[str, str]) -> list[dict]:
    events: list[dict] = []
    if not path.exists():
        print(f"log not found: {path}", file=sys.stderr)
        return events
    gate_re = _gate_re(pair)
    with path.open(encoding="utf-8", errors="ignore") as f:
        for line in f:
            m = gate_re.match(line)
            if not m:
                continue
            arm, d, hms, gate, mat, conf, n = m.groups()
            if d != day:
                continue
            events.append({
                "arm": arm,
                "gate": gate,
                "ts": datetime.strptime(f"{d} {hms}", "%Y-%m-%d %H:%M:%S"),
                "material": mat == "True",
                "confidence": float(conf),
                "n_headlines": int(n),
            })
    return events


def _pair(events: list[dict],
          pair: tuple[str, str]) -> tuple[list[dict], int, int]:
    """Return (divergent_pairs, total_pairs, agree_count).

    `pair = (left, right)`: the first id is the anchor the second is
    matched against. Field names in the divergence row stay
    `laya_*`/`jev_*` for schema stability (the dashboard, EOD scanner,
    and historical reports all read those keys); when both arms run a
    Jev gate (features-v1), `laya_*` carries left's reading and `jev_*`
    carries right's.
    """
    left, right = pair
    by_n: dict[int, list[dict]] = defaultdict(list)
    for e in events:
        by_n[e["n_headlines"]].append(e)

    divergent: list[dict] = []
    total, agree = 0, 0
    for group in by_n.values():
        group.sort(key=lambda x: x["ts"])
        used = [False] * len(group)
        for i, e in enumerate(group):
            if e["arm"] != left or used[i]:
                continue
            best_j, best_dt = None, PAIR_WINDOW_SEC + 1
            for j, o in enumerate(group):
                if o["arm"] != right or used[j]:
                    continue
                dt = abs((o["ts"] - e["ts"]).total_seconds())
                if dt <= PAIR_WINDOW_SEC and dt < best_dt:
                    best_j, best_dt = j, dt
            if best_j is None:
                continue
            c = group[best_j]
            used[i] = True
            used[best_j] = True
            total += 1
            if e["material"] == c["material"]:
                agree += 1
                continue
            divergent.append({
                "ts": min(e["ts"], c["ts"]).isoformat(),
                "n_headlines": e["n_headlines"],
                "laya_material": e["material"],
                "laya_conf": e["confidence"],
                "jev_material": c["material"],
                "jev_conf": c["confidence"],
                "acting_arm": left if e["material"] else right,
                "pair_gap_sec": round(best_dt, 2),
            })
    divergent.sort(key=lambda x: x["ts"])
    return divergent, total, agree


def _parse_orders(path: Path, day: str,
                  pair: tuple[str, str]) -> list[dict]:
    """order_submitted events on the paired arms for the given day."""
    rows: list[dict] = []
    if not path.exists():
        return rows
    order_re = _order_re(pair)
    with path.open(encoding="utf-8", errors="ignore") as f:
        for line in f:
            m = order_re.match(line)
            if not m:
                continue
            arm, d, hms, ticker, side, qty = m.groups()
            if d != day:
                continue
            rows.append({
                "arm": arm,
                "ts": datetime.strptime(f"{d} {hms}", "%Y-%m-%d %H:%M:%S"),
                "ticker": ticker,
                "side": side,
                "qty": float(qty),
            })
    return rows


class _BarFetcher:
    """Thin wrapper over Alpaca's StockHistoricalDataClient.

    Caches per-(ticker, minute) so a batch of divergences on the same
    tickers in the same ~15-min window makes at most one upstream
    request per minute per ticker. Returns None on any error so the
    caller can keep going with a partial score.
    """

    def __init__(self) -> None:
        from dotenv import load_dotenv
        load_dotenv()
        from alpaca.data.historical.stock import StockHistoricalDataClient
        key = os.environ.get("ALPACA_API_KEY") or os.environ.get("ALPACA_KEY_ID")
        secret = (os.environ.get("ALPACA_API_SECRET")
                  or os.environ.get("ALPACA_SECRET_KEY"))
        if not (key and secret):
            raise RuntimeError("ALPACA_API_KEY / _SECRET missing in env")
        self._client = StockHistoricalDataClient(api_key=key, secret_key=secret)
        self._cache: dict[tuple[str, datetime], float | None] = {}

    def close_at(
        self, ticker: str, ts: datetime, fallback_forward: bool = False,
    ) -> float | None:
        """Last 1-min bar close at or just before `ts`. Accepts naive
        timestamps as US/Eastern (that's what the arm log emits);
        converts to UTC for the Alpaca call. Returns None on miss.

        `fallback_forward=True` extends the lookup to the first bar at
        or after `ts` within ~10 min if the exact minute has no print.
        Use this for the entry price only - IEX pre-market (before
        09:30 ET) is sparse enough that many tickers have zero bars
        before the open, and we want "entry = first-available print"
        semantics there. Exit-window lookups keep the strict default:
        a T+5 that falls back to T+9 would silently distort the win/
        loss ledger.
        """
        import zoneinfo
        et = zoneinfo.ZoneInfo("America/New_York")
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=et)
        ts_utc = ts.astimezone(UTC)
        minute = ts_utc.replace(second=0, microsecond=0)
        key = (ticker, minute, fallback_forward)
        if key in self._cache:
            return self._cache[key]
        try:
            from alpaca.data.requests import StockBarsRequest
            from alpaca.data.timeframe import TimeFrame
            # Default to a tight +/- 2 min window. The entry-price case
            # widens the forward side to 10 min so a pre-market gate
            # can snap to the open print.
            end_offset = 10 if fallback_forward else 2
            req = StockBarsRequest(
                symbol_or_symbols=ticker,
                timeframe=TimeFrame.Minute,
                start=minute - timedelta(minutes=2),
                end=minute + timedelta(minutes=end_offset),
                feed="iex",
            )
            resp = self._client.get_stock_bars(req)
            bars = resp.data.get(ticker, []) if hasattr(resp, "data") else []
            if not bars:
                self._cache[key] = None
                return None
            match = None
            cutoff = minute + timedelta(minutes=1)
            for b in bars:
                b_min = b.timestamp if b.timestamp.tzinfo else b.timestamp.replace(tzinfo=UTC)
                if b_min <= cutoff:
                    match = b
            if match is None and fallback_forward:
                # No bar covers the exact minute. Pick the next-available
                # print (bars are already sorted by Alpaca).
                for b in bars:
                    b_min = b.timestamp if b.timestamp.tzinfo else b.timestamp.replace(tzinfo=UTC)
                    if b_min > cutoff:
                        match = b
                        break
            price = float(match.close) if match is not None else None
            self._cache[key] = price
            return price
        except Exception:  # noqa: BLE001
            self._cache[key] = None
            return None


def _score_divergence(
    divergence: dict,
    orders: list[dict],
    fetcher: _BarFetcher | None,
) -> dict:
    """Attach `acting_arm_tickers`, `acting_arm_order_count`,
    `acting_arm_notional_usd` and `acting_arm_pnl_15min_usd` to the
    divergence row. `pnl_15min_usd` is None if we can't price the
    forward window (no orders, no fetcher, or Alpaca said no)."""
    arm = divergence["acting_arm"]
    gate_ts = datetime.fromisoformat(divergence["ts"])
    end = gate_ts + timedelta(seconds=ORDER_WINDOW_SEC)
    fired = [o for o in orders
             if o["arm"] == arm and gate_ts <= o["ts"] <= end]
    out = dict(divergence)
    out["acting_arm_order_count"] = len(fired)
    out["acting_arm_tickers"] = sorted({o["ticker"] for o in fired})
    out["acting_arm_notional_usd"] = 0.0
    windows = sorted({FORWARD_WINDOW_MIN, *EXTRA_FORWARD_WINDOWS_MIN})
    for w in windows:
        out[f"acting_arm_pnl_{w}min_usd"] = None
    if not fired or fetcher is None:
        return out
    pnl_by_window = {w: 0.0 for w in windows}
    priced_by_window = {w: 0 for w in windows}
    notional = 0.0
    for o in fired:
        # Entry snaps forward if the exact gate-minute has no IEX
        # print (common for pre-market gates on low-volume names);
        # exits stay strict so T+5 means T+5.
        entry = fetcher.close_at(o["ticker"], gate_ts, fallback_forward=True)
        if entry is None:
            continue
        notional += entry * o["qty"]
        # Buy wins when price rises (long exposure); sell wins when price
        # falls (short exposure or avoided drawdown on an exited long).
        direction = 1.0 if o["side"] == "buy" else -1.0
        for w in windows:
            exit_ = fetcher.close_at(o["ticker"], gate_ts + timedelta(minutes=w))
            if exit_ is None:
                continue
            pnl_by_window[w] += direction * (exit_ - entry) * o["qty"]
            priced_by_window[w] += 1
    out["acting_arm_notional_usd"] = round(notional, 2)
    out["acting_arm_priced_orders"] = priced_by_window[FORWARD_WINDOW_MIN]
    for w in windows:
        out[f"acting_arm_pnl_{w}min_usd"] = (
            round(pnl_by_window[w], 2) if priced_by_window[w] else None
        )
    return out


def _resolve_pair(experiment: str | None,
                  pair_arg: str | None) -> tuple[str, str]:
    """Resolve the two arm-ids this run compares.

    Explicit `--pair X,Y` always wins. With `--experiment NAME` and no
    pair, pick the first two gated arms; skips arms with no gate (A on
    features-v1 is finBERT-only and emits no gate events). Falls back
    to legacy (B, C) otherwise.
    """
    if pair_arg:
        parts = [p.strip() for p in pair_arg.split(",") if p.strip()]
        if len(parts) != 2:
            raise SystemExit(
                f"--pair must be two comma-separated arm ids, got {pair_arg!r}"
            )
        return parts[0], parts[1]
    if experiment:
        try:
            from agentic_investor.experiments.manifest import load_experiment
            exp = load_experiment(experiment)
            gated = [a.arm_id for a in exp.arms if _has_materiality_gate(a)]
            if len(gated) >= 2:
                return gated[0], gated[1]
            arm_ids = [a.arm_id for a in exp.arms]
            if len(arm_ids) >= 2:
                return arm_ids[0], arm_ids[1]
        except Exception:  # noqa: BLE001
            pass
    return ("B", "C")


def _has_materiality_gate(arm) -> bool:
    """True if the arm runs Jev or Laya materiality (emits gate events).

    `arm.env` dict carries the flag strings. Default (unset) is on, so
    only treat an explicit "0" as disabled, matching flags.py.
    """
    env = getattr(arm, "env", {}) or {}
    jev = env.get("AGENTIC_JEV_MATERIALITY_ENABLED", "1")
    laya = env.get("AGENTIC_LAYA_MATERIALITY_ENABLED", "0")
    return jev != "0" or laya != "0"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default=None,
                    help="YYYY-MM-DD, default today (UTC)")
    ap.add_argument("--stdout", action="store_true",
                    help="print JSONL to stdout instead of writing a file")
    ap.add_argument("--with-forward-pnl", action="store_true",
                    help="also mark each divergence to T+15min using "
                         "Alpaca 1-min bars (needs ALPACA_API_KEY env)")
    ap.add_argument("--pair", default=None,
                    help="two comma-separated arm ids to compare "
                         "(default: B,C)")
    ap.add_argument("--experiment", default=None,
                    help="experiment manifest to resolve default pair "
                         "from when --pair is omitted")
    args = ap.parse_args()

    pair = _resolve_pair(args.experiment, args.pair)
    day = args.date or date.today().isoformat()
    events = _parse_events(LOG, day, pair)
    if not events:
        print(f"no gate events for {day} (pair={pair[0]}/{pair[1]})")
        return 1

    divergent, total, agree = _pair(events, pair)
    left, right = pair
    print(f"date: {day}  pair: {left} vs {right}")
    print(f"gates: {len(events)} "
          f"({sum(1 for e in events if e['arm']==left)} {left}, "
          f"{sum(1 for e in events if e['arm']==right)} {right})")
    print(f"paired: {total}  agree: {agree}  "
          f"diverge: {len(divergent)}  "
          f"({100*len(divergent)/max(1,total):.1f}%)")

    if args.with_forward_pnl and divergent:
        orders = _parse_orders(LOG, day, pair)
        fetcher: _BarFetcher | None
        try:
            fetcher = _BarFetcher()
        except Exception as exc:  # noqa: BLE001
            print(f"forward-pnl: fetcher init failed ({exc}); scoring "
                  "attribution-only", file=sys.stderr)
            fetcher = None
        divergent = [_score_divergence(d, orders, fetcher) for d in divergent]
        wins = sum(1 for d in divergent
                   if (d.get("acting_arm_pnl_15min_usd") or 0) > 0)
        losses = sum(1 for d in divergent
                     if (d.get("acting_arm_pnl_15min_usd") or 0) < 0)
        unpriced = sum(1 for d in divergent
                       if d.get("acting_arm_pnl_15min_usd") is None)
        total_pnl = sum(d.get("acting_arm_pnl_15min_usd") or 0.0
                        for d in divergent)
        print(f"forward-pnl: {wins} wins, {losses} losses, "
              f"{unpriced} unpriced  net=${total_pnl:+.2f}")

    lines = [json.dumps(d, default=str) for d in divergent]
    if args.stdout:
        for line in lines:
            print(line)
    else:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        out_path = OUT_DIR / f"gate_divergences_{day}.jsonl"
        # Write to a PID-suffixed tmp sibling then atomically replace.
        # Prevents (a) the dashboard endpoint reading a half-written
        # file mid-regen and (b) two concurrent writers clobbering each
        # other's .tmp. os.replace is atomic on both POSIX and Windows.
        tmp = out_path.with_suffix(f"{out_path.suffix}.{os.getpid()}.tmp")
        tmp.write_text("\n".join(lines) + ("\n" if lines else ""),
                       encoding="utf-8")
        os.replace(tmp, out_path)
        print(f"wrote {len(lines)} divergences to {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
