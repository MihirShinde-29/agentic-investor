"""LLM self-confidence calibration report per arm.

For each allocation_reasoning event in a session.jsonl, the LLM
emits a `confidence` in [0, 1] - its self-assessed probability that
the new allocation outperforms the previous one over the next day.
The exact "outperforms previous" counterfactual is unobservable
(we only ran ONE allocation at each tick), so this script uses a
practical proxy: did the arm's paper equity rise over the next
60 trading minutes after the rec was saved?

A well-calibrated model's bin-average confidence should track the
bin's observed hit rate. Perfect calibration = diagonal reliability
diagram. Brier score summarizes the deviation into one number
(lower is better).

Caveat baked into the output: proxying "outperforms previous" with
"equity went up after T+60min" conflates confidence in a specific
reallocation with confidence in a market direction - the LLM might
be well-calibrated on reallocation deltas but poorly on absolute
P&L, and this script can't disambiguate. The number is still useful
as a trend over time per arm.

Usage:
    python scripts/calibration_curve.py                      # today
    python scripts/calibration_curve.py --date 2026-10-16
    python scripts/calibration_curve.py --since 2026-10-01   # pooled window
    python scripts/calibration_curve.py --forward-min 30     # tighter proxy
    python scripts/calibration_curve.py --experiment features-v1

Outputs a markdown block to stdout and `out/analytics/calibration_<day>.md`
when `--date` is set (so EOD can glue it into the daily report).
"""

from __future__ import annotations

import argparse
import glob
import json
import sqlite3
import sys
from collections import defaultdict
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

OUT_DIR = Path("out/analytics")
_LEGACY_ARM_DB = {
    "A": "out/experiments/reasoning-quality/A.db",
    "B": "out/experiments/reasoning-quality/B.db",
    "C": "out/experiments/reasoning-quality/C.db",
}


def _parse_ts(raw: str) -> datetime | None:
    if not raw:
        return None
    try:
        return datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except (ValueError, AttributeError):
        return None


def _load_reasoning_events(arm_id: str, days: list[str]) -> list[dict]:
    """Return every allocation_reasoning event across session dirs
    for this arm on the given UTC date strings (oldest first)."""
    out: list[dict] = []
    for day in days:
        for d in sorted(glob.glob(f"out/sessions/{day}T*_{arm_id}/")):
            path = Path(d) / "session.jsonl"
            if not path.exists():
                continue
            with path.open(encoding="utf-8", errors="replace") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if row.get("event") != "allocation_reasoning":
                        continue
                    ts = _parse_ts(row.get("ts") or "")
                    if ts is None:
                        continue
                    conf = row.get("confidence")
                    if conf is None:
                        continue
                    try:
                        conf_f = float(conf)
                    except (TypeError, ValueError):
                        continue
                    out.append({
                        "ts": ts,
                        "rec_id": row.get("rec_id"),
                        "confidence": conf_f,
                    })
    out.sort(key=lambda r: r["ts"])
    return out


def _load_equity_trace(db_path: Path) -> list[tuple[datetime, float]]:
    """Return (ts, equity) pairs from paper_snapshots sorted by ts.
    Empty on any error."""
    if not db_path.exists():
        return []
    rows: list[tuple[datetime, float]] = []
    try:
        with sqlite3.connect(str(db_path)) as c:
            cur = c.execute(
                "SELECT captured_at, account_json FROM paper_snapshots "
                "ORDER BY captured_at ASC",
            )
            for captured_at, acct_json in cur:
                ts = _parse_ts(captured_at)
                if ts is None or not acct_json:
                    continue
                try:
                    acct = json.loads(acct_json)
                except json.JSONDecodeError:
                    continue
                eq = acct.get("equity")
                if eq is None:
                    continue
                try:
                    rows.append((ts, float(eq)))
                except (TypeError, ValueError):
                    continue
    except sqlite3.Error:
        return []
    return rows


def _equity_at(trace: list[tuple[datetime, float]], ts: datetime) -> float | None:
    """Last snapshot at or before ts. None if trace empty or every
    snapshot is in the future."""
    best: float | None = None
    for t, eq in trace:
        if t <= ts:
            best = eq
        else:
            break
    return best


def _outcomes(reasons: list[dict],
              trace: list[tuple[datetime, float]],
              forward_min: int) -> list[tuple[float, int]]:
    """Pair each reasoning event with a binary outcome (equity rose
    over the next `forward_min`). Drops events where either the
    at-ts or at-ts+Nmin equity is missing."""
    pairs: list[tuple[float, int]] = []
    for r in reasons:
        eq0 = _equity_at(trace, r["ts"])
        eq1 = _equity_at(trace, r["ts"] + timedelta(minutes=forward_min))
        if eq0 is None or eq1 is None:
            continue
        if eq1 == eq0:
            continue  # no change -> no signal, drop rather than guess
        pairs.append((r["confidence"], 1 if eq1 > eq0 else 0))
    return pairs


def _reliability_bins(pairs: list[tuple[float, int]], n_bins: int = 10
                      ) -> list[dict]:
    """Fixed-width bins over [0, 1]. Each dict:
       {bin, n, mean_conf, hit_rate, pct_of_sample}."""
    buckets: dict[int, list[tuple[float, int]]] = defaultdict(list)
    for conf, out in pairs:
        # Clamp conf into [0, 1), then pick the floor-indexed bin.
        c = min(0.999999, max(0.0, conf))
        idx = int(c * n_bins)
        buckets[idx].append((conf, out))
    n_total = len(pairs)
    rows: list[dict] = []
    for i in range(n_bins):
        bucket = buckets.get(i, [])
        if not bucket:
            continue
        mc = sum(c for c, _ in bucket) / len(bucket)
        hr = sum(o for _, o in bucket) / len(bucket)
        rows.append({
            "bin": f"[{i / n_bins:.1f}, {(i + 1) / n_bins:.1f})",
            "n": len(bucket),
            "mean_conf": round(mc, 3),
            "hit_rate": round(hr, 3),
            "pct_of_sample": round(100 * len(bucket) / max(1, n_total), 1),
        })
    return rows


def _brier_score(pairs: list[tuple[float, int]]) -> float:
    if not pairs:
        return float("nan")
    return sum((c - o) ** 2 for c, o in pairs) / len(pairs)


def _log_loss(pairs: list[tuple[float, int]]) -> float:
    """Clamped log loss. Zero events where the LLM was dead sure and
    wrong would blow up without the eps clamp."""
    if not pairs:
        return float("nan")
    import math
    eps = 1e-6
    total = 0.0
    for c, o in pairs:
        cc = max(eps, min(1 - eps, c))
        total += -(o * math.log(cc) + (1 - o) * math.log(1 - cc))
    return total / len(pairs)


def _resolve_arms(experiment: str | None) -> dict[str, Path]:
    """Return {arm_id: paper_db_path}. Legacy A/B/C when no
    experiment given."""
    if not experiment:
        return {a: Path(p) for a, p in _LEGACY_ARM_DB.items()}
    try:
        from agentic_investor.experiments.manifest import load_experiment
        exp = load_experiment(experiment)
    except Exception as e:  # noqa: BLE001
        print(f"[calibration] experiment load failed ({e}); falling back to "
              "A/B/C", file=sys.stderr)
        return {a: Path(p) for a, p in _LEGACY_ARM_DB.items()}
    exp_root = Path("out/experiments") / exp.name
    return {a.arm_id: exp_root / f"{a.arm_id}.db" for a in exp.arms}


def _render_arm(arm_id: str, pairs: list[tuple[float, int]]) -> str:
    lines = [f"### arm {arm_id}"]
    if not pairs:
        lines.append("(no (confidence, outcome) pairs in window)")
        return "\n".join(lines) + "\n"
    rows = _reliability_bins(pairs, n_bins=10)
    brier = _brier_score(pairs)
    ll = _log_loss(pairs)
    hit_rate = sum(o for _, o in pairs) / len(pairs)
    lines.append(f"- n paired recs: **{len(pairs)}**")
    lines.append(f"- hit rate: **{hit_rate:.3f}**")
    lines.append(f"- Brier score: **{brier:.4f}**  (lower better; "
                 "0.25 = always 0.5 baseline)")
    lines.append(f"- log loss: **{ll:.4f}**")
    lines.append("")
    lines.append("| bin | n | pct | mean conf | hit rate | diff |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for r in rows:
        diff = round(r["mean_conf"] - r["hit_rate"], 3)
        lines.append(
            f"| {r['bin']} | {r['n']} | {r['pct_of_sample']}% | "
            f"{r['mean_conf']} | {r['hit_rate']} | "
            f"{diff:+.3f} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default=None,
                    help="single UTC day to analyze (YYYY-MM-DD, default today)")
    ap.add_argument("--since", default=None,
                    help="earliest day to include; pools from --since to --date")
    ap.add_argument("--forward-min", type=int, default=60,
                    help="minutes after rec_ts at which to measure "
                         "equity-delta outcome (default 60)")
    ap.add_argument("--experiment", default=None,
                    help="experiments/<name>.yaml to resolve arms from")
    args = ap.parse_args()

    end_day = args.date or date.today().isoformat()
    start_day = args.since or end_day
    days: list[str] = []
    cur = date.fromisoformat(start_day)
    end = date.fromisoformat(end_day)
    while cur <= end:
        days.append(cur.isoformat())
        cur = cur.fromordinal(cur.toordinal() + 1)

    arms = _resolve_arms(args.experiment)
    print(f"[calibration] arms={sorted(arms)} days={days[0]}..{days[-1]} "
          f"forward_min={args.forward_min}", file=sys.stderr)

    body: list[str] = []
    body.append(f"# Calibration curve - {start_day} to {end_day}")
    body.append("")
    body.append(f"Outcome proxy: paper equity rose over the next "
                f"{args.forward_min} minutes after the rec was logged. "
                "Not identical to the LLM's self-reported "
                "\"outperforms-previous\" question - treat as directional.")
    body.append("")
    body.append(f"generated at {datetime.now(UTC).isoformat(timespec='seconds')}")
    body.append("")
    for arm_id, db_path in sorted(arms.items()):
        reasons = _load_reasoning_events(arm_id, days)
        trace = _load_equity_trace(db_path)
        pairs = _outcomes(reasons, trace, args.forward_min)
        body.append(_render_arm(arm_id, pairs))
    report = "\n".join(body)
    print(report)

    if args.date and not args.since:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        out_path = OUT_DIR / f"calibration_{args.date}.md"
        out_path.write_text(report, encoding="utf-8")
        print(f"[calibration] wrote {out_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
