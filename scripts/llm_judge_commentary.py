"""LLM-as-judge daily commentary.

Pairs with scripts/calibration_curve.py on the same session data:
calibration grades confidence numbers, judge grades reasoning
quality in retrospect. Two different axes, same evidence.

Flow per arm per day:
  - Load allocation_reasoning + opinion_drift_skip + fill events
    from out/sessions/<day>T*_<arm>/session.jsonl.
  - Pair each decision with the next-60-min equity delta from
    paper_snapshots. Same proxy as calibration_curve - a direct
    "did this allocation outperform the counterfactual" is
    unobservable.
  - Compress into a short transcript (top-K by |delta|, cap
    rationales at ~400 chars, fold in drift-skips + fill summary).
  - Call a judge model with a Pydantic schema so EOD can parse
    deterministically. Default: allocator gpt-4o-mini -> judge
    gpt-4o. --judge-model swaps if the allocator was already 4o.
  - Emit one markdown block per arm into out/analytics/judge_<day>.md.

Usage:
    python scripts/llm_judge_commentary.py
    python scripts/llm_judge_commentary.py --date 2026-10-19
    python scripts/llm_judge_commentary.py --experiment features-v1

Keep `from __future__ import annotations` OFF: Pydantic needs the
Literal[...] in JudgeVerdict to resolve at schema-build time, and
deferred-eval + importlib loading (how the tests load this script)
can't find Literal in the right scope.
"""

import argparse
import glob
import json
import sqlite3
import sys
from collections import defaultdict
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

OUT_DIR = Path("out/analytics")
_LEGACY_ARM_DB = {
    "A": "out/experiments/reasoning-quality/A.db",
    "B": "out/experiments/reasoning-quality/B.db",
    "C": "out/experiments/reasoning-quality/C.db",
}
_DEFAULT_JUDGE_MODEL = "gpt-4o"
_FORWARD_MIN = 60              # outcome window per decision
_MAX_REASONS_IN_PROMPT = 20    # cap transcript rows to keep context small
_MAX_RATIONALE_CHARS = 400     # per-decision rationale truncation
_MAX_DRIFT_SKIPS_IN_PROMPT = 10


# --- response schema (what the judge returns) ----------------------------


class DecisionNote(BaseModel):
    ticker: str = Field(..., description="Ticker the note is about.")
    verdict: Literal["GOOD", "QUESTIONABLE", "BAD"]
    rationale: str = Field(
        ..., max_length=400,
        description="1-2 sentences on why this move earns this verdict. "
                    "Reference the actual decision and its outcome.",
    )


class JudgeVerdict(BaseModel):
    """Grader output for one arm, one day."""

    overall_grade: Literal["A", "B", "C", "D", "F"] = Field(
        ..., description="Process-quality grade. Favor reasoning quality "
                         "over P&L luck - a well-thought-out loser can "
                         "still be a B, a thesis-free winner is still a D.",
    )
    headline: str = Field(..., max_length=180,
                          description="One sentence summary of the day.")
    what_worked: list[str] = Field(
        ..., min_length=0, max_length=3,
        description="1-3 specific things the LLM did well today. Empty "
                    "is fine on a bad day.",
    )
    what_didnt: list[str] = Field(
        ..., min_length=0, max_length=3,
        description="1-3 specific things that look wrong in hindsight.",
    )
    notable_decisions: list[DecisionNote] = Field(
        default_factory=list, max_length=5,
        description="Up to 5 specific ticker-level moves worth calling out.",
    )


# --- shared load helpers (parallel to calibration_curve.py) --------------


def _parse_ts(raw: str) -> datetime | None:
    if not raw:
        return None
    try:
        return datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except (ValueError, AttributeError):
        return None


def _load_session_events(arm_id: str, day: str) -> list[dict]:
    """Return every event row for the arm on this UTC day, oldest first."""
    out: list[dict] = []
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
                out.append(row)
    out.sort(key=lambda r: r.get("ts") or "")
    return out


def _load_equity_trace(db_path: Path) -> list[tuple[datetime, float]]:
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


def _equity_at(trace: list[tuple[datetime, float]], ts: datetime
               ) -> float | None:
    best: float | None = None
    for t, eq in trace:
        if t <= ts:
            best = eq
        else:
            break
    return best


# --- transcript shaping --------------------------------------------------


def _compress_rationale(raw: str) -> str:
    if not raw:
        return ""
    s = raw.strip().replace("\n", " ")
    if len(s) <= _MAX_RATIONALE_CHARS:
        return s
    return s[:_MAX_RATIONALE_CHARS - 1].rstrip() + "…"


def _pair_decisions_with_outcomes(
    events: list[dict],
    trace: list[tuple[datetime, float]],
) -> list[dict]:
    """One row per allocation_reasoning event with its 60-min equity
    delta. Rows where the start or end equity is missing are kept but
    have delta=None so the judge sees "unknown outcome" rather than a
    silent drop."""
    out: list[dict] = []
    for row in events:
        if row.get("event") != "allocation_reasoning":
            continue
        ts = _parse_ts(row.get("ts") or "")
        if ts is None:
            continue
        eq0 = _equity_at(trace, ts)
        eq1 = _equity_at(trace, ts + timedelta(minutes=_FORWARD_MIN))
        delta = None
        if eq0 is not None and eq1 is not None and eq0 != 0:
            delta = (eq1 - eq0) / eq0 * 100
        out.append({
            "ts": ts.isoformat(timespec="minutes"),
            "rec_id": row.get("rec_id"),
            "confidence": row.get("confidence"),
            "rationale": _compress_rationale(row.get("rationale", "")),
            "delta_60m_pct": None if delta is None else round(delta, 3),
        })
    return out


def _select_top_rows(rows: list[dict], cap: int) -> list[dict]:
    """Pick the K rows most worth showing the judge: biggest |delta|
    first, ties broken by having a non-null confidence. Keeps the
    chronological order of the picks so the judge can read in-time."""
    def _score(r: dict) -> tuple[float, int]:
        d = r.get("delta_60m_pct")
        mag = abs(d) if isinstance(d, (int, float)) else -1.0
        has_conf = 1 if r.get("confidence") is not None else 0
        return (mag, has_conf)
    scored = sorted(rows, key=_score, reverse=True)
    picked = scored[:cap]
    return sorted(picked, key=lambda r: r["ts"])


def _collect_drift_skips(events: list[dict],
                         trace: list[tuple[datetime, float]]
                         ) -> list[dict]:
    """Drift-skipped proposals carry proposed_intents + triggering_news;
    pair them with the same 60-min proxy so the judge sees skip
    counterfactuals, not just skipped text."""
    skips: list[dict] = []
    for row in events:
        if row.get("event") != "opinion_drift_skip":
            continue
        ts = _parse_ts(row.get("ts") or "")
        if ts is None:
            continue
        eq0 = _equity_at(trace, ts)
        eq1 = _equity_at(trace, ts + timedelta(minutes=_FORWARD_MIN))
        delta = None
        if eq0 is not None and eq1 is not None and eq0 != 0:
            delta = (eq1 - eq0) / eq0 * 100
        intents = row.get("proposed_intents") or []
        if not isinstance(intents, list):
            intents = []
        skips.append({
            "ts": ts.isoformat(timespec="minutes"),
            "intents": intents[:4],
            "delta_60m_pct": None if delta is None else round(delta, 3),
        })
    skips.sort(key=lambda r: abs(r.get("delta_60m_pct") or 0.0), reverse=True)
    return skips[:_MAX_DRIFT_SKIPS_IN_PROMPT]


def _summarize_fills(events: list[dict]) -> dict:
    """Bucket fills, or submitted orders when the fill stream is empty.

    The paper broker emits `order_filled` on reconcile now, but
    session logs from before that fix only have `order_submitted`.
    Fall back to submitted-non-cancelled so back-runs still produce
    useful fill counts.
    """
    buckets: dict[str, dict] = defaultdict(
        lambda: {"n_fills": 0, "shares_bought": 0.0, "shares_sold": 0.0},
    )
    has_true_fills = any(
        r.get("event") in ("order_filled", "fill") for r in events
    )
    accept = ("order_filled", "fill") if has_true_fills else ("order_submitted",)
    for row in events:
        if row.get("event") not in accept:
            continue
        status = str(row.get("status") or "").lower()
        if status in ("cancelled", "canceled", "rejected", "expired"):
            continue
        tkr = str(row.get("ticker") or "").upper()
        if not tkr:
            continue
        side = str(row.get("side") or "").lower()
        qty = row.get("qty") or row.get("filled_qty") or 0
        try:
            qty = float(qty)
        except (TypeError, ValueError):
            qty = 0.0
        buckets[tkr]["n_fills"] += 1
        if side == "buy":
            buckets[tkr]["shares_bought"] += qty
        elif side == "sell":
            buckets[tkr]["shares_sold"] += qty
    return {
        "n_total_fills": sum(b["n_fills"] for b in buckets.values()),
        "per_ticker": dict(buckets),
    }


# --- prompt + call -------------------------------------------------------


_SYSTEM = (
    "You are an experienced quant reviewing one trading day for one "
    "arm of a paper-trading A/B experiment. Grade the arm's LLM "
    "decisions with the benefit of hindsight. Separate luck from "
    "skill: a well-reasoned loser can earn a B, a thesis-free winner "
    "stays a D. Be specific - reference actual tickers and amounts "
    "when you make a call. Say less rather than more."
)


def _build_user_prompt(arm_id: str, day: str, start_eq: float | None,
                       end_eq: float | None, decisions: list[dict],
                       drift_skips: list[dict], fills_summary: dict) -> str:
    header_lines: list[str] = []
    header_lines.append(f"Arm: {arm_id}")
    header_lines.append(f"Day: {day}")
    if start_eq is not None and end_eq is not None:
        pct = (end_eq - start_eq) / start_eq * 100 if start_eq else 0.0
        header_lines.append(
            f"Equity: ${start_eq:,.2f} -> ${end_eq:,.2f} ({pct:+.2f}%)"
        )
    header_lines.append(f"Decisions logged: {len(decisions)}")
    header_lines.append(f"Drift-skipped proposals: {len(drift_skips)}")
    header_lines.append(f"Total fills: {fills_summary['n_total_fills']}")

    body_lines: list[str] = ["", "## Compressed day transcript (top-K)"]
    picks = _select_top_rows(decisions, _MAX_REASONS_IN_PROMPT)
    for r in picks:
        conf = r.get("confidence")
        delta = r.get("delta_60m_pct")
        delta_s = "n/a" if delta is None else f"{delta:+.2f}%"
        conf_s = "n/a" if conf is None else f"{conf:.2f}"
        body_lines.append(
            f"- {r['ts']} | conf={conf_s} | 60m Δequity={delta_s}\n"
            f"  rationale: {r['rationale']}"
        )

    if drift_skips:
        body_lines.append("")
        body_lines.append("## Drift-skipped proposals (what the LLM did NOT do)")
        for s in drift_skips:
            delta = s.get("delta_60m_pct")
            delta_s = "n/a" if delta is None else f"{delta:+.2f}%"
            intents = s.get("intents") or []
            body_lines.append(
                f"- {s['ts']} | 60m Δequity after skip={delta_s} | "
                f"intents={intents}"
            )

    body_lines.append("")
    body_lines.append("## Fill activity")
    per_tkr = fills_summary["per_ticker"]
    if per_tkr:
        for tkr, b in sorted(per_tkr.items()):
            body_lines.append(
                f"- {tkr}: {b['n_fills']} fills, "
                f"bought={b['shares_bought']:.1f} shares, "
                f"sold={b['shares_sold']:.1f} shares"
            )
    else:
        body_lines.append("- (no fills - either very quiet day or trade gate off)")

    return "\n".join(header_lines + body_lines)


def _call_judge(arm_id: str, day: str, decisions: list[dict],
                drift_skips: list[dict], fills_summary: dict,
                start_eq: float | None, end_eq: float | None,
                judge_model: str) -> JudgeVerdict | None:
    """Call the judge model. None on any error (never raise)."""
    try:
        from agentic_investor.llm.client import structured_complete
    except Exception as e:  # noqa: BLE001
        print(f"[judge] LLM client import failed: {e}", file=sys.stderr)
        return None
    user = _build_user_prompt(
        arm_id, day, start_eq, end_eq,
        decisions, drift_skips, fills_summary,
    )
    try:
        return structured_complete(
            JudgeVerdict,
            [
                {"role": "system", "content": _SYSTEM},
                {"role": "user", "content": user},
            ],
            model=judge_model,
            temperature=0.1,
            timeout=120.0,
        )
    except Exception as e:  # noqa: BLE001
        print(f"[judge] arm {arm_id} call failed: {e}", file=sys.stderr)
        return None


# --- renderer ------------------------------------------------------------


def _render_arm(arm_id: str, verdict: JudgeVerdict | None,
                decisions: list[dict], fills_summary: dict,
                start_eq: float | None, end_eq: float | None) -> str:
    out: list[str] = [f"### arm {arm_id}"]
    if not decisions:
        out.append("(no allocation decisions logged - arm quiet or offline)")
        return "\n".join(out) + "\n"
    if verdict is None:
        out.append("(judge call failed - transcript was available, see stderr "
                   "for the exception)")
        return "\n".join(out) + "\n"
    pct_str = ""
    if start_eq is not None and end_eq is not None and start_eq:
        pct = (end_eq - start_eq) / start_eq * 100
        pct_str = f" ({pct:+.2f}%)"
    out.append(f"- grade: **{verdict.overall_grade}**{pct_str}")
    out.append(f"- headline: {verdict.headline}")
    out.append(f"- decisions: {len(decisions)}, fills: "
               f"{fills_summary['n_total_fills']}")
    if verdict.what_worked:
        out.append("")
        out.append("**what worked**")
        for b in verdict.what_worked:
            out.append(f"- {b}")
    if verdict.what_didnt:
        out.append("")
        out.append("**what didn't**")
        for b in verdict.what_didnt:
            out.append(f"- {b}")
    if verdict.notable_decisions:
        out.append("")
        out.append("**notable decisions**")
        for d in verdict.notable_decisions:
            out.append(f"- `{d.ticker}` **{d.verdict}** — {d.rationale}")
    out.append("")
    return "\n".join(out)


# --- arm resolution (same as calibration_curve) --------------------------


def _resolve_arms(experiment: str | None) -> dict[str, Path]:
    if not experiment:
        return {a: Path(p) for a, p in _LEGACY_ARM_DB.items()}
    try:
        from agentic_investor.experiments.manifest import load_experiment
        exp = load_experiment(experiment)
    except Exception as e:  # noqa: BLE001
        print(f"[judge] experiment load failed ({e}); falling back to A/B/C",
              file=sys.stderr)
        return {a: Path(p) for a, p in _LEGACY_ARM_DB.items()}
    exp_root = Path("out/experiments") / exp.name
    return {a.arm_id: exp_root / f"{a.arm_id}.db" for a in exp.arms}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default=None,
                    help="UTC day to review (YYYY-MM-DD, default today)")
    ap.add_argument("--experiment", default=None,
                    help="experiments/<name>.yaml to resolve arms from")
    ap.add_argument("--judge-model", default=_DEFAULT_JUDGE_MODEL,
                    help=f"LLM to use as grader (default {_DEFAULT_JUDGE_MODEL})")
    args = ap.parse_args()

    day = args.date or date.today().isoformat()
    arms = _resolve_arms(args.experiment)
    print(f"[judge] arms={sorted(arms)} day={day} model={args.judge_model}",
          file=sys.stderr)

    body: list[str] = []
    body.append(f"# LLM judge commentary - {day}")
    body.append("")
    body.append(f"Judge model: `{args.judge_model}`. Outcome proxy for each "
                f"decision: 60-minute paper-equity delta after the rec. "
                f"Judge is instructed to grade on process quality, not "
                f"P&L luck.")
    body.append("")
    body.append(f"generated at {datetime.now(UTC).isoformat(timespec='seconds')}")
    body.append("")

    for arm_id, db_path in sorted(arms.items()):
        events = _load_session_events(arm_id, day)
        trace = _load_equity_trace(db_path)
        decisions = _pair_decisions_with_outcomes(events, trace)
        drift_skips = _collect_drift_skips(events, trace)
        fills_summary = _summarize_fills(events)
        start_eq = trace[0][1] if trace else None
        end_eq = trace[-1][1] if trace else None
        verdict: JudgeVerdict | None = None
        if decisions:
            verdict = _call_judge(
                arm_id, day, decisions, drift_skips, fills_summary,
                start_eq, end_eq, args.judge_model,
            )
        body.append(
            _render_arm(arm_id, verdict, decisions, fills_summary,
                        start_eq, end_eq),
        )
    report = "\n".join(body)
    print(report)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / f"judge_{day}.md"
    out_path.write_text(report, encoding="utf-8")
    print(f"[judge] wrote {out_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
