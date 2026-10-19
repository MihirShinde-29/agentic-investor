"""Per-arm LLM cost + quality comparison, scoped to a date range.

Reads out/logs/experiment.out and summarizes per arm:
  - llm_calls (count), prompt_tokens, completion_tokens, cached_tokens
  - estimated $ cost (recomputed from token counts × per-model price,
    not trusting the inline estimated_cost_usd field — it rounds to
    $0.00 for small calls)
  - allocation schema failures (instructor_failed events)
  - max retry attempts on any single call
  - regens started vs completed (gives the "lost regen" count)
  - orders submitted

Written for the Mon 2026-10-12 B-swap to gpt-5.6-luna, where A and C
stay on gpt-4o-mini so B-vs-{A,C} is a model A/B at matched gate.

Usage:
    python scripts/model_compare.py                     # today
    python scripts/model_compare.py --since 2026-10-12  # from swap day
    python scripts/model_compare.py --since 2026-10-12 --out out/analytics/luna_vs_4o.md
"""

from __future__ import annotations

import argparse
import re
from collections import defaultdict
from datetime import date, datetime
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
LOG = REPO / "out" / "logs" / "experiment.out"

# Mirror llm/client.py:_PRICES. Keep in sync when adding models there.
PRICES: dict[str, tuple[float, float]] = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1-nano": (0.10, 0.40),
    "gpt-5.6-luna": (0.20, 1.20),
    "gpt-5.6-terra": (2.00, 12.00),
    "gpt-5.6-sol": (4.00, 20.00),
}

ARM_RE = re.compile(r"^\[([ABC])\] (\d{4}-\d{2}-\d{2})")
LLM_CALL_RE = re.compile(
    r"\[llm_call\] "
    r"rec_id=(?P<rec>\S+) "
    r"model=(?P<model>\S+) "
    r"prompt_tokens=(?P<pt>\d+) "
    r"completion_tokens=(?P<ct>\d+) "
    r"cached_tokens=(?P<cached>\d+)"
)
INSTRUCTOR_FAIL_RE = re.compile(
    r"instructor_failed: model=\S+ attempts=(?P<attempts>\d+)"
)
REGEN_START_RE = re.compile(r"\[regen_start\]")
REGEN_DONE_RE = re.compile(r"\[regen_done\]")
ORDER_RE = re.compile(r"\[order_submitted\] ticker=(?P<t>\S+) side=(?P<s>\S+)")


def _price_for(model: str) -> tuple[float, float] | None:
    """Match the model string against PRICES tolerantly.

    LiteLLM sometimes dates the model (gpt-4o-mini-2024-07-18); the loop
    also wraps providers like 'anthropic/claude-...'. We fall back to a
    substring match so dated or namespaced ids still get a price.
    """
    if model in PRICES:
        return PRICES[model]
    for name, price in PRICES.items():
        if name in model or model.startswith(name):
            return price
    return None


def _estimate_cost(model: str, pt: int, ct: int, cached: int) -> float:
    price = _price_for(model)
    if price is None:
        return 0.0
    in_rate, out_rate = price
    # OpenAI: cache-read = 50% of input. Terra/Sol/Luna follow the same
    # tier rule per the Oct 2026 pricing pages. Anthropic differs but
    # we're not using it on these arms.
    uncached = max(0, pt - cached)
    return (
        uncached * in_rate / 1_000_000
        + cached * (in_rate * 0.5) / 1_000_000
        + ct * out_rate / 1_000_000
    )


def _parse_range(since: str | None, until: str | None) -> tuple[date, date]:
    today = date.today()
    lo = datetime.strptime(since, "%Y-%m-%d").date() if since else today
    hi = datetime.strptime(until, "%Y-%m-%d").date() if until else today
    if lo > hi:
        raise SystemExit(f"since ({lo}) must be <= until ({hi})")
    return lo, hi


def collect(lo: date, hi: date) -> dict:
    """Walk experiment.out and bucket metrics per arm, inside [lo, hi]."""
    arms: dict[str, dict] = defaultdict(lambda: {
        "llm_calls": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "cached_tokens": 0,
        "cost_usd": 0.0,
        "models_seen": set(),
        "schema_fails": 0,
        "max_attempts": 0,
        "regen_starts": 0,
        "regen_dones": 0,
        "orders": 0,
        "buys": 0,
        "sells": 0,
    })
    if not LOG.exists():
        return arms
    with LOG.open(encoding="utf-8", errors="replace") as fh:
        for raw in fh:
            m = ARM_RE.match(raw)
            if not m:
                continue
            arm = m.group(1)
            d = datetime.strptime(m.group(2), "%Y-%m-%d").date()
            if d < lo or d > hi:
                continue
            a = arms[arm]
            call = LLM_CALL_RE.search(raw)
            if call:
                pt = int(call.group("pt"))
                ct = int(call.group("ct"))
                cached = int(call.group("cached"))
                model = call.group("model")
                a["llm_calls"] += 1
                a["prompt_tokens"] += pt
                a["completion_tokens"] += ct
                a["cached_tokens"] += cached
                a["cost_usd"] += _estimate_cost(model, pt, ct, cached)
                a["models_seen"].add(model)
                continue
            fail = INSTRUCTOR_FAIL_RE.search(raw)
            if fail:
                a["schema_fails"] += 1
                a["max_attempts"] = max(
                    a["max_attempts"], int(fail.group("attempts")),
                )
                continue
            if REGEN_START_RE.search(raw):
                a["regen_starts"] += 1
                continue
            if REGEN_DONE_RE.search(raw):
                a["regen_dones"] += 1
                continue
            order = ORDER_RE.search(raw)
            if order:
                a["orders"] += 1
                if order.group("s") == "buy":
                    a["buys"] += 1
                else:
                    a["sells"] += 1
    return arms


def _fmt_cost(x: float) -> str:
    return f"${x:,.4f}" if x < 10 else f"${x:,.2f}"


def render(arms: dict, lo: date, hi: date) -> str:
    out: list[str] = []
    out.append(f"# model_compare {lo} .. {hi}")
    out.append("")
    out.append("## per-arm totals")
    out.append("")
    header = (
        "arm  | model(s)                 |   calls |  prompt_tok |  compl_tok "
        "|  cached | cost_usd | schema_fail | max_retry | regen s/d | orders b/s"
    )
    out.append("```")
    out.append(header)
    out.append("-" * len(header))
    for arm in sorted(arms.keys()):
        a = arms[arm]
        models = ",".join(sorted(a["models_seen"])) or "-"
        out.append(
            f"{arm:4s} | {models:24.24s} | {a['llm_calls']:7d} "
            f"| {a['prompt_tokens']:11d} | {a['completion_tokens']:10d} "
            f"| {a['cached_tokens']:7d} | {_fmt_cost(a['cost_usd']):>8s} "
            f"| {a['schema_fails']:11d} | {a['max_attempts']:9d} "
            f"| {a['regen_starts']:4d}/{a['regen_dones']:<4d} "
            f"| {a['buys']:3d}/{a['sells']:<3d}"
        )
    out.append("```")
    out.append("")
    out.append("## pairwise cost delta (vs arm with cheapest cost_usd)")
    out.append("")
    if arms:
        base_arm = min(arms, key=lambda k: arms[k]["cost_usd"])
        base_cost = arms[base_arm]["cost_usd"]
        for arm in sorted(arms.keys()):
            if arm == base_arm:
                continue
            delta = arms[arm]["cost_usd"] - base_cost
            ratio = (arms[arm]["cost_usd"] / base_cost) if base_cost else 0.0
            out.append(
                f"- {arm} vs {base_arm}: +{_fmt_cost(delta)} "
                f"({ratio:.2f}x the token spend)"
            )
    out.append("")
    out.append("## notes")
    out.append("")
    out.append("- cost_usd is recomputed from token counts x per-model price,")
    out.append("  not from the log's `estimated_cost_usd` field (which rounds")
    out.append("  per-call sub-cent values to $0.00).")
    out.append("- regen s/d: regen_starts / regen_dones. A gap = regen aborted")
    out.append("  by a knob (opinion_drift, materiality, cite_to_trade) or")
    out.append("  by an instructor_failed. Larger gap on a swapped-model arm")
    out.append("  without a schema_fail bump = model is making the gates skip")
    out.append("  more often (not necessarily worse — may be more selective).")
    out.append("- orders b/s: buys / sells. For Luna-vs-4o on arm B, watch")
    out.append("  for a materially different buy:sell ratio.")
    return "\n".join(out) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", help="YYYY-MM-DD, default = today")
    ap.add_argument("--until", help="YYYY-MM-DD, default = today")
    ap.add_argument("--out", help="write to this file (otherwise stdout)")
    args = ap.parse_args()
    lo, hi = _parse_range(args.since, args.until)
    arms = collect(lo, hi)
    report = render(arms, lo, hi)
    if args.out:
        p = Path(args.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(report, encoding="utf-8")
        print(f"wrote {p}")
    else:
        print(report, end="")


if __name__ == "__main__":
    main()
