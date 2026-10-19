"""Smoke test for scripts/model_compare.py.

The script is used starting Mon 2026-10-12 to compare arm B
(gpt-5.6-luna) against arms A and C (gpt-4o-mini). The regex
contract and the per-model cost math are the two things worth
pinning: a silent regression there would quietly skew the A/B.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SCRIPT = REPO / "scripts" / "model_compare.py"
spec = importlib.util.spec_from_file_location("model_compare", SCRIPT)
mc = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(mc)


def test_estimate_cost_matches_price_table():
    # 1M input + 1M output on gpt-4o-mini = $0.75
    assert mc._estimate_cost("gpt-4o-mini", 1_000_000, 1_000_000, 0) == 0.75
    # Luna: 1M in + 1M out = $0.20 + $1.20 = $1.40
    assert mc._estimate_cost("gpt-5.6-luna", 1_000_000, 1_000_000, 0) == 1.40


def test_estimate_cost_applies_openai_cache_discount():
    # 1M input where all is cache-read -> 50% off input, no output cost
    full = mc._estimate_cost("gpt-4o-mini", 1_000_000, 0, 0)
    cached = mc._estimate_cost("gpt-4o-mini", 1_000_000, 0, 1_000_000)
    assert cached == full * 0.5


def test_price_for_matches_dated_model_strings():
    # LiteLLM returns things like gpt-4o-mini-2024-07-18 in llm_call lines
    assert mc._price_for("gpt-4o-mini-2024-07-18") == (0.15, 0.60)
    assert mc._price_for("gpt-5.6-luna-20260709") == (0.20, 1.20)


def test_price_for_returns_none_on_unknown_model():
    assert mc._price_for("fake-model-9000") is None


def test_llm_call_regex_parses_log_line():
    line = (
        "[B] 2026-10-07 14:00:00,000 INFO session: [llm_call] "
        "rec_id=42 model=gpt-4o-mini prompt_tokens=1000 "
        "completion_tokens=200 cached_tokens=400 "
        "cache_creation_tokens=0 cache_hit_ratio=0.40 "
        "estimated_cost_usd=0.00"
    )
    m = mc.LLM_CALL_RE.search(line)
    assert m is not None
    assert m.group("model") == "gpt-4o-mini"
    assert int(m.group("pt")) == 1000
    assert int(m.group("ct")) == 200
    assert int(m.group("cached")) == 400


def test_collect_tallies_llm_calls_and_schema_fails(tmp_path):
    log = tmp_path / "experiment.out"
    log.write_text(
        "\n".join([
            "[A] 2026-10-12 09:30:00,000 INFO session: [llm_call] "
            "rec_id=1 model=gpt-4o-mini prompt_tokens=500 "
            "completion_tokens=100 cached_tokens=0 ...",
            "[B] 2026-10-12 09:30:01,000 INFO session: [llm_call] "
            "rec_id=1 model=gpt-5.6-luna prompt_tokens=600 "
            "completion_tokens=80 cached_tokens=200 ...",
            "[B] 2026-10-12 10:00:00,000 ERROR agentic_investor.llm.client: "
            "instructor_failed: model=Allocation attempts=3 messages=2 "
            "prompt_chars=42000",
            "[C] 2026-10-12 09:31:00,000 INFO session: [regen_start] reason=batch-window-closed",
            "[C] 2026-10-12 09:31:30,000 INFO session: [regen_done] rec_id=1 targets={2}",
            "[C] 2026-10-12 09:31:31,000 INFO session: [order_submitted] "
            "ticker=NVDA side=buy qty=5.0 ...",
        ]),
        encoding="utf-8",
    )
    # Point the module at the temp log, then collect
    mc.LOG = log
    from datetime import date
    arms = mc.collect(date(2026, 10, 12), date(2026, 10, 12))
    assert arms["A"]["llm_calls"] == 1
    assert arms["A"]["prompt_tokens"] == 500
    assert arms["B"]["llm_calls"] == 1
    assert arms["B"]["cached_tokens"] == 200
    assert arms["B"]["schema_fails"] == 1
    assert arms["B"]["max_attempts"] == 3
    assert arms["C"]["regen_starts"] == 1
    assert arms["C"]["regen_dones"] == 1
    assert arms["C"]["orders"] == 1
    assert arms["C"]["buys"] == 1
    assert arms["B"]["cost_usd"] > 0  # Luna price is in the table
