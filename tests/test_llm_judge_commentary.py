"""LLM-as-judge commentary (features-v1 #9).

Pure-helper coverage (no LLM calls): transcript shaping, outcome
pairing, drift-skip collation, prompt assembly, and the markdown
renderer. The one place we do exercise `structured_complete`, we
monkeypatch it to return a canned JudgeVerdict so no network fires.
"""

from __future__ import annotations

import importlib.util
import json
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

_SCRIPT = (Path(__file__).resolve().parents[1] / "scripts"
           / "llm_judge_commentary.py")


def _load_script_module():
    """The judge is a script (not a package). Load it as a module so
    tests can poke its helpers directly."""
    spec = importlib.util.spec_from_file_location("llm_judge_commentary",
                                                   _SCRIPT)
    assert spec and spec.loader
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


mod = _load_script_module()


_NOW = datetime(2026, 10, 19, 14, 30, tzinfo=UTC)


# --- compress + pair unit math -------------------------------------------

def test_compress_rationale_truncates_long_strings():
    s = "x" * (mod._MAX_RATIONALE_CHARS + 50)
    out = mod._compress_rationale(s)
    assert len(out) <= mod._MAX_RATIONALE_CHARS
    assert out.endswith("…")


def test_compress_rationale_preserves_short_strings():
    assert mod._compress_rationale("hello") == "hello"
    assert mod._compress_rationale("  spaced  ") == "spaced"


def test_pair_decisions_with_outcomes_computes_delta():
    events = [
        {"event": "allocation_reasoning",
         "ts": _NOW.isoformat(),
         "rec_id": "R1", "confidence": 0.7, "rationale": "nvda strong"},
    ]
    trace = [
        (_NOW, 100_000.0),
        (_NOW + timedelta(minutes=60), 101_000.0),
    ]
    rows = mod._pair_decisions_with_outcomes(events, trace)
    assert len(rows) == 1
    assert rows[0]["delta_60m_pct"] == pytest.approx(1.0, abs=1e-3)


def test_pair_decisions_null_delta_when_no_trace():
    events = [{"event": "allocation_reasoning",
               "ts": _NOW.isoformat(), "rec_id": "R1",
               "confidence": None, "rationale": "r"}]
    rows = mod._pair_decisions_with_outcomes(events, [])
    assert len(rows) == 1
    assert rows[0]["delta_60m_pct"] is None


def test_pair_decisions_skips_non_reasoning():
    events = [
        {"event": "order_filled", "ts": _NOW.isoformat()},
        {"event": "allocation_reasoning", "ts": _NOW.isoformat(),
         "rec_id": "R1", "confidence": 0.5, "rationale": "r"},
        {"event": "something_else", "ts": _NOW.isoformat()},
    ]
    rows = mod._pair_decisions_with_outcomes(events, [])
    assert [r["rec_id"] for r in rows] == ["R1"]


def test_select_top_rows_picks_biggest_moves():
    rows = [
        {"ts": "2026-10-19T13:00", "confidence": 0.5,
         "delta_60m_pct": 0.1, "rationale": "small"},
        {"ts": "2026-10-19T14:00", "confidence": 0.6,
         "delta_60m_pct": -5.0, "rationale": "huge loss"},
        {"ts": "2026-10-19T15:00", "confidence": None,
         "delta_60m_pct": 2.0, "rationale": "ok"},
    ]
    picks = mod._select_top_rows(rows, cap=2)
    # Chronological order kept after top-K scoring.
    assert [r["rationale"] for r in picks] == ["huge loss", "ok"]


def test_select_top_rows_handles_null_delta():
    rows = [
        {"ts": "2026-10-19T13:00", "confidence": 0.5,
         "delta_60m_pct": None, "rationale": "unknown"},
        {"ts": "2026-10-19T14:00", "confidence": 0.6,
         "delta_60m_pct": -1.0, "rationale": "clear"},
    ]
    picks = mod._select_top_rows(rows, cap=2)
    assert len(picks) == 2
    # The clear-outcome row should outscore the null-delta one.
    assert any(r["rationale"] == "clear" for r in picks)


def test_collect_drift_skips_pairs_outcome():
    events = [
        {"event": "opinion_drift_skip",
         "ts": _NOW.isoformat(),
         "proposed_intents": [{"ticker": "NVDA", "to_weight": 10.0}],
         "triggering_news_ids": ["N1"]},
    ]
    trace = [
        (_NOW, 100_000.0),
        (_NOW + timedelta(minutes=60), 99_500.0),
    ]
    skips = mod._collect_drift_skips(events, trace)
    assert len(skips) == 1
    assert skips[0]["delta_60m_pct"] == pytest.approx(-0.5, abs=1e-3)


def test_summarize_fills_buckets_by_side():
    events = [
        {"event": "order_filled", "ticker": "NVDA",
         "side": "buy", "qty": 10},
        {"event": "order_filled", "ticker": "NVDA",
         "side": "sell", "qty": 4},
        {"event": "order_filled", "ticker": "AAPL",
         "side": "buy", "qty": 5},
    ]
    s = mod._summarize_fills(events)
    assert s["n_total_fills"] == 3
    assert s["per_ticker"]["NVDA"]["shares_bought"] == 10
    assert s["per_ticker"]["NVDA"]["shares_sold"] == 4
    assert s["per_ticker"]["AAPL"]["shares_bought"] == 5


# --- prompt assembly -----------------------------------------------------


def test_build_prompt_includes_equity_line():
    decisions = [
        {"ts": "2026-10-19T14:00", "rec_id": "R1", "confidence": 0.6,
         "rationale": "r", "delta_60m_pct": 0.5},
    ]
    prompt = mod._build_user_prompt(
        "B", "2026-10-19", 100_000.0, 101_000.0,
        decisions, [], {"n_total_fills": 2, "per_ticker": {}},
    )
    assert "arm: B" in prompt.lower() or "Arm: B" in prompt
    assert "+1.00%" in prompt
    assert "r" in prompt


def test_build_prompt_handles_no_fills():
    prompt = mod._build_user_prompt(
        "B", "2026-10-19", None, None, [], [],
        {"n_total_fills": 0, "per_ticker": {}},
    )
    assert "no fills" in prompt


# --- renderer ------------------------------------------------------------


def test_render_arm_with_quiet_day():
    out = mod._render_arm("B", None, [], {"n_total_fills": 0, "per_ticker": {}},
                          None, None)
    assert "no allocation decisions" in out


def test_render_arm_with_failed_judge():
    decisions = [
        {"ts": "t", "rec_id": "R1", "confidence": None,
         "rationale": "r", "delta_60m_pct": None},
    ]
    out = mod._render_arm("B", None, decisions,
                          {"n_total_fills": 1, "per_ticker": {}}, 100.0, 100.0)
    assert "judge call failed" in out


def test_render_arm_with_verdict():
    verdict = mod.JudgeVerdict(
        overall_grade="B",
        headline="Solid day; one iffy flip on NVDA.",
        what_worked=["held conviction on AAPL"],
        what_didnt=["flipped NVDA twice on same news"],
        notable_decisions=[
            mod.DecisionNote(
                ticker="NVDA", verdict="QUESTIONABLE",
                rationale="Flipped long -> short within 15 min on no new "
                          "material; lost ~0.3pp.",
            ),
        ],
    )
    decisions = [
        {"ts": "t", "rec_id": "R1", "confidence": 0.6,
         "rationale": "r", "delta_60m_pct": 1.0},
    ]
    out = mod._render_arm("B", verdict, decisions,
                          {"n_total_fills": 3, "per_ticker": {}},
                          100_000.0, 101_000.0)
    assert "grade: **B**" in out
    assert "+1.00%" in out
    assert "AAPL" in out
    assert "NVDA" in out
    assert "QUESTIONABLE" in out


# --- integration via monkeypatched structured_complete -------------------


def _seed_session(tmp_path, arm_id: str, day: str, now: datetime) -> None:
    import os
    os.chdir(tmp_path)
    sess_dir = tmp_path / "out" / "sessions" / f"{day}T090000+0000_{arm_id}"
    sess_dir.mkdir(parents=True)
    rows = [
        {"event": "allocation_reasoning", "ts": now.isoformat(),
         "rec_id": "R1", "confidence": 0.7, "rationale": "long NVDA"},
        {"event": "order_filled", "ts": now.isoformat(),
         "ticker": "NVDA", "side": "buy", "qty": 10},
    ]
    (sess_dir / "session.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows), encoding="utf-8",
    )


def _seed_paper_db(tmp_path, arm_id: str, start_eq: float, end_eq: float,
                   t0: datetime) -> Path:
    exp_root = tmp_path / "out" / "experiments" / "test"
    exp_root.mkdir(parents=True, exist_ok=True)
    db_path = exp_root / f"{arm_id}.db"
    with sqlite3.connect(str(db_path)) as c:
        c.execute("CREATE TABLE paper_snapshots "
                  "(captured_at TEXT, account_json TEXT)")
        c.executemany(
            "INSERT INTO paper_snapshots VALUES (?, ?)",
            [
                (t0.isoformat(), json.dumps({"equity": start_eq})),
                ((t0 + timedelta(minutes=60)).isoformat(),
                 json.dumps({"equity": end_eq})),
            ],
        )
    return db_path


def test_judge_run_end_to_end(monkeypatch, tmp_path):
    """Full pipe: session events + paper db -> compressed prompt ->
    (monkeypatched) judge call -> rendered markdown."""
    day = "2026-10-19"
    t0 = datetime(2026, 10, 19, 14, 0, tzinfo=UTC)
    _seed_session(tmp_path, "B", day, t0)
    db_path = _seed_paper_db(tmp_path, "B", 100_000.0, 101_000.0, t0)

    # Load events from the session we just wrote.
    events = mod._load_session_events("B", day)
    assert any(e["event"] == "allocation_reasoning" for e in events)
    trace = mod._load_equity_trace(db_path)
    assert trace, "paper db trace should load"

    decisions = mod._pair_decisions_with_outcomes(events, trace)
    drift_skips = mod._collect_drift_skips(events, trace)
    fills = mod._summarize_fills(events)
    assert decisions, "should pair at least one decision"
    assert fills["n_total_fills"] == 1

    captured_prompts: list[str] = []

    def _fake(response_model, messages, **_kw):
        # Capture the user prompt so we can assert on its shape.
        captured_prompts.append(messages[-1]["content"])
        return response_model(
            overall_grade="B",
            headline="Test headline.",
            what_worked=["ok"], what_didnt=[],
            notable_decisions=[],
        )

    import agentic_investor.llm.client as llm_client
    monkeypatch.setattr(llm_client, "structured_complete", _fake)

    verdict = mod._call_judge(
        "B", day, decisions, drift_skips, fills,
        trace[0][1], trace[-1][1], "gpt-4o",
    )
    assert verdict is not None and verdict.overall_grade == "B"
    rendered = mod._render_arm("B", verdict, decisions, fills,
                                trace[0][1], trace[-1][1])
    assert "grade: **B**" in rendered
    # Prompt actually carried the compressed decision line.
    assert captured_prompts
    assert "long NVDA" in captured_prompts[0]


def test_judge_call_returns_none_on_exception(monkeypatch):
    import agentic_investor.llm.client as llm_client

    def _boom(*a, **kw):
        raise RuntimeError("rate limit")

    monkeypatch.setattr(llm_client, "structured_complete", _boom)
    v = mod._call_judge(
        "B", "2026-10-19",
        [{"ts": "t", "rec_id": "r", "confidence": 0.5,
          "rationale": "r", "delta_60m_pct": None}],
        [], {"n_total_fills": 0, "per_ticker": {}},
        100.0, 100.0, "gpt-4o",
    )
    assert v is None
