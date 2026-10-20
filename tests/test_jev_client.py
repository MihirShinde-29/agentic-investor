"""Tests for the Jev wrapper.

Two axes: (a) flag off vs on, (b) Jev call succeeds vs fails.
Both public functions must always return a valid result — never raise —
and must fall back to the deterministic path whenever Jev isn't
available (flag off, SDK unimportable, TYPESAFE_API_KEY unset,
client init raises, or API call raises).
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from agentic_investor.llm import jev_client
from agentic_investor.llm.jev_client import (
    VERDICT_LABELS,
    MaterialityResult,
    VerdictResult,
    _deterministic_materiality,
    _deterministic_verdict,
    materiality_check,
    verdict_for_trade,
)


@pytest.fixture(autouse=True)
def _isolated_jev_cache(tmp_path, monkeypatch):
    """Redirect both Jev disk caches to a per-test tmp dir so one test's
    cached decision can't short-circuit another's client. Without this
    the serial-execution and prob-ordering tests silently hit entries
    from prior runs instead of exercising the real client."""
    monkeypatch.setattr(jev_client, "_JEV_CACHE_DIR", tmp_path / "jev")
    monkeypatch.setattr(jev_client, "_JEV_MM_CACHE_DIR", tmp_path / "jev" / "mm")


@pytest.fixture(autouse=True)
def _reset_client(monkeypatch):
    # Existing per-headline tests use call-order-dependent fake clients
    # (self.i += 1). Pin the pool to 1 so their assumptions hold.
    # Parallel-path tests below override this explicitly.
    monkeypatch.setenv("AGENTIC_JEV_MATERIALITY_MAX_WORKERS", "1")
    jev_client._reset_client_for_tests()
    yield
    jev_client._reset_client_for_tests()


# --- deterministic verdict ------------------------------------------------

def test_deterministic_too_early_when_recent():
    r = _deterministic_verdict(
        {"side": "buy", "age_min": 10}, [{"minutes": 10, "pnl_pct": 0.3}],
    )
    assert r.label == "TOO_EARLY"
    assert r.from_jev is False


def test_deterministic_working_when_buy_up_after_60m():
    r = _deterministic_verdict(
        {"side": "buy", "age_min": 65},
        [{"minutes": 30, "pnl_pct": 0.4}, {"minutes": 60, "pnl_pct": 1.2}],
    )
    assert r.label == "WORKING"


def test_deterministic_wrong_when_buy_down_after_60m():
    r = _deterministic_verdict(
        {"side": "buy", "age_min": 65},
        [{"minutes": 60, "pnl_pct": -0.9}],
    )
    assert r.label == "WRONG"


def test_deterministic_unclear_when_chop():
    r = _deterministic_verdict(
        {"side": "buy", "age_min": 65},
        [{"minutes": 60, "pnl_pct": 0.2}],
    )
    assert r.label == "UNCLEAR"


def test_deterministic_sell_inverts_sign():
    """A SELL that's followed by a price DROP is WORKING (we exited
    into a fall). A SELL followed by a rally is WRONG (sold too early).
    """
    working = _deterministic_verdict(
        {"side": "sell", "age_min": 65},
        [{"minutes": 60, "pnl_pct": -0.9}],
    )
    assert working.label == "WORKING"
    wrong = _deterministic_verdict(
        {"side": "sell", "age_min": 65},
        [{"minutes": 60, "pnl_pct": 1.3}],
    )
    assert wrong.label == "WRONG"


def test_deterministic_reversal_after_60m():
    """Trajectory goes green then turns red by the 60m point. The
    60m sample is what dominates - matches how humans judge.
    """
    r = _deterministic_verdict(
        {"side": "buy", "age_min": 70},
        [{"minutes": 15, "pnl_pct": 1.5}, {"minutes": 60, "pnl_pct": -0.7}],
    )
    assert r.label == "WRONG"


def test_deterministic_empty_trajectory_is_unclear():
    r = _deterministic_verdict({"side": "buy", "age_min": 65}, [])
    assert r.label == "UNCLEAR"


# --- flag-gated dispatch --------------------------------------------------

def test_verdict_uses_deterministic_when_flag_off(monkeypatch):
    monkeypatch.setenv("AGENTIC_JEV_VERDICT_ENABLED", "0")
    r = verdict_for_trade(
        {"side": "buy", "age_min": 65},
        [{"minutes": 60, "pnl_pct": 1.0}],
    )
    assert r.from_jev is False
    assert r.label == "WORKING"


def test_materiality_uses_deterministic_when_flag_off(monkeypatch):
    monkeypatch.setenv("AGENTIC_JEV_MATERIALITY_ENABLED", "0")
    r = materiality_check(["NVDA beats earnings"], {"NVDA"})
    assert r.from_jev is False
    assert r.material is True


def test_materiality_deterministic_no_match():
    r = _deterministic_materiality(["Weather update"], {"AAPL"})
    assert r.material is False


# --- Jev happy path (mocked SDK) ------------------------------------------

class _FakeAnswer:
    def __init__(self, choice=None, noul=None, probability=0.9):
        self.choice = choice
        self.noul = noul
        self.probability = probability


class _LenientAnswers:
    """Dict-like whose __getitem__ returns the sole stored answer under
    any key. The two-stage materiality path asks under "market_moving"
    first and "material" on fallback; letting tests specify either key
    (or just one) keeps fakes simple without each one listing both."""
    def __init__(self, inner: dict):
        self._inner = inner
    def __getitem__(self, key):
        if key in self._inner:
            return self._inner[key]
        if self._inner:
            return next(iter(self._inner.values()))
        raise KeyError(key)
    def __contains__(self, key) -> bool:
        return bool(self._inner)


class _FakeResponse:
    def __init__(self, answers: dict):
        self.answers = _LenientAnswers(answers)


class _FakeClient:
    def __init__(self, answers: dict):
        self._answers = answers
        self.calls: list[tuple[str, dict]] = []

    def system_one(self, *, state: str, questions: dict) -> _FakeResponse:
        self.calls.append((state, questions))
        return _FakeResponse(self._answers)


def test_verdict_uses_jev_when_flag_on_and_client_returns(monkeypatch):
    monkeypatch.setenv("AGENTIC_JEV_VERDICT_ENABLED", "1")
    monkeypatch.setenv("TYPESAFE_API_KEY", "fake-key")
    monkeypatch.setattr(
        jev_client, "_get_client",
        lambda: _FakeClient({"verdict": _FakeAnswer(choice="WORKING",
                                                      probability=0.83)}),
    )
    r = verdict_for_trade(
        {"side": "buy", "age_min": 65},
        [{"minutes": 60, "pnl_pct": 0.2}],  # deterministic would say UNCLEAR
    )
    assert r.from_jev is True
    assert r.label == "WORKING"
    assert 0.82 < r.confidence < 0.84


def test_verdict_unknown_label_falls_back(monkeypatch):
    """A Jev response with an out-of-vocabulary label must not
    corrupt the downstream prompt block."""
    monkeypatch.setenv("AGENTIC_JEV_VERDICT_ENABLED", "1")
    monkeypatch.setenv("TYPESAFE_API_KEY", "fake-key")
    monkeypatch.setattr(
        jev_client, "_get_client",
        lambda: _FakeClient({"verdict": _FakeAnswer(choice="WEIRD_LABEL")}),
    )
    r = verdict_for_trade(
        {"side": "buy", "age_min": 65},
        [{"minutes": 60, "pnl_pct": 1.0}],
    )
    assert r.from_jev is False
    assert r.label in VERDICT_LABELS


def test_verdict_jev_exception_falls_back(monkeypatch):
    class _BoomClient:
        def system_one(self, **_kw):
            raise RuntimeError("simulated jev outage")
    monkeypatch.setenv("AGENTIC_JEV_VERDICT_ENABLED", "1")
    monkeypatch.setenv("TYPESAFE_API_KEY", "fake-key")
    monkeypatch.setattr(jev_client, "_get_client", lambda: _BoomClient())
    r = verdict_for_trade(
        {"side": "buy", "age_min": 65},
        [{"minutes": 60, "pnl_pct": 1.0}],
    )
    assert r.from_jev is False
    assert r.label == "WORKING"


def test_materiality_uses_jev_per_headline_when_flag_on(monkeypatch, tmp_path):
    """Per-headline mode: every headline gets its own Jev call. High
    probability + portfolio ticker named in the headline -> batch
    material=True with confidence = the max prob across the batch.
    Headline without any held ticker named stays not-material per
    arm even at high market-moving prob - sector-contagion gets
    caught by the per-arm fallback the two-stage path doesn't
    cover.
    """
    monkeypatch.setenv("AGENTIC_JEV_MATERIALITY_ENABLED", "1")
    monkeypatch.setenv("TYPESAFE_API_KEY", "fake-key")
    monkeypatch.setattr(jev_client, "_JEV_CACHE_DIR", tmp_path)
    monkeypatch.setattr(jev_client, "_JEV_MM_CACHE_DIR", tmp_path / "mm")

    call_count = {"n": 0}
    probs = [0.85, 0.30]  # first headline material, second not

    class _StatefulClient:
        def system_one(self, *, state, questions):
            i = call_count["n"]
            call_count["n"] += 1
            noul = probs[i] if i < len(probs) else 0.5
            return _FakeResponse({"material": _FakeAnswer(noul=noul)})

    monkeypatch.setattr(jev_client, "_get_client", lambda: _StatefulClient())
    r = materiality_check(
        ["AAPL beats on iPhone demand", "SPY reaches new high"],
        {"AAPL", "MSFT"},
    )
    assert r.from_jev is True
    assert r.material is True             # H1: 0.85 + AAPL mentioned
    assert call_count["n"] == 2           # one call per headline
    assert 0.84 < r.confidence < 0.86     # max prob when material
    # per-headline breakdown carries the audit trail
    assert len(r.per_headline) == 2
    assert r.per_headline[0][1] == 0.85
    assert r.per_headline[0][2] is True
    assert r.per_headline[1][1] == 0.30
    assert r.per_headline[1][2] is False


def test_materiality_per_headline_any_one_material_flips_batch(monkeypatch):
    """The core motivation for per-headline mode: 1 good signal
    hiding in a batch of noise MUST flip the batch to material.
    Pre-fix batch mode would return False on such a batch.
    """
    monkeypatch.setenv("AGENTIC_JEV_MATERIALITY_ENABLED", "1")
    monkeypatch.setenv("TYPESAFE_API_KEY", "fake-key")

    probs = [0.05, 0.10, 0.15, 0.92, 0.08]  # single material headline

    class _StatefulClient:
        def __init__(self):
            self.i = 0
        def system_one(self, *, state, questions):
            noul = probs[self.i]
            self.i += 1
            return _FakeResponse({"material": _FakeAnswer(noul=noul)})

    monkeypatch.setattr(jev_client, "_get_client", lambda: _StatefulClient())
    # Headline 4 names NVDA so the market-moving prob of 0.92 flips
    # the arm; other headlines are generic noise, so even their mm
    # probs can't surface material under the new two-stage path.
    r = materiality_check(
        ["a"*20, "b"*20, "c"*20, "NVDA guidance raised", "e"*20], {"NVDA"},
    )
    assert r.material is True
    assert r.confidence == 0.92


def test_materiality_contagion_reserve_flips_without_ticker_mention(monkeypatch):
    """Stage 2b: a market-moving headline that doesn't name any held
    ticker still gets a chance via the per-arm Jev call so sector
    / correlation contagion can flip it material. Specifically covers
    the arm-B regression we hit after the first two-stage refactor cut
    this out."""
    monkeypatch.setenv("AGENTIC_JEV_MATERIALITY_ENABLED", "1")
    monkeypatch.setenv("TYPESAFE_API_KEY", "fake-key")

    # Stateful client: first call for each headline (stage 1 under the
    # "market_moving" question key) returns 0.80 -> market-moving.
    # Second call (stage 2b per-arm) returns 0.90, True -> material to
    # this portfolio despite no ticker mention in the headline.
    stage_calls = {"n": 0}

    class _TwoStageClient:
        def system_one(self, *, state, questions):
            stage_calls["n"] += 1
            # Alternate: odd = stage-1 answer, even = stage-2b answer
            noul = 0.80 if stage_calls["n"] % 2 == 1 else 0.90
            return _FakeResponse({"material": _FakeAnswer(noul=noul)})

    monkeypatch.setattr(jev_client, "_get_client", lambda: _TwoStageClient())
    # Portfolio holds MSFT; headline is about CRM. Direct ticker-mention
    # path would mark not-material. Contagion reserve lets the LLM say
    # "software sector read-through" and flip it.
    r = materiality_check(
        ["CRM slides on Braze acquisition concerns"], {"MSFT"},
    )
    assert r.material is True
    assert stage_calls["n"] == 2  # stage 1 + stage 2b both fired
    # The per_headline rollup carries the stage-2b probability (not the
    # stage-1 one) because stage-2b's answer is the authoritative
    # per-arm verdict.
    assert r.per_headline[0][1] == 0.90


def test_materiality_low_prob_all_returns_false(monkeypatch):
    """Every headline low-prob -> batch False. Confidence reports
    the distance-from-ambiguity of the max prob (so we know how
    confidently non-material it was)."""
    monkeypatch.setenv("AGENTIC_JEV_MATERIALITY_ENABLED", "1")
    monkeypatch.setenv("TYPESAFE_API_KEY", "fake-key")

    probs = [0.02, 0.08, 0.12]

    class _StatefulClient:
        def __init__(self):
            self.i = 0
        def system_one(self, *, state, questions):
            noul = probs[self.i]
            self.i += 1
            return _FakeResponse({"material": _FakeAnswer(noul=noul)})

    monkeypatch.setattr(jev_client, "_get_client", lambda: _StatefulClient())
    r = materiality_check(["bakery", "weather", "local"], {"AAPL"})
    assert r.from_jev is True
    assert r.material is False
    # max prob = 0.12, distance from 0.5 = 0.38, *2 = 0.76
    assert 0.75 < r.confidence < 0.77


def test_materiality_per_headline_fallback_on_single_call_error(
    monkeypatch, tmp_path,
):
    """If every Jev stage for a specific headline errors, that
    headline falls through to the deterministic ticker-mention path.
    Other headlines still get their Jev decision. Batch shouldn't
    abort entirely."""
    monkeypatch.setenv("AGENTIC_JEV_MATERIALITY_ENABLED", "1")
    monkeypatch.setenv("TYPESAFE_API_KEY", "fake-key")
    monkeypatch.setattr(jev_client, "_JEV_CACHE_DIR", tmp_path)
    monkeypatch.setattr(jev_client, "_JEV_MM_CACHE_DIR", tmp_path / "mm")

    class _FlakeyClient:
        """First call succeeds (H1 stage-1), all later calls raise -
        so H2's stage-1 AND the stage-1-fallback per-arm call both
        error and we fall through to the deterministic path for H2."""
        def __init__(self): self.i = 0
        def system_one(self, *, state, questions):
            self.i += 1
            if self.i >= 2:
                raise RuntimeError("simulated Jev flake")
            return _FakeResponse({"material": _FakeAnswer(noul=0.30)})

    monkeypatch.setattr(jev_client, "_get_client", lambda: _FlakeyClient())
    r = materiality_check(
        ["headline A", "headline B mentions AAPL directly"], {"AAPL"},
    )
    # H1: stage-1 returned 0.30 -> short-circuits, not material.
    # H2: every stage raised -> deterministic -> AAPL mentioned -> material.
    assert r.material is True
    assert r.from_jev is True  # overall still counts as Jev path


def test_materiality_populates_jev_ms_timing(monkeypatch):
    """Per-headline mode records wall-clock so the postmortem can
    say "avg 200ms/call, max 800ms in the tail" instead of just
    reporting cost. Both fields must be populated on the happy path,
    and jev_ms_total must be at least jev_ms_max (invariant: sum
    over N calls >= max of those calls when N >= 1).
    """
    import time as _time
    monkeypatch.setenv("AGENTIC_JEV_MATERIALITY_ENABLED", "1")
    monkeypatch.setenv("TYPESAFE_API_KEY", "fake-key")

    class _SlowClient:
        """Each call sleeps briefly so perf_counter records a
        non-zero delta. A truly-instant mock would leave ms_max=0
        and hide a bug where we forgot to record.
        """
        def system_one(self, *, state, questions):
            _time.sleep(0.005)
            return _FakeResponse({"material": _FakeAnswer(noul=0.10)})

    monkeypatch.setattr(jev_client, "_get_client", lambda: _SlowClient())
    r = materiality_check(["h1", "h2", "h3"], {"AAPL"})
    assert r.from_jev is True
    assert r.jev_ms_max > 0.0, "max per-call ms should be populated"
    assert r.jev_ms_total >= r.jev_ms_max, (
        "sum-over-calls must be >= max-over-calls"
    )
    # 3 calls x ~5ms each = ~15ms total; upper bound generous so the
    # assertion survives a loaded CI runner.
    assert r.jev_ms_total < 5000.0


def test_materiality_ms_zero_on_deterministic_fallback(monkeypatch):
    """When the flag is off (deterministic path) we never call Jev
    so both timing fields must stay 0.0. A leaked non-zero here
    would confuse the postmortem's "avg gate ms" over an arm that
    doesn't run Jev at all.
    """
    monkeypatch.setenv("AGENTIC_JEV_MATERIALITY_ENABLED", "0")
    r = materiality_check(["h1"], {"AAPL"})
    assert r.from_jev is False
    assert r.jev_ms_total == 0.0
    assert r.jev_ms_max == 0.0


def test_materiality_empty_headlines_short_circuits(monkeypatch):
    """Never call Jev for an empty batch — the answer is always False.
    Preserves the free-tier request quota on quiet-market windows."""
    monkeypatch.setenv("AGENTIC_JEV_MATERIALITY_ENABLED", "1")
    monkeypatch.setenv("TYPESAFE_API_KEY", "fake-key")
    called = []
    class _WatchClient:
        def system_one(self, **_kw):
            called.append(1)
            return _FakeResponse({"material": _FakeAnswer(noul=True)})
    monkeypatch.setattr(jev_client, "_get_client", lambda: _WatchClient())
    r = materiality_check([], {"AAPL"})
    assert r.material is False
    assert called == []


def test_confidence_extractor_handles_scores_dict():
    """Older SDK responses returned `scores: dict` instead of a
    probability scalar. Extractor should pick the max score."""
    answer = SimpleNamespace(choice="WORKING", scores={
        "WORKING": 0.65, "WRONG": 0.20, "UNCLEAR": 0.10, "TOO_EARLY": 0.05,
    })
    assert 0.64 < jev_client._extract_confidence(answer) < 0.66


def test_confidence_extractor_returns_neutral_when_missing():
    answer = SimpleNamespace(choice="WORKING")
    assert jev_client._extract_confidence(answer) == 0.5


def test_get_client_returns_none_when_key_unset(monkeypatch):
    """Explicit auth guard — a missing key at process start should
    not lead to an SDK-side error surfaced at first call."""
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    jev_client._reset_client_for_tests()
    assert jev_client._get_client() is None


def test_return_types():
    r1 = _deterministic_verdict({"side": "buy", "age_min": 65}, [])
    assert isinstance(r1, VerdictResult)
    r2 = _deterministic_materiality([], set())
    assert isinstance(r2, MaterialityResult)


# --- parallel per-headline path ------------------------------------------

class _ContentKeyedClient:
    """Thread-safe fake keyed off headline text (via `state` string
    substring match), not call count. Lets parallel-path tests reason
    about results regardless of which thread finishes first.
    """
    def __init__(self, mapping: dict[str, float]):
        # substring -> noul probability
        self._mapping = mapping
        import threading as _th
        self._lock = _th.Lock()
        self.calls: list[str] = []

    def system_one(self, *, state: str, questions: dict) -> _FakeResponse:
        with self._lock:
            self.calls.append(state)
        for needle, noul in self._mapping.items():
            if needle in state:
                return _FakeResponse({"material": _FakeAnswer(noul=noul)})
        return _FakeResponse({"material": _FakeAnswer(noul=0.0)})


def test_materiality_parallel_pool_faster_than_serial(monkeypatch):
    """Wall-clock proof: N slow calls in a pool of 8 finish in ~one
    call's worth of time, not N. Uses a client that sleeps a fixed
    amount per call so the speedup is deterministic on CI."""
    import time as _time

    class _SlowClient:
        def system_one(self, *, state, questions):
            _time.sleep(0.05)  # 50ms per call
            return _FakeResponse({"material": _FakeAnswer(noul=0.10)})

    monkeypatch.setenv("AGENTIC_JEV_MATERIALITY_ENABLED", "1")
    monkeypatch.setenv("TYPESAFE_API_KEY", "fake-key")
    monkeypatch.setenv("AGENTIC_JEV_MATERIALITY_MAX_WORKERS", "8")
    monkeypatch.setattr(jev_client, "_get_client", lambda: _SlowClient())

    heads = [f"headline {i}" for i in range(8)]
    t0 = _time.perf_counter()
    r = materiality_check(heads, {"NVDA"})
    wall_ms = (_time.perf_counter() - t0) * 1000.0

    # Serial would be ~400ms (8 * 50ms). Parallel with 8 workers
    # should land under ~200ms even on a loaded CI runner.
    assert r.from_jev is True
    assert wall_ms < 250.0, f"parallel wall-clock {wall_ms:.0f}ms too high"
    # Timing invariant still holds: total >= max per-call.
    assert r.jev_ms_total >= r.jev_ms_max


def test_materiality_parallel_preserves_per_headline_order(monkeypatch):
    """per_headline output must be aligned to input headline order even
    though the pool completes calls out of order. Uses jittered sleeps
    so calls definitely finish in a different order than they started.
    """
    import random as _rand
    import time as _time
    _rand.seed(0)

    monkeypatch.setenv("AGENTIC_JEV_MATERIALITY_ENABLED", "1")
    monkeypatch.setenv("TYPESAFE_API_KEY", "fake-key")
    monkeypatch.setenv("AGENTIC_JEV_MATERIALITY_MAX_WORKERS", "8")

    # One headline names the held ticker so its 0.55 mm prob flips
    # the arm; others are noise with no exposure.
    mapping = {
        "APPLE": 0.11,
        "BANANA": 0.22,
        "CHERRY": 0.33,
        "DATE": 0.44,
        "ELDER XYZ update": 0.55,
    }

    class _JitteredClient(_ContentKeyedClient):
        def system_one(self, *, state, questions):
            _time.sleep(_rand.uniform(0.005, 0.030))
            return super().system_one(state=state, questions=questions)

    monkeypatch.setattr(
        jev_client, "_get_client",
        lambda: _JitteredClient(mapping),
    )

    heads = list(mapping.keys())
    r = materiality_check(heads, {"XYZ"})
    # ELDER's 0.55 flips the batch.
    assert r.material is True
    assert len(r.per_headline) == 5
    # Each per-headline entry's probability matches its input position.
    for i, needle in enumerate(heads):
        assert needle in r.per_headline[i][0]
        assert abs(r.per_headline[i][1] - mapping[needle]) < 1e-6


def test_materiality_parallel_partial_failure_falls_back_per_headline(
    monkeypatch,
):
    """One call raising in parallel must not abort the batch; that
    headline routes through ticker-mention while others keep their
    Jev decisions. Same contract the serial path already had."""
    monkeypatch.setenv("AGENTIC_JEV_MATERIALITY_ENABLED", "1")
    monkeypatch.setenv("TYPESAFE_API_KEY", "fake-key")
    monkeypatch.setenv("AGENTIC_JEV_MATERIALITY_MAX_WORKERS", "4")

    class _MixedClient:
        def system_one(self, *, state, questions):
            if "BOOM" in state:
                raise RuntimeError("simulated jev flake")
            return _FakeResponse({"material": _FakeAnswer(noul=0.10)})

    monkeypatch.setattr(jev_client, "_get_client", lambda: _MixedClient())
    heads = ["quiet 1", "BOOM mentions NVDA", "quiet 2"]
    r = materiality_check(heads, {"NVDA"})
    # BOOM headline raised -> mention path -> material=True
    assert r.material is True
    assert r.from_jev is True


def test_materiality_serial_when_max_workers_1(monkeypatch, tmp_path):
    """max_workers=1 must skip the thread pool entirely (no
    ThreadPoolExecutor overhead on quiet windows)."""
    monkeypatch.setenv("AGENTIC_JEV_MATERIALITY_ENABLED", "1")
    monkeypatch.setenv("TYPESAFE_API_KEY", "fake-key")
    monkeypatch.setenv("AGENTIC_JEV_MATERIALITY_MAX_WORKERS", "1")
    # Isolate the on-disk cache; otherwise a cached decision from a
    # prior test run can short-circuit the client and leave
    # thread_names empty.
    monkeypatch.setattr(jev_client, "_JEV_CACHE_DIR", tmp_path)
    monkeypatch.setattr(jev_client, "_JEV_MM_CACHE_DIR", tmp_path / "mm")

    class _CountingClient:
        def __init__(self):
            self.thread_names: list[str] = []
        def system_one(self, *, state, questions):
            import threading as _th
            self.thread_names.append(_th.current_thread().name)
            return _FakeResponse({"material": _FakeAnswer(noul=0.10)})

    cc = _CountingClient()
    monkeypatch.setattr(jev_client, "_get_client", lambda: cc)
    materiality_check(["a", "b", "c"], {"NVDA"})
    # All three calls happened on the same (main) thread.
    assert len(set(cc.thread_names)) == 1
    # And it wasn't a jev-mat worker.
    assert not any(n.startswith("jev-mat") for n in cc.thread_names)
