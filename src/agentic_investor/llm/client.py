"""Provider-agnostic LLM access with per-run call + cost tracking.

Wraps LiteLLM (many providers behind one call) with instructor (schema-guided,
validated, auto-retried structured output), a tenacity retry-on-transient loop
for provider-side 503 / 429 / timeouts, and a lightweight per-command usage
tracker (calls, tokens, estimated cost) so every CLI command can print an LLM
usage summary.
"""

import copy
import logging
import os
import threading
from dataclasses import dataclass, field

import instructor
import litellm
from dotenv import load_dotenv
from instructor.core import InstructorRetryException
from pydantic import BaseModel, ValidationError

# LiteLLM logs every completion call at INFO twice ("LiteLLM completion()..."
# once from litellm.utils, once from Wrapper: Completed Call). Fills the Fly
# log buffer and drowns real events. Quiet it unless the user opted in via
# LITELLM_LOG.
if os.getenv("LITELLM_LOG") is None:
    for _name in ("LiteLLM", "LiteLLM Proxy", "litellm"):
        logging.getLogger(_name).setLevel(logging.WARNING)
from tenacity import (  # noqa: E402
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

from agentic_investor.config import get_settings

# Let LiteLLM pick up provider keys (OPENAI_API_KEY, GEMINI_API_KEY, ...) from .env.
load_dotenv()

_client = instructor.from_litellm(litellm.completion)

# Provider-side transient errors worth backing off on. Bad-schema or auth
# errors fall through immediately.
_TRANSIENT = (
    litellm.exceptions.ServiceUnavailableError,
    litellm.exceptions.RateLimitError,
    litellm.exceptions.APIConnectionError,
    litellm.exceptions.Timeout,
    litellm.exceptions.InternalServerError,
)


def _is_transient(exc: BaseException) -> bool:
    # instructor wraps the underlying provider error in InstructorRetryException,
    # so isinstance on the top-level exception misses it. Walk the cause chain.
    current: BaseException | None = exc
    while current is not None:
        if isinstance(current, _TRANSIENT):
            return True
        current = current.__cause__ or current.__context__
    return False


# Cost tracking: per-run counter of LLM calls, tokens, and estimated $ cost.
# Prices are (input, output) per 1M tokens in USD, approximate as of 2026-08.
# Verify against the provider's live pricing when it matters.
_PRICES: dict[str, tuple[float, float]] = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1-nano": (0.10, 0.40),
    "gpt-5.6-luna": (0.20, 1.20),
    "gpt-5.6-terra": (2.00, 12.00),
    "gpt-5.6-sol": (4.00, 20.00),
    "gemini/gemini-flash-latest": (0.30, 2.50),
    "gemini/gemini-flash-lite-latest": (0.075, 0.30),
    "gemini/gemini-2.5-flash": (0.30, 2.50),
    "anthropic/claude-haiku-4-5": (1.00, 5.00),
    "anthropic/claude-sonnet-4-5": (3.00, 15.00),
    "anthropic/claude-sonnet-4-6": (3.00, 15.00),
    "anthropic/claude-opus-4-7": (15.00, 75.00),
}


def _estimate_cost(
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
    *,
    cached_tokens: int = 0,
    cache_creation_tokens: int = 0,
) -> float:
    """Estimate USD cost per LiteLLM's usage dict.

    Anthropic and OpenAI price cached input differently:
      - OpenAI: cache_read = 50% of base input rate; cache_creation not
        separately billed (build-side cost is folded into standard input).
      - Anthropic: cache_read = 10% of base; cache_creation = 125% of base.

    LiteLLM's `prompt_tokens` includes both cache_read and cache_creation
    on Anthropic responses, so we split them apart before scaling.
    """
    prices = _PRICES.get(model)
    if prices is None:
        for name, p in _PRICES.items():
            if name in model or model in name:
                prices = p
                break
    if prices is None:
        return 0.0
    in_rate, out_rate = prices
    is_anthropic = "anthropic" in model or "claude" in model
    uncached = max(0, prompt_tokens - cached_tokens - cache_creation_tokens)
    if is_anthropic:
        cache_read_rate = in_rate * 0.10
        cache_write_rate = in_rate * 1.25
    else:
        cache_read_rate = in_rate * 0.50
        cache_write_rate = in_rate  # OpenAI: no extra creation surcharge
    input_cost = (
        uncached * in_rate
        + cached_tokens * cache_read_rate
        + cache_creation_tokens * cache_write_rate
    ) / 1_000_000
    output_cost = completion_tokens * out_rate / 1_000_000
    return input_cost + output_cost


@dataclass
class _CallStats:
    n_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    cache_creation_tokens: int = 0
    estimated_cost_usd: float = 0.0
    by_model: dict[str, dict] = field(default_factory=dict)


_stats = _CallStats()
_stats_lock = threading.Lock()

# Per-call ring buffer for downstream session logging. `_track_usage`
# appends one dict per successful LiteLLM call; the paper-loop drains
# this after each allocate/regen so the dashboard can show live
# cache-hit-rate + spend without depending on end-of-run summaries.
# Capped so a long-running arm with a broken drainer doesn't leak.
_RECENT_CALLS_CAP = 500
_recent_calls: list[dict] = []


def reset_call_stats() -> None:
    """Zero out the LLM usage counters (call at the start of each CLI command)."""
    global _stats
    with _stats_lock:
        _stats = _CallStats()
        _recent_calls.clear()


def get_call_stats() -> _CallStats:
    """Return a snapshot of the current LLM usage counters."""
    with _stats_lock:
        return _CallStats(
            n_calls=_stats.n_calls,
            prompt_tokens=_stats.prompt_tokens,
            completion_tokens=_stats.completion_tokens,
            cached_tokens=_stats.cached_tokens,
            cache_creation_tokens=_stats.cache_creation_tokens,
            estimated_cost_usd=_stats.estimated_cost_usd,
            by_model={k: dict(v) for k, v in _stats.by_model.items()},
        )


def format_call_stats(stats: _CallStats | None = None) -> str:
    """Human-readable one-block summary for CLI display."""
    s = stats if stats is not None else get_call_stats()
    if s.n_calls == 0:
        return "  LLM usage: 0 calls (no LLM hit this run)"
    cache_hint = ""
    if s.prompt_tokens > 0 and s.cached_tokens > 0:
        pct = s.cached_tokens / s.prompt_tokens * 100
        cache_hint = f" ({s.cached_tokens:,} cached, {pct:.0f}% hit)"
    lines = [
        f"  LLM usage: {s.n_calls} calls, "
        f"{s.prompt_tokens:,} input{cache_hint} + {s.completion_tokens:,} output "
        f"tokens, ~${s.estimated_cost_usd:.4f} estimated"
    ]
    for model, m in s.by_model.items():
        cached = m.get("cached", 0)
        c_hint = f" ({cached:,} cached)" if cached else ""
        lines.append(
            f"    - {model}: {m['calls']} calls, "
            f"{m['prompt']:,}{c_hint}/{m['completion']:,} tokens, ~${m['cost']:.4f}"
        )
    return "\n".join(lines)


def _extract_cached_tokens(usage: dict) -> int:
    """Pull cached-input-tokens (READ from cache) from usage payload."""
    details = usage.get("prompt_tokens_details") or {}
    if hasattr(details, "model_dump"):
        details = details.model_dump()
    elif hasattr(details, "__dict__"):
        details = {**getattr(details, "__dict__", {})}
    cached = int(details.get("cached_tokens", 0) or 0)
    # Anthropic: usage.cache_read_input_tokens (LiteLLM passes through)
    cached += int(usage.get("cache_read_input_tokens", 0) or 0)
    return cached


def _extract_cache_creation_tokens(usage: dict) -> int:
    """Pull cache-creation input tokens (WRITTEN to cache this call).

    Anthropic bills these at 1.25x the standard input rate but only on
    the write; subsequent reads are 0.1x. Tracking creation vs read lets
    us tell the difference between "cache is warming up" (high creation,
    low read) and "cache is working" (low creation, high read).
    """
    return int(usage.get("cache_creation_input_tokens", 0) or 0)


def _track_usage(kwargs, completion_response, start_time, end_time) -> None:
    """LiteLLM success callback: pull token counts + estimate cost, accumulate."""
    try:
        usage = getattr(completion_response, "usage", None) or {}
        if hasattr(usage, "model_dump"):
            usage = usage.model_dump()
        elif hasattr(usage, "__dict__"):
            usage = {**getattr(usage, "__dict__", {})}
        prompt = int(usage.get("prompt_tokens", 0) or 0)
        completion = int(usage.get("completion_tokens", 0) or 0)
        cached = _extract_cached_tokens(usage)
        creation = _extract_cache_creation_tokens(usage)
        model = kwargs.get("model", "unknown")
        cost = _estimate_cost(
            model, prompt, completion,
            cached_tokens=cached, cache_creation_tokens=creation,
        )
        with _stats_lock:
            _stats.n_calls += 1
            _stats.prompt_tokens += prompt
            _stats.completion_tokens += completion
            _stats.cached_tokens += cached
            _stats.cache_creation_tokens += creation
            _stats.estimated_cost_usd += cost
            m = _stats.by_model.setdefault(
                model,
                {"calls": 0, "prompt": 0, "completion": 0, "cached": 0, "cost": 0.0},
            )
            m["calls"] += 1
            m["prompt"] += prompt
            m["completion"] += completion
            m["cached"] += cached
            m["cost"] += cost
            # Ring-buffer append for downstream draining. Trim opportunistically
            # so an arm that never calls pop_recent_calls (unit test, throwaway
            # script) doesn't accumulate forever.
            _recent_calls.append({
                "model": model,
                "prompt_tokens": prompt,
                "completion_tokens": completion,
                "cached_tokens": cached,
                "cache_creation_tokens": creation,
                "cache_hit_ratio": (cached / prompt) if prompt > 0 else 0.0,
                "estimated_cost_usd": round(cost, 6),
            })
            if len(_recent_calls) > _RECENT_CALLS_CAP:
                # Drop the oldest half in one splice. Better than
                # popping one at a time from the head - Python lists
                # are O(n) on left-pop.
                del _recent_calls[:len(_recent_calls) - _RECENT_CALLS_CAP // 2]
    except Exception:  # noqa: BLE001 - never let telemetry break a real call
        pass


def pop_recent_calls() -> list[dict]:
    """Return every LLM call since the last drain and clear the buffer.

    Called by the paper-loop after each allocate/regen so a dashboard
    consumer can see cache-hit-rate per call rather than aggregated over
    a whole session. Safe to call from any thread; returns [] when no
    calls were recorded.
    """
    with _stats_lock:
        out = list(_recent_calls)
        _recent_calls.clear()
        return out


# Register the tracker with LiteLLM. Extend rather than replace so we don't
# clobber any other callbacks a caller might have set.
if _track_usage not in (litellm.success_callback or []):
    litellm.success_callback = [*(litellm.success_callback or []), _track_usage]


def _maybe_enable_langfuse() -> None:
    """Wire LiteLLM's built-in Langfuse callback if credentials are set.

    Langfuse traces every LLM call (prompts, completions, tokens, cost) into
    a UI you can browse to debug allocator decisions. Opt-in via env vars so
    a fresh clone with no keys still works.
    """
    import os

    if not os.getenv("LANGFUSE_PUBLIC_KEY") or not os.getenv("LANGFUSE_SECRET_KEY"):
        return
    for hook in ("success_callback", "failure_callback"):
        current = list(getattr(litellm, hook, None) or [])
        if "langfuse" not in current:
            setattr(litellm, hook, [*current, "langfuse"])


_maybe_enable_langfuse()


@retry(
    reraise=True,
    stop=stop_after_attempt(5),
    wait=wait_exponential(multiplier=2, min=3, max=30),
    retry=retry_if_exception(_is_transient),
)
def structured_complete[T: BaseModel](
    response_model: type[T],
    messages: list[dict],
    *,
    model: str | None = None,
    temperature: float | None = None,
    max_retries: int = 7,
    timeout: float = 120.0,
    max_tokens: int | None = None,
) -> T:
    """Call the LLM and return a validated instance of response_model.

    Two retry loops layered here:
    - instructor's max_retries re-prompts the LLM when the reply fails schema
      validation. Was 3 originally, bumped to 5 after the 2026-09-18 A/B
      revealed a recurring 'cash as position' hallucination pattern. Bumped
      again to 7 after 2026-10-13's cluster of weights-sum validator
      failures where the LLM was clearly converging on the right answer
      across retries (155 -> 155 -> 120 -> 80 on one tick) but ran out
      of attempts before landing in the repair band.
    - the outer tenacity decorator retries on provider transient errors
      (503, 429, connection blips) with exponential backoff, walking the
      exception chain because instructor wraps provider errors.
    Every successful call is logged into the module-level usage tracker via
    litellm's success_callback so CLI commands can print a per-run summary.

    `timeout` bounds each individual completion call so a stuck provider
    response can't freeze the whole loop while tenacity waits for it.
    One gotcha: instructor's inner retry (v2/core/retry.py:155-158) ALSO
    reads this kwarg and ORs stop_after_delay(timeout) into its stop
    condition, so `timeout` doubles as the total-retry-time wall clock.
    Previously 30s meant max_retries=7 silently capped at ~5 attempts
    against a 50k-char prompt at ~6s/attempt. 120s gives the 7-attempt
    budget real room while still unblocking a truly stuck call.
    """
    s = get_settings()
    # LiteLLM's OpenAI adapter strips Anthropic-only cache_control markers
    # from the messages list in place. Deep-copy so the caller's messages
    # survive intact for a subsequent call to a different provider (e.g.
    # the ensemble path where the same list is sent to gpt-4o-mini then
    # anthropic/claude-haiku-4-5 in the same tick).
    messages = copy.deepcopy(messages)
    effective_model = model or s.llm_model

    # Deterministic-replay hook (task #151): if AGENTIC_REPLAY_FROM is
    # set, try to serve a cached response for this exact prompt hash.
    # `try_replay` raises ReplayMiss in strict mode (the default) so
    # a drift caught here is loud rather than silent.
    served_from_replay = False
    from agentic_investor.orchestrator.recorder import (
        is_recording,
        record_call,
        try_replay,
    )
    try:
        replay_hit, replay_obj = try_replay(
            effective_model, response_model.__name__, messages, response_model,
        )
    except Exception:  # pragma: no cover - defensive: never let replay
                       # infrastructure block a live call
        replay_hit, replay_obj = (False, None)
    if replay_hit:
        served_from_replay = True
        # Still record it if AGENTIC_RECORD_TO is set - lets a chained
        # replay-of-replay accumulate history across passes.
        if is_recording():
            record_call(
                effective_model, response_model.__name__, messages,
                replay_obj, served_from_replay=True,
            )
        return replay_obj

    create_kwargs: dict = {
        "model": effective_model,
        "messages": messages,
        "response_model": response_model,
        "temperature": s.llm_temperature if temperature is None else temperature,
        "max_retries": max_retries,
        "timeout": timeout,
    }
    if max_tokens is not None:
        create_kwargs["max_tokens"] = max_tokens
    try:
        result = _client.chat.completions.create(**create_kwargs)
    except InstructorRetryException as exc:
        _log_instructor_failure(exc, response_model, messages)
        raise

    if is_recording():
        record_call(
            effective_model, response_model.__name__, messages,
            result, served_from_replay=served_from_replay,
        )
    return result


def _log_instructor_failure(
    exc: InstructorRetryException,
    response_model: type[BaseModel],
    messages: list[dict],
) -> None:
    """Dump every failed attempt with field-level validation errors and the
    LLM's raw output so we can see WHICH field the model keeps mangling.
    Instructor's default message truncates at "1 validation error for X",
    which is useless for diagnosis.
    """
    log = logging.getLogger(__name__)
    total_msg_chars = sum(len(str(m.get("content", ""))) for m in messages)
    log.error(
        "instructor_failed: model=%s attempts=%d messages=%d prompt_chars=%d",
        response_model.__name__,
        len(exc.failed_attempts or []),
        len(messages),
        total_msg_chars,
    )
    for att in exc.failed_attempts or []:
        cause = att.exception
        if isinstance(cause, ValidationError):
            for err in cause.errors():
                loc = ".".join(str(p) for p in err.get("loc", ()))
                log.error(
                    "  attempt=%d field=%s type=%s msg=%s input=%r",
                    att.attempt_number,
                    loc,
                    err.get("type", "?"),
                    err.get("msg", "?"),
                    _truncate(err.get("input"), 200),
                )
        else:
            log.error(
                "  attempt=%d non_validation_error=%s: %s",
                att.attempt_number,
                type(cause).__name__,
                _truncate(str(cause), 500),
            )
        try:
            content = att.completion.choices[0].message.content
        except (AttributeError, IndexError, TypeError):
            content = None
        if content:
            log.error(
                "  attempt=%d raw_completion=%s",
                att.attempt_number,
                _truncate(content, 800),
            )


def _truncate(v, n: int) -> str:
    s = repr(v) if not isinstance(v, str) else v
    return s if len(s) <= n else s[:n] + f"...<+{len(s) - n} chars>"
