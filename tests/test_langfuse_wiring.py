"""Langfuse opt-in wiring (features-v1 #10).

Covers the two behaviors `_maybe_enable_langfuse` promises in its
docstring:
  1. When both LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY are set,
     the string "langfuse" is added to both success_callback and
     failure_callback on the litellm module.
  2. When either key is missing, no mutation happens, so a fresh
     clone that has no Langfuse keys stays untouched.

Guards against the real bug this project hit on 2026-10-19: a live
trace probe revealed litellm 1.96.2's built-in integration crashes
against langfuse>=3.0 (`langfuse.version.__version__` -> AttributeError).
A separate assertion in test_version_pin walls the dependency drift
in by failing CI if the installed Langfuse SDK goes >= 3.0.
"""

from __future__ import annotations

import importlib

import pytest


@pytest.fixture
def _fresh_litellm(monkeypatch):
    """Reset litellm's callbacks around each test so we don't leak."""
    import litellm
    monkeypatch.setattr(litellm, "success_callback", [], raising=False)
    monkeypatch.setattr(litellm, "failure_callback", [], raising=False)
    yield litellm


def test_wiring_fires_when_both_keys_present(monkeypatch, _fresh_litellm):
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk_test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk_test")
    # Re-import so _maybe_enable_langfuse runs under the fresh env.
    from agentic_investor.llm import client as llm_client
    llm_client._maybe_enable_langfuse()
    assert "langfuse" in _fresh_litellm.success_callback
    assert "langfuse" in _fresh_litellm.failure_callback


def test_wiring_skipped_when_public_missing(monkeypatch, _fresh_litellm):
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk_test")
    from agentic_investor.llm import client as llm_client
    llm_client._maybe_enable_langfuse()
    assert "langfuse" not in _fresh_litellm.success_callback
    assert "langfuse" not in _fresh_litellm.failure_callback


def test_wiring_skipped_when_secret_missing(monkeypatch, _fresh_litellm):
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk_test")
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    from agentic_investor.llm import client as llm_client
    llm_client._maybe_enable_langfuse()
    assert "langfuse" not in _fresh_litellm.success_callback


def test_wiring_idempotent(monkeypatch, _fresh_litellm):
    """Calling the opt-in twice must not stack duplicate 'langfuse'
    strings on the callback list - that would ship every trace to
    the backend twice."""
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk_test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk_test")
    from agentic_investor.llm import client as llm_client
    llm_client._maybe_enable_langfuse()
    llm_client._maybe_enable_langfuse()
    assert _fresh_litellm.success_callback.count("langfuse") == 1
    assert _fresh_litellm.failure_callback.count("langfuse") == 1


def test_installed_langfuse_sdk_is_v2():
    """Regression guard. litellm 1.96.2's langfuse integration reads
    `langfuse.version.__version__`, which the SDK moved under
    `langfuse._version` in 3.0+. If someone bumps the lower bound in
    pyproject past 3.0 without also updating litellm, every LLM call
    with the Langfuse keys set would crash at trace-emit time. This
    test fails loudly so the mismatch gets caught in CI, not Monday
    at market open.
    """
    langfuse = importlib.import_module("langfuse")
    ver = getattr(langfuse, "_version", None) or getattr(langfuse, "version", None)
    assert ver is not None, "langfuse SDK has neither _version nor version"
    assert hasattr(ver, "__version__"), "langfuse version module missing __version__"
    major = int(ver.__version__.split(".", 1)[0])
    assert major < 3, (
        f"langfuse SDK is {ver.__version__}; litellm 1.96.x only "
        "supports langfuse<3.0 (see pyproject.toml comment)."
    )
