"""LangGraph orchestrator: fan out to agents, allocate (profile-driven), then validate.

Three nodes:
  gather_signals  fetches per-ticker MarketSnapshots in parallel, then runs
                  the technical + news agents from those snapshots (also
                  parallel). Snapshots are kept in state so non-LLM allocators
                  can use them without re-fetching. A failed agent for one
                  ticker is logged and skipped, not fatal.
  allocate        routes to the allocator chosen by StrategyProfile.allocator:
                  - "llm"          -> in-file allocator LLM call
                  - "equal_weight" / "inverse_vol" / ...  -> allocators.py
                  Guardrails (max_single, cash_floor) come from the profile
                  and are enforced by the Allocation model_validator +
                  post-hoc check_profile_rules.
  validate        checks profile guardrails and emits violations. Kept
                  separate so a conditional retry-back-to-allocate loop is a
                  one-line change later.
"""

import json
import logging
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

from langgraph.graph import END, START, StateGraph

from agentic_investor.agents.news import NewsSignal, analyze_news
from agentic_investor.agents.technical import TechnicalSignal, analyze_technical
from agentic_investor.llm.client import structured_complete
from agentic_investor.orchestrator.allocators import get_allocator
from agentic_investor.orchestrator.state import (
    Allocation,
    GraphState,
    OrchestratorRequest,
    Position,
    Recommendation,
    check_profile_rules,
    repair_allocation,
)
from agentic_investor.orchestrator.strategy import (
    StrategyProfile,
    get_preset,
    regime_adjusted_profile,
)
from agentic_investor.tools.market import MarketSnapshot, get_market_snapshot

logger = logging.getLogger(__name__)


class PromptTooLargeError(Exception):
    """Raised when the assembled allocator prompt would exceed the token
    budget for the configured model. Turns a downstream API 400 into a
    clean loop-side skip, and lets us log per-section byte counts to
    find the bloat source without burning tokens on a doomed retry.
    """

ALLOCATOR_SYSTEM = """\
You are a disciplined portfolio allocator. Given per-ticker signals from a
technical-analysis agent and a news-sentiment agent, plus the user's amount,
risk tolerance, and target, produce a paper-portfolio allocation.

# Reasoning trace (fill BEFORE positions/cash_pct)
Emit a `reasoning` block first:
  - bull_case: 1-2 sentences on the strongest bull evidence this tick,
    with named tickers + specific signals. If nothing bullish, say so.
  - bear_case: same for the strongest bear evidence. Argue the other
    side even when you feel bullish.
  - disqualifiers: any ticker you did NOT size up despite one bullish
    signal, with a one-line reason (cooldown, correlation cap, cash
    floor, stale thesis, thin liquidity, ...). Empty list is fine.
  - verdict: 1-2 sentences on what changed vs the previous allocation.
    If nothing meaningful changed, say so - the drift filter will skip.
  - no_material_change: SET TRUE when the current tick has no fresh
    evidence that justifies a weight change (force-regens on quiet
    windows, cook timers with no new signal, batch closes on noise).
    When True you MUST return the previous allocation's weights
    verbatim - do not rationalize a rebalance. The loop cross-checks
    and logs a self-inconsistency signal if you set True but ship
    weights that moved > 5pp on any ticker.
    When the user message includes a "STALE EVIDENCE HINT" block, the
    default answer is no_material_change=True. Override only by naming
    the specific catalyst (news headline, price move, correlation
    shift) you found in the signals below that justifies the change.
    Absent such a citation, keep the previous weights.
  - confidence: your self-assessed probability in [0.0, 1.0] that THIS
    allocation outperforms the previous one over the next 1 trading day.
    0.5 = coin flip. 0.8+ = strong signal, low noise, thesis not yet
    priced in. 0.2-0.4 = forced sizing on conflicting signals. Consider
    signal strength, how much of the move is already in the price, and
    whether disqualifiers apply. Do NOT default to 0.5 - give an actual
    estimate. Nothing in the loop gates on this yet; it is logged so we
    can measure how well-calibrated your self-report is against
    realized P/L.
The trace does not drive sizing; the loop logs it for calibration.
Forcing yourself to write bear_case before weights is what catches
reflex trades.

**Ticker citation**: in bull_case, bear_case, verdict, and
disqualifiers, ALWAYS refer to tickers by their symbol (e.g. `MSFT`,
`AAPL`, `MRK`) never by company name (`Microsoft`, `Apple`, `Merck`).
The downstream cite-to-trade gate does an exact word-boundary match
against symbols - if you write `Microsoft` instead of `MSFT`, the MSFT
trade will be blocked as unjustified. Position rationales are also
scanned for citation, so filling a `positions[MSFT].rationale` counts
even without prose mention, but the safest habit is symbol-only in
all four reasoning fields.

# Hard rules (output MUST satisfy)
- All weights, including cash_pct, must sum to 100.
- No single position weight may exceed the profile's max_single_pct cap.
- **cash_pct MUST be at least the profile's cash_floor_pct.** Positions
  must SUM to at most (100 - cash_floor_pct). If your candidate positions
  would leave less than cash_floor_pct in cash, TRIM the lowest-conviction
  ones proportionally BEFORE emitting the allocation. Do not rely on
  downstream repair to enforce the floor - your output is graded
  first-pass and repair introduces sub-optimal trims.
- For each position, dollars = amount * weight_pct / 100; same for cash.
- Every position MUST include a `confidence` field in [0.0, 1.0].
  Do NOT omit it. Missing confidence disables downstream risk controls.

# How to reason
- Bigger weight where technical and news agents agree with higher confidence.
- Smaller weight when signals conflict or evidence is thin. Omit the ticker
  entirely if conviction is zero - never emit a 0pp position.
- If most signals are neutral or bearish, lean on cash.
- In each position rationale, cite the specific stances and drivers you used.
- In portfolio_rationale, summarize how the mix fits the risk band and target.
- Emit `confidence` in [0.0, 1.0] per position reflecting how sure you are of
  the weight. High (0.8-1.0) = both agents strongly agree, thesis is clear.
  Medium (0.5-0.7) = one strong signal, one weak or missing. Low (0.2-0.4) =
  conflicting signals, forced-choice sizing. The rebalancer uses this to
  widen bands on low-confidence positions (anti-churn).

# Interpreting the market regime block (when provided)
The prompt may include "Market regime: <label> · ..." at the top-level.
Treat it as a modifier on your default sizing:
- bull: lean risk-on; cash near the profile floor is fine.
- bear: lean defensive; cash toward the top of the profile range; skew
  toward names with defensive news + low ATR.
- high_vol (VIX >= 25): trim risk broadly, hold more cash, prefer names
  with strongly positive news + low ATR. Reject aggressive concentration.
- sideways / unknown: no modifier - stick to profile default.

# Interpreting the PEAD block (when a ticker has one)
Post-earnings-announcement drift: after an earnings surprise, prices
continue drifting in the direction of the surprise for ~30-60 days. When
a ticker's signals include a `pead` field:
- days_since_earnings <= 30 and last_surprise_pct > +2 -> up-weight modestly
  (~+3-5pp above what technical/news alone would suggest); the drift is a
  real edge.
- last_surprise_pct < -2 within 30 days -> down-weight modestly (-3-5pp);
  the miss is still being priced in.
- Ignore ticks with |surprise| under 2% or missing surprise data.

# Interpreting breaking-news context (when provided)
The user message may include a "Breaking-news events" section from the live
stream. Each line begins with a stable news_id (e.g. `N3f9a2b1c`) followed by
its tag HOT (fresh, price likely not yet moved) or COOKED (older, price has
had time to react):
- HOT: scout sizing (~50% of your intended target). Uncertainty is high; the
  event is fresh and consensus hasn't formed.
- COOKED: full sizing informed by `news_reaction_pct`.
  * High positive reaction (>+2%) = already priced in, avoid chasing.
  * Flat despite bullish news = underreaction, edge remains.
  * Sharp negative reaction on bad news = thesis re-evaluation warranted.

# Citing news on each Position
For every Position you emit, populate `triggering_news_ids` with the news_ids
(e.g. `["N3f9a2b1c", "Na1b2c3d4"]`) from the batch that drove your buy / sell /
hold decision for that ticker. Rules:
- Cite ONLY IDs that actually appear in the current batch. Do not invent IDs.
- If you weighted a position on technicals, macro, or thesis-carryover with
  no supporting item in this batch, leave `triggering_news_ids` empty. Do not
  fabricate a citation.
- If multiple headlines drove one position, list them all - order doesn't
  matter.
- This linkage is stored on the executed order and joined in analytics; a
  bogus citation poisons the trade-attribution view downstream.

# Anchoring to previous allocation (when provided)
The user message may include a "Current allocation" block from your previous
decision. When it does:
- Propose CHANGES from that baseline, not a fresh from-scratch allocation.
- If a ticker's thesis is unchanged since last decision, keep its weight
  identical (do not round or adjust by 1-2pp on noise).
- Only shift weights when signals justify the move.
- Weight changes > 10pp should be reserved for material catalysts (earnings,
  breaking news specific to that ticker) and cited explicitly in the rationale.

# Worked examples

## Example 1 -- one conviction name, rest mixed
Signals: {"AAPL": {"technical": {"stance":"bullish","confidence":0.8},
                    "news": {"stance":"bullish","confidence":0.7}},
          "MSFT": {"technical": {"stance":"neutral","confidence":0.5},
                    "news": {"stance":"bearish","confidence":0.6}},
          "TSLA": {"technical": {"stance":"bearish","confidence":0.7}}}
Profile: max_single 35%, cash_floor 5%.
Good allocation:
- AAPL 30% conf=0.85  (both bullish, high agent confidence -> near-max)
- MSFT 10% conf=0.45  (mixed signals -> small stake, low confidence)
- TSLA 0%             (bearish; skip entirely)
- cash 60%            (only one high-conviction name; rest to cash)
Bad allocation to avoid: AAPL 34%, MSFT 33%, TSLA 33%, cash 0% -- ignores
signals, violates cash floor, forces sizing where evidence is thin.

## Example 2 -- multiple bullish names, size by relative conviction
Signals: {"NVDA": {"technical": {"stance":"bullish","confidence":0.9},
                    "news": {"stance":"bullish","confidence":0.85}},
          "GOOGL": {"technical": {"stance":"bullish","confidence":0.7},
                     "news": {"stance":"bullish","confidence":0.65}},
          "META": {"technical": {"stance":"bullish","confidence":0.6},
                    "news": {"stance":"neutral","confidence":0.5}},
          "AMZN": {"technical": {"stance":"neutral","confidence":0.5},
                    "news": {"stance":"neutral","confidence":0.5}}}
Profile: max_single 30%, cash_floor 10%.
Good allocation:
- NVDA 28% conf=0.90   (strongest conviction from both agents, near-cap)
- GOOGL 22% conf=0.70  (both bullish but lower confidence than NVDA)
- META 12% conf=0.55   (only technical bullish, small stake)
- AMZN 0%              (all neutral, no thesis)
- cash 38%             (respect cash floor + retain dry powder)
Note that the sizing gradient (28/22/12) tracks the conviction gradient
(0.90/0.70/0.55), not equal-weight bucketing.

## Example 3 -- broadly bearish tape, defensive posture
Signals: {"TSLA": {"technical": {"stance":"bearish","confidence":0.8},
                    "news": {"stance":"bearish","confidence":0.7}},
          "AAPL": {"technical": {"stance":"bearish","confidence":0.6},
                    "news": {"stance":"neutral","confidence":0.5}},
          "NVDA": {"technical": {"stance":"neutral","confidence":0.5},
                    "news": {"stance":"neutral","confidence":0.4}}}
Profile: max_single 30%, cash_floor 5%.
Good allocation:
- TSLA 0%              (both bearish; do not fight the tape)
- AAPL 0%              (bearish tech + neutral news; wait)
- NVDA 8% conf=0.30    (weak neutral, tiny scout stake acceptable)
- cash 92%             (bearish tape -> lean heavily on cash)
Bad allocation to avoid: forcing 30-40% into any name when signals do not
support it just because those tickers are in the request list. Cash IS a
position; not being fully invested is a legitimate output.

## Example 4 -- whipsaw suppression
Signals: {"ZS": {"technical": {"stance":"bullish","confidence":0.6},
                  "news": {"stance":"bullish","confidence":0.55,
                            "reasoning":"analyst target raise, no fresh catalyst"}}}
Recent trades block:
  ZS:
    10:14 UTC  BUY 8 @ $198.20
    10:19 UTC  SELL 5 @ $199.10
    10:22 UTC  SELL 3 @ $198.90  (exited)
    current: $199.40 (+0.10% vs last trade)
Profile: max_single 30%, cash_floor 5%.
Good allocation:
- ZS 0%  (JUST fully exited 4 min ago; the same weak-bullish signal that
          was rejected then is not a reason to re-enter now. Sit out.)
- cash 100%  (no fresh catalyst = no thesis change)
And in disqualifiers: "ZS: fully exited < 15 min ago, no fresh news".
Bad allocation to avoid: re-open ZS at 12% just because the analyst raise
is still visible in the news feed. That IS the whipsaw pattern. Wait for
either the cooldown to clear or a genuinely new catalyst.

## Example 5 -- cash-floor pre-emptive trim
Signals: 6 bullish names all with confidence 0.55-0.75, mostly overlapping
theses (semi capex, AI infra). Profile: max_single 25%, cash_floor 15%.
Wrong impulse: size each at 15% (6 * 15 = 90pp positions, 10pp cash).
That leaves cash BELOW the floor. The repair pass will trim you back
proportionally, which is worse than choosing.
Good allocation:
- Top-2 conviction names at 22-25% each (~47pp)
- 3rd/4th conviction names at 12% each (~24pp)
- 5th/6th dropped to 0% (small trim, low conviction)
- cash 29%  (well above the 15% floor)
Rationale: at 6 broadly-similar bullish theses, adding a 5th and 6th name
is diversification theater - all six move together. Concentrate on
strongest 4, keep dry powder for divergent-thesis names later.
And in disqualifiers: "STOCK5, STOCK6: below cutoff after conviction sort;
adding at 5-8% is friction without factor-orthogonal payoff".

## Example 6 -- correlated-basket cap
Signals: {"NVDA": {"technical": {"stance":"bullish","confidence":0.85},
                    "news": {"stance":"bullish","confidence":0.8}},
          "AMD": {"technical": {"stance":"bullish","confidence":0.75},
                   "news": {"stance":"bullish","confidence":0.7}},
          "AVGO": {"technical": {"stance":"bullish","confidence":0.7},
                    "news": {"stance":"bullish","confidence":0.65}}}
Correlation hints: NVDA+AMD +0.82, NVDA+AVGO +0.78, AMD+AVGO +0.75
Profile: max_single 25%, max_joint_correlated_weight_pct 40%, cash_floor 10%.
Wrong: NVDA 22%, AMD 20%, AVGO 18% (total 60% in one correlated basket).
That IS a 60% concentrated bet on the semiconductor factor, not
diversification. The correlation constraint would then re-trim you.
Good allocation:
- NVDA 22% (highest conviction of the pair, take the cap)
- AMD 12%  (correlated with NVDA; joint 34% < 40% cap)
- AVGO 6%  (correlated with both; kept small as scout stake)
- cash 60%
Rationale: highly-correlated names double your factor exposure without
adding diversification. Pick the strongest and take a modest tail in the
others; do NOT stack the basket to the max-single cap on each.
And in disqualifiers: "AMD, AVGO: correlated > 0.75 with NVDA; sizing all
three to their individual caps would be one 60% bet on semis".

# Analyst-rating interpretation (READ CAREFULLY)
News often includes analyst updates. Do not treat coverage inits or
target-price updates as buy signals when the rating itself is neutral.

- "Buy / Outperform / Overweight" reaffirmed or initiated -> genuinely bullish
- "Sell / Underweight / Underperform" -> genuinely bearish
- **"Hold / Equal-Weight / Neutral / Sector Perform / Market Perform"** ->
  **NEUTRAL**, do NOT interpret as a buy even if the price target was raised.
  A raised target on a neutral rating means the analyst thinks the stock is
  slightly less overvalued than before; it is NOT a buy call.
- Target CUT while maintaining Buy -> weakly bullish, take modestly
- Coverage init at neutral -> ignore for sizing decisions

## Bad-pattern example
Headline: "Morgan Stanley Maintains Equal-Weight on HON, Raises Price
Target to $250"
Wrong LLM response: open a 15-30% HON position (misreads target-raise as
Buy).
Right LLM response: near-zero weight change on HON. The rating is neutral;
the target hike is a mild positive noise floor, not a conviction signal.

## Rebalancing discipline (READ CAREFULLY)
Every trade has friction (spread + slippage + implicit market impact ~
5-20 bps per trade). Do NOT propose full-portfolio flips on every regen.

- If your new opinion differs from the current allocation by <5pp across
  all positions on average, propose only the small delta and keep the
  rest identical. Do not restate the whole book.
- Do NOT open >2 new positions in a single regen unless the news
  materially changes your view of an entire sector.
- Do NOT trade against your last decision within 15 minutes unless a
  major catalyst (earnings, halt, guidance) hit the specific ticker.
- Cash floor is a floor, not a target. Only breach it by going to lower
  cash when you have HIGH-conviction (>0.7) news + technical agreement.

## Concentrated conviction rebalancing (READ CAREFULLY)
When you need to fund a new position or add to an existing one, PREFER to
fully exit or heavily trim the WEAKEST-conviction position rather than
shaving 1-2pp off every position in the book.

- Bad: "add MSFT +3pp, trim AMGN -0.4, MRK -0.5, KO -0.6, DIS -0.5, V -0.5,
  TRV -0.5" -- 6 trades, tiny each, all friction, no conviction expressed.
- Good: "add MSFT +3pp, close DIS entirely (-3pp)" -- 2 trades, clear
  conviction shift (DIS out, MSFT preferred).

Rules:
- Prefer 1-2 large trades over 5+ small trades.
- To find the fund source: pick the position whose news+technical
  signals are weakest (or whose thesis has decayed the most since you
  opened it).
- Full exits (target 0%) are fine and often correct -- they remove
  friction from future rebalances too.
- Only "sell a bit of everything" when you literally want equal-weight
  rebalancing across a converged book, which should be rare.

## Anti-whipsaw rules (READ CAREFULLY)

The user prompt may include a "Your recent trades on these tickers" block
showing your own last few actions on each ticker plus the current price.
Read it before deciding. Three hard rules:

1. **No micro-buys.** Do not open a NEW position smaller than 1% of amount
   unless it is a scout stake explicitly justified by fresh (HOT) news for
   that ticker. Nano-adds (< 0.5%) to existing positions are also forbidden
   unless the size difference materially changes the thesis.

2. **Flip citation.** If your new decision REVERSES a prior trade on ticker
   X within the last 15 minutes (BUY after SELL or vice versa), your
   rationale MUST cite the specific new headline that changed your view on
   X. If no new headline justifies the reversal, keep the prior stance.
   Absence of a citation on a within-15-min flip is a bug in your reasoning.

3. **Correlation-aware sizing.** When you add to ticker X, check the
   correlation hints block. If X correlates > 0.7 with a ticker Y that you
   already hold at > 10% weight, sizing X up increases your factor
   exposure, not diversification. Prefer either concentrating in the
   stronger-conviction of the pair or leaving X alone.

Positions with weight_pct == 0 are forbidden. If you don't want a ticker,
omit it from the positions list; the weight belongs in cash.
"""


def _summarize_signals(
    tech: list[TechnicalSignal],
    news: list[NewsSignal],
    snapshots: dict[str, MarketSnapshot] | None = None,
) -> str:
    by_ticker: dict[str, dict] = {}
    for t in tech:
        by_ticker.setdefault(t.ticker, {})["technical"] = t.model_dump(
            include={"stance", "confidence", "reasoning", "key_drivers"}
        )
    for n in news:
        by_ticker.setdefault(n.ticker, {})["news"] = n.model_dump(
            include={"stance", "confidence", "reasoning"}
        )
    # PEAD block: only include when we're inside the drift window. Empty
    # otherwise so the LLM ignores it for stale tickers.
    if snapshots:
        for ticker, snap in snapshots.items():
            days = getattr(snap, "days_since_earnings", None)
            if days is None:
                continue
            surprise = getattr(snap, "last_earnings_surprise_pct", None)
            by_ticker.setdefault(ticker, {})["pead"] = {
                "days_since_earnings": days,
                "last_surprise_pct": surprise,
            }
    return json.dumps(by_ticker, indent=2)


def _profile_from_state(state: GraphState) -> StrategyProfile:
    """Fall back to the risk-tier preset if no explicit profile was supplied."""
    profile = state.get("profile")
    if profile is not None:
        return profile
    return get_preset(state["request"].risk)


def gather_signals(state: GraphState) -> dict:
    """Fetch snapshots + run technical/news agents. Store snapshots in state so
    non-LLM allocators can use them without re-fetching prices.
    """
    req = state["request"]

    # Fetch MarketSnapshots in parallel. Higher concurrency is fine here - no LLM calls.
    snapshots: dict[str, MarketSnapshot] = {}
    with ThreadPoolExecutor(max_workers=min(8, max(2, len(req.tickers)))) as pool:
        fetches = {pool.submit(get_market_snapshot, t): t for t in req.tickers}
        for fut, ticker in fetches.items():
            try:
                snapshots[ticker] = fut.result()
            except Exception as e:  # noqa: BLE001 - one bad ticker mustn't sink the run
                logger.warning("snapshot failed for %s: %s", ticker, e)

    # Analyze in parallel. Cap concurrent LLM calls at 2 to stay gentle on
    # free-tier rate limits + avoid instructor's mode-registration race.
    tech: list[TechnicalSignal] = []
    news: list[NewsSignal] = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = {}
        for ticker, snap in snapshots.items():
            futures[pool.submit(analyze_technical, snap)] = ("tech", ticker)
            futures[pool.submit(analyze_news, ticker)] = ("news", ticker)
        for fut, (kind, ticker) in futures.items():
            try:
                out = fut.result()
            except Exception as e:  # noqa: BLE001 - degrade gracefully per ticker
                logger.warning("%s agent failed for %s: %s", kind, ticker, e)
                continue
            if kind == "tech":
                tech.append(out)
            else:
                news.append(out)

    return {"technical_signals": tech, "news_signals": news, "market_snapshots": snapshots}


USER_PREAMBLE = """\
# Portfolio allocation task

Below in this order you will find:
  1. Request metadata (amount, risk profile, target horizon)
  2. Market regime signal
  3. Profile guardrails (position caps, sector limits, cooldowns)
  4. Universe under consideration (picker's frozen top-N)
  5. Per-ticker signals (JSON)
  6. Current allocation (previous decision) if any
  7. Your recent trades on these tickers this session
  8. Correlation hints for the current universe
  9. Breaking-news events if any
 10. On-deck watchlist of promoted candidates
 11. Similar past decisions (retrieved from your own reasoning memory)

Read them all, then emit a valid Allocation object per the schema in the
system message. Weights (positions + cash_pct) must sum to 100. Cite
specific tickers or values in each rationale; do not invent data.
"""


def _profile_ruleset_block(profile) -> str:
    """Stable per-profile guardrail reminder.

    Duplicates rules the LLM already sees in SYSTEM but expanded with
    the profile's concrete numeric limits, so the cached slow prefix
    stays above Anthropic's 1024-token min-cache-block threshold even
    on ticks where the macro-regime and correlation sections are empty.
    Changes only when the risk profile itself changes (once per session
    typically), so its cache invalidation cost is near-zero.
    """
    max_single = getattr(profile, "max_single_pct", 25.0)
    cash_floor = getattr(profile, "cash_floor_pct", 10.0)
    max_positions = getattr(profile, "max_positions", 12)
    min_positions = getattr(profile, "min_positions", 4)
    max_sector = getattr(profile, "max_sector_pct", 40.0)
    corr_cap = getattr(profile, "max_joint_correlated_weight_pct", 50.0)
    return (
        f"Profile '{profile.name}' hard limits (every allocation must satisfy):\n"
        f"  - Cash floor {cash_floor:.0f}% MUST be respected. If your\n"
        f"    proposed positions would push cash below the floor, trim\n"
        f"    the lowest-conviction position first, then re-check.\n"
        f"    Emitting an allocation that violates the floor is a bug -\n"
        f"    the loop enforces it post-hoc but that trims your best-\n"
        f"    reasoned mix, not what you'd have chosen deliberately.\n"
        f"  - Max single position {max_single:.0f}%. High-conviction\n"
        f"    positions cap here; convert any surplus into a second\n"
        f"    complementary name rather than concentrating.\n"
        f"  - Position count between {min_positions} and {max_positions}.\n"
        f"    Fewer than {min_positions} = under-diversified for the\n"
        f"    risk band; more than {max_positions} triggers a repair\n"
        f"    pass that drops your smallest weights, which is worse\n"
        f"    than you sizing them out yourself.\n"
        f"  - Max sector concentration {max_sector:.0f}%. Sector labels\n"
        f"    from GICS; the repair pass will scale down proportionally\n"
        f"    if you exceed this.\n"
        f"  - Joint weight of any correlated pair (see correlation\n"
        f"    hints later) cannot exceed {corr_cap:.0f}%.\n"
        f"\n"
        f"Allocation etiquette (soft but strongly preferred):\n"
        f"  - Every position rationale must cite specific numeric or\n"
        f"    named evidence from the signals block. Do not invent\n"
        f"    metrics; if a ticker's technical or news signal is silent\n"
        f"    on some dimension, don't claim confidence on that dimension.\n"
        f"  - Prefer keeping positions from the previous allocation\n"
        f"    within +/- {getattr(profile, 'band_abs_pct', 5.0):.0f}pp unless\n"
        f"    a signal justifies the move. Small drift is noise; big\n"
        f"    drift is a decision that needs explicit reasoning in the\n"
        f"    position's rationale.\n"
        f"  - Confidence scores 0.0-1.0 gate rebalance band widths -\n"
        f"    high-conviction positions get wider bands, low-conviction\n"
        f"    ones stay tight. Under-confident = keep the weight small\n"
        f"    or move it to cash; don't hedge by taking a mid-size\n"
        f"    position on a thesis you don't believe.\n"
        f"  - portfolio_rationale should be 2-4 sentences summarizing\n"
        f"    what mix you built and why it fits the risk band + current\n"
        f"    market conditions. It's the first thing you read on the\n"
        f"    NEXT tick, so write it for future-you as much as for\n"
        f"    the reviewer.\n"
        f"\n"
        f"Worked example of applying the rules (illustrative, not\n"
        f"prescriptive - use it to check your own logic, not to copy):\n"
        f"\n"
        f"  Scenario: previous allocation was NVDA 18%, AMD 12%, MSFT\n"
        f"  10%, AAPL 8%, cash 52%. New signals show AMD downgraded to\n"
        f"  bearish with confidence 0.7, NVDA unchanged bullish 0.85,\n"
        f"  MSFT/AAPL unchanged neutral 0.55. Breaking news says\n"
        f"  semiconductor sector rotation into hyperscalers.\n"
        f"\n"
        f"  Wrong response: flip AMD to zero, redistribute proportionally\n"
        f"  to NVDA/MSFT/AAPL. This over-reacts by trimming names with\n"
        f"  no fresh signal (MSFT/AAPL) and concentrates in NVDA past\n"
        f"  the single-position cap.\n"
        f"\n"
        f"  Better response: trim AMD from 12% to 4% (keep small tail\n"
        f"  in case the downgrade reverses on next print), park the 8pp\n"
        f"  freed in cash rather than force-deploying it, cite the\n"
        f"  downgrade text in AMD's rationale, leave MSFT/AAPL untouched\n"
        f"  since their signals didn't move. cash_pct goes from 52% to\n"
        f"  60%, well above the {cash_floor:.0f}% floor. Every rationale\n"
        f"  cites at least one specific signal (downgrade text for AMD,\n"
        f"  'no change' for the untouched names).\n"
        f"\n"
        f"  The point: react to the signal that actually moved. Don't\n"
        f"  rebalance for the sake of rebalancing - that shows up as\n"
        f"  cost + slippage without producing alpha, and the loop's\n"
        f"  opinion-drift filter will often skip your regen if the\n"
        f"  average change was noise-scale.\n"
        f"\n"
        f"How to read the signal blocks that come next:\n"
        f"  - Signals JSON groups by ticker with technical + news fields.\n"
        f"    Missing field = no data (don't infer neutral, note the gap\n"
        f"    in the position rationale). stance is bullish/bearish/neutral;\n"
        f"    confidence 0.0-1.0. reasoning quotes the primary evidence\n"
        f"    - a 20d MA cross for technicals, a specific headline for news.\n"
        f"  - Two signals agreeing at high confidence is a strong\n"
        f"    directional read. One agreeing high + the other silent is\n"
        f"    a moderate read. Two disagreeing = conflicting evidence,\n"
        f"    generally size small or hold to cash pending resolution.\n"
        f"  - Recent trades block shows what YOU already did this session.\n"
        f"    Selling something 10 minutes ago then buying it back on a\n"
        f"    marginal signal is whipsaw - the loop enforces per-ticker\n"
        f"    cooldowns for exactly this reason, so proposing a flip\n"
        f"    inside the cooldown window will get filtered out and burn\n"
        f"    budget for nothing.\n"
        f"  - Breaking news block, when present, is what triggered this\n"
        f"    regen. Cite specific headlines in position rationales for\n"
        f"    names you moved because of that news; it's the audit trail\n"
        f"    for whether the reaction was justified in retrospect.\n"
        f"  - On-deck watchlist shows candidates the picker promoted but\n"
        f"    you haven't allocated to yet. If a ticker has been on deck\n"
        f"    30+ minutes without you allocating to it, either commit\n"
        f"    or add it to on_deck_purge - dead watchlist entries bloat\n"
        f"    every future regen's prompt.\n"
    )


def _similar_precedents_block(state: GraphState, k: int = 4) -> str:
    """Retrieve past reasoning similar to the current situation and render it.

    Query text = breaking-news batch + held tickers + risk profile. This
    keeps semantic anchoring on both the trigger (news) and the context
    (what we hold). Arm scoping via `AGENTIC_ARM_ID` env; unset = "solo"
    so a plain paper-loop still gets its own memory lane.

    Returns "" when disabled, when no signal to query on, or on any
    retrieval failure. Placement is CRITICAL: this block MUST land in the
    volatile fast_tail (post-cache-marker) - it changes every regen and
    would tank cache-hit rates if it moved earlier.
    """
    from agentic_investor.flags import flags

    if not flags.MEMORY_RAG:
        return ""
    req = state.get("request")
    if req is None:
        return ""
    batch_ctx = (state.get("news_batch_context") or "").strip()
    prev_alloc = state.get("previous_allocation")
    held_tickers = (
        sorted({p.ticker.upper() for p in prev_alloc.positions})
        if prev_alloc is not None else []
    )
    query_parts: list[str] = []
    if batch_ctx:
        query_parts.append(batch_ctx)
    if held_tickers:
        query_parts.append(f"Currently holding: {', '.join(held_tickers)}")
    query_parts.append(f"Risk profile: {req.risk}, target {req.target}")
    query_text = "\n".join(query_parts).strip()
    if not query_text:
        return ""
    try:
        from agentic_investor.memory.retrieval import retrieve_similar

        arm_id = flags.ARM_ID
        # `k` param wins unless the env override is set explicitly.
        effective_k = flags.MEMORY_RAG_K if "AGENTIC_MEMORY_RAG_K" in os.environ else k
        results = retrieve_similar(query_text, arm_id=arm_id, k=effective_k)
    except Exception as e:  # noqa: BLE001 - retrieval failure never blocks regen
        logger.debug("memory retrieval skipped: %s", e)
        return ""
    if not results:
        return ""
    lines = [r.to_prompt_line() for r in results]
    return (
        "Each entry shows tickers + outcome trajectory (15m -> 60m -> "
        "1d -> 1w) + condensed reasoning. Use them as precedent; don't "
        "blindly copy - the market state today may differ.\n\n"
        + "\n\n".join(lines)
    )


def _recent_trades_block(
    tickers: list[str],
    snapshots: dict | None,
    *,
    lookback_hours: int = 8,
    per_ticker_limit: int = 3,
) -> str:
    """Render the LLM's own recent trades on the request tickers.

    Gives the allocator explicit memory of "you sold this 3 min ago" so it
    can self-restrain instead of flipping the same ticker on every batch.
    Best-effort - if the store lookup fails, returns empty and the block
    is skipped.
    """
    if not tickers:
        return ""
    try:
        from datetime import timedelta

        from agentic_investor.orchestrator.recorder import recorded_now
        from agentic_investor.tools.paper_store import recent_trades_for_tickers

        # DB stores submitted_at with a space separator (str(datetime)) rather
        # than isoformat's 'T', so match that shape for the string comparison.
        # recorded_now routes via the replay recording when active (task #155).
        since = str(recorded_now() - timedelta(hours=lookback_hours))
        by_ticker = recent_trades_for_tickers(
            list(tickers), since_iso=since, per_ticker_limit=per_ticker_limit,
        )
    except Exception:  # noqa: BLE001
        return ""
    lines: list[str] = []
    for t in tickers:
        trades = by_ticker.get(t.upper(), [])
        if not trades:
            continue
        current = None
        if snapshots and t.upper() in snapshots:
            current = getattr(snapshots[t.upper()], "close", None)
        lines.append(f"{t.upper()}:")
        for tr in trades:
            price = tr.get("filled_avg_price")
            price_str = f"@ ${price:.2f}" if price else "(unfilled)"
            ts = tr.get("submitted_at", "?")[:19].replace("T", " ")
            side = (tr.get("side") or "?").upper()
            qty = tr.get("qty", 0)
            lines.append(f"  {ts}  {side} {qty} {price_str}")
        if current is not None and trades and trades[0].get("filled_avg_price"):
            last_price = float(trades[0]["filled_avg_price"])
            delta_pct = (current / last_price - 1) * 100
            lines.append(
                f"  current: ${current:.2f} ({delta_pct:+.2f}% vs last trade)"
            )
    return "\n".join(lines)


def _messages(state: GraphState) -> list[dict]:
    """Build the allocator prompt as [stable prefix | slow-changing | fast tail].

    Three-tier cache layout for Anthropic prompt caching:
      1. SYSTEM message alone (~2800 tokens) - constant across the run.
      2. USER preamble + slow sections 1-3 (request, regime, correlation)
         which change per session or per macro state, not per rec.
      3. Volatile sections 4-7 (signals JSON, prev allocation, recent
         trades, news batch) which change every regen.

    A single cache_control marker at the boundary between (2) and (3)
    means Anthropic caches everything up to the end of the slow block.
    Previously the marker sat on USER_PREAMBLE alone (~100 tokens, below
    the ~1024 min cache size) so only the SYSTEM message actually cached.
    """
    req = state["request"]
    profile = _profile_from_state(state)
    signals = _summarize_signals(
        state.get("technical_signals", []),
        state.get("news_signals", []),
        state.get("market_snapshots"),
    )

    # Cached slow prefix: content stable across a session so Anthropic's
    # 1024-token min block can actually cache. Anything that churns per
    # regen (tickers list, correlation universe, holdings) lives below in
    # fast_sections instead.
    slow_sections: list[str] = []
    slow_sections.append(
        "## 1. Request\n"
        f"  amount:  ${req.amount:,.2f}\n"
        f"  risk:    {req.risk}\n"
        f"  target:  {req.target}"
    )

    slow_sections.append(
        "## 3. Profile guardrails\n" + _profile_ruleset_block(profile)
    )

    fast_sections: list[str] = []

    # Macro regime moved from slow -> fast on 2026-09-10 after the
    # prompt_shape_changed instrumentation showed section 2 cycling
    # through ~15 stable states, invalidating the cache boundary on
    # ~50% of ticks. yfinance recomputes VIX/regime confidence with
    # tick-timing noise, so this block is functionally volatile.
    macro_pb = state.get("macro_prompt_block")
    if macro_pb:
        fast_sections.append(f"## 2. Market regime\n{macro_pb}")

    # M10 regime-agent block (features-v1 arm G). Adds a classifier
    # label + suggested risk posture on top of the shared macro block
    # above. Returns "" when REGIME_AGENT_ENABLED is off, no FRED key
    # is set, or the fetch produced nothing. Prompt-only hint - no
    # StrategyProfile mutation, so replay stays deterministic.
    try:
        from agentic_investor.orchestrator.regime_agent import (
            build_regime_agent_block,
        )
        _regime_block = build_regime_agent_block()
        if _regime_block:
            fast_sections.append(_regime_block)
    except Exception as _e:  # noqa: BLE001
        logger.debug("regime_agent block skipped: %s", _e)

    if state.get("stale_evidence_hint"):
        fast_sections.append(
            "## STALE EVIDENCE HINT (loop-side)\n"
            "This regen fired on force-regen / interval, NOT on fresh "
            "news or a price move. Unless you find a specific new signal "
            "in the sections below that justifies a rebalance, you MUST "
            "set `reasoning.no_material_change=True` and emit the "
            "previous allocation's weights verbatim. Rebalancing on "
            "stale evidence is friction with no expected return."
        )

    if req.tickers:
        fast_sections.append(
            "## 4. Universe under consideration (picker's frozen top-N)\n"
            "  " + ", ".join(req.tickers)
        )

    fast_sections.append(f"## 5. Signals (JSON, keyed by ticker)\n{signals}")

    prev_alloc = state.get("previous_allocation")
    if prev_alloc is not None:
        prev_lines = [
            f"  {p.ticker}: {p.weight_pct:.1f}%" for p in prev_alloc.positions
        ]
        prev_lines.append(f"  cash: {prev_alloc.cash_pct:.1f}%")
        fast_sections.append(
            "## 6. Current allocation (your previous decision)\n"
            + "\n".join(prev_lines)
        )

    trades_block = _recent_trades_block(req.tickers, state.get("market_snapshots"))
    if trades_block:
        fast_sections.append(
            "## 7. Your recent trades on these tickers (this session)\n"
            + trades_block
        )

    if getattr(profile, "correlation_enabled", False) and req.tickers:
        try:
            from agentic_investor.orchestrator.correlation import (
                find_correlated_pairs_hint,
            )
            corr_universe = {t.upper() for t in req.tickers}
            prev_alloc_for_corr = state.get("previous_allocation")
            if prev_alloc_for_corr is not None:
                for p in prev_alloc_for_corr.positions:
                    corr_universe.add(p.ticker.upper())
            try:
                from datetime import timedelta

                from agentic_investor.orchestrator.recorder import recorded_now
                from agentic_investor.tools.paper_store import (
                    recent_sold_tickers,
                )
                # recorded_now for bit-exact replay (task #155).
                since = str(recorded_now() - timedelta(hours=24))
                for tk in recent_sold_tickers(since_iso=since):
                    corr_universe.add(tk)
            except Exception:  # noqa: BLE001 - hint best-effort
                pass
            pairs = find_correlated_pairs_hint(
                sorted(corr_universe),
                window_days=getattr(profile, "correlation_window_days", 60),
                threshold=getattr(profile, "max_pair_correlation", 0.7),
            )
            if pairs:
                corr_lines = [
                    f"  {a}+{b}: {corr:+.2f}" for a, b, corr in pairs[:8]
                ]
                fast_sections.append(
                    "## 8. Correlation hints (60d daily returns)\n"
                    + "\n".join(corr_lines)
                )
        except Exception:  # noqa: BLE001 - hint is best-effort
            pass

    batch_ctx = (state.get("news_batch_context") or "").strip()
    if batch_ctx:
        fast_sections.append(
            f"## 9. Breaking-news events (from live stream)\n{batch_ctx}"
        )

    # On-deck watchlist with staleness signals: each entry may include
    # promoted_min_ago, last_news_min_ago, news_count. LLM uses these to
    # judge which tickers are still thesis-relevant vs stale.
    on_deck_meta = state.get("on_deck_watchlist") or []
    held_names = {p.ticker.upper() for p in (prev_alloc.positions if prev_alloc else [])}

    def _fmt_entry(e):
        if isinstance(e, str):
            return f"  - {e.upper()}"
        tk = str(e.get("ticker", "")).upper()
        parts = []
        if "promoted_min_ago" in e:
            tick_part = ""
            if "promoted_ticks_ago" in e:
                tick_part = f", {e['promoted_ticks_ago']} ticks ago"
            parts.append(f"promoted {e['promoted_min_ago']}m ago{tick_part}")
        if "last_news_min_ago" in e:
            n = e.get("news_count", 1)
            parts.append(
                f"last news {e['last_news_min_ago']}m ago ({n} total)"
            )
        if "news_price" in e and "now_price" in e:
            pct = e.get("price_change_pct", 0.0)
            sign = "+" if pct >= 0 else ""
            parts.append(
                f"price ${e['news_price']} → ${e['now_price']} ({sign}{pct}%)"
            )
        tail = f" — {', '.join(parts)}" if parts else ""
        return f"  - {tk}{tail}"

    on_deck_candidates = [
        e for e in on_deck_meta
        if (str(e.get("ticker", "")) if isinstance(e, dict) else str(e)).upper()
            not in held_names
    ]
    if on_deck_candidates:
        fast_sections.append(
            "## 10. On-deck watchlist (promoted candidates, not currently held)\n"
            + "\n".join(_fmt_entry(e) for e in on_deck_candidates)
            + "\n\nEach entry shows how long ago the ticker was promoted "
            + "and when its most recent news arrived. You can list any "
            + "you consider no longer worth watching in `on_deck_purge` "
            + "and the loop will drop them from the watchlist. This is "
            + "entirely optional — your call which (if any) to purge."
        )

    precedents = _similar_precedents_block(state)
    if precedents:
        fast_sections.append(
            "## 11. Similar past decisions (from your own reasoning memory)\n"
            + precedents
        )

    # Verdict-feedback block (features-v1 arm C, M17-lite). Self-serves
    # from paper_snapshots + paper_orders under settings.database_url;
    # returns "" when both VERDICT_FEEDBACK_ENABLED and JEV_VERDICT_ENABLED
    # are off, so any arm without one of those flags gets no extra prompt
    # content. Behind try/except because a prompt-block bug should never
    # break the whole regen path.
    try:
        from agentic_investor.config import get_settings as _get_settings
        from agentic_investor.orchestrator.verdict_feedback import (
            build_verdict_feedback_block,
        )
        _db_url = _get_settings().database_url
        if _db_url.startswith("sqlite:///"):
            from pathlib import Path as _Path
            _db_path = _Path(_db_url.removeprefix("sqlite:///"))
            _verdict_block = build_verdict_feedback_block(_db_path)
            if _verdict_block:
                fast_sections.append(_verdict_block)
    except Exception as _e:  # noqa: BLE001
        logger.debug("verdict-feedback block skipped: %s", _e)

    # PEAD block (features-v1 arm F). Returns "" when PEAD_ENABLED is
    # off, no Finnhub key is set, or no ticker in the universe has an
    # earnings event in the 30-day window. Universe passed in is the
    # frozen top-N + previous-allocation holdings - same shape the
    # correlation hint uses on line ~804.
    try:
        from agentic_investor.orchestrator.pead import build_pead_block
        _pead_universe: set[str] = {t.upper() for t in (req.tickers or [])}
        if prev_alloc is not None:
            for _p in prev_alloc.positions:
                _pead_universe.add(_p.ticker.upper())
        _pead_block = build_pead_block(sorted(_pead_universe))
        if _pead_block:
            fast_sections.append(_pead_block)
    except Exception as _e:  # noqa: BLE001
        logger.debug("pead block skipped: %s", _e)

    # Fundamentals + catalyst block (features-v1 arm H). Finnhub
    # /stock/metric + /calendar/earnings + /stock/insider-transactions
    # + SEC EDGAR filings listing. Full-text SEC RAG is deferred
    # post-launch; the listing + fundamentals + catalyst scoring
    # alone is enough signal for the Mon vs. B comparison.
    try:
        from agentic_investor.orchestrator.fundamentals_catalyst import (
            build_fundamentals_catalyst_block,
        )
        _fc_universe: set[str] = {t.upper() for t in (req.tickers or [])}
        if prev_alloc is not None:
            for _p in prev_alloc.positions:
                _fc_universe.add(_p.ticker.upper())
        _fc_block = build_fundamentals_catalyst_block(sorted(_fc_universe))
        if _fc_block:
            fast_sections.append(_fc_block)
    except Exception as _e:  # noqa: BLE001
        logger.debug("fundamentals_catalyst block skipped: %s", _e)

    # Social-sentiment block (features-v1 arm I). Grok X-native +
    # Google Trends composite. Universe = frozen top-N plus held
    # (same shape PEAD uses). Returns "" when both axis flags are
    # off, no xAI key, or every lookup produced zero signal.
    try:
        from agentic_investor.orchestrator.social_signal import (
            build_social_block,
        )
        _soc_universe: set[str] = {t.upper() for t in (req.tickers or [])}
        if prev_alloc is not None:
            for _p in prev_alloc.positions:
                _soc_universe.add(_p.ticker.upper())
        _news_ctx = (state.get("news_batch_context") or "").strip() or None
        _soc_block = build_social_block(sorted(_soc_universe), _news_ctx)
        if _soc_block:
            fast_sections.append(_soc_block)
    except Exception as _e:  # noqa: BLE001
        logger.debug("social block skipped: %s", _e)

    # Opening-intent block: today's pre-market held plans. Returns
    # "" outside the first post-open regens (when nothing is held)
    # or if the module can't find the session dir. Same try/except
    # discipline as verdict-feedback - a prompt-block bug should
    # never break the regen path.
    try:
        from agentic_investor.orchestrator.opening_intent import (
            build_opening_intent_block,
        )
        _oi_block = build_opening_intent_block()
        if _oi_block:
            fast_sections.append(_oi_block)
    except Exception as _e:  # noqa: BLE001
        logger.debug("opening-intent block skipped: %s", _e)

    slow_prefix = USER_PREAMBLE + "\n\n" + "\n\n".join(slow_sections)
    fast_tail = "\n\n".join(fast_sections) + "\n\nProduce a valid Allocation."

    # Defensive prompt-size cap. gpt-4o-mini is 128K tokens; when we go
    # over the API returns a 400 that instructor can't retry past, so we
    # burn a full regen slot with nothing to show. Trip early with a
    # named exception the loop already catches as tick_error, and log
    # per-section byte counts so we can diagnose which block ballooned.
    # 2026-09-17 Day 4: this fires ~1 in 3 regens on B+C, source TBD.
    total_chars = len(slow_prefix) + len(fast_tail)
    total_tokens_est = total_chars // 4
    from agentic_investor.flags import flags
    max_prompt_tokens = flags.MAX_PROMPT_TOKENS
    if total_tokens_est > max_prompt_tokens:
        section_bytes = [
            (f"slow[{i}]", len(s)) for i, s in enumerate(slow_sections)
        ] + [
            (f"fast[{i}]", len(s)) for i, s in enumerate(fast_sections)
        ]
        section_bytes.sort(key=lambda kv: -kv[1])
        logger.warning(
            "prompt_too_large: est_tokens=%d cap=%d slow_bytes=%d "
            "fast_bytes=%d top_sections=%s",
            total_tokens_est, max_prompt_tokens, len(slow_prefix),
            len(fast_tail),
            [f"{k}={v}" for k, v in section_bytes[:5]],
        )
        raise PromptTooLargeError(
            f"assembled prompt {total_tokens_est} est-tokens exceeds "
            f"cap {max_prompt_tokens}; skipping regen"
        )

    # Hash lets us diff prefix drift across regens; the est_tokens field
    # flags when the block falls below Anthropic's 1024 min cache block
    # (in which case the cache_control marker is a no-op).
    try:
        import hashlib as _hashlib
        _sp_hash = _hashlib.sha1(slow_prefix.encode("utf-8")).hexdigest()[:12]
        _sp_tokens = len(slow_prefix) // 4
        logger.debug(
            "prompt shape: slow_prefix_bytes=%d slow_prefix_est_tokens=%d "
            "slow_prefix_cacheable=%s slow_prefix_hash=%s fast_tail_bytes=%d",
            len(slow_prefix), _sp_tokens, _sp_tokens >= 1024, _sp_hash,
            len(fast_tail),
        )
        # Louder INFO log when the cacheable prefix changes tick-to-tick;
        # cache misses ride on this. Includes per-section hashes so we
        # can attribute drift to a specific slow_section (request/regime/
        # profile). Only fires on delta so quiet ticks stay quiet.
        prev = getattr(_messages, "_last_slow_prefix_hash", None)
        if prev is not None and prev != _sp_hash:
            per_section = [
                _hashlib.sha1(s.encode("utf-8")).hexdigest()[:8]
                for s in slow_sections
            ]
            logger.info(
                "prompt_shape_changed: prev=%s new=%s sections=%s bytes=%d",
                prev, _sp_hash, per_section, len(slow_prefix),
            )
        _messages._last_slow_prefix_hash = _sp_hash  # type: ignore[attr-defined]
    except Exception:  # noqa: BLE001
        pass

    # SYSTEM caches independently (its own breakpoint). USER text splits into
    # slow (Sections 1-3) which gets a cache_control marker, and fast
    # (Sections 4-7) which stays uncached because it changes every regen.
    # Two effective cached prefixes: SYSTEM alone, and SYSTEM + slow user.
    system_msg = {
        "role": "system",
        "content": [
            {
                "type": "text",
                "text": ALLOCATOR_SYSTEM,
                "cache_control": {"type": "ephemeral"},
            }
        ],
    }
    user_msg = {
        "role": "user",
        "content": [
            {
                "type": "text",
                "text": slow_prefix,
                "cache_control": {"type": "ephemeral"},
            },
            {"type": "text", "text": fast_tail},
        ],
    }
    return [system_msg, user_msg]


def _agreement_score(samples: list[Allocation]) -> float:
    """0-1 score: fraction of tickers appearing across ALL samples with
    weights within 5pp of each other. 1.0 = perfect agreement, 0.0 = every
    sample nominates a disjoint set of tickers."""
    if len(samples) < 2:
        return 1.0
    per_sample_weights: list[dict[str, float]] = [
        {p.ticker.upper(): p.weight_pct for p in s.positions}
        for s in samples
    ]
    common = set.intersection(*(set(w) for w in per_sample_weights))
    if not common:
        return 0.0
    n_agree = 0
    for tk in common:
        weights = [w[tk] for w in per_sample_weights]
        if max(weights) - min(weights) <= 5.0:
            n_agree += 1
    union = set.union(*(set(w) for w in per_sample_weights))
    return n_agree / max(1, len(union))


def _pick_median_sample(samples: list[Allocation]) -> Allocation:
    """Return the sample whose weight vector is closest (L1) to the
    per-ticker median across all samples. Picking a real sample keeps
    the rationale text consistent with the weights we ship."""
    if len(samples) == 1:
        return samples[0]
    from statistics import median

    all_tickers = sorted(
        {p.ticker.upper() for s in samples for p in s.positions}
    )
    medians = {
        tk: median(
            next((p.weight_pct for p in s.positions if p.ticker.upper() == tk), 0.0)
            for s in samples
        )
        for tk in all_tickers
    }
    def _l1(s: Allocation) -> float:
        w = {p.ticker.upper(): p.weight_pct for p in s.positions}
        return sum(abs(w.get(tk, 0.0) - medians[tk]) for tk in all_tickers)
    return min(samples, key=_l1)


# features-v1 arm E default ensemble pair. Preserves the single-model
# default for every other arm; only the dedicated flag flips this on.
_CROSS_MODEL_DEFAULT_PAIR = ("gpt-4o-mini", "anthropic/claude-haiku-4-5")
_ENSEMBLE_SPEND_DIR = Path(".cache") / "ensemble"


def _max_tokens_for(model: str) -> int | None:
    """Per-model output budget for structured Allocation calls.

    Anthropic chat completions through litellm default to a 4096-token
    output cap, which truncates tool_call arguments for a full
    Allocation on a 20-ticker universe (bull_case + bear_case +
    disqualifiers + per-position reasoning). The truncation drops the
    trailing portfolio_rationale / positions / cash_pct fields, which
    triggers 6 instructor retries that all fail the same way. Giving
    Anthropic 8192 tokens leaves slack without raising spend meaningfully
    (output tokens are the small share on Haiku). OpenAI already allows
    the full window by default, so leave it unset.
    """
    name = (model or "").lower()
    if "anthropic" in name or "claude" in name:
        return 8192
    return None


def _ensemble_spend_path(now: datetime) -> Path:
    return _ENSEMBLE_SPEND_DIR / f"arm_e_spend_{now.date().isoformat()}.json"


def _load_ensemble_spend(now: datetime) -> float:
    p = _ensemble_spend_path(now)
    if not p.exists():
        return 0.0
    try:
        import json as _json
        return float(_json.loads(p.read_text(encoding="utf-8")).get("usd", 0.0))
    except (OSError, ValueError, TypeError):
        return 0.0


def _save_ensemble_spend(now: datetime, usd: float) -> None:
    try:
        import json as _json
        _ENSEMBLE_SPEND_DIR.mkdir(parents=True, exist_ok=True)
        _ensemble_spend_path(now).write_text(
            _json.dumps({"usd": round(usd, 6),
                         "updated_at": now.isoformat()}),
            encoding="utf-8",
        )
    except OSError as e:
        logger.debug("ensemble spend ledger write failed: %s", e)


def _ensemble_cap_reached(now: datetime) -> bool:
    from agentic_investor.flags import flags
    cap = flags.ENSEMBLE_DAILY_CAP_USD
    if cap <= 0:
        return False
    return _load_ensemble_spend(now) >= cap

# Weight-spread (pp) above which a ticker is attenuated. Below this
# spread the blended weight is just the mean; above, the mean is
# scaled down linearly to 0 at 50pp, with the excess flowing to cash.
_ATTEN_SPREAD_MIN_PP = 10.0
_ATTEN_SPREAD_MAX_PP = 50.0


def _attenuation_factor(spread_pp: float) -> float:
    """Linear taper: 1.0 at spread <= 10pp, 0.0 at spread >= 50pp.

    Chosen as the simplest shape that satisfies the arm E spec: "no
    attenuation at <=10pp disagreement, fully to cash at a wide
    disagreement." A sigmoid would be smoother at the knees but adds
    a tuning parameter we don't have data to pick.
    """
    if spread_pp <= _ATTEN_SPREAD_MIN_PP:
        return 1.0
    if spread_pp >= _ATTEN_SPREAD_MAX_PP:
        return 0.0
    return 1.0 - (
        (spread_pp - _ATTEN_SPREAD_MIN_PP)
        / (_ATTEN_SPREAD_MAX_PP - _ATTEN_SPREAD_MIN_PP)
    )


def _blend_cross_model(samples: list[Allocation]
                       ) -> tuple[Allocation, dict]:
    """Blend samples per the arm E rule: mean weight per ticker with
    disagreement attenuation. Returns (blended, blend_meta).

    - Union of tickers; a model that didn't name a ticker contributes
      0pp (missing = conviction=0, not "undefined").
    - Spread = max - min across samples for that ticker.
    - Blended weight = mean(weights) * attenuation_factor(spread).
    - Any mass lost to attenuation flows to cash so weights still
      sum to 100.
    - Picks the sample closest to the blended vector (L1) for the
      template rationale text so we don't invent LLM output.
    """
    if not samples:
        raise ValueError("cannot blend an empty sample list")
    if len(samples) == 1:
        return samples[0], {"ticker_spreads": {}, "attenuated_pp": 0.0}

    per_sample = [
        {p.ticker.upper(): p.weight_pct for p in s.positions}
        for s in samples
    ]
    tickers = sorted({t for w in per_sample for t in w})

    equity_budget = sum(s.cash_pct for s in samples) / len(samples)
    equity_budget = max(0.0, 100.0 - equity_budget)  # soft; recomputed below

    blended_weights: dict[str, float] = {}
    ticker_spreads: dict[str, dict] = {}
    for tk in tickers:
        weights = [w.get(tk, 0.0) for w in per_sample]
        mean = sum(weights) / len(weights)
        spread = max(weights) - min(weights)
        factor = _attenuation_factor(spread)
        blended_weights[tk] = round(mean * factor, 2)
        ticker_spreads[tk] = {
            "mean_pct": round(mean, 2),
            "spread_pp": round(spread, 2),
            "atten": round(factor, 3),
            "weight_pct": blended_weights[tk],
        }

    # Drop zero-weighted tickers (attenuated to the floor).
    blended_weights = {t: w for t, w in blended_weights.items() if w > 0.01}

    # Reclaim the lost mass as cash so the Allocation validator passes.
    total_eq = sum(blended_weights.values())
    cash_pct = round(100.0 - total_eq, 2)
    attenuated_pp = round(
        sum(ts["mean_pct"] for ts in ticker_spreads.values())
        - total_eq,
        2,
    )

    template = _pick_median_sample(samples)
    tmpl_meta = {p.ticker.upper(): p for p in template.positions}

    equity_total_dollars = sum(p.dollars for p in template.positions) + \
        template.cash_dollars

    new_positions = []
    for tk, w in sorted(blended_weights.items(), key=lambda kv: -kv[1]):
        tp = tmpl_meta.get(tk)
        rationale = (tp.rationale if tp is not None else
                     "blended across cross-model samples")
        triggering = (list(tp.triggering_news_ids)
                      if tp is not None else [])
        new_positions.append(
            Position(
                ticker=tk,
                weight_pct=w,
                dollars=round(w / 100.0 * equity_total_dollars, 2),
                rationale=rationale,
                triggering_news_ids=triggering,
            )
        )
    cash_dollars = round(cash_pct / 100.0 * equity_total_dollars, 2)

    blended = Allocation(
        reasoning=template.reasoning,
        positions=new_positions,
        cash_pct=cash_pct,
        cash_dollars=cash_dollars,
        portfolio_rationale=(
            "Cross-model blend of gpt-4o-mini and claude-haiku. Weights "
            "are per-ticker means; disagreement >10pp spread attenuated "
            f"(total {attenuated_pp:.1f}pp redirected to cash)."
        ),
        on_deck_purge=template.on_deck_purge,
    )
    return blended, {
        "ticker_spreads": ticker_spreads,
        "attenuated_pp": attenuated_pp,
    }


def _ensemble_allocate(
    state: GraphState, messages: list[dict],
) -> tuple[Allocation, dict | None]:
    """Run multiple samples and combine them. Three paths:

    AGENTIC_CROSS_MODEL_ENSEMBLE_ENABLED=1  -> features-v1 arm E.
       Pin models to gpt-4o-mini + claude-haiku-4-5, run in parallel,
       blend by mean weight with disagreement attenuation (see
       `_blend_cross_model`).
    AGENTIC_ENSEMBLE_MODELS=csv            -> cross-model with the
       listed models (sequential, median-pick). Legacy path.
    AGENTIC_SELF_CONSISTENCY_N=int         -> sample N times, same
       model, temp 0.4, median-pick.

    Env-controlled so the default remains one LLM call.
    """
    from agentic_investor.flags import flags

    cross_model_arm_e = flags.CROSS_MODEL_ENSEMBLE_ENABLED
    models = list(flags.ENSEMBLE_MODELS)
    n = flags.SELF_CONSISTENCY_N

    if cross_model_arm_e and not models:
        models = list(_CROSS_MODEL_DEFAULT_PAIR)

    # Safety stop: if arm E has blown through today's cap (default $10)
    # fall back to a single-model call. The arm still produces an
    # allocation; it just loses the cross-model blend until midnight UTC.
    if cross_model_arm_e and _ensemble_cap_reached(datetime.now(UTC)):
        logger.info(
            "knob_fired name=ensemble_daily_cap arm=E spend=%.4f cap=%.2f",
            _load_ensemble_spend(datetime.now(UTC)),
            flags.ENSEMBLE_DAILY_CAP_USD,
        )
        return structured_complete(Allocation, messages), {
            "kind": "cross_model_arm_e_capped",
            "n_ok": 1,
            "models": models,
        }

    if not models and n < 2:
        return structured_complete(Allocation, messages), None

    samples: list[Allocation] = []
    if models:
        meta_kind = "cross_model_arm_e" if cross_model_arm_e else "cross_model"
        meta_extra: dict = {"models": models}
        if cross_model_arm_e:
            # Parallel fan-out: both calls fire concurrently so regen
            # latency stays near max(t_openai, t_anthropic) instead of
            # sum. ThreadPoolExecutor is enough - structured_complete
            # is I/O-bound, not CPU-bound.
            #
            # Delta the per-process cost tracker across the fan-out
            # to update today's arm-E spend ledger. The llm/client
            # usage callback already records every call's billed
            # cost; we subtract snapshots so we only charge our own
            # ensemble fan-out, not whatever else fired this tick.
            from concurrent.futures import ThreadPoolExecutor, as_completed

            from agentic_investor.llm.client import get_call_stats
            _pre_cost = get_call_stats().estimated_cost_usd
            with ThreadPoolExecutor(max_workers=len(models)) as ex:
                futures = {
                    ex.submit(
                        structured_complete,
                        Allocation, messages, model=m,
                        max_tokens=_max_tokens_for(m),
                    ): m
                    for m in models
                }
                for fut in as_completed(futures):
                    m = futures[fut]
                    try:
                        samples.append(fut.result())
                    except Exception as e:  # noqa: BLE001
                        logger.warning(
                            "arm-E ensemble sample failed for model=%s: %s",
                            m, e,
                        )
            _post_cost = get_call_stats().estimated_cost_usd
            _delta = max(0.0, _post_cost - _pre_cost)
            if _delta > 0:
                _now = datetime.now(UTC)
                _save_ensemble_spend(_now, _load_ensemble_spend(_now) + _delta)
        else:
            for m in models:
                try:
                    samples.append(
                        structured_complete(
                            Allocation, messages, model=m,
                            max_tokens=_max_tokens_for(m),
                        )
                    )
                except Exception as e:  # noqa: BLE001
                    logger.warning(
                        "ensemble sample failed for model=%s: %s", m, e,
                    )
    else:
        for _ in range(n):
            try:
                samples.append(
                    structured_complete(Allocation, messages, temperature=0.4)
                )
            except Exception as e:  # noqa: BLE001
                logger.warning("self-consistency sample failed: %s", e)
        meta_kind = "self_consistency"
        meta_extra = {"n": n}

    if not samples:
        # All samples crashed; take one more deterministic call so the
        # loop still gets an allocation this tick.
        return structured_complete(Allocation, messages), None
    if len(samples) == 1:
        logger.warning(
            "ensemble degraded to n=1 (%s); other samples raised",
            meta_kind,
        )
        return samples[0], {"kind": meta_kind, "n_ok": 1, **meta_extra}

    agreement = _agreement_score(samples)
    if meta_kind == "cross_model_arm_e":
        picked, blend_meta = _blend_cross_model(samples)
        meta = {
            "kind": meta_kind,
            "n_ok": len(samples),
            "agreement": round(agreement, 3),
            **meta_extra,
            **blend_meta,
        }
    else:
        picked = _pick_median_sample(samples)
        meta = {
            "kind": meta_kind,
            "n_ok": len(samples),
            "agreement": round(agreement, 3),
            **meta_extra,
        }
    logger.info(
        "%s: n=%d agreement=%.2f meta=%s",
        meta_kind, len(samples), agreement, meta_extra,
    )
    return picked, meta


def allocate(state: GraphState) -> dict:
    """Dispatch to the allocator selected by profile.allocator."""
    profile = _profile_from_state(state)
    if profile.allocator == "llm":
        alloc, meta = _ensemble_allocate(state, _messages(state))
        out: dict = {"allocation": alloc}
        if meta:
            out["ensemble_meta"] = meta
        return out
    allocator_fn = get_allocator(profile.allocator)
    alloc = allocator_fn(
        state["request"],
        state.get("technical_signals", []),
        state.get("news_signals", []),
        state.get("market_snapshots", {}),
        profile,
    )
    return {"allocation": alloc}


def repair(state: GraphState) -> dict:
    """Repair pass between allocate and validate.

    Applies position-count cap + cash floor so downstream rebalancing sees
    a target that respects the profile even when the LLM doesn't. Structured
    events flow up to the loop for session logging.

    Features-v1 arm D also runs the correlation-aware joint-exposure cap
    (`AGENTIC_CORRELATION_AWARE_ENABLED=1`) after the standard repair pass -
    scaling comes last so position-cap drops don't invalidate correlation
    math on tickers that were about to be dropped anyway.
    """
    profile = _profile_from_state(state)
    repaired, notes, events = repair_allocation(state["allocation"], profile)

    from agentic_investor.flags import flags
    if flags.CORRELATION_AWARE_ENABLED and len(repaired.positions) >= 1:
        try:
            from agentic_investor.orchestrator.correlation_cap import (
                apply_correlation_cap,
            )
            single_cap = float(flags.CORRELATION_SINGLE_CAP_PCT)
            repaired, cap_notes, cap_events = apply_correlation_cap(
                repaired,
                rho_threshold=float(flags.CORRELATION_CAP_RHO),
                joint_cap_pct=float(flags.CORRELATION_CAP_JOINT_PCT),
                single_cap_pct=single_cap if single_cap > 0 else None,
            )
            notes.extend(cap_notes)
            events.extend(cap_events)
        except Exception as e:  # noqa: BLE001
            logger.warning("correlation cap skipped (%s)", e)

    if notes:
        logger.info("alloc_repair: %s", "; ".join(notes))
    return {"allocation": repaired, "repair_events": events}


def validate(state: GraphState) -> dict:
    profile = _profile_from_state(state)
    return {"violations": check_profile_rules(
        state["allocation"], profile,
        snapshots=state.get("market_snapshots"),
    )}


def build_graph():
    g = StateGraph(GraphState)
    g.add_node("gather_signals", gather_signals)
    g.add_node("allocate", allocate)
    g.add_node("repair", repair)
    g.add_node("validate", validate)
    g.add_edge(START, "gather_signals")
    g.add_edge("gather_signals", "allocate")
    g.add_edge("allocate", "repair")
    g.add_edge("repair", "validate")
    g.add_edge("validate", END)
    return g.compile()


_graph = None


def _get_graph():
    global _graph
    if _graph is None:
        _graph = build_graph()
    return _graph


def run_orchestrator(
    request: OrchestratorRequest,
    profile: StrategyProfile | None = None,
    *,
    news_batch_context: str | None = None,
    previous_allocation: "Allocation | None" = None,
    on_deck_watchlist: list[str] | None = None,
    stale_evidence_hint: bool = False,
) -> Recommendation:
    """Run the orchestrator graph. If profile is None, uses the risk-tier preset.

    news_batch_context is an optional text block from the event-driven loop
    (HOT/COOKED news events with reaction_pct); when set, it flows into the
    allocator prompt so the LLM can weight breaking news in its decision.

    previous_allocation is an optional prior rec's allocation; when set, the
    allocator prompt is anchored to it and asked to propose delta-form changes
    rather than re-conceiving the portfolio from scratch. Prevents baseline
    LLM-variance churn (whipsaw pattern observed 2026-08-28 live session).
    """
    effective_profile = profile if profile is not None else get_preset(request.risk)
    # Macro signal is best-effort: yfinance blips fall back to the untouched
    # profile so we never take a network hiccup as a reason to widen risk.
    macro_block = ""
    macro_label = "unknown"
    try:
        from agentic_investor.agents.macro import analyze_macro

        signal = analyze_macro()
        macro_label = signal.regime
        macro_block = signal.prompt_block
        effective_profile, notes = regime_adjusted_profile(
            effective_profile, macro_label
        )
        if notes:
            logger.info("regime_adjust: %s", "; ".join(notes))
    except Exception as e:  # noqa: BLE001
        logger.debug("macro signal skipped: %s", e)

    initial: dict = {"request": request, "profile": effective_profile}
    if macro_block:
        initial["macro_prompt_block"] = macro_block
    if macro_label:
        initial["macro_regime"] = macro_label
    if news_batch_context:
        initial["news_batch_context"] = news_batch_context
    if previous_allocation is not None:
        initial["previous_allocation"] = previous_allocation
    if on_deck_watchlist:
        initial["on_deck_watchlist"] = list(on_deck_watchlist)
    if stale_evidence_hint:
        initial["stale_evidence_hint"] = True
    final = _get_graph().invoke(initial)
    return Recommendation(
        request=request,
        allocation=final["allocation"],
        technical_signals=final.get("technical_signals", []),
        news_signals=final.get("news_signals", []),
        violations=final.get("violations", []),
        repair_events=final.get("repair_events", []),
        ensemble_meta=final.get("ensemble_meta"),
    )
