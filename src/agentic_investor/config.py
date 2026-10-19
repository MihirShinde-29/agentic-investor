"""App configuration loaded from env vars (12-factor style).

Everything reads settings through get_settings() instead of touching
os.environ directly, so secrets stay out of code and the same build runs
in dev, CI, and prod with different env values.
"""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LiteLLM model strings, e.g. "gpt-4o-mini" or "gemini/gemini-2.5-flash".
    llm_model: str = "gpt-4o-mini"
    orchestrator_model: str = "gpt-4o"
    llm_temperature: float = 0.2

    # Optional so the app boots without them; dev runs on mocks.
    openai_api_key: str | None = None
    anthropic_api_key: str | None = None
    gemini_api_key: str | None = None

    # Local embeddings, no API key required.
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    # HuggingFace token (optional - only needed for gated models like
    # finBERT-tone variants). Falls back to anonymous access when unset.
    hf_token: str | None = None

    # --- features-v1 external data providers ----------------------------
    # All three were added for the 2026-10-20 9-arm launch. Each one
    # drives a specific arm; the arm renders an empty block if the
    # key is missing, so a partial-keys dev env still boots.

    # Finnhub: arm F PEAD (earnings calendar) + arm H fundamentals &
    # catalysts (/stock/metric, insider transactions). Free tier is
    # 60 calls/min; our cache-first access pattern stays well under.
    finnhub_api_key: str | None = None

    # xAI (Grok): arm I social sentiment via native X access.
    xai_api_key: str | None = None

    # FRED (St. Louis Fed): arm G M10 regime detector (10Y/2Y/3M
    # yields, Fed funds, BAA-AAA credit spread).
    fred_api_key: str | None = None

    # SEC EDGAR requires a descriptive User-Agent on every request.
    sec_edgar_user_agent: str = "agentic-investor (educational; you@example.com)"

    langfuse_public_key: str | None = None
    langfuse_secret_key: str | None = None
    langfuse_host: str = "http://localhost:3000"

    database_url: str = "sqlite:///./agentic_investor.db"
    # Legacy chromadb dir; kept for cleanup / migration inspection only.
    # No live code path reads it anymore (2026-09-17 migration retired
    # chromadb entirely - recs to rec_store, news to news_store).
    chroma_dir: str = "./.chroma"
    # M17 recommendations vector store (sqlite-vec). Distinct file from
    # database_url because arm subprocesses each have their own DATABASE_URL
    # but the rec index is shared across arms for A/B-safe cross-retrieval.
    rec_store_path: str = "./.rec_store.db"
    # News article vector store (sqlite-vec). Separate file from
    # rec_store_path because news has a different lifecycle (fetched fresh
    # per-ticker; ~1-2 orders of magnitude more rows than recs) and will
    # get its own TTL/purge in task #147.
    news_store_path: str = "./.news_store.db"
    data_dir: str = "./data"

    # Alpaca paper trading. Sign up at alpaca.markets for free paper keys.
    # ALPACA_PAPER=false switches to live trading - do NOT flip this without
    # deliberate review; the client wrapper enforces paper=True by default.
    alpaca_api_key: str | None = None
    alpaca_api_secret: str | None = None
    alpaca_paper: bool = True
    # Additional Alpaca paper accounts for parallel-arm testing. Started as
    # a 3-account (A/B/C) layout under M13; extended to 9 accounts for the
    # 2026-10 features-v1 experiment. Each arm holds its own book so
    # per-arm P&L deltas stay honest apples-to-apples. Leave blank when
    # not running an experiment that uses the slot.
    alpaca_api_key_b: str | None = None
    alpaca_api_secret_b: str | None = None
    alpaca_api_key_c: str | None = None
    alpaca_api_secret_c: str | None = None
    alpaca_api_key_d: str | None = None
    alpaca_api_secret_d: str | None = None
    alpaca_api_key_e: str | None = None
    alpaca_api_secret_e: str | None = None
    alpaca_api_key_f: str | None = None
    alpaca_api_secret_f: str | None = None
    alpaca_api_key_g: str | None = None
    alpaca_api_secret_g: str | None = None
    alpaca_api_key_h: str | None = None
    alpaca_api_secret_h: str | None = None
    alpaca_api_key_i: str | None = None
    alpaca_api_secret_i: str | None = None


@lru_cache
def get_settings() -> Settings:
    return Settings()
