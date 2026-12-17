"""Shared Alpaca news feed for N-arm experiments.

Alpaca allows one concurrent news websocket per API key. A single writer
subscribes and appends every headline to SQLite; each arm's NewsStreamer
uses SharedBusStream (duck-types NewsDataStream) to poll that table.
"""

from __future__ import annotations

import asyncio
import json
import logging
import sqlite3
import threading
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

logger = logging.getLogger(__name__)

_READER_POLL_INTERVAL_SEC = 0.5
_READER_STARTUP_WAIT_SEC = 30.0

# Last ws frame time, mutated by the ws _on_news handler and sampled
# by the staleness watchdog thread. Mutable single-slot list because
# we need the handler closure and the watchdog thread to share one
# writable location without reaching for a global declaration.
_WS_LAST_FRAME_AT: list[datetime | None] = [None]


def bus_path_from_url(bus_url: str) -> Path:
    if not bus_url.startswith("sqlite:///"):
        raise ValueError(
            f"only sqlite:/// bus URLs supported (got {bus_url!r})"
        )
    return Path(bus_url.removeprefix("sqlite:///"))


def init_bus_table(db_path: Path) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(str(db_path)) as conn:
        # WAL so N readers don't block the writer or each other.
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS bus_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts_received TEXT NOT NULL,
                ts_published TEXT NOT NULL,
                symbols_json TEXT NOT NULL,
                headline TEXT NOT NULL,
                summary TEXT NOT NULL DEFAULT '',
                url TEXT NOT NULL DEFAULT '',
                source TEXT NOT NULL DEFAULT ''
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS ix_bus_id ON bus_events(id)"
        )


@dataclass
class _BusItem:
    symbols: list[str]
    headline: str
    summary: str
    created_at: str
    url: str
    source: str


def _insert_bus_event(
    db_path: Path,
    *,
    ts_received: str,
    ts_published: str,
    symbols: list[str],
    headline: str,
    summary: str,
    url: str,
    source: str,
) -> None:
    """One-shot insert helper - single-column write path shared between
    the websocket handler and the REST backfill.
    """
    with sqlite3.connect(str(db_path)) as conn:
        conn.execute(
            "INSERT INTO bus_events "
            "(ts_received, ts_published, symbols_json, "
            " headline, summary, url, source) "
            "VALUES (?,?,?,?,?,?,?)",
            (
                ts_received, ts_published,
                json.dumps([str(x) for x in symbols]),
                headline, summary, url, source,
            ),
        )


def _backfill_news_since(
    db_path: Path,
    since_iso: str | None,
    until_iso: str,
    *,
    max_window_hours: float = 4.0,
) -> int:
    """REST-query Alpaca News for `[since_iso, until_iso]` and insert
    any missed events. Returns the count inserted.

    `since_iso=None` means "no prior events" - we cap the window at
    `max_window_hours` so a first-start / cold-boot doesn't pull the
    entire historical corpus.
    """
    from datetime import timedelta

    from alpaca.data.historical.news import NewsClient
    from alpaca.data.requests import NewsRequest

    from agentic_investor.config import get_settings

    s = get_settings()
    if not (s.alpaca_api_key and s.alpaca_api_secret):
        return 0
    client = NewsClient(api_key=s.alpaca_api_key, secret_key=s.alpaca_api_secret)

    until_dt = datetime.fromisoformat(until_iso.replace("Z", "+00:00"))
    if since_iso:
        since_dt = datetime.fromisoformat(since_iso.replace("Z", "+00:00"))
    else:
        since_dt = until_dt - timedelta(hours=max_window_hours)
    # Cap: don't chew Alpaca quota on huge windows.
    if until_dt - since_dt > timedelta(hours=max_window_hours):
        since_dt = until_dt - timedelta(hours=max_window_hours)

    req = NewsRequest(
        symbols=None,  # match the wildcard subscription
        start=since_dt,
        end=until_dt,
        limit=50,
    )
    try:
        resp = client.get_news(req)
    except Exception as e:  # noqa: BLE001
        logger.warning("news backfill REST call failed: %s", e)
        return 0

    now_iso = datetime.now(UTC).isoformat()
    n = 0
    # Dedup against what's already in the DB by (headline, ts_published)
    # so backfill after a partial catch doesn't double-insert.
    with sqlite3.connect(str(db_path)) as conn:
        for arts in resp.data.values():
            for a in arts:
                headline = str(getattr(a, "headline", ""))
                if not headline:
                    continue
                ts_pub = str(getattr(a, "created_at", None) or now_iso)
                row = conn.execute(
                    "SELECT 1 FROM bus_events "
                    "WHERE headline = ? AND ts_published = ? LIMIT 1",
                    (headline, ts_pub),
                ).fetchone()
                if row is not None:
                    continue
                symbols = list(getattr(a, "symbols", None) or [])
                _insert_bus_event(
                    db_path,
                    ts_received=now_iso,
                    ts_published=ts_pub,
                    symbols=symbols,
                    headline=headline,
                    summary=str(getattr(a, "summary", "")),
                    url=str(getattr(a, "url", "")),
                    source=str(getattr(a, "source", "")),
                )
                n += 1
    return n


def _arm_key_pairs(exclude: str = "") -> list[tuple[str, str, str]]:
    """Rotation set for the REST poller. Reads
    ALPACA_API_KEY_[B..I] + ALPACA_API_SECRET_[B..I] from env.
    `exclude` drops the letter whose key is already in use by the
    news-bus websocket writer, so one key never hosts both a REST
    poll AND a ws connection against Alpaca's 1-conn-per-key limit.
    """
    import os

    # news_bus runs as a bare subprocess that never imports llm/client
    # (where .env is loaded), so the arm keys from .env are invisible
    # here unless we load them explicitly. Idempotent; safe to re-call.
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass

    skip = (exclude or "").upper()
    out: list[tuple[str, str, str]] = []
    for letter in "BCDEFGHI":
        if letter == skip:
            continue
        k = os.environ.get(f"ALPACA_API_KEY_{letter}")
        sec = os.environ.get(f"ALPACA_API_SECRET_{letter}")
        if k and sec:
            out.append((letter, k, sec))
    return out


def _resolve_ws_candidates(
    suffix: str, primary_key: str, primary_secret: str,
) -> list[tuple[str, str, str]]:
    """Ordered pool of (label, api_key, api_secret) tuples the ws
    writer can rotate through. First entry is the preferred key from
    `suffix`; the rest are every other arm key in env + primary at
    the tail as last-resort fallback.

    Empty suffix -> primary first, then B..I.
    Letter -> that letter first, then the others (B..I minus letter)
      in alphabetical order, then primary.

    The watchdog advances the index on prolonged silence; when the
    pool is exhausted it wraps so a transient dip on key X doesn't
    pin us to a different key forever.
    """
    import os

    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass

    primary_entry = ("primary", primary_key, primary_secret)
    arm_entries: list[tuple[str, str, str]] = []
    for letter in "BCDEFGHI":
        k = os.environ.get(f"ALPACA_API_KEY_{letter}")
        sec = os.environ.get(f"ALPACA_API_SECRET_{letter}")
        if k and sec:
            arm_entries.append((letter, k, sec))

    preferred = (suffix or "").strip().upper()
    if not preferred:
        return [primary_entry, *arm_entries]
    chosen = next((e for e in arm_entries if e[0] == preferred), None)
    if chosen is None:
        logger.warning(
            "news ws key suffix=%s requested but env is missing "
            "ALPACA_API_KEY_%s/SECRET_%s - falling back to primary",
            preferred, preferred, preferred,
        )
        return [primary_entry, *arm_entries]
    rest = [e for e in arm_entries if e[0] != preferred]
    return [chosen, *rest, primary_entry]


# Rotation state shared between the ws factory, the watchdog thread,
# and the REST poller. Writes are small atomic slot updates - the GIL
# plus the single-writer pattern (watchdog is the only mutator of
# index / stream_ref) is enough; no lock needed.
_WS_KEY_STATE: dict = {
    "candidates": [],         # list[(label, key, secret)]
    "index": 0,                # current slot
    "stream_ref": [None],      # mutable slot holding the live NewsDataStream
    "exclude_slot": [""],      # letter the REST poller must skip, "" = none
    "rotations": 0,            # cumulative rotation count for telemetry
}


def _rest_poll_once(
    db_path: Path,
    key_id: str,
    key_secret: str,
    lookback_sec: int,
) -> int:
    """One REST round-trip: pull the last `lookback_sec` of news and
    insert any rows not already in the bus. Returns the insert count.
    """
    from datetime import timedelta

    from alpaca.data.historical.news import NewsClient
    from alpaca.data.requests import NewsRequest

    client = NewsClient(api_key=key_id, secret_key=key_secret)
    end = datetime.now(UTC)
    start = end - timedelta(seconds=lookback_sec)
    req = NewsRequest(symbols=None, start=start, end=end, limit=50)
    try:
        resp = client.get_news(req)
    except Exception as e:  # noqa: BLE001
        # 429 is the expected failure mode when a key hits its quota;
        # we just move to the next arm's key on the next tick. Logged
        # at debug so a steady state of key-rotation doesn't spam.
        logger.debug("news REST poll failed: %s", e)
        return 0

    now_iso = datetime.now(UTC).isoformat()
    n = 0
    with sqlite3.connect(str(db_path)) as conn:
        for arts in resp.data.values():
            for a in arts:
                headline = str(getattr(a, "headline", ""))
                if not headline:
                    continue
                ts_pub = str(getattr(a, "created_at", None) or now_iso)
                row = conn.execute(
                    "SELECT 1 FROM bus_events "
                    "WHERE headline = ? AND ts_published = ? LIMIT 1",
                    (headline, ts_pub),
                ).fetchone()
                if row is not None:
                    continue
                _insert_bus_event(
                    db_path,
                    ts_received=now_iso,
                    ts_published=ts_pub,
                    symbols=list(getattr(a, "symbols", None) or []),
                    headline=headline,
                    summary=str(getattr(a, "summary", "")),
                    url=str(getattr(a, "url", "")),
                    source=str(getattr(a, "source", "")),
                )
                n += 1
    return n


def _start_rest_poll_thread(
    db_path: Path,
    status,
    *,
    interval_sec: int,
    lookback_sec: int,
    exclude_key_slot: list[str] | None = None,
) -> None:
    """Daemon thread that supplements the ws with REST polls. See
    AGENTIC_NEWS_REST_POLL_SEC. Rotates arm keys round-robin so no
    single key sees burst load, and so a 429 on one key doesn't
    pause the whole feed. `exclude_key_slot` is a mutable single-slot
    list the ws rotation writes to; the poller re-reads it each tick
    so a mid-session rotation takes effect on the very next poll.
    """
    def _current_exclude() -> str:
        return exclude_key_slot[0] if exclude_key_slot else ""

    initial_pairs = _arm_key_pairs(exclude=_current_exclude())
    if not initial_pairs:
        logger.info(
            "news REST poller: no ALPACA_API_KEY_[B..I] set; skipping",
        )
        return

    def _loop() -> None:
        idx = 0
        logger.info(
            "news REST poller armed: interval=%ds lookback=%ds keys=%d",
            interval_sec, lookback_sec, len(initial_pairs),
        )
        hb_polls = 0
        hb_inserted = 0
        # Heartbeat ~ every 10 min of wall time regardless of interval.
        hb_every = max(1, 600 // max(interval_sec, 1))
        while True:
            time.sleep(interval_sec)
            # Re-resolve each tick so a mid-session ws rotation updates
            # the exclude set. Falls back to initial_pairs if the live
            # exclude set would drain the pool.
            key_pairs = (_arm_key_pairs(exclude=_current_exclude())
                         or initial_pairs)
            letter, k_id, k_sec = key_pairs[idx % len(key_pairs)]
            idx += 1
            try:
                n = _rest_poll_once(db_path, k_id, k_sec, lookback_sec)
            except Exception as e:  # noqa: BLE001
                logger.warning("news REST poll crashed (key=%s): %s",
                               letter, e)
                continue
            hb_polls += 1
            if n > 0:
                hb_inserted += n
                status.record_event(datetime.now(UTC).isoformat(), count=n)
                logger.info(
                    "news REST poll: key=%s inserted=%d (ws gap filler)",
                    letter, n,
                )
            if hb_polls >= hb_every:
                # Prove the poller is still turning the crank when it hasn't
                # inserted anything in a while - distinguishes a dead
                # thread from a quiet news window.
                logger.info(
                    "news REST poll heartbeat: polls=%d inserted=%d "
                    "(last %dm)",
                    hb_polls, hb_inserted, (hb_polls * interval_sec) // 60,
                )
                hb_polls = 0
                hb_inserted = 0

    t = threading.Thread(
        target=_loop, name="news-rest-poller", daemon=True,
    )
    t.start()


def _finnhub_poll_once(
    db_path: Path, api_key: str, lookback_sec: int,
) -> int:
    """One Finnhub /news round-trip. Pulls the general market feed
    (~Benzinga + SeekingAlpha + GlobeNewsWire + Reuters wire mix) and
    inserts any rows not already in the bus. Returns insert count.

    Finnhub's /news endpoint returns a list of articles with
    `datetime` (unix seconds), `headline`, `summary`, `url`, `source`,
    `related` (comma-separated tickers). We filter client-side to the
    lookback window because Finnhub's API doesn't take a start/end
    filter on this endpoint (only `minId` for pagination). Fine - the
    full response is already small (~50-100 items).
    """
    import urllib.parse
    import urllib.request

    qs = urllib.parse.urlencode({"category": "general", "token": api_key})
    url = f"https://finnhub.io/api/v1/news?{qs}"
    try:
        with urllib.request.urlopen(url, timeout=10) as r:  # noqa: S310
            payload = json.loads(r.read().decode("utf-8"))
    except Exception as e:  # noqa: BLE001
        logger.debug("finnhub /news fetch failed: %s", e)
        return 0
    if not isinstance(payload, list):
        return 0

    now = datetime.now(UTC)
    cutoff = now.timestamp() - lookback_sec
    now_iso = now.isoformat()
    n = 0
    with sqlite3.connect(str(db_path)) as conn:
        for a in payload:
            if not isinstance(a, dict):
                continue
            try:
                ts = float(a.get("datetime") or 0)
            except (TypeError, ValueError):
                continue
            if ts <= 0 or ts < cutoff:
                continue
            headline = str(a.get("headline") or "")
            if not headline:
                continue
            ts_pub = datetime.fromtimestamp(ts, UTC).isoformat()
            row = conn.execute(
                "SELECT 1 FROM bus_events "
                "WHERE headline = ? AND ts_published = ? LIMIT 1",
                (headline, ts_pub),
            ).fetchone()
            if row is not None:
                continue
            related = str(a.get("related") or "")
            symbols = [t.strip().upper() for t in related.split(",")
                       if t.strip()]
            _insert_bus_event(
                db_path,
                ts_received=now_iso,
                ts_published=ts_pub,
                symbols=symbols,
                headline=headline,
                summary=str(a.get("summary") or ""),
                url=str(a.get("url") or ""),
                source=f"finnhub:{a.get('source') or ''}",
            )
            n += 1
    return n


def _start_finnhub_poll_thread(
    db_path: Path, status, *, interval_sec: int, lookback_sec: int,
) -> None:
    """Daemon thread for Finnhub /news. Third source on the bus
    alongside the Alpaca ws (fiscal.ai only on paper) and the Alpaca
    REST poller (Benzinga). Finnhub's free tier is 60 req/min so we
    don't need key rotation; one shared key is fine.
    """
    import os

    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass

    api_key = os.environ.get("FINNHUB_API_KEY")
    if not api_key:
        logger.info("finnhub /news poller: FINNHUB_API_KEY unset; skipping")
        return

    def _loop() -> None:
        logger.info(
            "finnhub /news poller armed: interval=%ds lookback=%ds",
            interval_sec, lookback_sec,
        )
        hb_polls = 0
        hb_inserted = 0
        hb_every = max(1, 600 // max(interval_sec, 1))
        while True:
            time.sleep(interval_sec)
            try:
                n = _finnhub_poll_once(db_path, api_key, lookback_sec)
            except Exception as e:  # noqa: BLE001
                logger.warning("finnhub /news poll crashed: %s", e)
                continue
            hb_polls += 1
            if n > 0:
                hb_inserted += n
                status.record_event(datetime.now(UTC).isoformat(), count=n)
                logger.info("finnhub /news poll: inserted=%d", n)
            if hb_polls >= hb_every:
                logger.info(
                    "finnhub /news heartbeat: polls=%d inserted=%d "
                    "(last %dm)",
                    hb_polls, hb_inserted, (hb_polls * interval_sec) // 60,
                )
                hb_polls = 0
                hb_inserted = 0

    t = threading.Thread(
        target=_loop, name="news-finnhub-poller", daemon=True,
    )
    t.start()


def _rotate_ws_key_to_next() -> tuple[str, str]:
    """Advance the rotation index and force the live stream to close
    so the supervisor's reconnect loop picks up the new key via
    `_factory`. Returns (old_label, new_label) for logging.
    """
    pool = _WS_KEY_STATE["candidates"]
    if len(pool) <= 1:
        return (pool[0][0] if pool else "none",
                pool[0][0] if pool else "none")
    old_idx = _WS_KEY_STATE["index"]
    new_idx = (old_idx + 1) % len(pool)
    _WS_KEY_STATE["index"] = new_idx
    _WS_KEY_STATE["rotations"] += 1
    old_label = pool[old_idx][0]
    new_label = pool[new_idx][0]

    # Signal the live stream to close. alpaca-py's NewsDataStream
    # inherits a stop_ws() that queues a close on the ws's own event
    # loop; safe to call from a different thread.
    stream = _WS_KEY_STATE["stream_ref"][0]
    if stream is not None:
        try:
            stream.stop_ws()
        except Exception as e:  # noqa: BLE001
            # If stop_ws fails the supervisor will still reconnect on
            # the next natural error; just note it and move on.
            logger.warning("stop_ws failed during rotation: %s", e)
    return (old_label, new_label)


def _start_ws_watchdog_thread(*, stale_warn_sec: int, rotate: bool = True) -> None:
    """Watchdog for the Alpaca news ws. Logs a WARNING when the socket
    has gone this many seconds without delivering a frame, so a silent
    socket (fiscal.ai paper tier has done this to us) can't masquerade
    as a quiet news window. Sampled from the single-slot module
    _WS_LAST_FRAME_AT that _on_news stamps on every frame.

    When `rotate` is True and the candidate pool has >1 entries, the
    watchdog also advances `_WS_KEY_STATE` to the next key on the first
    silent-threshold crossing, so a persistently dead key doesn't
    strand the socket. Only one rotation per silent streak - the
    `warned` latch gates it until a frame lands on the new key (or
    the next streak crosses the threshold on that key too).
    """
    check_sec = max(30, stale_warn_sec // 4)

    def _loop() -> None:
        logger.info(
            "news ws watchdog armed: stale_warn=%ds check_every=%ds "
            "rotate=%s pool_size=%d",
            stale_warn_sec, check_sec, rotate,
            len(_WS_KEY_STATE["candidates"]),
        )
        warned = False
        while True:
            time.sleep(check_sec)
            last = _WS_LAST_FRAME_AT[0]
            if last is None:
                continue
            silence = (datetime.now(UTC) - last).total_seconds()
            if silence >= stale_warn_sec:
                if not warned:
                    cur = _WS_KEY_STATE["candidates"][
                        _WS_KEY_STATE["index"]
                    ][0] if _WS_KEY_STATE["candidates"] else "?"
                    logger.warning(
                        "news ws silent for %ds on key=%s (threshold=%ds). "
                        "Socket may be dead or Alpaca is not pushing - "
                        "REST poller is covering the gap.",
                        int(silence), cur, stale_warn_sec,
                    )
                    if rotate and len(_WS_KEY_STATE["candidates"]) > 1:
                        old_label, new_label = _rotate_ws_key_to_next()
                        logger.warning(
                            "news ws rotating key %s -> %s "
                            "(rotation #%d)",
                            old_label, new_label,
                            _WS_KEY_STATE["rotations"],
                        )
                        # Reset the frame clock so we give the new key
                        # a full stale_warn_sec window to prove itself
                        # before the next rotation decision.
                        _WS_LAST_FRAME_AT[0] = datetime.now(UTC)
                    warned = True
            elif warned:
                logger.info(
                    "news ws recovered: last frame %ds ago", int(silence),
                )
                warned = False

    t = threading.Thread(target=_loop, name="news-ws-watchdog", daemon=True)
    t.start()


def run_bus_writer(bus_url: str) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        force=True,
    )
    from alpaca.data.live.news import NewsDataStream

    from agentic_investor.config import get_settings
    from agentic_investor.experiments._bus_purge import start_purge_thread
    from agentic_investor.experiments._bus_stream import (
        BusStatus,
        run_with_reconnect,
    )
    from agentic_investor.flags import flags

    s = get_settings()
    db_path = bus_path_from_url(bus_url)
    init_bus_table(db_path)
    status = BusStatus.open(db_path)
    logger.info("news bus writer starting -> %s", db_path)

    # TTL purge: drop bus_events older than NEWS_BUS_TTL_HOURS (default
    # 4h - 4x the STALE cutoff used by the decision engine's
    # render_batch_context, comfortable margin). Sweeps every 5 min.
    news_bus_ttl_h = flags.NEWS_BUS_TTL_HOURS

    def _purge_bus(conn):
        # Use ts_received (writer-side clock, always sane) rather than
        # ts_published (which is provider-set, occasionally weird).
        from datetime import UTC, datetime, timedelta
        cutoff = (
            datetime.now(UTC) - timedelta(hours=news_bus_ttl_h)
        ).isoformat()
        cur = conn.execute(
            "DELETE FROM bus_events WHERE ts_received < ?", (cutoff,),
        )
        return cur.rowcount

    start_purge_thread(
        db_path, _purge_bus,
        interval_sec=300.0,  # 5 min
        label="news_bus",
    )

    # Also purge the news_articles + vec_news store owned by tools/
    # news.py (post-#146). Uses NEWS_STORE_TTL_DAYS, default 30 (news
    # recency for RAG matters most in the near term; older articles are
    # diluted by fresher signal anyway).
    news_store_ttl_days = flags.NEWS_STORE_TTL_DAYS
    news_store_path = Path(s.news_store_path)

    def _purge_news_store(conn):
        # Two-table cleanup: DELETE metadata rows first, then remove
        # their vec_news counterparts by joined-on internal_id. Doing it
        # in one transaction is fine since the writer thread owns the
        # only other lock and it's tiny per-insert.
        from datetime import UTC, datetime, timedelta
        cutoff = (
            datetime.now(UTC) - timedelta(days=news_store_ttl_days)
        ).isoformat()
        # Collect internal_ids we're about to delete so vec_news can drop
        # them by rowid (sqlite-vec vec0 tables don't support subquery
        # DELETE the same way regular tables do).
        rows = conn.execute(
            "SELECT internal_id FROM news_articles WHERE published_at < ?",
            (cutoff,),
        ).fetchall()
        if not rows:
            return 0
        ids = [r[0] for r in rows]
        # DELETE metadata first
        placeholders = ",".join("?" * len(ids))
        conn.execute(
            f"DELETE FROM news_articles WHERE internal_id IN ({placeholders})",
            ids,
        )
        # DELETE vec rows one-by-one; vec0 accepts single-rowid DELETEs.
        for iid in ids:
            conn.execute("DELETE FROM vec_news WHERE rowid = ?", (iid,))
        return len(ids)

    # The news store is a separate sqlite file with a vec0 virtual table,
    # so each purge connection needs sqlite_vec.load() before it can
    # touch vec_news. start_purge_thread opens its own connection per
    # sweep so no cross-file locking.
    import sqlite_vec

    def _load_vec(conn):
        conn.enable_load_extension(True)
        sqlite_vec.load(conn)
        conn.enable_load_extension(False)

    if news_store_path.exists():
        start_purge_thread(
            news_store_path, _purge_news_store,
            interval_sec=3600.0,  # once an hour is plenty for a days-TTL
            label="news_store",
            conn_setup=_load_vec,
        )
    else:
        logger.info(
            "news store path not present yet (%s); skipping TTL thread",
            news_store_path,
        )

    # Build the ws candidate pool once; the preferred key is index 0,
    # and the watchdog advances the index on prolonged silence.
    candidates = _resolve_ws_candidates(
        suffix=flags.NEWS_WS_KEY_SUFFIX,
        primary_key=s.alpaca_api_key,
        primary_secret=s.alpaca_api_secret,
    )
    _WS_KEY_STATE["candidates"] = candidates
    _WS_KEY_STATE["index"] = 0
    initial_label = candidates[0][0] if candidates else "none"
    _WS_KEY_STATE["exclude_slot"][0] = (
        initial_label if initial_label != "primary" else ""
    )
    logger.info(
        "news ws candidate pool: %s (preferred=%s)",
        [c[0] for c in candidates], initial_label,
    )

    # REST poller: supplements the ws tier (fiscal.ai only on paper)
    # with Benzinga items pulled via REST. Keyed on arm B..I creds so
    # we don't share whatever key the ws is currently using. The
    # exclude slot is re-read each tick so a rotation during the day
    # takes effect on the very next REST poll.
    rest_poll_sec = int(flags.NEWS_REST_POLL_SEC)
    if rest_poll_sec > 0:
        _start_rest_poll_thread(
            db_path, status,
            interval_sec=rest_poll_sec,
            lookback_sec=int(flags.NEWS_REST_LOOKBACK_SEC),
            exclude_key_slot=_WS_KEY_STATE["exclude_slot"],
        )

    # Finnhub /news: third source on the bus. ~40% headline overlap
    # with Alpaca-Benzinga (dedupe by (headline, ts_published) handles
    # it) but doubles our effective surface on the remaining ~60%.
    finnhub_poll_sec = int(flags.NEWS_FINNHUB_POLL_SEC)
    if finnhub_poll_sec > 0:
        _start_finnhub_poll_thread(
            db_path, status,
            interval_sec=finnhub_poll_sec,
            lookback_sec=int(flags.NEWS_FINNHUB_LOOKBACK_SEC),
        )

    async def _on_news(item) -> None:
        symbols = list(getattr(item, "symbols", None) or [])
        published = getattr(item, "created_at", None) or datetime.now(UTC)
        ts_pub = str(published)
        now = datetime.now(UTC)
        ts_recv = now.isoformat()
        _WS_LAST_FRAME_AT[0] = now
        _insert_bus_event(
            db_path,
            ts_received=ts_recv,
            ts_published=ts_pub,
            symbols=symbols,
            headline=str(getattr(item, "headline", "")),
            summary=str(getattr(item, "summary", "")),
            url=str(getattr(item, "url", "")),
            source=str(getattr(item, "source", "")),
        )
        status.record_event(ts_pub)

    ws_stale_warn_sec = int(flags.NEWS_WS_STALE_WARN_SEC)
    if ws_stale_warn_sec > 0:
        _start_ws_watchdog_thread(stale_warn_sec=ws_stale_warn_sec)

    def _factory():
        pool = _WS_KEY_STATE["candidates"]
        label, k, sec = pool[_WS_KEY_STATE["index"] % len(pool)]
        _WS_KEY_STATE["exclude_slot"][0] = (
            label if label != "primary" else ""
        )
        stream = NewsDataStream(api_key=k, secret_key=sec)
        _WS_KEY_STATE["stream_ref"][0] = stream
        logger.info("news ws writer using key=%s", label)
        return stream

    def _run(stream):
        stream.subscribe_news(_on_news, "*")
        stream.run()

    def _backfill(before_ts_iso, now_iso):
        n = _backfill_news_since(db_path, before_ts_iso, now_iso)
        if n > 0:
            status.record_event(now_iso, count=n)
        return n

    return run_with_reconnect(
        stream_factory=_factory,
        run_stream=_run,
        on_reconnect=_backfill,
        status=status,
        label="news-bus",
    )


class SharedBusStream:
    """Duck-types NewsDataStream: subscribe_news + run.

    Each reader tracks its own last-seen id so N arms polling the same
    bus each get every headline exactly once.
    """

    def __init__(
        self,
        bus_url: str,
        *,
        poll_interval: float = _READER_POLL_INTERVAL_SEC,
    ):
        self._url = bus_url
        self._poll = poll_interval
        self._callback = None
        self._stop = threading.Event()
        self._last_id = 0

    def subscribe_news(self, cb, *_symbols) -> None:
        # Writer already subscribes to "*"; NewsStreamer's own dedup +
        # fanout decides which tickers reach the arm's decision pipeline.
        self._callback = cb

    def stop(self) -> None:
        self._stop.set()

    def run(self) -> None:
        if self._callback is None:
            raise RuntimeError(
                "SharedBusStream.run called before subscribe_news"
            )
        db_path = bus_path_from_url(self._url)
        deadline = time.monotonic() + _READER_STARTUP_WAIT_SEC
        while not db_path.exists() and time.monotonic() < deadline:
            if self._stop.wait(0.5):
                return
        if not db_path.exists():
            raise FileNotFoundError(
                f"news bus DB never appeared: {db_path}"
            )
        # NewsStreamer._on_news is async, so we need an event loop.
        loop = asyncio.new_event_loop()
        try:
            asyncio.set_event_loop(loop)
            self._poll_loop(db_path, loop)
        finally:
            loop.close()

    def _poll_loop(self, db_path: Path, loop) -> None:
        while not self._stop.is_set():
            rows = self._fetch_new_rows(db_path)
            for row in rows:
                id_, _ts_recv, ts_pub, symj, headline, summary, url, source = row
                try:
                    symbols = json.loads(symj) if symj else []
                except json.JSONDecodeError:
                    symbols = []
                item = _BusItem(
                    symbols=[str(x) for x in symbols],
                    headline=headline,
                    summary=summary,
                    created_at=ts_pub,
                    url=url,
                    source=source,
                )
                loop.run_until_complete(self._callback(item))
                self._last_id = id_
            if self._stop.wait(self._poll):
                return

    def _fetch_new_rows(self, db_path: Path) -> list[tuple]:
        try:
            with sqlite3.connect(str(db_path)) as conn:
                return conn.execute(
                    "SELECT id, ts_received, ts_published, symbols_json, "
                    "headline, summary, url, source "
                    "FROM bus_events WHERE id > ? ORDER BY id",
                    (self._last_id,),
                ).fetchall()
        except sqlite3.OperationalError as e:
            # Writer may be mid-init; next poll retries.
            logger.debug("news bus poll transient error: %s", e)
            return []
