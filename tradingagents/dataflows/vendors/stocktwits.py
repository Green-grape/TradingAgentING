"""StockTwits symbol messages from saved pages and the public stream."""

from __future__ import annotations

import contextlib
import html
import http.client
import json
import logging
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from functools import lru_cache
from pathlib import Path
from urllib.request import Request, urlopen

from tradingagents.dataflows.config import get_config
from tradingagents.dataflows.date_window import NEW_YORK, coverage_gap, ny_date, ny_day_start, to_utc
from tradingagents.dataflows.symbols import crypto_base, safe_ticker_component

logger = logging.getLogger(__name__)

_API = "https://api.stocktwits.com/api/2/streams/symbol/{ticker}.json"
_UA = "tradingagents/0.2 (+https://github.com/TauricResearch/TradingAgents)"
_PROJECT_ROOT = Path(__file__).resolve().parents[3]
_HISTORICAL_PAGE_SIZE = 30
_EARLIEST = datetime.min.replace(tzinfo=UTC)
_LATEST = datetime.max.replace(tzinfo=UTC)


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _timestamp(raw) -> datetime | None:
    if isinstance(raw, str) and ("T" in raw or " " in raw):
        with contextlib.suppress(ValueError, OverflowError):
            return to_utc(datetime.fromisoformat(raw.replace("Z", "+00:00")))
    return None


def _created_at(message) -> datetime | None:
    """Parse a message's ISO 8601 ``created_at``; None when missing or malformed."""
    return _timestamp(message.get("created_at"))


def _within_window(messages, start, end):
    """Keep dated publications between the inclusive UTC bounds."""
    return [m for m in messages if (stamp := _created_at(m)) is not None and start <= stamp <= end]


def _body(message) -> str:
    """The message text; the API serves it HTML-escaped (``&amp;``, ``&#39;``)."""
    body = message.get("body")
    return html.unescape(body) if isinstance(body, str) else ""


def _stocktwits_symbol(ticker: str) -> str:
    """Map a crypto pair to StockTwits' ``<BASE>.X`` convention.

    StockTwits lists crypto as ``BTC.X`` (Yahoo's ``BTC-USD`` form 404s), so any
    crypto symbol resolves to its base plus ``.X``; other symbols pass through
    upper-cased.
    """
    base = crypto_base(ticker)
    return f"{base}.X" if base else ticker.strip().upper()


def _fields(value) -> dict:
    return value if isinstance(value, dict) else {}


def _message_id(value) -> str:
    return str(value) if type(value) in (str, int) else ""


def _sentiment(message):
    return _fields(_fields(message.get("entities")).get("sentiment")).get("basic")


def _username(message):
    return _fields(message.get("user")).get("username", "?")


@dataclass(frozen=True)
class _Archive:
    messages: tuple[dict, ...] = ()
    timestamps: tuple[datetime, ...] = ()
    ids: frozenset[str] = frozenset()
    ranges: tuple[tuple[datetime, datetime], ...] = ()
    problem: str = ""

    def between(self, start, end) -> tuple[dict, ...]:
        return self.messages[
            bisect_left(self.timestamps, start) : bisect_right(self.timestamps, end)
        ]

    def latest_page(self, end) -> tuple[dict, ...]:
        """Reconstruct one symbol-stream page as of the requested end."""
        stop = bisect_right(self.timestamps, end)
        if stop <= _HISTORICAL_PAGE_SIZE:
            return self.messages[:stop]
        start = stop - _HISTORICAL_PAGE_SIZE
        boundary = self.timestamps[start]
        if self.timestamps[start - 1] != boundary:
            return self.messages[start:stop]
        # A page boundary can split posts published in the same second.
        # Select the highest StockTwits IDs at that timestamp before formatting.
        first_tied = bisect_left(self.timestamps, boundary, hi=start)
        after_tied = bisect_right(self.timestamps, boundary, lo=start, hi=stop)

        def stream_id(post):
            ident = post["id"]
            digits = ident.lstrip("0") if ident.isascii() and ident.isdecimal() else ""
            return len(digits), digits

        tied = sorted(self.messages[first_tied:after_tied], key=stream_id, reverse=True)
        return (*tied[: after_tied - start], *self.messages[after_tied:stop])


def _load_archived_stocktwits_messages(symbol: str) -> _Archive:
    root = _PROJECT_ROOT / Path(get_config()["stocktwits_archive_dir"]).expanduser()
    directory = root / symbol
    try:
        # The downloader adds and replaces pages atomically, changing the directory mtime.
        return _read_archive(directory, directory.stat().st_mtime_ns)
    except FileNotFoundError:
        if not root.is_dir():
            return _Archive(problem="historical archive directory missing")
        return _Archive(problem=f"historical archive missing for ${symbol}")
    except OSError as exc:
        logger.warning("StockTwits archive is unreadable for %s: %s", symbol, exc)
        return _Archive(problem="historical archive is unreadable")


@lru_cache(maxsize=4)
def _read_archive(directory: Path, _revision: int) -> _Archive:
    """Index the downloader's numbered JSON pages for one symbol."""
    files = sorted(p for p in directory.iterdir() if p.match("page_*.json"))
    if not files:
        return _Archive(problem=f"historical archive missing for ${directory.name}")

    messages = []
    by_id = {}
    ranges = []
    previous_page, next_cursor = 0, ""
    damaged = False
    for path in files:
        try:
            record = _fields(json.loads(path.read_bytes()))
            response = _fields(record.get("response"))
            posts = response.get("messages")
            status = _fields(response.get("response")).get("status", 200)
            if (
                record.get("ticker") != directory.name
                or status != 200
                or not isinstance(posts, list)
            ):
                raise ValueError("unexpected ticker, response status or messages")
        except (OSError, ValueError, RecursionError) as exc:
            logger.warning("Skipping StockTwits archive page %s: %s", path, exc)
            damaged = True
            next_cursor = ""
            continue

        collected = _timestamp(record.get("collected_at"))
        dated = []
        for post in posts:
            stamp = _created_at(_fields(post))
            if stamp is None:
                continue
            dated.append(stamp)
            ident = _message_id(post.get("id"))
            # Keep only values used by screening and formatting. No reshares or engagement metadata.
            message = {
                "id": ident,
                "created_at": post["created_at"],
                "body": post.get("body"),
                "user": {"username": _username(post)},
                "entities": {"sentiment": {"basic": _sentiment(post)}},
            }
            if not ident:
                messages.append((stamp, message))
            elif ident not in by_id or (collected or _LATEST) < by_id[ident][0]:
                by_id[ident] = (collected or _LATEST, stamp, message)

        page = record.get("page")
        request = _message_id(record.get("request_cursor"))
        cursor = _fields(response.get("cursor"))
        more = cursor.get("more")
        following = _message_id(cursor.get("max")) if more is True else ""
        if (
            type(page) is not int
            or page < 1
            or collected is None
            or "request_cursor" not in record
            or (page == 1) != (record["request_cursor"] is None)
            or (page > 1 and not request)
            or len(dated) != len(posts)
            or type(more) is not bool
            or (more and (not dated or not following or following == request))
            or (dated and max(dated) > collected)
        ):
            logger.warning("Incomplete or malformed StockTwits archive metadata in %s", path)
            damaged = True
            next_cursor = ""
            continue

        # An isolated page proves only its own span. Only a stream head
        # can extend the observed interval forward to its collection time.
        if dated:
            oldest = min(dated)
            newest = collected if page == 1 else max(dated)
            if ranges and page == previous_page + 1 and request and request == next_cursor:
                lower, upper = ranges.pop()
                oldest, newest = min(lower, oldest), max(upper, newest)
            ranges.append((oldest, newest))
        elif page == 1:
            # An empty head gives evidence at collection time, with no known retention horizon.
            ranges.append((collected, collected))
        previous_page, next_cursor = page, following

    messages.extend((stamp, post) for _, stamp, post in by_id.values())
    messages.sort(key=lambda item: item[0])
    return _Archive(
        tuple(post for _, post in messages),
        tuple(stamp for stamp, _ in messages),
        frozenset(by_id),
        tuple(ranges),
        "historical archive has malformed or unreadable records" if damaged else "",
    )


def _fetch_live_stocktwits_messages(symbol: str, timeout: float) -> tuple[list[dict], str]:
    url = _API.format(ticker=symbol)
    req = Request(url, headers={"User-Agent": _UA, "Accept": "application/json"})
    try:
        with urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read())
    except (OSError, http.client.HTTPException) as exc:
        # OSError covers URLError/TimeoutError/connection resets; HTTPException
        # covers chunked-transfer errors (IncompleteRead/BadStatusLine, #1024).
        logger.warning("StockTwits fetch failed for %s: %s", symbol, exc)
        return [], f"live API unavailable ({type(exc).__name__})"
    except (ValueError, RecursionError) as exc:
        logger.warning("Could not decode StockTwits live response for %s: %s", symbol, exc)
        return [], "malformed live API response"

    data = _fields(data)
    posts = data.get("messages")
    if not isinstance(posts, list) or _fields(data.get("response")).get("status", 200) != 200:
        logger.warning("Unexpected StockTwits live response for %s", symbol)
        return [], "malformed live API response"
    valid = [post for post in posts if isinstance(post, dict)]
    if len(valid) != len(posts):
        logger.warning("Skipping malformed StockTwits live records for %s", symbol)
        return valid, "malformed live API records"
    return valid, ""


def _unique_messages(posts):
    seen = set()
    messages = []
    for post in posts:
        ident = _message_id(post.get("id"))
        if ident and ident in seen:
            continue
        if ident:
            seen.add(ident)
        messages.append(post)
    return messages


def _merge_stocktwits_messages(archive, archived, live, start, end, *, dated):
    # Archive duplicates have already been resolved by collection time. An
    # archive copy outside the window still wins if a live timestamp differs.
    messages = [
        *archived,
        *(post for post in live if _message_id(post.get("id")) not in archive.ids),
    ]
    if dated:
        messages = _within_window(messages, start, end)
    # Stable ties for records without IDs. Two stable sorts keep ID ties ascending.
    messages.sort(key=lambda post: _message_id(post.get("id")))
    messages.sort(key=lambda post: _created_at(post) or _EARLIEST, reverse=True)
    return messages


def _covers_window(ranges, start, end) -> bool:
    """Check that the requested interval is inside the union of observed ranges."""
    covered_to = start
    for lower, upper in sorted(ranges):
        if lower > covered_to:
            break
        if upper >= end:
            return True
        covered_to = max(covered_to, upper)
    return False


def fetch_stocktwits_messages(
    ticker: str,
    limit: int = 30,
    timeout: float = 10.0,
    start_date: str | None = None,
    end_date: str | None = None,
    screen=None,
) -> str:
    """Return formatted posts. Windows ending before today in New York are archive-only.

    Dates include the whole New York calendar day. Historical windows filter and screen one
    reconstructed archive page. A live window with a start before today also
    reads the archive. With no dates the public stream is the only source.
    """
    try:
        symbol = safe_ticker_component(_stocktwits_symbol(ticker))
        start = (
            ny_day_start(date.fromisoformat(start_date))
            if start_date
            else _EARLIEST
        )
        end = (
            ny_day_start(date.fromisoformat(end_date) + timedelta(days=1)) - timedelta(microseconds=1)
            if end_date
            else _LATEST
        )
    except ValueError:
        return "<stocktwits unavailable: invalid symbol or date window>"
    if start > end:
        return "<stocktwits unavailable: invalid date window>"

    now = _utc_now()
    today = ny_day_start(ny_date(now))
    dated = bool(start_date or end_date)
    historical = end < today
    archive = (
        _load_archived_stocktwits_messages(symbol)
        if historical or (start_date and start < today)
        else _Archive()
    )
    archived = archive.latest_page(end) if historical else archive.between(start, end)
    live, live_problem = (
        ([], "") if historical else _fetch_live_stocktwits_messages(symbol, timeout)
    )
    live = _unique_messages(live)
    messages = _merge_stocktwits_messages(archive, archived, live, start, end, dated=dated)

    archive_overlaps = any(lower <= end and upper >= start for lower, upper in archive.ranges)
    mixed = not historical and bool(archived or archive_overlaps)
    source = "Local StockTwits archive" if historical or mixed else "StockTwits live API"
    if mixed:
        source += " + live API"
    provenance = f"Source: {source}"
    if dated:
        window = f"{start_date or 'open'}..{end_date or 'open'}"
        provenance += f"\nRequested window (America/New_York): {window}"
        # The latest stream is newest-first. Its oldest dated item provides
        # evidence of where this particular response reaches back.
        live_times = [_created_at(post) for post in live]
        live_from = min((stamp for stamp in live_times if stamp is not None), default=now)
        ranges = archive.ranges
        if live_times and all(live_times) and not live_problem and live_from <= now:
            ranges = (*ranges, (live_from, now))
        observed_end = now if not end_date or ny_date(end) == ny_date(now) else end
        complete = (
            start <= observed_end
            and not live_problem
            and _covers_window(ranges, start, observed_end)
        )
        if archive.problem and (historical or mixed):
            complete = False
        problems = [
            problem for problem in (archive.problem, live_problem) if problem and not complete
        ]
        if (
            historical
            and not messages
            and archive.ranges
            and (
                end < min(lo for lo, _ in archive.ranges)
                or start > max(hi for _, hi in archive.ranges)
            )
        ):
            problems.append("requested historical window is outside archive coverage")
        coverage = (
            "Complete for the observed stream"
            if complete
            else ("Partial" if messages or archive_overlaps else "Unknown")
        )
        if problems:
            coverage += " (" + ", ".join(problems) + ")"
        provenance += f"\nCoverage: {coverage}"
        if historical or mixed:
            if messages:
                newest, oldest = _created_at(messages[0]), _created_at(messages[-1])
                provenance += (
                    f"\nObserved message dates in window: {ny_date(oldest)}..{ny_date(newest)}"
                )
            if mixed:
                live_count = len(_within_window(live, start, end))
                provenance += (
                    f"\nUnique in-window posts before screening: {len(archived)} archive, "
                    f"{live_count} live, {len(messages)} combined"
                )
        if not messages:
            if complete:
                return f"<no StockTwits messages for ${symbol} within {window}>\n{provenance}"
            reason = ", ".join(problems) or "requested window has a coverage gap"
            if not (historical or mixed or problems) and start_date and end_date:
                gap = coverage_gap(
                    live_times, start_date, end_date, "StockTwits", f"messages about ${symbol}"
                )
                if gap:
                    return f"{gap}\n{provenance}"
            return f"<stocktwits unavailable for {window}: {reason}>\n{provenance}"
    elif live_problem:
        if not messages:
            return f"<stocktwits unavailable: {live_problem}>"
        provenance += f"\nCoverage: Partial ({live_problem})"
    elif not messages:
        return f"<no StockTwits messages found for ${symbol}>"

    return _format_stocktwits_messages(messages, ticker, limit, screen, provenance)


def _format_stocktwits_messages(messages, ticker, limit, screen, provenance) -> str:
    note = ""
    if screen:
        keep, note = screen([_body(m) for m in messages])
        screened = len(messages)
        messages = [m for m, kept in zip(messages, keep, strict=True) if kept]
        if not messages:
            return (
                f"{note}\n\n{provenance}\n\n"
                f"<none of the {screened} StockTwits messages is about ${ticker.upper()}>"
            )

    lines = []
    bullish = bearish = unlabeled = 0
    for m in messages[:limit]:
        stamp = _created_at(m)
        created = stamp.astimezone(NEW_YORK).isoformat() if stamp else ""
        user = _username(m)
        sentiment = _sentiment(m)
        body = _body(m).replace("\n", " ").strip()
        if len(body) > 280:
            body = body[:280] + "…"

        if sentiment == "Bullish":
            bullish += 1
            tag = "Bullish"
        elif sentiment == "Bearish":
            bearish += 1
            tag = "Bearish"
        else:
            unlabeled += 1
            tag = "no-label"
        lines.append(f"[{created} · @{user} · {tag}] {body}")

    total = bullish + bearish + unlabeled
    bull_pct = round(100 * bullish / total) if total else 0
    bear_pct = round(100 * bearish / total) if total else 0
    summary = (
        f"Bullish: {bullish} ({bull_pct}%) · "
        f"Bearish: {bearish} ({bear_pct}%) · "
        f"Unlabeled: {unlabeled} · "
        f"Total: {total} most-recent messages"
    )
    return (
        (f"{note}\n\n" if note else "") + provenance + "\n\n" + summary + "\n\n" + "\n".join(lines)
    )
