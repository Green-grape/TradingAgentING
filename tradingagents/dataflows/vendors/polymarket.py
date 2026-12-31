"""Polymarket prediction-market vendor.

Surfaces market-implied probabilities for forward-looking events (Fed
decisions, recession, elections, geopolitics, crypto) to the news analyst, as a
complement to news (what happened) and FRED macro data (where things stand):
what the crowd actually prices to happen next.

Uses Polymarket's public Gamma API for market discovery and live quotes, and
its Data API v2 for historical trades and prices.
"""
import json
import logging
import math
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime, timedelta
from itertools import repeat

import requests

from tradingagents.dataflows.date_window import is_historical, ny_day_start, to_utc

logger = logging.getLogger(__name__)

GAMMA_BASE = "https://gamma-api.polymarket.com"
DATA_BASE = "https://data-api.polymarket.com/v2"

# Network timeout (seconds), consistent with the other vendors.
REQUEST_TIMEOUT = 30

# Default number of markets to return, ranked by traded volume.
DEFAULT_LIMIT = 6
HISTORICAL_SEARCH_PAGES = 5
HISTORICAL_TRADE_PAGES = 200


def _request(path: str, params: dict, *, base: str = GAMMA_BASE, client=requests) -> dict:
    response = client.get(f"{base}/{path}", params=params, timeout=REQUEST_TIMEOUT)
    response.raise_for_status()
    return response.json()


def _parse_json_list(value) -> list:
    """Gamma encodes ``outcomes``/``outcomePrices`` as JSON-string arrays."""
    if isinstance(value, list):
        return value
    try:
        return json.loads(value)
    except (json.JSONDecodeError, TypeError):
        return []


def _is_forward_looking(market: dict, now: datetime) -> bool:
    """Keep only open markets that resolve in the future.

    ``closed`` is the reliable resolved flag (``active`` stays True even for
    settled markets), and a past ``endDate`` means the event already resolved —
    either way it is not a forward-looking signal.
    """
    if market.get("closed"):
        return False
    end_date = market.get("endDate")
    if end_date:
        try:
            if datetime.fromisoformat(end_date.replace("Z", "+00:00")) < now:
                return False
        except ValueError:
            pass
    return bool(_parse_json_list(market.get("outcomePrices"))) and bool(
        _parse_json_list(market.get("outcomes"))
    )


def _odds(prob: float) -> str:
    """A probability as a percentage; within 1% of 0 or 100 its distance from
    there keeps two significant digits, so 0.05% is not 0% and 99.95% not 100%."""
    def decimals(distance: float) -> int:
        return 1 - math.floor(math.log10(distance))

    if 0 < prob < 0.01:
        percent = prob * 100
        return f"{percent:.{decimals(percent)}f}".rstrip("0").rstrip(".") + "%"
    if 0.99 < prob < 1:
        distance = (1 - prob) * 100
        return f"{100 - distance:.{decimals(distance)}f}".rstrip("0").rstrip(".") + "%"
    return f"{prob:.0%}"


def _market_time(value: str | None) -> datetime | None:
    try:
        return to_utc(datetime.fromisoformat(value)) if value else None
    except ValueError:
        return None


def _historical_candidates(topic: str, cutoff: datetime) -> list[dict]:
    candidates = {}
    for page in range(1, HISTORICAL_SEARCH_PAGES + 1):
        result = _request("public-search", {
            "q": topic, "events_status": "closed", "keep_closed_markets": 1,
            "limit_per_type": 50, "page": page,
        })
        for event in result.get("events") or []:
            for market in event.get("markets") or []:
                condition = market.get("conditionId")
                if not condition or condition in candidates:
                    continue
                created = _market_time(market.get("createdAt"))
                opened = _market_time(market.get("startDate")) or created
                closed = _market_time(market.get("closedTime"))
                if not created or created > cutoff or opened > cutoff:
                    continue
                if (closed and closed <= cutoff) or (market.get("closed") and not closed):
                    continue
                tokens = _parse_json_list(market.get("clobTokenIds"))
                outcomes = _parse_json_list(market.get("outcomes"))
                if tokens and len(tokens) == len(outcomes):
                    candidates[condition] = market
        if not (result.get("pagination") or {}).get("hasMore"):
            break
    return list(candidates.values())


def _historical_volume(market: dict, cutoff_ts: int) -> float | None:
    """Sum each indexed taker fill at or before the cutoff, including the last page."""
    condition = market["conditionId"]
    # The condition feed only serves the latest three years.
    opened = _market_time(market.get("startDate")) or _market_time(market["createdAt"])
    if opened < datetime.now(UTC) - timedelta(days=3 * 365):
        return None

    params = {"condition": condition, "limit": 1000, "taker_only": "true"}
    seen_cursors = set()
    volume = 0.0
    try:
        with requests.Session() as session:
            for _ in range(HISTORICAL_TRADE_PAGES):
                result = _request("trades", params, base=DATA_BASE, client=session)
                volume += math.fsum(
                    float(trade["size"]) for trade in result["data"] or []
                    if trade["timestamp"] <= cutoff_ts
                )
                pagination = result["pagination"]
                cursor = pagination.get("next_cursor")
                if not cursor and not pagination.get("has_more"):
                    return volume
                if not cursor or cursor in seen_cursors:
                    break
                seen_cursors.add(cursor)
                params["cursor"] = cursor
    except (requests.RequestException, KeyError, TypeError, ValueError) as exc:
        logger.warning("Polymarket trade history failed for %s: %s", condition, exc)
        return None
    logger.warning("Polymarket trade pagination did not finish for %s", condition)
    return None


def _historical_odds(market: dict, cutoff_ts: int) -> str:
    token = _parse_json_list(market["clobTokenIds"])[0]
    outcome = _parse_json_list(market["outcomes"])[0]
    try:
        result = _request("prices-history", {"token_id": token, "as_of": cutoff_ts}, base=DATA_BASE)
        point = max(
            (point for point in result.get("data") or []
             if point["timestamp"] <= cutoff_ts and point.get("resolution_seconds") != 0),
            key=lambda point: point["timestamp"],
            default=None,
        )
        if point is not None:
            prob = float(point["price"])
            if 0 <= prob <= 1:
                observed = datetime.fromtimestamp(point["timestamp"], UTC)
                return f"{outcome} {_odds(prob)} (observed {observed:%Y-%m-%d %H:%M UTC})"
    except (requests.RequestException, KeyError, TypeError, ValueError) as exc:
        logger.warning("Polymarket price history failed for token %s: %s", token, exc)
    return "Historical odds unavailable"


def _get_historical_markets(topic: str, limit: int, as_of_date: date) -> str:
    cutoff = ny_day_start(as_of_date + timedelta(days=1)) - timedelta(seconds=1)
    cutoff_ts = int(cutoff.timestamp())
    candidates = _historical_candidates(topic, cutoff)
    with ThreadPoolExecutor(max_workers=8) as pool:
        volumes = list(pool.map(_historical_volume, candidates, repeat(cutoff_ts)))
    ranked = [
        (volume, market) for volume, market in zip(volumes, candidates, strict=True)
        if volume is not None and volume > 0
    ]
    ranked.sort(key=lambda row: row[0], reverse=True)

    lines = [
        f'## Polymarket prediction markets: "{topic}"',
        f"Historical as of {as_of_date} (America/New_York), through {cutoff:%Y-%m-%d %H:%M:%S UTC}. "
        f"Ranked by cumulative "
        "indexed taker trade size (estimated historical volumeNum, in shares). "
        f"Candidates come from up to {HISTORICAL_SEARCH_PAGES} pages of the current Gamma search.",
    ]
    unavailable = volumes.count(None)
    if unavailable:
        lines.append(f"Trade history was incomplete or unavailable for {unavailable} candidate markets.")
    lines.append("")
    if not ranked:
        lines.append("No matching markets with usable trade volume by the cutoff.")
    for volume, market in ranked[:limit]:
        lines.append(
            f"- **{market.get('question')}** — {_historical_odds(market, cutoff_ts)} "
            f"({volume:,.6f} shares)"
        )
    return "\n".join(lines) + "\n"


def get_prediction_markets(topic: str, limit: int | None = None, as_of_date: str | None = None) -> str:
    """Return live or historical prediction-market probabilities for an event topic.

    Args:
        topic: Event keyword(s), e.g. "Fed rate cut", "recession 2026",
            "US election", or a sector/company event.
        limit: Max markets to return (ranked by traded volume); ``None`` uses
            DEFAULT_LIMIT.
        as_of_date: The analysis date (YYYY-MM-DD or YYYYMMDD). Historical
            dates use a cutoff at the end of the day in America/New_York.

    Returns:
        A markdown report of the most-traded markets matching the topic that
        were open at the analysis cutoff.
    """
    analysis_date = date.fromisoformat(as_of_date) if as_of_date else None
    if limit is None:
        limit = DEFAULT_LIMIT

    try:
        if analysis_date and is_historical(analysis_date.isoformat()):
            return _get_historical_markets(topic, limit, analysis_date)
        data = _request("public-search", {"q": topic, "limit_per_type": 20})
    except requests.RequestException as e:
        logger.warning("Polymarket search failed for %r: %s", topic, e)
        return (
            f"Polymarket data is currently unavailable (network error: {e}). "
            f"Proceed without prediction-market signal for '{topic}'."
        )

    now = datetime.now(UTC)
    candidates = [
        m
        for event in data.get("events", [])
        for m in event.get("markets", [])
        if _is_forward_looking(m, now)
    ]
    candidates.sort(key=lambda m: m.get("volumeNum") or 0, reverse=True)

    header = (
        f'## Polymarket prediction markets: "{topic}"\n'
        f"Live, market-implied probabilities (higher traded volume = deeper, "
        f"more reliable). A probability is the crowd's priced odds of the event, "
        f"not a forecast you should take as certain.\n\n"
    )

    if not candidates:
        return header + (
            f"No open prediction markets matched '{topic}'. Polymarket coverage "
            f"is concentrated in macro, political, geopolitical, and crypto "
            f"events; a specific equity may have none."
        )

    lines = []
    for m in candidates[:limit]:
        prices = _parse_json_list(m.get("outcomePrices"))
        outcomes = _parse_json_list(m.get("outcomes"))
        try:
            prob = float(prices[0])
        except (ValueError, IndexError):
            continue
        label = outcomes[0] if outcomes else "Yes"
        volume = m.get("volumeNum") or 0
        end_date = (m.get("endDate") or "")[:10]
        wk = m.get("oneWeekPriceChange")
        wk_str = (
            f", 1-week {wk * 100:+.1f}pp"
            if isinstance(wk, (int, float)) and wk
            else ""
        )
        lines.append(
            f"- **{m.get('question')}** — {label} {_odds(prob)} "
            f"(${volume:,.0f} volume, resolves {end_date}{wk_str})"
        )

    return header + "\n".join(lines) + "\n"
