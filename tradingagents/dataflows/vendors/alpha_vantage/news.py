import json
from datetime import UTC, date, datetime, timedelta

from tradingagents.dataflows.config import get_config
from tradingagents.dataflows.date_window import NEW_YORK, ny_day_start, withhold_undisclosed_trades
from tradingagents.dataflows.errors import VendorUnavailableError
from tradingagents.dataflows.vendors.alpha_vantage.common import (
    _make_api_request,
)


def _news_window(start_date, end_date, **params):
    start = ny_day_start(date.fromisoformat(start_date))
    stop = ny_day_start(date.fromisoformat(end_date) + timedelta(days=1))
    raw = _make_api_request(
        "NEWS_SENTIMENT",
        {**params, "time_from": start.strftime("%Y%m%dT%H%M"), "time_to": stop.strftime("%Y%m%dT%H%M")},
    )
    try:
        data = json.loads(raw) if isinstance(raw, str) else raw
        feed = data["feed"]
        if not isinstance(feed, list):
            raise ValueError("invalid feed")
    except (KeyError, TypeError, ValueError) as exc:
        raise VendorUnavailableError("Alpha Vantage returned no valid timestamped news feed") from exc
    eligible = []
    missing = 0
    for item in feed:
        try:
            published = datetime.strptime(item["time_published"], "%Y%m%dT%H%M%S").replace(tzinfo=UTC)
        except (KeyError, TypeError, ValueError):
            missing += 1
            continue
        if start <= published < stop:
            eligible.append({**item, "published_at_new_york": published.astimezone(NEW_YORK).isoformat()})
    return {
        **data, "feed": eligible, "items": str(len(eligible)),
        "publication_window_new_york": [start_date, end_date],
        "undated_items_excluded": missing,
    }


def get_news(ticker, start_date, end_date) -> dict[str, str] | str:
    """Returns live and historical market news & sentiment data from premier news outlets worldwide.

    Covers stocks, cryptocurrencies, forex, and topics like fiscal policy, mergers & acquisitions, IPOs.

    Args:
        ticker: Stock symbol for news articles.
        start_date: Start date for news search.
        end_date: End date for news search.

    Returns:
        Dictionary containing news sentiment data or JSON string.
    """

    return _news_window(
        start_date, end_date, tickers=ticker, limit=str(get_config()["news_article_limit"]),
    )


def get_global_news(
    as_of_date, look_back_days: int | None = None, limit: int | None = None
) -> dict[str, str] | str:
    """Returns global market news & sentiment data without ticker-specific filtering.

    Covers broad market topics like financial markets, economy, and more.

    Args:
        as_of_date: Current date in yyyy-mm-dd format.
        look_back_days: Number of days to look back; ``None`` uses
            ``global_news_lookback_days`` from the active config.
        limit: Maximum number of articles; ``None`` uses
            ``global_news_article_limit`` from the active config.

    Returns:
        Dictionary containing global news sentiment data or JSON string.
    """
    config = get_config()
    if look_back_days is None:
        look_back_days = config["global_news_lookback_days"]
    if limit is None:
        limit = config["global_news_article_limit"]

    start = date.fromisoformat(as_of_date) - timedelta(days=look_back_days)
    return _news_window(
        start.isoformat(), as_of_date,
        topics="financial_markets,economy_macro,economy_monetary", limit=str(limit),
    )


def get_insider_transactions(
    symbol: str, as_of_date: str | None = None
) -> dict[str, str] | str:
    """Returns latest and historical insider transactions by key stakeholders.

    Covers transactions by founders, executives, board members, etc.

    Args:
        symbol: Ticker symbol. Example: "IBM".
        as_of_date: The analysis date (yyyy-mm-dd); a past one withholds them.

    Returns:
        Dictionary containing insider transaction data or JSON string.
    """

    withheld = withhold_undisclosed_trades(as_of_date, symbol)
    if withheld:
        return withheld
    return _make_api_request("INSIDER_TRANSACTIONS", {"symbol": symbol})
