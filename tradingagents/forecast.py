"""Shared forecast settings and probability-based exposure sizing."""

import math
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from enum import StrEnum
from functools import lru_cache
from numbers import Integral

import exchange_calendars
import pandas as pd

from tradingagents.dataflows.date_window import NEW_YORK


DEFAULT_FORECAST_HORIZON = 5


class GraphMode(StrEnum):
    FULL = "full"
    RESEARCH = "research"


def validate_forecast_horizon(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError("forecast_horizon must be a positive integer in trading days")
    return int(value)


# Daily feeds for foreign listings use the exchange's session label.
_EXCHANGE_SUFFIXES = {
    "TO": "XTSE", "V": "XTSX", "L": "XLON", "DE": "XETR", "F": "XFRA",
    "PA": "XPAR", "AS": "XAMS", "SW": "XSWX", "MI": "XMIL", "MC": "XMAD",
    "ST": "XSTO", "CO": "XCSE", "HE": "XHEL", "OL": "XOSL", "AX": "XASX",
    "NZ": "XNZE", "T": "XTKS", "HK": "XHKG", "SS": "XSHG", "SZ": "XSHG",
    "KS": "XKRX", "KQ": "XKRX", "TW": "XTAI", "TWO": "XTAI", "SI": "XSES",
    "NS": "XBOM", "BO": "XBOM", "SA": "BVMF", "MX": "XMEX", "JO": "XJSE",
}


@dataclass(frozen=True)
class ForecastDates:
    trade_date: str
    entry_date: str
    exit_date: str
    market_data_end_date: str

    @property
    def information_cutoff_date(self) -> str:
        return (date.fromisoformat(self.entry_date) - timedelta(days=1)).isoformat()

    def state_fields(self) -> dict[str, str]:
        return {
            "trade_date": self.trade_date,
            "entry_date": self.entry_date,
            "exit_date": self.exit_date,
            "information_cutoff_date": self.information_cutoff_date,
            "market_data_end_date": self.market_data_end_date,
        }


@lru_cache(maxsize=32)
def _session_calendar(name: str, year: int, end_year: int):
    return exchange_calendars.get_calendar(
        name, start=f"{year - 1}-01-01", end=f"{end_year}-12-31"
    )


def resolve_forecast_dates(
    ticker: str, trade_date: str, horizon: int, asset_type: str = "stock",
    *, now: datetime | None = None,
) -> ForecastDates:
    """Schedule a forecast by exchange sessions and an inclusive New York cutoff."""
    horizon = validate_forecast_horizon(horizon)
    now = now or datetime.now(UTC)
    analysis = date.fromisoformat(trade_date)
    # Continuous markets use New York calendar days for the forecast schedule.
    if asset_type == "crypto":
        entry = analysis + timedelta(days=1)
        last_closed = min(analysis, now.astimezone(NEW_YORK).date() - timedelta(days=1))
        return ForecastDates(
            trade_date, entry.isoformat(), (entry + timedelta(days=horizon)).isoformat(),
            last_closed.isoformat(),
        )
    name = _EXCHANGE_SUFFIXES.get(ticker.upper().rpartition(".")[2], "XNYS")
    end_year = (analysis + timedelta(days=2 * horizon + 30)).year
    calendar = _session_calendar(name, analysis.year, end_year)
    entry = calendar.date_to_session(pd.Timestamp(analysis + timedelta(days=1)), direction="next")
    exit_day = calendar.session_offset(entry, horizon)
    last_closed = calendar.previous_session(entry)
    while calendar.session_close(last_closed) > now:
        last_closed = calendar.previous_session(last_closed)
    return ForecastDates(
        trade_date, entry.date().isoformat(), exit_day.date().isoformat(),
        last_closed.date().isoformat(),
    )


def probability_to_weight(probability_up: float) -> float:
    """Map a forecast to signed exposure via the standard normal CDF."""
    if not 0 <= probability_up <= 1:
        raise ValueError("Upside probability must be between 0 and 1")
    if probability_up in (0, 1):
        return 2 * probability_up - 1
    z = (probability_up - 0.5) / math.sqrt(probability_up * (1 - probability_up))
    return math.erf(z / math.sqrt(2))


def rating_from_probability(probability_up: float) -> str:
    """Preserve the decision interface for a directional forecast."""
    if probability_up > 0.5:
        return "Buy"
    if probability_up < 0.5:
        return "Sell"
    return "Hold"
