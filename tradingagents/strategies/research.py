"""Point-in-time checks for the US strategy review. No trade labels or realized prices."""

from functools import lru_cache
from typing import Literal

import pandas as pd
from pydantic import Field

from tradingagents.agents.schemas import ResearchForecast
from tradingagents.weight_backtest import TargetWeight

from .supply_chain import _graph
from .v20 import _read

Code = Literal["NONE", "CASH_COVER", "CASH_GAP", "BUYER_UP", "BUYER_DOWN"]
DIRECTION = {"NONE": 0, "CASH_COVER": 1, "CASH_GAP": -1, "BUYER_UP": 1, "BUYER_DOWN": -1}
STARTS = {"2026-10-30": "2026-09-30", "2026-11-30": "2026-10-30"}


class EvidenceForecast(ResearchForecast):
    review_code: Code = Field(
        description="Use NONE unless one dated code from the supplied list materially supports or contradicts the demand thesis. Explain the observation and date in rationale."
    )


class ReviewedTarget(TargetWeight):
    review_code: Code = "NONE"


@lru_cache(maxsize=1)
def _filings():
    return _read("review-filings.csv").set_index(
        ["date", "issuer", "ticker"], verify_integrity=True
    )


def evidence(row):
    """Only admit observations published since the last rebalance and before this cutoff."""
    start = STARTS.get(row.date)
    if start is None:
        return {}
    records = {}
    filings = _filings()
    key = (row.date, row.issuer, row.ticker)
    if key in filings.index:
        r = filings.loc[key]
        if not (r.period <= r.filed < row.date):
            raise ValueError("Invalid filing vintage")
        # Cash flow from operations is not comparable for banking, insurance and REITs.
        if (
            r.filed >= start
            and not 60 <= row.sic <= 67
            and r.income > 0
            and pd.notna(r.operating_cash)
        ):
            desc = (
                f"{r.filed} 공시 {r.source}, {r.period} 기준 TTM 순이익 {r.income / 1e6:,.2f}, "
                f"영업현금흐름 {r.operating_cash / 1e6:,.2f} (백만 달러)"
            )
            if r.operating_cash < r.income:
                records["CASH_GAP"] = (
                    desc + " · 순이익보다 영업현금흐름이 작음. 일시적 운전자본 변동 가능."
                )
            elif 0 <= r.investment < r.operating_cash:
                records["CASH_COVER"] = (
                    desc + f", 투자 지출 {r.investment / 1e6:,.2f} · 현금 전환과 투자 후 잔액 양호."
                )
    links = _graph("customer-signals")
    recent = (
        links[
            links.supplier_cik.eq(row.issuer)
            & links.signal_date.between(start, row.date, inclusive="left")
            & links.use_from.le(links.signal_date)
            & links.use_to.ge(row.date)
        ]
        .sort_values("signal_date", ascending=False)
        .drop_duplicates("customer_cik")
    )
    for r in recent.itertuples():
        if r.sales_yoy > 0 and r.accel_pp > 0:
            code = "BUYER_UP"
        elif r.sales_yoy < 0 and r.accel_pp < 0:
            code = "BUYER_DOWN"
        else:
            continue
        records.setdefault(
            code,
            f"{r.signal_date} 고객 {r.customer_ticker} 매출 전년 대비 {r.sales_yoy:+.2f}%, 가속 {r.accel_pp:+.2f}%p · 공급사 수주 전환 미확인.",
        )
    return records


def customer_strength(row):
    if "customer" in row:
        return row.customer
    return _filings().loc[(row.date, row.issuer, row.ticker), "customer"]
