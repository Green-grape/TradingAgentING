from datetime import date, timedelta

import pytest

from tradingagents.dataflows.fmp.overview import MarketClient, cash_dividend_window, market_overview
from tradingagents.dataflows.vendors.sec_overview import Overview


def test_market_overview_preserves_cutoff_and_observed_price_basis():
    class Client:
        def fetch(self, endpoint, symbol, **params):
            if endpoint == "historical-price-eod/non-split-adjusted":
                assert params["to"] == "2026-06-01"
                return [
                    {"date": "2026-06-01", "adjClose": 100},
                    {"date": "2026-06-02", "adjClose": 500},
                ], "OK"
            if endpoint == "historical-market-capitalization":
                return [
                    {"date": "2026-06-01", "marketCap": 1000},
                    {"date": "2026-06-02", "marketCap": 5000},
                ], "OK"
            if endpoint == "tipranks-pit-symbol":
                assert params["date"] == "2026-06-01"
                return [
                    {
                        "date": "2026-06-01",
                        "expertUID": "a",
                        "lastRecommendation": "buy",
                        "priceTarget": 120,
                        "priceTargetCurrency": "USD",
                    },
                    {
                        "date": "2026-06-02",
                        "expertUID": "a",
                        "lastRecommendation": "sell",
                        "priceTarget": 777,
                        "priceTargetCurrency": "USD",
                    },
                ], "OK"
            return [], "empty"

    sec = Overview({"DilutedEPSTTM": 5, "RevenueTTM": 500, "Currency": "USD"}, {})
    result = market_overview(Client(), "ABC", date(2026, 6, 2), sec).values
    assert result["MarketCapitalization"] == 1000
    assert result["TrailingPE"] == 20
    assert result["AnalystTargetPrice"] == 120
    assert result["AnalystRatingBuy"] == 1


@pytest.mark.parametrize("endpoint", ["profile", "company-search", "analyst-estimates", "quote"])
def test_market_client_rejects_snapshot_only_endpoints(endpoint):
    with pytest.raises(ValueError):
        MarketClient("").fetch(endpoint, "AAPL")


def test_news_and_monthly_ratings_respect_the_cutoff():
    class Client:
        def fetch(self, endpoint, symbol, **params):
            if endpoint == "price-target-news":
                return [
                    {
                        "publishedDate": "2025-06-30T04:05:00Z",
                        "priceTarget": 150,
                        "newsURL": "future",
                    },
                    {
                        "publishedDate": "2025-06-30T03:59:00Z",
                        "priceTarget": 110,
                        "adjPriceTarget": 999,
                        "newsURL": "visible",
                    },
                    {
                        "publishedDate": "2025-06-29T21:59:00Z",
                        "priceTarget": 99,
                        "newsURL": "different",
                        "symbol": "OTHER",
                    },
                    {"priceTarget": 100, "newsURL": "undated"},
                ], "OK"
            if endpoint == "grades-historical":

                def grades(day, count):
                    return {
                        "date": day,
                        **dict.fromkeys(
                            (
                                "analystRatingsStrongBuy",
                                "analystRatingsBuy",
                                "analystRatingsHold",
                                "analystRatingsSell",
                                "analystRatingsStrongSell",
                            ),
                            count,
                        ),
                    }

                return [
                    grades("2025-07-01", 100),
                    grades("2025-06-01", 90),
                    grades("2025-05-01", 0),
                ], "OK"
            if endpoint == "tipranks-pit-symbol":
                return [
                    {
                        "date": "2025-06-29",
                        "lastRecommendationDate": "2025-07-01",
                        "expertUID": "bad",
                        "priceTargetCurrency": "USD",
                        "priceTarget": 200,
                    },
                    {
                        "date": "2025-06-28",
                        "lastRecommendationDate": "2025-06-28",
                        "expertUID": "good",
                        "priceTargetCurrency": "EUR",
                        "priceTarget": 100,
                    },
                ], "OK"
            return [], "empty"

    result = market_overview(Client(), "ABC", date(2025, 6, 30), Overview({"Currency": "USD"}, {}))
    assert result.values["AnalystRatingBuy"] == 0
    assert result.values["AnalystPriceTargetUpdates"][0]["ReportedPriceTarget"] == 110
    assert len(result.values["AnalystPriceTargetUpdates"]) == 1
    assert "AnalystTargetPrice" not in result.values


def test_moving_averages_use_only_splits_already_effective():
    cutoff = date(2025, 6, 30)
    sessions = [day for i in range(1, 366) if (day := cutoff - timedelta(days=i)).weekday() < 5]

    class Client:
        def fetch(self, endpoint, symbol, **params):
            if endpoint == "historical-price-eod/non-split-adjusted":
                rows = [{"date": cutoff.isoformat(), "adjClose": 100000}]
                for day in sessions:
                    value = 100 if day >= date(2025, 6, 2) else 200
                    rows.append(
                        {
                            "date": day.isoformat(),
                            "adjClose": value,
                            "adjHigh": value,
                            "adjLow": value,
                        }
                    )
                return rows, "OK"
            if endpoint == "splits":
                return [
                    {"date": "2025-06-02", "numerator": 2, "denominator": 1},
                    {"date": "2025-06-30", "numerator": 10, "denominator": 1},
                ], "OK"
            return [], "empty"

    result = market_overview(Client(), "ABC", cutoff, Overview({"DilutedEPSTTM": 5}, {}))
    assert result.values["50DayMovingAverage"] == 100
    assert result.values["200DayMovingAverage"] == 100
    assert result.values["52WeekHigh"] == result.values["52WeekLow"] == 100
    assert "TrailingPE" not in result.values


def test_verified_class_eps_and_all_class_equity_use_independent_bases():
    cutoff = date(2025, 7, 1)
    session = date(2025, 6, 30)

    class Client:
        def fetch(self, endpoint, ticker, **params):
            if endpoint == "historical-price-eod/non-split-adjusted":
                return [
                    {"date": session.isoformat(), "adjClose": 100 if ticker == "ABC-A" else 10}
                ], "OK"
            if endpoint == "historical-market-capitalization":
                return [{"date": session.isoformat(), "marketCap": 9999}], "OK"
            if endpoint == "splits" and ticker == "ABC-A":
                return [{"date": "2025-06-20", "numerator": 2, "denominator": 1}], "OK"
            return [], "empty"

    sec = Overview(
        {"Currency": "USD", "RevenueTTM": 500, "StockholdersEquity": 400, "DilutedEPSTTM": 10},
        {"SharesOutstanding": "SEC cover"},
        net_debt=(100, "SEC net debt"),
        share_class="A",
        single_common_class=False,
        common_share_counts={"ABC.A": 10, "ABC.B": 20},
        share_count_date=date(2025, 6, 10),
        class_eps=(10, "SEC class A EPS"),
        per_share_basis={"diluted": (date(2024, 1, 1), date(2025, 6, 10))},
    )
    result = market_overview(Client(), "ABC.A", cutoff, sec)
    assert result.values["TrailingPE"] == 20
    assert result.values["PriceToSalesRatioTTM"] == 2200 / 500
    assert result.values["PriceToBookRatio"] == 2200 / 400
    assert result.values["EnterpriseValue"] == 2300
    assert result.values["MarketCapitalization"] == 9999
    assert "ABC-A, ABC-B" in result.sources["PriceToBookRatio"]

    sec.common_share_counts = {}
    result = market_overview(Client(), "ABC.A", cutoff, sec)
    assert result.values["TrailingPE"] == 20
    assert "PriceToBookRatio" not in result.values
    assert "EnterpriseValue" not in result.values

    sec.per_share_basis["diluted"] = (date(2024, 1, 1), date(2025, 6, 20))
    result = market_overview(Client(), "ABC.A", cutoff, sec)
    assert "TrailingPE" not in result.values


def test_cash_dividend_window_uses_raw_events_and_rejects_ambiguous_cycles():
    cutoff = date(2026, 1, 1)
    start, end = date(2025, 1, 1), date(2025, 12, 31)
    rows = [
        {
            "symbol": "ABC-A",
            "date": day,
            "declarationDate": day,
            "dividend": 0.5,
            "adjDividend": 5,
            "frequency": "Quarterly",
        }
        for day in ("2024-12-01", "2025-03-01", "2025-06-01", "2025-09-01", "2025-12-01")
    ]

    def recover(events, splits=None):
        return cash_dividend_window(
            events, "ABC-A", cutoff, start, end, splits or {}, by_declaration=False
        )

    assert recover(rows)[0] == 2
    assert (
        recover(rows + [{**rows[-1], "date": "2026-01-01", "declarationDate": "2026-01-01"}])[0]
        == 2
    )
    assert recover(rows[:-1]) is None
    assert recover([*rows, {**rows[-1], "dividend": 1}]) is None
    assert recover([*rows[:-1], {**rows[-1], "symbol": "ABC-B"}]) is None
    assert recover([*rows[:-1], {**rows[-1], "declarationDate": "2026-01-01"}]) is None
    assert recover(rows, {date(2025, 7, 1): {"splitType": "spin-off"}}) is None
