from unittest.mock import Mock

import pytest

from tradingagents.dataflows import router
from tradingagents.dataflows.errors import NoMarketDataError
from tradingagents.dataflows.vendors.alpha_vantage import fundamentals as av


@pytest.mark.parametrize("query", [av.get_balance_sheet, av.get_income_statement, av.get_cashflow])
def test_dated_alpha_vantage_statements_are_unavailable_without_a_vintage(monkeypatch, query):
    fetch = Mock(return_value={"quarterlyReports": [{"totalRevenue": "revised"}]})
    monkeypatch.setattr(av, "_make_api_request", fetch)
    with pytest.raises(NoMarketDataError, match="no as-filed accession or vintage"):
        query("AAPL", as_of_date="2024-11-01")
    fetch.assert_not_called()


def test_undated_alpha_vantage_statement_retains_live_behavior(monkeypatch):
    fetch = Mock(return_value={"quarterlyReports": []})
    monkeypatch.setattr(av, "_make_api_request", fetch)
    assert av.get_income_statement("AAPL") == {"quarterlyReports": []}


def test_dated_statement_falls_back_to_sec_when_configured(monkeypatch):
    monkeypatch.setattr(router, "get_vendor", lambda *args: "alpha_vantage,sec_edgar")
    sec = Mock(return_value="As-filed SEC data")
    monkeypatch.setitem(router.VENDOR_METHODS["get_income_statement"], "sec_edgar", sec)
    assert router.route_to_vendor("get_income_statement", "AAPL", "quarterly", "2024-11-01") == "As-filed SEC data"
    sec.assert_called_once_with("AAPL", "quarterly", "2024-11-01")
