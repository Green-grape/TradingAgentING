from unittest.mock import Mock

import pytest

from tradingagents.dataflows import router
from tradingagents.dataflows.fmp import insider


@pytest.mark.unit
@pytest.mark.parametrize(
    ("analysis_date", "includes_thursday"),
    [("2025-07-04", False), ("2025-07-05", False), ("2025-07-07", True)],
)
def test_default_route_paginates_and_waits_until_the_next_us_session(
    monkeypatch, analysis_date, includes_thursday
):
    monkeypatch.setenv("FMP_API_KEY", "test-key")
    monkeypatch.setattr(insider, "_PAGE_SIZE", 3)
    first_page = [
        {
            "filingDate": "2025-07-09",
            "transactionDate": "2025-07-01",
            "reportingName": "Future filing",
        },
        {"filingDate": "2025-07-03", "reportingName": "Thursday filing"},
        {"filingDate": "invalid", "reportingName": "Unknown filing date"},
    ]
    second_page = [{"filingDate": "2025-07-02", "reportingName": "Wednesday filing"}]
    request = Mock(side_effect=[
        Mock(json=Mock(return_value=first_page)),
        Mock(json=Mock(return_value=second_page)),
    ])
    monkeypatch.setattr(insider, "get_scrubbed", request)

    result = router.route_to_vendor("get_insider_transactions", "ibm", analysis_date)

    assert "Wednesday filing" in result
    assert ("Thursday filing" in result) is includes_thursday
    assert "Future filing" not in result and "Unknown filing date" not in result
    assert request.call_args_list[0].kwargs["params"] == {
        "symbol": "IBM", "page": 0, "limit": 3, "apikey": "test-key"
    }
    assert request.call_args_list[1].kwargs["params"]["page"] == 1


@pytest.mark.unit
def test_missing_fmp_key_uses_the_next_configured_vendor(monkeypatch):
    monkeypatch.delenv("FMP_API_KEY", raising=False)
    request = Mock()
    monkeypatch.setattr(insider, "get_scrubbed", request)
    legacy = Mock(return_value="legacy report")
    monkeypatch.setitem(router.VENDOR_METHODS["get_insider_transactions"], "alpha_vantage", legacy)

    assert router.route_to_vendor("get_insider_transactions", "IBM", "2025-07-07") == "legacy report"
    legacy.assert_called_once_with("IBM", "2025-07-07")
    request.assert_not_called()
