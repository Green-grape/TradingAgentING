import json
from datetime import date

import pytest

from tradingagents.dataflows.errors import NoMarketDataError, VendorUnavailableError
from tradingagents.dataflows.vendors.alpha_vantage import fundamentals as av


def filing(end, filed, form="10-Q", accession="one"):
    return {"end": date.fromisoformat(end), "filed": date.fromisoformat(filed),
            "form": form, "accession": accession}


def test_historical_statements_filter_and_explain_restatement_risk(monkeypatch):
    filings = [filing("2023-07-01", "2023-08-04"),
               filing("2024-09-28", "2024-11-01", "10-K")]
    monkeypatch.setattr(av, "_filings", lambda ticker: filings)
    payload = {"symbol": "AAPL", "quarterlyReports": [
        {"fiscalDateEnding": "2023-06-30", "totalRevenue": "100"},
        {"fiscalDateEnding": "2024-09-30", "totalRevenue": "200"},
        {"fiscalDateEnding": "2024-03-31", "totalRevenue": "300"}],
        "annualReports": [{"fiscalDateEnding": "2024-09-30", "totalRevenue": "400"}]}
    monkeypatch.setattr(av, "_make_api_request", lambda *args: json.dumps(payload))
    result = json.loads(av.get_income_statement("AAPL", as_of_date="2024-11-01"))
    assert [r["totalRevenue"] for r in result["quarterlyReports"]] == ["100"]
    assert result["annualReports"] == []
    assert result["quarterlyReports"][0]["secPeriodGapDays"] == 1
    assert "restatements" in result["historicalDataNotice"]
    after = json.loads(av.get_income_statement("AAPL", as_of_date="2024-11-02"))
    assert len(after["quarterlyReports"]) == 2 and len(after["annualReports"]) == 1


def test_ambiguous_and_duplicate_mappings_are_excluded():
    rows = [{"fiscalDateEnding": "2023-06-30"}]
    two = [filing("2023-06-29", "2023-08-01"), filing("2023-07-01", "2023-08-02")]
    assert av._map_reports(rows, two, date(2024, 1, 1), False) == []
    assert av._map_reports(rows + [{"fiscalDateEnding": "2023-07-01"}], two[1:], date(2024, 1, 1), False) == []


def test_sec_unavailable_does_not_fetch_unfiltered_data(monkeypatch):
    monkeypatch.setattr(av, "_filings", lambda ticker: (_ for _ in ()).throw(VendorUnavailableError("SEC down")))
    monkeypatch.setattr(av, "_make_api_request", lambda *a: pytest.fail("must not fetch"))
    with pytest.raises(VendorUnavailableError):
        av.get_cashflow("AAPL", as_of_date="2024-01-01")


def test_no_matched_reports_raises_for_fallback(monkeypatch):
    monkeypatch.setattr(av, "_filings", lambda ticker: [])
    monkeypatch.setattr(av, "_make_api_request", lambda *a: '{"quarterlyReports": []}')
    with pytest.raises(NoMarketDataError):
        av.get_balance_sheet("AAPL", as_of_date="2024-01-01")


def test_loads_older_submissions(monkeypatch):
    from tradingagents.dataflows.vendors import sec_edgar
    monkeypatch.setattr(sec_edgar, "cik_for", lambda ticker: "0000320193")
    block = {"form": ["10-Q"], "reportDate": ["2023-07-01"],
             "filingDate": ["2023-08-04"], "accessionNumber": ["x"]}
    monkeypatch.setattr(sec_edgar, "_cached_json", lambda url, name:
                        block if "-submissions-" in url else {"filings": {"recent": {k: [] for k in block},
                            "files": [{"name": "CIK0000320193-submissions-001.json"}]}})
    assert av._filings("AAPL")[0]["end"] == date(2023, 7, 1)
