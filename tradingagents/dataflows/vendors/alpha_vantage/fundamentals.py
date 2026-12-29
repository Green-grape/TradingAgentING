"""Alpha Vantage fundamentals with SEC filing-date checks for historical runs."""

import json
from datetime import date

from tradingagents.dataflows.date_window import is_historical, withhold_live_profile
from tradingagents.dataflows.errors import NoMarketDataError, VendorUnavailableError
from tradingagents.dataflows.vendors import sec_edgar
from tradingagents.dataflows.vendors.alpha_vantage.common import _make_api_request

_SUBMISSIONS_URL = "https://data.sec.gov/submissions/"
_PERIOD_BUFFER_DAYS = 14


def get_fundamentals(ticker: str, as_of_date: str = None) -> str:
    """Return the current overview; historical overview values are unavailable."""
    withheld = withhold_live_profile(as_of_date, ticker)
    if withheld:
        return withheld
    return _make_api_request("OVERVIEW", {"symbol": ticker})


def _filings(ticker: str) -> list[dict]:
    """Load SEC submissions, including older history, using the EDGAR cache."""
    cik = sec_edgar.cik_for(ticker)
    if cik is None:
        raise NoMarketDataError(ticker, ticker, "SEC filing dates unavailable")
    name = f"CIK{cik}.json"
    data = sec_edgar._cached_json(_SUBMISSIONS_URL + name, "submissions_" + name)
    try:
        filings = data["filings"]
        blocks = [filings["recent"]]
        for item in filings.get("files", []):
            name = item["name"]
            if (
                not name.startswith(f"CIK{cik}-submissions-")
                or not name.endswith(".json")
                or "/" in name
                or "\\" in name
            ):
                raise ValueError("invalid submissions filename")
            blocks.append(
                sec_edgar._cached_json(_SUBMISSIONS_URL + name, "submissions_" + name)
            )
        result = []
        for block in blocks:
            keys = ("form", "reportDate", "filingDate", "accessionNumber")
            columns = [block[key] for key in keys]
            if len({len(column) for column in columns}) != 1:
                raise ValueError("unequal SEC submission columns")
            for form, end, filed, accession in zip(*columns):
                if form not in ("10-Q", "10-K") or not end or not filed:
                    continue
                end_date, filed_date = date.fromisoformat(end), date.fromisoformat(
                    filed
                )
                if filed_date >= end_date:
                    result.append(
                        {
                            "form": form,
                            "end": end_date,
                            "filed": filed_date,
                            "accession": accession,
                        }
                    )
        return result
    except (KeyError, TypeError, ValueError) as exc:
        raise VendorUnavailableError(
            "SEC submissions response is incomplete or invalid"
        ) from exc


def _map_reports(
    reports: list, filings: list[dict], as_of: date, annual: bool
) -> list[dict]:
    """Match nearest period within 14 days, excluding ambiguous or unavailable rows."""
    earliest = {}
    for filing in filings:
        if annual and filing["form"] != "10-K":
            continue
        end = filing["end"]
        if end not in earliest or (filing["filed"], filing["accession"]) < (
            earliest[end]["filed"],
            earliest[end]["accession"],
        ):
            earliest[end] = filing
    candidates = []
    for report in reports:
        try:
            end = date.fromisoformat(report["fiscalDateEnding"])
        except (KeyError, TypeError, ValueError):
            continue
        options = [
            (abs((f["end"] - end).days), f)
            for f in earliest.values()
            if abs((f["end"] - end).days) <= _PERIOD_BUFFER_DAYS
        ]
        if not options:
            continue
        distance = min(d for d, _ in options)
        best = [f for d, f in options if d == distance]
        if len(best) != 1:
            continue
        candidates.append((report, end, best[0]))
    counts = {}
    for _, _, filing in candidates:
        counts[filing["end"]] = counts.get(filing["end"], 0) + 1
    return [
        dict(
            report,
            secFilingDate=filing["filed"].isoformat(),
            secPeriodEnd=filing["end"].isoformat(),
            secPeriodGapDays=(filing["end"] - end).days,
            secAccessionNumber=filing["accession"],
            secForm=filing["form"],
        )
        for report, end, filing in candidates
        if counts[filing["end"]] == 1 and filing["filed"] < as_of
    ]


def _statement(ticker: str, function: str, as_of_date: str | None):
    if not is_historical(as_of_date):
        return _make_api_request(function, {"symbol": ticker})
    as_of = date.fromisoformat(as_of_date)
    # Do not fetch or return the AV payload when filing dates are unavailable.
    filings = _filings(ticker)
    raw = _make_api_request(function, {"symbol": ticker})
    try:
        data = json.loads(raw) if isinstance(raw, str) else raw
        if not isinstance(data, dict):
            raise ValueError("expected a JSON object")
        output = {"symbol": data.get("symbol", ticker)}
        for key, annual in (("annualReports", True), ("quarterlyReports", False)):
            reports = data.get(key, [])
            if not isinstance(reports, list):
                raise ValueError("invalid reports")
            output[key] = _map_reports(reports, filings, as_of, annual)
    except (TypeError, ValueError) as exc:
        raise VendorUnavailableError(
            "Invalid Alpha Vantage statement response"
        ) from exc
    if not output["annualReports"] and not output["quarterlyReports"]:
        raise NoMarketDataError(
            ticker,
            ticker,
            f"no Alpha Vantage statements matched to SEC filings before {as_of_date}",
        )
    output["historicalDataNotice"] = (
        "SEC filing dates are matched within 14 days of the Alpha Vantage period end; "
        "reports are available starting the day after filing. Alpha Vantage values may "
        "include later restatements and are not point-in-time values. Quarterly values "
        "matched to 10-K may be derived by the vendor."
    )
    return json.dumps(output)


def get_balance_sheet(ticker: str, freq: str = "quarterly", as_of_date: str = None):
    return _statement(ticker, "BALANCE_SHEET", as_of_date)


def get_cashflow(ticker: str, freq: str = "quarterly", as_of_date: str = None):
    return _statement(ticker, "CASH_FLOW", as_of_date)


def get_income_statement(ticker: str, freq: str = "quarterly", as_of_date: str = None):
    return _statement(ticker, "INCOME_STATEMENT", as_of_date)


if __name__ == "__main__":
    import sys
    import pprint
    from dotenv import load_dotenv
    from pathlib import Path

    env_path = Path(__file__).resolve().parents[4] / ".env"
    load_dotenv(env_path)

    ticker = sys.argv[1] if len(sys.argv) > 1 else "AAPL"
    as_of = sys.argv[2] if len(sys.argv) > 2 else "2020-01-01"
    with open(f"{ticker}_balance_sheet.json", "w") as f:
        f.write(get_balance_sheet(ticker, as_of_date=as_of))
    with open(f"{ticker}_cashflow.json", "w") as f:
        f.write(get_cashflow(ticker, as_of_date=as_of))
    with open(f"{ticker}_income_statement.json", "w") as f:
        f.write(get_income_statement(ticker, as_of_date=as_of))
