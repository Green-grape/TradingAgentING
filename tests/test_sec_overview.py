"""SEC overview cutoffs and stock class regression coverage."""

from datetime import UTC, date, datetime

from tradingagents.dataflows.vendors import sec_overview
from tradingagents.dataflows.vendors.sec_filing_exceptions import issuer_cik
from tradingagents.dataflows.vendors.sec_overview import (
    CoverFact,
    Fact,
    Filing,
    cover_values,
    overview,
    ticker_key,
)


def test_xom_uses_issuer_that_held_the_ticker_at_each_cutoff():
    assert issuer_cik("XOM", 2115436, date(2026, 7, 1)) == 34088
    assert issuer_cik("XOM", 2115436, date(2026, 7, 2)) == 2115436


def test_xom_overview_bridges_gap_between_issuer_change_and_successor_10q(monkeypatch):
    q1 = Filing("old-q1", date(2026, 3, 31), date(2026, 5, 4), None, "10-Q", "old")
    q2 = Filing("new-q2", date(2026, 6, 30), date(2026, 8, 3), None, "10-Q", "new")

    class Reports:
        def filter(self, *, accession_number):
            return [accession_number]

    dossiers = {34088: ([q1], [], Reports()), 2115436: ([q2], [], Reports())}
    monkeypatch.setattr(sec_overview, "edgartools_tickers", lambda: {"XOM": 2115436})
    monkeypatch.setattr(sec_overview, "edgartools_data", lambda _, cik: dossiers[cik])
    monkeypatch.setattr(sec_overview, "edgar_cover", lambda *_: [])
    june, july, filing_day, august = (
        date(2026, 6, 30), date(2026, 7, 24), date(2026, 8, 3), date(2026, 8, 4)
    )

    runs = sec_overview.load_overviews("XOM", [june, july, filing_day, august], enrich=False)

    for day in (june, july, filing_day):
        assert runs[day].cik == 34088
        assert runs[day].result.latest_filing == q1
    assert runs[august].cik == 2115436
    assert runs[august].result.latest_filing == q2


def test_ticker_normalization_accepts_quotes_from_sec_cover_values():
    assert ticker_key(" “CBRE” ") == "CBRE"


def test_ttm_uses_one_fiscal_year_and_matching_ytd_without_future_amendments():
    reports = [
        Filing("FY", date(2025, 12, 31), date(2026, 2, 20), None, "10-K", "FY"),
        Filing("Q1", date(2026, 3, 31), date(2026, 5, 1), None, "10-Q", "Q1"),
        Filing(
            "AMEND",
            date(2026, 3, 31),
            date(2026, 5, 4),
            datetime.fromisoformat("2026-05-06T00:30:00+00:00"),
            "10-Q/A",
            "AMEND",
        ),
    ]

    def revenue(report, start, end, value):
        return Fact(
            "us-gaap:Revenues",
            "USD",
            date.fromisoformat(start),
            date.fromisoformat(end),
            report.filed,
            report.accession,
            value,
        )

    facts = [
        revenue(reports[0], "2025-01-01", "2025-12-31", 1000),
        revenue(reports[1], "2025-01-01", "2025-03-31", 250),
        revenue(reports[1], "2026-01-01", "2026-03-31", 300),
        revenue(reports[2], "2026-01-01", "2026-03-31", 340),
    ]
    before_quarter = overview("TEST", date(2026, 5, 1), reports, facts, {})
    before_amendment = overview("TEST", date(2026, 5, 5), reports, facts, {})
    after_amendment = overview("TEST", date(2026, 5, 6), reports, facts, {})

    assert before_quarter.values["RevenueTTM"] == 1000
    assert before_amendment.values["RevenueTTM"] == 1050
    assert "AMEND" not in before_amendment.sources["RevenueTTM"]
    assert after_amendment.values["RevenueTTM"] == 1090
    assert "AMEND" in after_amendment.sources["RevenueTTM"]


def test_share_class_excludes_other_classes_and_entity_level_total():
    period, reported = date(2025, 9, 30), date(2025, 10, 31)
    filing = Filing("Q", period, reported, None, "10-Q", "Q")
    facts = [
        CoverFact("DocumentPeriodEndDate", period.isoformat(), "issuer", None, None),
        CoverFact("EntityCentralIndexKey", "0001067983", "issuer", None, None),
        CoverFact("TradingSymbol", "BRK.A", "listing-a", "commonclassamember", None),
        CoverFact(
            "Security12bTitle", "Class A common stock", "listing-a", "commonclassamember", None
        ),
        CoverFact("TradingSymbol", "BRK.B", "listing-b", "commonclassbmember", None),
        CoverFact(
            "Security12bTitle", "Class B common stock", "listing-b", "commonclassbmember", None
        ),
        CoverFact(
            "EntityCommonStockSharesOutstanding", 523010, "a", "commonclassamember", reported
        ),
        CoverFact(
            "EntityCommonStockSharesOutstanding", 1372820139, "b", "commonclassbmember", reported
        ),
        CoverFact("EntityCommonStockSharesOutstanding", 1373343149, "issuer", None, reported),
    ]
    result = cover_values(facts, "BRK-A", 1067983, filing)
    assert result["SharesOutstanding"] == 523010
    assert result["_share_class"] == "A"
    without_class_shares = cover_values(facts[0:6] + facts[7:], "BRK-A", 1067983, filing)
    assert "SharesOutstanding" not in without_class_shares
    assert without_class_shares["_share_class"] == "A"


def test_common_stock_identified_when_notes_repeat_the_ticker():
    period = date(2026, 9, 30)
    filing = Filing("Q", period, date(2026, 10, 28), None, "10-Q", "Q")
    facts = [
        CoverFact("DocumentPeriodEndDate", period.isoformat(), "issuer", None, None),
        CoverFact("EntityCentralIndexKey", "0000789019", "issuer", None, None),
        CoverFact("TradingSymbol", "MSFT", "stock", "commonstockmember", None),
        CoverFact("Security12bTitle", "Common stock", "stock", "commonstockmember", None),
        CoverFact("SecurityExchangeName", "NASDAQ", "stock", "commonstockmember", None),
        CoverFact("TradingSymbol", "MSFT", "notes", "notesmember", None),
        CoverFact("Security12bTitle", "Notes due 2033", "notes", "notesmember", None),
        CoverFact("SecurityExchangeName", "NASDAQ", "notes", "notesmember", None),
        CoverFact("EntityCommonStockSharesOutstanding", 7426194552, "shares", None, period),
    ]
    result = cover_values(facts, "MSFT", 789019, filing)
    assert result["AssetType"] == "Common Stock"
    assert result["Exchange"] == "NASDAQ"
    assert result["SharesOutstanding"] == 7426194552


def test_rebuilds_ttm_eps_and_gross_profit_from_matching_filed_periods():
    annual = Filing(
        "0000063908-26-000035", date(2025, 12, 31), date(2026, 2, 24), None, "10-K", "FY"
    )
    quarter = Filing(
        "0000063908-26-000083", date(2026, 9, 30), date(2026, 11, 6), None, "10-Q", "Q3"
    )
    facts = []
    for filing, start, end, revenue, cost, shares, eps in (
        (annual, date(2025, 1, 1), annual.period, 8000, 3000, 700, 8),
        (quarter, date(2025, 1, 1), date(2025, 9, 30), 6000, 2000, 700, 6),
        (quarter, date(2026, 1, 1), quarter.period, 7000, 3000, 700, 7),
    ):
        for tag, unit, value in (
            ("Revenues", "USD", revenue),
            ("CostOfRevenue", "USD", cost),
            ("WeightedAverageNumberOfSharesOutstandingBasic", "shares", shares),
            ("EarningsPerShareBasic", "USD/shares", eps),
        ):
            facts.append(
                Fact("us-gaap:" + tag, unit, start, end, filing.filed, filing.accession, value)
            )
    result = overview("MCD", date(2026, 12, 19), [annual, quarter], facts, {})
    assert result.values["GrossProfitTTM"] == 5000
    assert result.values["EPS"] == 9
    assert result.values["RevenuePerShareTTM"] == 9000 / 700_000_000
    assert "shares in millions" in result.sources["RevenuePerShareTTM"]


def test_net_debt_uses_reported_total_or_current_and_noncurrent_debt():
    period, filed = date(2025, 12, 31), date(2026, 2, 1)
    report = Filing("FY", period, filed, None, "10-K", "FY")

    def balances(tags):
        facts = [
            Fact("us-gaap:" + tag, "USD", None, period, filed, "FY", value)
            for tag, value in {
                "CashAndCashEquivalentsAtCarryingValue": 40,
                "LongTermDebtNoncurrent": 70,
                "CommercialPaper": 6,
                **tags,
            }.items()
        ]
        return overview("ABC", date(2026, 2, 2), [report], facts, {})

    combined = balances({"DebtCurrent": 20, "ShortTermBorrowings": 6})
    assert combined.values["TotalDebt"] == 90
    assert combined.values["NetDebt"] == 50
    assert "DebtCurrent" in combined.sources["NetDebt"]
    direct = balances({"DebtAndCapitalLeaseObligations": 100, "DebtCurrent": 20})
    assert direct.values["NetDebt"] == 60
    assert "TotalDebt" not in direct.calculations
    assert "TotalDebt" not in balances({}).values


def test_balance_sheet_mezzanine_and_resolved_joint_filing_context():
    cutoff = date(2025, 12, 31)
    period, filed = date(2025, 9, 30), date(2025, 10, 30)
    report = Filing("Q", period, filed, None, "10-Q", "https://www.sec.gov/Q")

    def fact(tag, value):
        return Fact("us-gaap:" + tag, "USD", None, period, filed, "Q", value)

    facts = [
        fact("Assets", 1000),
        fact("Assets", 300),
        fact("Liabilities", 600),
        fact("StockholdersEquity", 330),
        fact("StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest", 375),
        fact("RedeemableNoncontrollingInterestEquityCarryingAmount", 25),
        fact("LiabilitiesAndStockholdersEquity", 1000),
    ]
    ambiguous = overview("ABC", cutoff, [report], facts, {})
    assert "TotalAssets" not in ambiguous.values
    result = overview("ABC", cutoff, [report], facts, {}, primary=[facts[0]])
    assert result.values["TotalAssets"] == 1000
    assert result.values["StockholdersEquity"] == 330
    assert result.balance_check["temporary_equity"] == 25


def test_total_revenue_retagging_uses_original_statements_only():
    annual = Filing("FY", date(2024, 12, 31), date(2025, 2, 1), None, "10-K", "FY")
    latest = Filing("Q", date(2025, 9, 30), date(2025, 10, 30), None, "10-Q", "Q")
    facts = [
        Fact(
            "us-gaap:RevenueFromContractWithCustomerExcludingAssessedTax",
            "USD",
            date(2024, 1, 1),
            annual.period,
            annual.filed,
            "FY",
            100,
        ),
        Fact("us-gaap:Revenues", "USD", date(2025, 1, 1), latest.period, latest.filed, "Q", 90),
        Fact("us-gaap:Revenues", "USD", date(2024, 1, 1), date(2024, 9, 30), latest.filed, "Q", 70),
        Fact("us-gaap:Revenues", "USD", date(2025, 1, 1), date(2025, 6, 30), latest.filed, "Q", 60),
        Fact("us-gaap:Revenues", "USD", date(2024, 1, 1), date(2024, 6, 30), latest.filed, "Q", 50),
    ]
    cutoff = date(2025, 10, 31)
    assert "RevenueTTM" not in overview("ABC", cutoff, [annual, latest], facts, {}).values
    result = overview("ABC", cutoff, [annual, latest], [], {}, primary=facts)
    assert result.values["RevenueTTM"] == 120
    assert result.values["QuarterlyRevenueGrowthYOY"] == 0.5
    assert "Revenues" in result.sources["RevenueTTM"]
    early = overview("ABC", latest.available, [annual, latest], [], {}, primary=facts)
    assert early.values["RevenueTTM"] == 100


def test_single_common_class_cover_with_named_listing_and_entity_wide_count():
    period, filed = date(2025, 9, 30), date(2025, 10, 31)
    report = Filing("Q", period, filed, None, "10-Q", "Q")
    facts = [
        CoverFact("DocumentPeriodEndDate", period.isoformat(), "issuer", None, None),
        CoverFact("EntityCentralIndexKey", "1", "issuer", None, None),
        CoverFact("TradingSymbol", "ABC", "common", "commonclassamember", None),
        CoverFact("Security12bTitle", "Class A common stock", "common", "commonclassamember", None),
        CoverFact("TradingSymbol", "ABC29", "notes", "notesmember", None),
        CoverFact("Security12bTitle", "Notes due 2029", "notes", "notesmember", None),
        CoverFact("EntityCommonStockSharesOutstanding", 1000, "total", None, filed),
    ]
    cover = cover_values(facts, "ABC", 1, report)
    assert cover["_single_common_class"]
    assert cover["SharesOutstanding"] == 1000
    assert cover["_common_share_counts"] == {"ABC": 1000}
    facts.append(
        CoverFact("EntityCommonStockSharesOutstanding", 5, "b", "commonclassbmember", filed)
    )
    cover = cover_values(facts, "ABC", 1, report)
    assert not cover["_single_common_class"]
    assert "_common_share_counts" not in cover


def test_original_filing_description_ignores_boilerplate():
    from types import SimpleNamespace

    from tradingagents.dataflows.vendors.sec_overview import filing_business

    item = (
        "Item 1. Business\n"
        + "This Annual Report contains forward-looking statements about products. " * 3
        + "\nThe company manufactures industrial products and supplies manufacturing "
        + "customers throughout the country through a network of regional facilities and local distributors."
        + "\nOur corporate website is located at: www.example.com/investors."
    )
    report = SimpleNamespace(obj=lambda: SimpleNamespace(business=item))
    filing = Filing("FY", date(2024, 12, 31), date(2025, 2, 1), None, "10-K", "FY")
    profile = filing_business(report, filing)
    assert profile["Description"][0].startswith("The company manufactures")
    assert profile["OfficialSite"] == ("https://www.example.com", "FY (Part I, Item 1)")


def test_tmobile_debt_contexts_require_filed_balance_sheet_subtotal():
    from types import SimpleNamespace

    from tradingagents.dataflows.vendors.sec_overview import original_facts

    period, filed = date(2025, 9, 30), date(2025, 10, 31)
    report = Filing("Q", period, filed, None, "10-Q", "Q")
    concept = "us-gaap:LongTermDebtNoncurrent"
    axis = "us-gaap:RelatedPartyTransactionsByRelatedPartyAxis"
    contexts = {
        "external": SimpleNamespace(
            entity={"identifier": "0001283699"},
            period={"instant": str(period)},
            dimensions={axis: "us-gaap:NonrelatedPartyMember"},
        ),
        "related": SimpleNamespace(
            entity={"identifier": "0001283699"},
            period={"instant": str(period)},
            dimensions={axis: "us-gaap:RelatedPartyMember"},
        ),
        "issuer": SimpleNamespace(
            entity={"identifier": "0001283699"},
            period={"instant": str(period)},
            dimensions={},
        ),
    }
    items = [
        {"context_ref": ctx, "concept": tag, "unit_ref": "USD", "numeric_value": value}
        for ctx, tag, value in (
            ("external", concept, 70),
            ("related", concept, 10),
            ("issuer", "us-gaap:ShortTermBorrowings", 20),
        )
    ]
    rows = [
        {
            "concept": concept.replace(":", "_"),
            "label": "Long-term debt",
            "values": {f"instant_{period}": 80},
        }
    ]
    xbrl = SimpleNamespace(
        contexts=contexts,
        units={"USD": {"type": "simple", "measure": "iso4217:USD"}},
        facts=SimpleNamespace(
            query=lambda: SimpleNamespace(
                by_concept=lambda pattern: SimpleNamespace(execute=lambda: items),
            )
        ),
        get_statement_by_type=lambda name: {"data": rows},
    )

    def run():
        return overview(
            "TMUS",
            date(2025, 12, 31),
            [report],
            [],
            {"CIK": "0001283699"},
            primary=list(original_facts(xbrl, report, 1283699)),
        )

    result = run()
    assert result.values["TotalDebt"] == 100
    assert "related + nonrelated parties" in result.sources["TotalDebt"]
    rows[0]["values"][f"instant_{period}"] = 82
    assert "TotalDebt" not in run().values


def test_filing_site_requires_issuer_and_keeps_disclosed_investor_path():
    from tradingagents.dataflows.vendors.sec_overview import disclosed_site

    assert disclosed_site(
        "The subsidiary's website is brand.com. Our investor relations website is example.com/ir.",
        "Example Holdings Inc",
    ) == ("https://example.com/ir", True)
    assert disclosed_site(
        "Our U.S. website is www.example.com. Our investor relations website is example.com/ir.",
        "Example Holdings Inc",
    ) == ("https://www.example.com", False)
    assert (
        disclosed_site(
            "Other Company's website is another.com. The Company's website is sec.gov.",
            "Example Holdings Inc",
        )
        is None
    )
    assert (
        disclosed_site(
            "Our website is example.com. Our corporate website is another.com.",
            "Example Holdings Inc",
        )
        is None
    )


def test_q4_revenue_growth_uses_comparable_fy_and_excludes_next_publication():
    def day(value):
        return date.fromisoformat(value)

    fy = Filing("FY", day("2025-09-30"), day("2025-11-01"), None, "10-K", "https://fy")
    q3 = Filing("Q3", day("2025-06-30"), day("2025-08-01"), None, "10-Q", "https://q3")
    late = Filing("LATE", day("2025-06-30"), day("2025-11-27"), None, "10-Q/A", "https://late")
    concept = "us-gaap:Revenues"

    def term(filing, start, end, value, canonical=False):
        return Fact(
            "overview:revenue" if canonical else concept,
            "USD",
            day(start),
            day(end),
            filing.filed,
            filing.accession,
            value,
            reported_concept=f"{concept} [role=test; {concept}@c1:USD={value}]"
            if canonical
            else None,
            scope="total revenue" if canonical else None,
        )

    fiscal = (
        term(fy, "2024-10-01", "2025-09-30", 130, True),
        term(fy, "2023-10-01", "2024-09-30", 110, True),
    )
    facts = (
        term(q3, "2024-10-01", "2025-06-30", 90),
        term(q3, "2023-10-01", "2024-06-30", 78),
        term(late, "2024-10-01", "2025-06-30", 123),
    )
    values = overview(
        "ABC", day("2025-11-27"), (fy, q3, late), facts, {}, primary=fiscal, semantic=True
    )
    assert values.values["QuarterlyRevenueGrowthYOY"] == 0.25
    assert "https://late" not in values.sources["QuarterlyRevenueGrowthYOY"]
    assert "QuarterlyEarningsGrowthYOY" not in values.values


def test_website_uses_only_the_incorporated_annual_exhibit():
    from types import SimpleNamespace

    from lxml import html

    from tradingagents.dataflows.vendors.sec_overview import incorporated_annual_website

    document = html.fromstring(
        "<p>Website information and company reporting—page 123.</p>"
        "<a href='annual.htm'>Annual Report to Security Holders</a>"
    )
    exhibit = SimpleNamespace(
        document_type="EX-13",
        document="annual.htm",
        content="<p>Issuer on the Internet</p>"
        "<p>Topics featured in this Annual Report can be found online at www.example.com.</p>",
    )
    report = SimpleNamespace(sgml=lambda: SimpleNamespace(attachments=[exhibit]))
    filing = Filing(
        "FY", date(2024, 12, 31), date(2025, 2, 1), None, "10-K", "https://sec.gov/f/FY.htm"
    )
    assert incorporated_annual_website(report, filing, document) == (
        "https://www.example.com",
        "https://sec.gov/f/annual.htm (EX-13, on the Internet)",
    )
    exhibit.document = "unincorporated.htm"
    assert incorporated_annual_website(report, filing, document) is None


def test_q4_earnings_release_uses_gaap_table_and_acceptance_cutoff(monkeypatch):
    from datetime import datetime
    from types import SimpleNamespace

    import edgar

    from tradingagents.dataflows.vendors.sec_overview import q4_diluted_eps, q4_earnings_release

    content = """
    <p>Adjusted diluted EPS was $4.99</p>
    <table>
      <tr><th>Three Months Ended</th><th>Twelve Months Ended</th></tr>
      <tr><th>September 27,2025</th><th>September 28,2024</th>
          <th>September 27,2025</th><th>September 28,2024</th></tr>
      <tr><td>Earnings per share:</td></tr>
      <tr><td>Basic</td><td>1.85</td><td>0.97</td><td>7.49</td><td>6.11</td></tr>
      <tr><td>Diluted</td><td>$</td><td>1.85</td><td>0.97</td><td>7.46</td><td>6.08</td></tr>
      <tr><td>Shares used in computing earnings per share:</td></tr>
      <tr><td>Diluted</td><td>14,863</td><td>15,242</td><td>15,004</td><td>15,408</td></tr>
    </table>
    """
    current, prior = date(2025, 9, 27), date(2024, 9, 28)
    assert q4_diluted_eps(content, current, prior, 7.46) == (1.85, 0.97)
    assert q4_diluted_eps(content, current, prior, 7.49) is None
    assert q4_diluted_eps(content, current, date(2024, 9, 27), 7.46) is None
    exhibit = SimpleNamespace(document_type="EX-99.1", document="earnings.htm", content=content)
    report = SimpleNamespace(sgml=lambda: SimpleNamespace(attachments=[exhibit]))
    submitted = {
        "accession_number": "0000000001-25-000001",
        "reportDate": "2025-10-29",
        "filing_date": date(2025, 10, 29),
        "acceptanceDateTime": datetime(2025, 10, 30, 22, 0, tzinfo=UTC),
        "form": "8-K",
        "primaryDocument": "cover.htm",
        "items": "2.02,9.01",
    }
    reports = SimpleNamespace(
        data=SimpleNamespace(to_pylist=lambda: [submitted]), filter=lambda **kwargs: [report]
    )
    monkeypatch.setattr(
        edgar, "Company", lambda _: SimpleNamespace(get_filings=lambda **_: reports)
    )
    annual = Filing("FY", current, date(2025, 10, 29), None, "10-K", "FY")
    assert q4_earnings_release(1, annual, date(2025, 10, 30), prior, 7.46) is None
    assert q4_earnings_release(1, annual, date(2025, 10, 31), prior, 7.46)[2:] == (1.85, 0.97)
