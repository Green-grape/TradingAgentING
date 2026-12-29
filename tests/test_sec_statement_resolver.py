"""Generic filing-backed verification and point-in-time regression cases."""

from datetime import date
from types import SimpleNamespace

import pytest

from tradingagents.dataflows.vendors.sec_overview import Fact, Filing, overview
from tradingagents.dataflows.vendors.sec_statement_resolver import FilingStatements

PERIOD = date(2025, 9, 30)
START = date(2025, 1, 1)
INSTANT = f"instant_{PERIOD}"
DURATION = f"duration_{START}_{PERIOD}"
ROLE = "http://example.test/role/ConsolidatedBalanceSheets"


def make_statement(rows, facts, *, statement="BalanceSheet", arcs=(), axes=()):
    contexts = {}
    raw = []
    for index, (concept, value, dimensions, unit, decimals) in enumerate(facts):
        context_id = f"c{index}"
        context_period = (
            {"instant": str(PERIOD)}
            if statement == "BalanceSheet"
            else {
                "startDate": str(START),
                "endDate": str(PERIOD),
            }
        )
        contexts[context_id] = SimpleNamespace(
            entity={"identifier": "999999"},
            period=context_period,
            dimensions=dimensions,
        )
        raw.append(
            {
                "concept": concept,
                "context_ref": context_id,
                "numeric_value": value,
                "unit_ref": unit,
                "decimals": decimals,
            }
        )
    tree = SimpleNamespace(
        all_arcs=[
            SimpleNamespace(child_id=child, parent_id=parent, weight=weight)
            for child, parent, weight in arcs
        ]
    )
    xbrl = SimpleNamespace(
        get_statement_by_type=lambda name: (
            {"role": ROLE, "data": rows} if name == statement else None
        ),
        facts=SimpleNamespace(
            query=lambda: SimpleNamespace(
                by_concept=lambda pattern: SimpleNamespace(execute=lambda: raw),
            )
        ),
        contexts=contexts,
        units={unit: {"type": "simple", "measure": f"iso4217:{unit}"} for unit in ("USD", "EUR")},
        calculation_trees={ROLE: tree},
        get_valid_dimensions_for_role=lambda role: set(axes),
        axes_for_role=lambda role: {
            axis: SimpleNamespace(domain_id=axis, is_typed_dimension=False) for axis in axes
        },
        domains_for_role=lambda role: {
            axis: SimpleNamespace(members=["custom:OneMember", "custom:TwoMember"]) for axis in axes
        },
    )
    return FilingStatements(xbrl, SimpleNamespace(period=PERIOD), 999999)


def row(tag, label, value, key=INSTANT):
    return {"concept": tag, "label": label, "values": {key: value}}


def raw(tag, value, dimensions=None, unit="USD", decimals="INF"):
    return tag, value, dimensions or {}, unit, decimals


def test_masked_gross_profit_uses_complete_filing_calculation_and_keeps_losses():
    revenue = "us-gaap:Revenues"
    cost = "us-gaap:CostOfRevenue"
    gross = "us-gaap:GrossProfit"
    rows = [row(revenue, "Total revenue", 100, DURATION), row(cost, "Cost of sales", 120, DURATION)]
    facts = [raw(revenue, 100), raw(cost, 120)]
    arcs = ((revenue, gross, 1), (cost, gross, -1))
    period = START, PERIOD
    original = make_statement(
        [*rows, row(gross, "Gross loss", -20, DURATION)],
        [*facts, raw(gross, -20)],
        statement="IncomeStatement",
        arcs=arcs,
    )
    expected = original.gross(period).value
    masked = make_statement(rows, facts, statement="IncomeStatement", arcs=arcs)
    recovered = masked.backfill_income("gross", period)
    assert recovered.value == expected == -20
    assert recovered.strategy == "linkbase"
    # An unobserved calculation child cannot be assumed zero.
    incomplete = make_statement(
        rows,
        facts,
        statement="IncomeStatement",
        arcs=(*arcs, ("us-gaap:CostOfServices", gross, -1)),
    )
    assert incomplete.backfill_income("gross", period) is None


def test_masked_operating_income_rejects_mixed_or_overlapping_components():
    revenue = "us-gaap:Revenues"
    expenses = "us-gaap:CostsAndExpenses"
    cost = "us-gaap:CostOfRevenue"
    operating = "us-gaap:OperatingIncomeLoss"
    rows = [
        row(revenue, "Total revenue", 100, DURATION),
        row(expenses, "Total operating costs and expenses", 80, DURATION),
    ]
    facts = [raw(revenue, 100), raw(expenses, 80)]
    arcs = ((revenue, operating, 1), (expenses, operating, -1))
    masked = make_statement(rows, facts, statement="IncomeStatement", arcs=arcs)
    assert masked.backfill_income("operating", (START, PERIOD)).value == 20
    overlapping = make_statement(
        [*rows, row(cost, "Cost of sales", 60, DURATION)],
        [*facts, raw(cost, 60)],
        statement="IncomeStatement",
        arcs=(*arcs, (cost, expenses, 1), (cost, operating, -1)),
    )
    assert overlapping.backfill_income("operating", (START, PERIOD)) is None


def test_pure_da_extension_requires_cashflow_relationship_and_no_mixed_cost():
    tag = "custom:DepreciationAndAmortization"
    cfo = "us-gaap:NetCashProvidedByUsedInOperatingActivities"
    rows = [row(tag, "Depreciation and amortization", 45, DURATION)]
    facts = [raw(tag, 45)]
    result = make_statement(rows, facts, statement="CashFlowStatement", arcs=((tag, cfo, 1),))
    recovered = result.backfill_income("da", (START, PERIOD))
    assert (recovered.value, recovered.strategy) == (45, "custom_tag")
    mixed = "custom:DepreciationAmortizationAndOther"
    result = make_statement(
        [*rows, row(mixed, "Depreciation, amortization and other", 70, DURATION)],
        [*facts, raw(mixed, 70)],
        statement="CashFlowStatement",
        arcs=((tag, cfo, 1), (mixed, cfo, 1)),
    )
    assert result.backfill_income("da", (START, PERIOD)) is None


def test_commercial_paper_note_uses_reported_zero_and_rejects_program_conflicts():
    tag = "us-gaap:CommercialPaper"
    axis = "us-gaap:DebtInstrumentAxis"
    rows = [row(tag, "Commercial paper", 0)]
    facts = [raw(tag, 0, {axis: "us-gaap:CommercialPaperMember"})]
    single = make_statement(rows, facts)
    amount = single.backfill_debt((None, PERIOD), {})["commercial_paper"]
    assert (amount.value, amount.strategy) == (0, "note_dimension")
    multiple = make_statement(rows, [*facts, raw(tag, 4, {axis: "custom:SecondProgramMember"})])
    assert "commercial_paper" not in multiple.backfill_debt((None, PERIOD), {})


def test_backfill_respects_filing_availability_and_preserves_direct_facts():
    filed = date(2025, 10, 20)
    after_cutoff = date(2025, 10, 22)
    report = Filing("original", PERIOD, filed, None, "10-Q", "https://sec.test/filing")
    amended = Filing("amended", PERIOD, after_cutoff, None, "10-Q/A", "https://sec.test/amendment")
    future_paper = Fact(
        "overview_backfill:commercial_paper",
        "USD",
        None,
        PERIOD,
        after_cutoff,
        amended.accession,
        0,
        strategy="note_dimension",
    )
    paper = future_paper._replace(filed=filed, accession=report.accession, value=5)
    direct = Fact("us-gaap:CommercialPaper", "USD", None, PERIOD, filed, report.accession, 25)
    result = overview(
        "ABC",
        after_cutoff,
        [report, amended],
        [],
        {},
        semantic=True,
        backfill=[future_paper],
    )
    assert "CommercialPaper" not in result.values
    result = overview(
        "ABC",
        after_cutoff,
        [report, amended],
        [],
        {},
        semantic=True,
        backfill=[paper, future_paper],
    )
    assert result.values["CommercialPaper"] == 5
    assert result.backfill["CommercialPaper"]["inputs"][0]["accession"] == report.accession
    result = overview(
        "ABC",
        after_cutoff,
        [report, amended],
        [direct],
        {},
        semantic=True,
        backfill=[paper, future_paper],
    )
    assert result.values["CommercialPaper"] == 25
    assert "CommercialPaper" not in result.backfill


@pytest.mark.parametrize(
    "label", ["Current portion of debt and finance leases", "Current portion of long-term debt"]
)
def test_custom_debt_components_under_liabilities_sum_without_cik(label):
    current, noncurrent = "abc:DebtCurrent", "abc:DebtNoncurrent"
    result = make_statement(
        [
            row(current, label, 20),
            row(noncurrent, "Debt and finance leases, net of current portion", 80),
        ],
        [raw(current, 20), raw(noncurrent, 80)],
        arcs=((current, "us-gaap:LiabilitiesCurrent", 1), (noncurrent, "us-gaap:Liabilities", 1)),
    ).debt((None, PERIOD))
    assert result["total_debt"].value == 100
    assert result["debt"].value == 100


def test_debt_subtotal_excludes_descendants_but_preserves_individual_fields():
    total = "us-gaap:DebtAndCapitalLeaseObligations"
    short = "us-gaap:ShortTermBorrowings"
    long = "us-gaap:LongTermDebtNoncurrent"
    resolver = make_statement(
        [
            row(total, "Total debt", 100),
            row(short, "Short-term borrowings", 20),
            row(long, "Long-term debt", 80),
        ],
        [raw(total, 100), raw(short, 20), raw(long, 80)],
        arcs=((total, "us-gaap:Liabilities", 1), (short, total, 1), (long, total, 1)),
    )
    values = resolver.debt((None, PERIOD))
    assert values["total_debt"].value == 100
    assert values["short_debt"].value == 20


def test_rounded_face_fact_and_conflicting_duplicate():
    tag = "us-gaap:CommercialPaper"
    resolver = make_statement(
        [row(tag, "Commercial paper", 5_208_000_000)],
        [raw(tag, 5_208_000_000, decimals=-5), raw(tag, 5_200_000_000, decimals=-8)],
    )
    assert resolver.match(resolver.rows["BalanceSheet"][0], (None, PERIOD)).value == 5_208_000_000
    resolver = make_statement(
        [row(tag, "Commercial paper", 5_208_000_000)],
        [raw(tag, 5_208_000_000, decimals=-5), raw(tag, 5_200_000_000, decimals=-5)],
    )
    assert resolver.match(resolver.rows["BalanceSheet"][0], (None, PERIOD)) is None


def test_face_dimension_sum_ignores_other_disclosure_axes_and_needs_full_scope():
    axis = "srt:ProductOrServiceAxis"
    tag = "us-gaap:DebtAndCapitalLeaseObligations"

    def resolver(facts):
        return make_statement(
            [row(tag, "Notes payable and other borrowings", 100)],
            facts,
            axes=[axis],
            arcs=((tag, "us-gaap:Liabilities", 1),),
        )

    facts = [
        raw(tag, 40, {axis: "custom:OneMember"}),
        raw(tag, 60, {axis: "custom:TwoMember"}),
        raw(tag, 40, {"srt:ConsolidatedEntitiesAxis": "srt:SubsidiariesMember"}),
    ]
    assert resolver(facts).debt((None, PERIOD))["total_debt"].value == 100
    assert "total_debt" not in resolver(facts[:1]).debt((None, PERIOD))


def test_cash_reconciliation_requires_unrestricted_or_explicit_total_restricted():
    combined = "us-gaap:CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents"
    restricted = "us-gaap:RestrictedCashAndCashEquivalents"
    rows = [row(combined, "Cash and cash equivalents", 105)]
    assert make_statement(rows, [raw(combined, 105)]).cash((None, PERIOD)) is None
    assert (
        make_statement(rows, [raw(combined, 105), raw(restricted, 5)]).cash((None, PERIOD)).value
        == 100
    )
    assert (
        make_statement(rows, [raw(combined, 105), raw(restricted, 5, unit="EUR")]).cash(
            (None, PERIOD)
        )
        is None
    )


def test_revenue_and_gross_loss_with_correct_scope():
    revenue, cost = "us-gaap:Revenues", "us-gaap:CostOfRevenue"
    resolver = make_statement(
        [
            row(revenue, "Total revenues", 100, DURATION),
            row(cost, "Total costs of revenue", 120, DURATION),
        ],
        [raw(revenue, 100), raw(cost, 120)],
        statement="IncomeStatement",
        arcs=((revenue, "us-gaap:GrossProfit", 1), (cost, "us-gaap:GrossProfit", -1)),
    )
    assert resolver.revenue((START, PERIOD)).value == 100
    assert resolver.gross((START, PERIOD)).value == -20


def test_da_excludes_impairment_and_other_components():
    tag = "abc:DepreciationAmortizationAndImpairment"
    resolver = make_statement(
        [row(tag, "Depreciation, amortization and impairment", 100, DURATION)],
        [raw(tag, 100)],
        statement="CashFlowStatement",
        arcs=((tag, "us-gaap:NetCashProvidedByUsedInOperatingActivities", 1),),
    )
    assert resolver.da((START, PERIOD)) is None


def test_canonical_ttm_and_future_filing_are_independent():
    fiscal = Filing("FY", date(2024, 12, 31), date(2025, 2, 1), None, "10-K", "FY")
    quarter = Filing("Q", PERIOD, date(2025, 11, 1), None, "10-Q", "Q")
    future = Filing("LATE", PERIOD, date(2025, 12, 31), None, "10-Q/A", "LATE")

    def make(filing, start, end, value, scope="total revenue"):
        return Fact(
            "overview:revenue",
            "USD",
            start,
            end,
            filing.filed,
            filing.accession,
            value,
            scope=scope,
        )

    original = [
        make(fiscal, date(2024, 1, 1), fiscal.period, 100),
        make(quarter, START, PERIOD, 90),
        make(quarter, date(2024, 1, 1), date(2024, 9, 30), 70),
    ]
    cutoff = date(2025, 12, 31)
    initial = overview("NEW", cutoff, [fiscal, quarter], [], {}, primary=original, semantic=True)
    late = make(future, START, PERIOD, 999)
    with_future = overview(
        "NEW", cutoff, [fiscal, quarter, future], [], {}, primary=[*original, late], semantic=True
    )
    assert initial.values["RevenueTTM"] == 120
    assert initial.values == with_future.values
    assert initial.sources == with_future.sources
    mismatch = [
        *original[:-1],
        make(quarter, date(2024, 1, 1), date(2024, 9, 30), 70, "net interest revenue"),
    ]
    assert (
        "RevenueTTM"
        not in overview(
            "NEW", cutoff, [fiscal, quarter], [], {}, primary=mismatch, semantic=True
        ).values
    )


def test_broken_balance_detail_with_matching_total_holds_ratios():
    filing = Filing("FY", PERIOD, date(2025, 11, 1), None, "10-K", "FY")
    facts = [
        Fact("us-gaap:" + tag, "USD", None, PERIOD, filing.filed, "FY", value)
        for tag, value in {
            "Assets": 100,
            "Liabilities": 80,
            "StockholdersEquity": 30,
            "LiabilitiesAndStockholdersEquity": 100,
        }.items()
    ]
    result = overview(
        "NEW",
        date(2025, 12, 31),
        [filing],
        facts,
        {"SharesOutstanding": 10, "_single_common_class": True, "_share_date": PERIOD},
        semantic=True,
    )
    assert result.values["TotalAssets"] == 100
    assert result.values["StockholdersEquity"] == 30
    assert result.balance_check["components_reconciled"] is False
    assert result.balance_check["reported_totals_reconciled"] is True
    assert "BookValue" not in result.values


def test_same_common_security_on_two_exchanges_and_concatenated_class_symbol():
    from tradingagents.dataflows.vendors.sec_overview import CoverFact, class_member, cover_values

    filing = Filing("Q", PERIOD, date(2025, 11, 1), None, "10-Q", "Q")
    stock = "us-gaap:StatementClassOfStockAxis"
    exchange = "dei:EntityListingsExchangeAxis"
    common = class_member({stock: "us-gaap:CommonStockMember", exchange: "exch:XNYS"}, listing=True)
    assert common == "commonstockmember"
    assert class_member({stock: "us-gaap:CommonStockMember", exchange: "exch:XNYS"}) == ""
    identity = [
        CoverFact("DocumentPeriodEndDate", PERIOD.isoformat(), "issuer", None, None),
        CoverFact("EntityCentralIndexKey", "999999", "issuer", None, None),
    ]
    multi_exchange = [
        CoverFact(tag, value, context, common, None)
        for context, market in (("ny", "NYSE"), ("ch", "CHX"))
        for tag, value in (
            ("TradingSymbol", "ABC"),
            ("Security12bTitle", "Capital stock"),
            ("SecurityExchangeName", market),
        )
    ]
    count = CoverFact("EntityCommonStockSharesOutstanding", 100, "shares", None, PERIOD)
    output = cover_values([*identity, *multi_exchange, count], "ABC", 999999, filing)
    assert output["Symbol"] == "ABC"
    assert set(output["Exchange"].split(", ")) == {"CHX", "NYSE"}
    assert output["SharesOutstanding"] == 100

    listings = [
        CoverFact(tag, value, member, member, None)
        for member, letter in (("classamember", "A"), ("classbmember", "B"))
        for tag, value in (
            ("TradingSymbol", "XYZ" + letter),
            ("Security12bTitle", f"Class {letter} Common Stock"),
            ("SecurityExchangeName", "NYSE"),
        )
    ]
    shares = [
        CoverFact("EntityCommonStockSharesOutstanding", 100, "sa", "classamember", PERIOD),
        CoverFact("EntityCommonStockSharesOutstanding", 200, "sb", "classbmember", PERIOD),
    ]
    output = cover_values([*identity, *listings, *shares], "XYZ.B", 999999, filing)
    assert output["Symbol"] == "XYZ.B"
    assert output["SharesOutstanding"] == 200
    assert not output["_single_common_class"]
    assert output["_common_share_counts"] == {"XYZ-A": 100, "XYZ-B": 200}


def test_pretax_operating_bridge_rejects_unclassified_and_wrong_signed_inputs():
    revenue = "us-gaap:Revenues"
    expenses = "abc:ExpensesAndOther"
    operating_cost = "us-gaap:SellingGeneralAndAdministrativeExpense"
    interest = "us-gaap:InterestExpense"
    pretax = "us-gaap:IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest"

    def resolve(cost_tag, interest_weight):
        facts = [(revenue, 100), (cost_tag, 60), (interest, 10), (expenses, 70), (pretax, 30)]
        statement = make_statement(
            [
                row(tag, "Revenue" if tag == revenue else tag, value, DURATION)
                for tag, value in facts
            ],
            [raw(tag, value) for tag, value in facts],
            statement="IncomeStatement",
            arcs=(
                (revenue, pretax, 1),
                (expenses, pretax, -1),
                (cost_tag, expenses, 1),
                (interest, expenses, interest_weight),
            ),
        )
        return statement.operating_income((START, PERIOD))

    assert resolve(operating_cost, 1).value == 40
    assert resolve(operating_cost, -1) is None
    assert resolve("abc:UnclassifiedCharge", 1) is None


def test_carrying_debt_note_reconciles_with_rounded_disclosure_only():
    from tradingagents.dataflows.vendors.sec_statement_resolver import Row

    face = "us-gaap:LongTermDebtNoncurrent"
    note = "us-gaap:DebtInstrumentCarryingAmount"
    period = (None, PERIOD)
    note_role = "http://example.test/role/FairValueMeasurements"

    def resolve(value, label):
        statement = make_statement(
            [row(face, "Long-term debt", 39_820_000_000)],
            [
                raw(face, 39_820_000_000, decimals="-6"),
                raw(note, value, decimals="-8"),
            ],
            arcs=((face, "us-gaap:Liabilities", 1),),
        )
        statement.notes[note_role] = [Row(note, label, "", note_role, 0, {INSTANT: value}, {})]
        return statement.debt(period).get("total_debt")

    assert resolve(39_800_000_000, "Debt obligations, carrying amount").value == 39_820_000_000
    assert resolve(36_500_000_000, "Debt obligations, carrying amount") is None
    assert resolve(39_800_000_000, "Debt obligations, fair value") is None


def test_notes_payable_schedule_proves_current_portion_of_term_debt():
    from dataclasses import replace

    principal, current, discount, noncurrent = (
        "us-gaap:NotesPayable",
        "us-gaap:DebtCurrent",
        "us-gaap:DebtInstrumentUnamortizedDiscountPremiumAndDebtIssuanceCostsNet",
        "us-gaap:LongTermDebtNoncurrent",
    )
    data = [
        row(principal, "Notes payable", 50152),
        row(current, "Less: current portion", 148),
        row(discount, "Less: unamortized discount and debt issuance costs", 351),
        row(noncurrent, "Total long-term debt", 49653),
    ]
    statement = make_statement(
        data, [raw(item["concept"], next(iter(item["values"].values()))) for item in data]
    )
    rows = statement.rows["BalanceSheet"]
    period = None, PERIOD
    face = statement.match(rows[-1], period)
    resolved = statement.notes_payable_carrying_value(rows, period, face)
    assert resolved.value == 49801
    assert resolved.strategy == "accounting_identity"
    assert statement.notes_payable_carrying_value(rows[1:], period, face) is None
    assert (
        statement.notes_payable_carrying_value(
            rows[:2] + [replace(rows[2], index=5), rows[-1]], period, face
        )
        is None
    )


def test_commercial_paper_program_reads_carrying_amount_and_rejects_conflicts():
    paper = "us-gaap:CommercialPaper"
    borrowing = "us-gaap:ShortTermBorrowings"
    scope = {"us-gaap:ShortTermDebtTypeAxis": "us-gaap:CommercialPaperMember"}
    period = None, PERIOD
    fields = [row(paper, "Commercial paper program", 1085)]
    facts = [raw(paper, 1085, scope), raw(paper, 1100, scope, decimals="-2")]
    arcs = [(paper, borrowing, 1)]
    reviewed = make_statement(fields, facts, arcs=arcs)
    assert reviewed.backfill_debt(period, {})["commercial_paper"].value == 1085
    assert "commercial_paper" not in make_statement(fields, facts).backfill_debt(period, {})
    conflict = make_statement(fields, [*facts, raw(paper, 1090, scope)], arcs=arcs)
    assert "commercial_paper" not in conflict.backfill_debt(period, {})

    basis = "us-gaap:FairValueByMeasurementBasisAxis"
    carrying = {**scope, basis: "us-gaap:CarryingReportedAmountFairValueDisclosureMember"}
    fair_value = {**scope, basis: "us-gaap:EstimateOfFairValueFairValueDisclosureMember"}
    reported = make_statement(
        [row(paper, "Carrying Amount - Commercial Paper", 0)],
        [raw(paper, 0, carrying), raw(paper, 7, fair_value)],
    )
    assert reported.backfill_debt(period, {})["commercial_paper"].value == 0


def test_term_debt_carrying_amount_requires_explicit_note_scope_and_face_tie():
    term = "us-gaap:LongTermDebt"
    total = "us-gaap:DebtAndCapitalLeaseObligations"
    period = None, PERIOD
    basis = "us-gaap:FairValueByMeasurementBasisAxis"
    rows = [
        row(term, "Long-term debt, including current portion", 186),
        row(term, "Carrying Amount", 100),
        row(total, "Total debt", 100),
    ]
    statement = make_statement(
        rows,
        [
            raw(term, 100, {basis: "us-gaap:CarryingReportedAmountFairValueDisclosureMember"}),
            raw(term, 86, {basis: "us-gaap:EstimateOfFairValueFairValueDisclosureMember"}),
            raw(total, 100),
        ],
    )
    title, carrying, face = statement.rows["BalanceSheet"]
    statement.notes[ROLE] = [title, carrying]
    verified_total = statement.match(face, period)
    assert statement.backfill_debt(period, {"total_debt": verified_total})["debt"].value == 100
    assert "debt" not in statement.backfill_debt(period, {})
    statement.notes[ROLE] = [carrying]
    assert "debt" not in statement.backfill_debt(period, {"total_debt": verified_total})
