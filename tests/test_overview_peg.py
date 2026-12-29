from datetime import date, timedelta

import pytest

from tradingagents.dataflows.fmp.overview import MarketOverview
from tradingagents.dataflows.vendors import sec_overview as sec
from tradingagents.dataflows.vendors.overview_peg import prior_eps_cutoff, trailing_peg

CUTOFF = date(2026, 12, 19)
SESSION = CUTOFF - timedelta(days=1)


def annual(year):
    return sec.Filing(
        str(year),
        date(year, 9, 30),
        date(year, 11, 1),
        None,
        "10-K",
        f"https://sec.example/{year}",
    )


def annual_peg(current_eps=6.0, previous_eps=5.0):
    old, current = annual(2025), annual(2026)
    facts = [
        sec.Fact(
            "us-gaap:EarningsPerShareDiluted",
            "USD/shares",
            date(filing.period.year - 1, 10, 1),
            filing.period,
            filing.filed,
            filing.accession,
            value,
        )
        for filing, value in ((old, previous_eps), (current, current_eps))
    ]
    cover = {"Symbol": "TEST", "Currency": "USD", "_single_common_class": True}
    previous = sec.overview("TEST", old.filed + timedelta(days=1), [old, current], facts, cover)
    now = sec.overview("TEST", CUTOFF, [old, current], facts, cover)
    market = MarketOverview(
        values={"TrailingPE": 30},
        audit_inputs={"TrailingPE": {"session": SESSION, "diluted_eps": current_eps, "splits": {}}},
    )
    return (
        sec.OverviewRun(1, [old, current], facts, now),
        sec.OverviewRun(1, [old, current], facts, previous),
        market,
    )


def test_diluted_annual_calculation_reuses_filed_eps():
    run, previous, market = annual_peg()
    assert prior_eps_cutoff(run, CUTOFF) == date(2025, 11, 2)
    result = trailing_peg(run, previous, market, CUTOFF)
    assert result.status == "calculated"
    assert result.growth_pct == pytest.approx(20)
    assert result.value == pytest.approx(1.5)
    assert "PEGRatio" not in run.result.values


def test_interim_windows_reuse_ytd_and_weighted_shares_with_exact_fiscal_match():
    reports = [
        sec.Filing(str(end), end, end + timedelta(days=28), None, form, str(end))
        for end, form in (
            (date(2024, 9, 30), "10-Q"),
            (date(2024, 12, 31), "10-K"),
            (date(2025, 9, 30), "10-Q"),
            (date(2025, 12, 31), "10-K"),
            (date(2026, 9, 30), "10-Q"),
        )
    ]
    facts = []
    for report, periods in zip(
        reports,
        (
            [(2024, 3)],
            [(2024, 4)],
            [(2024, 3), (2025, 4)],
            [(2025, 5)],
            [(2025, 4), (2026, 5)],
        ),
        strict=True,
    ):
        for year, earnings in periods:
            for tag, unit, amount in (
                ("EarningsPerShareDiluted", "USD/shares", earnings),
                ("WeightedAverageNumberOfDilutedSharesOutstanding", "shares", 100),
            ):
                facts.append(
                    sec.Fact(
                        "us-gaap:" + tag,
                        unit,
                        date(year, 1, 1),
                        report.period.replace(year=year),
                        report.filed,
                        report.accession,
                        amount,
                    )
                )
    cover = {"Symbol": "TEST", "Currency": "USD", "_single_common_class": True}
    previous = sec.overview("TEST", date(2025, 11, 1), reports, facts, cover)
    current = sec.overview("TEST", CUTOFF, reports, facts, cover)
    run = sec.OverviewRun(1, reports, facts, current)
    market = MarketOverview(
        values={"TrailingPE": 30},
        audit_inputs={"TrailingPE": {"session": SESSION, "diluted_eps": 6, "splits": {}}},
    )
    assert previous.diluted_eps_window.start == date(2024, 10, 1)
    assert current.diluted_eps_window.start == date(2025, 10, 1)
    assert prior_eps_cutoff(run, CUTOFF) == reports[2].filed + timedelta(days=1)
    result = trailing_peg(run, sec.OverviewRun(1, reports, facts, previous), market, CUTOFF)
    assert result.current_eps == pytest.approx(6)
    assert result.previous_eps == pytest.approx(5)
    assert result.value == pytest.approx(1.5)


@pytest.mark.parametrize(
    ("current", "previous", "reason"),
    [(0, 5, "Current"), (-6, 5, "Current"), (6, -5, "Prior"), (5, 5, "growth"), (4, 5, "growth")],
)
def test_nonpositive_inputs_are_not_applicable(current, previous, reason):
    result = trailing_peg(*annual_peg(current, previous), CUTOFF)
    assert result.status == "not_applicable"
    assert reason in result.reason
    assert result.value is None


def test_small_positive_growth_is_flagged_without_clipping():
    result = trailing_peg(*annual_peg(5.001, 5), CUTOFF)
    assert result.status == "calculated_near_zero_growth"
    assert result.value == pytest.approx(1500)


def test_normalizes_an_effective_split_after_prior_filing():
    run, previous, market = annual_peg()
    market.audit_inputs["TrailingPE"].update(diluted_eps=3, splits={date(2026, 12, 1): (2, 1)})
    result = trailing_peg(run, previous, market, CUTOFF)
    assert result.previous_eps == 2.5
    assert result.growth_pct == pytest.approx(20)
    assert result.value == pytest.approx(1.5)


@pytest.mark.parametrize(
    "issue",
    ["future_price", "unavailable_splits", "overlapping_split", "class", "period", "future_eps"],
)
def test_unverified_pit_or_share_inputs_are_rejected(issue):
    run, previous, market = annual_peg()
    if issue == "future_price":
        market.audit_inputs["TrailingPE"]["session"] = CUTOFF
    elif issue == "unavailable_splits":
        market.audit_inputs["TrailingPE"]["splits"] = None
    elif issue == "overlapping_split":
        market.audit_inputs["TrailingPE"]["splits"] = {date(2025, 8, 1): (2, 1)}
    elif issue == "class":
        previous.result.share_class = "A"
    elif issue == "period":
        window = previous.result.diluted_eps_window
        previous.result.diluted_eps_window = window._replace(end=window.end - timedelta(days=14))
    else:
        window = run.result.diluted_eps_window
        run.result.diluted_eps_window = window._replace(available=CUTOFF)
    assert trailing_peg(run, previous, market, CUTOFF).status == "pit_unverified"


def test_prior_eps_revision_is_guarded_by_release_date():
    run, previous, market = annual_peg()
    amendment = date(2026, 12, 10)
    revised = sec.Filing("revision", annual(2025).period, amendment, None, "10-K/A", "revision")
    revised_eps = run.facts[0]._replace(accession=revised.accession, filed=amendment, value=4.75)
    run = run._replace(filings=[*run.filings, revised], facts=[*run.facts, revised_eps])
    assert trailing_peg(run, previous, market, CUTOFF).status == "pit_unverified"
    assert trailing_peg(run, previous, market, date(2026, 12, 10)).value is None
    market.audit_inputs["TrailingPE"]["session"] = date(2026, 12, 9)
    assert trailing_peg(run, previous, market, date(2026, 12, 10)).value == pytest.approx(1.5)
