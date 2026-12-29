"""Compute an audit-only trailing PEG using the overview's SEC/FMP inputs."""

from dataclasses import dataclass
from datetime import timedelta
from math import isfinite, prod

from tradingagents.dataflows.vendors.sec_overview import ticker_key
from tradingagents.dataflows.vendors.sec_statement_resolver import rounding_interval

# One tenth of a percentage point is a warning for sensitivity to EPS rounding.
SMALL_GROWTH_PCT = 0.1


@dataclass
class TrailingPEG:
    current_eps: float | None = None
    previous_eps: float | None = None
    growth_pct: float | None = None
    pe: float | None = None
    value: float | None = None
    status: str = "missing"
    reason: str = ""
    source: str = ""


def prior_eps_cutoff(run, cutoff):
    """Locate the original same fiscal period's report already public by cutoff."""
    latest = run.result.latest_filing
    if latest is None:
        return None
    window = run.result.diluted_eps_window
    filings = [
        item
        for item in run.filings
        if item.form == latest.form
        and item.period <= item.available < cutoff
        and (
            item.period == window.start - timedelta(days=1)
            if window
            else abs((latest.period - item.period).days - 365) <= 7
        )
    ]
    if len({item.period for item in filings}) == 1:
        return min(item.available for item in filings) + timedelta(days=1)
    return None


def _revised_inputs(run, prior, cutoff):
    """Check original prior EPS inputs against later, still-PIT SEC facts."""
    periods = {
        item.accession: item for item in run.filings if item.period <= item.available < cutoff
    }
    current_window = run.result.diluted_eps_window
    newer = (*run.facts, *current_window.inputs)
    for original in prior.inputs:
        original_filing = periods.get(original.accession)
        if original_filing is None:
            continue
        low, high = rounding_interval(original.value, original.decimals)
        for candidate in newer:
            filed = periods.get(candidate.accession)
            if (
                not filed
                or filed.available <= original_filing.available
                or candidate.filed != filed.filed
                or candidate.end > filed.period
                or candidate[:4] != original[:4]
                or candidate.member != original.member
            ):
                continue
            other_low, other_high = rounding_interval(candidate.value, candidate.decimals)
            if low > other_high or other_low > high:
                return filed.url
    return None


def trailing_peg(run, previous, market, cutoff, *, prior_error=""):
    """Leave the Alpha Vantage PEGRatio field alone when its definition is unknown."""
    current = run.result
    prior = previous.result if previous else None
    now = current.diluted_eps_window
    before = prior.diluted_eps_window if prior else None
    current_source = current.sources.get("DilutedEPSTTM")
    previous_source = prior.sources.get("DilutedEPSTTM") if prior else None
    pe_source = market.sources.get("TrailingPE")
    result = TrailingPEG(
        current_eps=current.values.get("DilutedEPSTTM"),
        previous_eps=prior.values.get("DilutedEPSTTM") if prior else None,
        pe=market.values.get("TrailingPE"),
        source=" | ".join(
            dict.fromkeys(s for s in (current_source, previous_source, pe_source) if s)
        ),
    )

    def fail(status, reason):
        result.status, result.reason = status, reason
        return result

    if now is None or result.current_eps is None:
        status = "missing"
        reason = "No eligible current SEC diluted TTM EPS"
        if current.succession:
            status = "pit_unverified"
            reason = "No comparable diluted EPS bridge across the SEC registrant transition"
        return fail(status, reason)
    if now.available >= cutoff:
        return fail(
            "pit_unverified", "Current EPS filing was not available before New York midnight"
        )
    if (
        current.single_common_class is True
        and now.member is None
        or (
            current.single_common_class is False and now.member and current.class_eps[0] is not None
        )
    ):
        if result.current_eps <= 0:
            return fail("not_applicable", "Current listed-share diluted EPS is zero or negative")
    else:
        return fail("pit_unverified", "Current listed-share diluted EPS basis is unverified")
    if before is None or result.previous_eps is None:
        return fail(
            "missing", prior_error or "No eligible prior same fiscal period SEC diluted TTM EPS"
        )
    if before.available >= cutoff:
        return fail("pit_unverified", "Prior EPS filing was not available before New York midnight")
    if (
        current.latest_filing.form != prior.latest_filing.form
        or (now.start - before.end).days != 1
        or abs((now.end - now.start).days - (before.end - before.start).days) > 7
    ):
        return fail(
            "pit_unverified",
            "SEC TTM windows do not align to consecutive comparable fiscal periods",
        )
    if (
        run.cik != previous.cik
        or not current.values.get("Symbol")
        or not prior.values.get("Symbol")
        or ticker_key(current.values["Symbol"]) != ticker_key(prior.values["Symbol"])
        or current.share_class != prior.share_class
        or current.single_common_class != prior.single_common_class
        or now.member != before.member
        or not current.values.get("Currency")
        or current.values["Currency"] != prior.values.get("Currency")
    ):
        return fail(
            "pit_unverified",
            "Prior and current SEC reporting currency, issuer or listed class is unverified",
        )
    if revision := _revised_inputs(run, before, cutoff):
        result.source += " | " + revision
        return fail(
            "pit_unverified", "Later eligible SEC disclosure revises a prior diluted EPS input"
        )
    if result.previous_eps <= 0:
        return fail("not_applicable", "Prior listed-share diluted EPS is zero or negative")

    basis = market.audit_inputs.get("TrailingPE", {})
    session, splits = basis.get("session"), basis.get("splits")
    if not session or session >= cutoff or splits is None or result.pe is None:
        return fail(
            "pit_unverified", "PIT TrailingPE, last trade date or split basis could not be verified"
        )
    if result.pe <= 0:
        return fail("not_applicable", "TrailingPE is zero or negative")
    if any(before.start <= day <= before.available for day in splits):
        return fail("pit_unverified", "Split overlaps the prior EPS input windows or filing date")
    result.current_eps = basis["diluted_eps"]
    result.previous_eps /= prod(
        numerator / denominator
        for day, (numerator, denominator) in splits.items()
        if before.available < day <= session
    )
    result.growth_pct = (result.current_eps / result.previous_eps - 1) * 100
    if result.growth_pct <= 0:
        return fail("not_applicable", "Year-over-year diluted EPS growth is zero or negative")
    value = result.pe / result.growth_pct
    if not isfinite(value):
        return fail("missing", "Trailing PEG exceeds the finite numeric range")
    result.value = value
    result.status = (
        "calculated_near_zero_growth" if result.growth_pct < SMALL_GROWTH_PCT else "calculated"
    )
    return result
