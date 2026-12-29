"""Narrow source-data corrections and issuer history, independent of statement accounting."""

from datetime import date

# These MCD income statements label shares in millions but omit the iXBRL scale.
MCD_SHARE_SCALE = {
    "0000063908-25-000012",
    "0000063908-25-000059",
    "0000063908-26-000035",
    "0000063908-26-000083",
}


def correct_weighted_share_scale(fact):
    return (
        fact.accession in MCD_SHARE_SCALE
        and fact.unit == "shares"
        and fact.member is None
        and fact.concept
        in {
            "us-gaap:WeightedAverageNumberOfSharesOutstandingBasic",
            "us-gaap:WeightedAverageNumberOfDilutedSharesOutstanding",
        }
    )


# (successor CIK, predecessor CIK, effective date, public filing date, original filing).
ISSUER_TRANSITIONS = {
    "XOM": (
        2115436,
        34088,
        date(2026, 7, 1),
        date(2026, 7, 1),
        "https://www.sec.gov/Archives/edgar/data/2115436/000119312526291990/d71068d8k12b.htm",
    ),
}


def issuer_transition(symbol, current_cik):
    key = symbol.strip().strip("\"'“”‘’").upper().replace(".", "-")
    transition = ISSUER_TRANSITIONS.get(key)
    return transition if transition and current_cik == transition[0] else None


def issuer_cik(symbol, current_cik, cutoff):
    transition = issuer_transition(symbol, current_cik)
    if transition:
        successor, predecessor, effective, published, _ = transition
        if current_cik == successor and cutoff <= max(effective, published):
            return predecessor
    return current_cik


def issuer_history(symbol, current_cik, cutoff):
    """Yield registrants in order of precedence and their exclusive filing cutoffs."""
    active = issuer_cik(symbol, current_cik, cutoff)
    yield active, cutoff
    transition = issuer_transition(symbol, current_cik)
    if transition and active == current_cik:
        _, predecessor, effective, published, _ = transition
        yield predecessor, max(effective, published)
