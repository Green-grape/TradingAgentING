"""Dated V20 research instructions. Only one selected row enters an agent run."""

import re

import pandas as pd

from .strategy import SNAPSHOT
from .supply_chain import supply_evidence

THESIS = """US V20 | Test whether customer demand can reach this issuer's cash flow before expectations adjust.
Use evidence available by the signal close. Identify the observation date and source for material claims.
Keep estimates, company disclosures and proxies distinct. Treat missing evidence as unknown.

The 100-point demand score weights customer sales, acceleration, investment and direct links 25,
forecast sales growth 20, leading accounts 15, acceleration 10, positive growth breadth in SIC 10,
EPS revisions 15 and 20-session return 5. Missing EPS revisions receive the midpoint.
Require positive forecast growth, customer strength above 0.50 or positive leading accounts,
observed EPS revision at least -2%, 20-session return above -10% and verified KRW 300m turnover.
Retain eligible holdings in the top 40 first. Select 20, at most four per SIC and six per end market.
Sizing uses size bands, inverse volatility, valuation and financial checks, sector strength, upside
within a downside-risk decile and modeled drawdown risk. Cap each name at 8%, or 5% on warning
or failed reconciliation. Business and end-market caps are max(30%, 5% per selected constituent).
Limit indirect exposure to each named customer to 1%. Monthly decisions fill at the next session close.
The reference weight is a research baseline. Actual holdings are unknown unless supplied separately.
Use the supplied ranks and weights as computed. Never invent a missing input or rerank from prose."""

ROLES = {
    "fundamentals": (
        "Trace customer capex to orders, deferred revenue or backlog, then margins and operating "
        "cash flow. Check receivables and inventory for a false demand signal. Identify one "
        "disclosure that would invalidate the forecast."
    ),
    "market": (
        "Test 20-session strength against 65-session leadership and peers. Distinguish a broad "
        "reversal from a single-name rebound. Flag price moves that may have priced in growth."
    ),
    "news": (
        "Date the catalyst. Separate customer commitments, cancellations and guidance changes "
        "from speculative supply-chain links. Check whether revisions already captured the news."
    ),
    "social": (
        "Assess crowding and expectation risk. Do not treat sentiment as verified orders or EPS."
    ),
    "bull": (
        "Build the strongest demand transmission case. Link a dated customer or industry signal "
        "to issuer revenue, incremental margin and cash. Explain what estimates could still miss."
    ),
    "bear": (
        "Try to falsify the demand case. Check double orders, pull-forward, customer concentration, "
        "margin leakage and EPS cuts. Name the first measurable invalidation and its threshold."
    ),
    "research": (
        "Adjudicate which link in the customer-to-cash chain is best supported. Identify the "
        "weakest assumption and a dated KPI for the next review."
    ),
    "trader": (
        "Explain what would justify changing the reference allocation. Reconcile price strength "
        "with the catalyst and specify a measurable exit condition. No orders are being placed."
    ),
    "aggressive": (
        "Quantify the opportunity cost of underweighting a confirmed demand inflection. "
        "Account for risk-peer upside and the binding concentration limits."
    ),
    "conservative": (
        "Stress a lost customer, margin reversal and correlated end markets. Check warning flags "
        "and distinguish a modeled 30% loss event from expected loss."
    ),
    "neutral": (
        "Compare the two risk cases at the reference size. State which new observation would "
        "change the balance and which risks cannot be assessed from a single issuer."
    ),
    "portfolio": (
        "Decide independently. In the investment thesis say whether to keep, reduce or reject "
        "the V20 allocation, explain any deviation, and name a falsifying KPI. Put your own "
        "proposed portfolio fraction in target_weight. For the historical review the simulator caps "
        "each target at its reference weight, floors it at zero and leaves any reduction in cash. "
        "Do not claim that this single-name opinion rebalances the 20-name book."
    ),
}


def signal_for(row):
    """Allowlist signal-time evidence only. Do not pass a DataFrame or arbitrary text."""
    if not re.fullmatch(r"[A-Z][A-Z0-9.\-]{0,14}", row.ticker):
        raise ValueError("Invalid V20 ticker")
    limit = 0.05 if row.quality or not row.matched else 0.08
    evidence = (
        f"{row.ticker} | {row.date} US close | {row.bm} / {row.end}\n"
        f"Rank {row['rank']}/20, demand {row.D:.2f}/100, reference weight {row.weight:.4%}, "
        f"name cap {limit:.0%}, top-40 retention {'yes' if row.retained else 'no'}.\n"
        f"Sector score {row.A:.3f}, risk-peer upside percentile {row.neutral:.1%}, "
        f"modeled -30% touch probability over 252 / 504 sessions "
        f"{row.pdown252:.1%} / {row.pdown504:.1%}.\n"
        f"Accounting warning {bool(row.quality)}, reconciled {bool(row.matched)}, "
        f"reverse DCF check {bool(row.MRD)}, downside valuation check {bool(row.passB)}."
    )
    eps = "unobserved" if pd.isna(row.rev) else f"{row.rev:+.2%}"
    lead = "unobserved" if pd.isna(row.lead) else f"{row.lead:+.4f}"
    if row.date == SNAPSHOT:
        stage = row.stage + (f" #{row.stage_rank}" if row.stage_rank else "")
        evidence += (
            f"\nDaily screen only. Industry {stage}, customer strength {row.customer:.3f}, "
            f"forecast sales growth {row.sales:+.2%}, leading accounts {lead}, "
            f"EPS revision {eps}, 20-session return {row.r20:+.2%}."
        )
    else:
        evidence += (
            f"\nMonth-end signal. Forecast sales growth {row.sales:+.2%}, leading accounts {lead}, "
            f"lagged EPS revision {eps}, 20-session return {row.r20:+.2%}. "
            "Historical customer subscore unavailable."
        )
    return {
        "date": row.date,
        "ticker": row.ticker,
        "weight": float(row.weight),
        "evidence": evidence + "\n" + supply_evidence(row.issuer, row.date),
    }


def validate_signal(signal, ticker, day, asset_type="stock"):
    if asset_type != "stock" or signal["ticker"] != ticker or signal["date"] != day:
        raise ValueError("V20 requires the exact stock ticker and signal date")


def prompt(signal, role):
    return f"{THESIS}\n\n{signal['evidence']}\n\nYour V20 task: {ROLES[role]}"


def comparison(signal, proposed):
    agent = "unavailable" if proposed is None else f"{proposed:+.4%}"
    return f"V20 reference weight {signal['weight']:.4%} | Agent target weight {agent}"
