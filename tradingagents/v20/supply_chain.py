"""Dated evidence for the research graph. Never used to refit or rerank the frozen book."""

import re
from functools import lru_cache

import pandas as pd

from .strategy import SNAPSHOT, _read


@lru_cache(maxsize=3)
def _graph(name):
    return _read(name + ".csv.gz")


def _symbol(value):
    return value if re.fullmatch(r"[A-Z][A-Z0-9.\-]{0,14}", str(value)) else "unknown"


def supply_evidence(issuer, day):
    """Match by CIK in either direction. Exclude same-day and expired observations."""
    rel = _graph("relations")
    active = rel[rel.start.lt(day) & rel.end.ge(day)].sort_values("start", ascending=False)
    lines = [
        "Supply chain | Recorded links are research leads. Verify timing and economic exposure."
    ]
    for label, own, peer in [
        ("Customers", "issuer", "customer"),
        ("Suppliers", "customer_cik", "supplier"),
    ]:
        linked = active[active[own] == issuer].drop_duplicates(peer)
        items = [
            f"{_symbol(getattr(r, peer))} ({r.kind}, {r.start})"
            for r in linked.head(5).itertuples()
        ]
        lines.append(
            f"{label} ({len(linked)} dated, up to five shown): " + (", ".join(items) or "unknown")
        )

    signals = _graph("customer-signals")
    first = (pd.Timestamp(day) - pd.Timedelta(days=180)).date().isoformat()
    recent = (
        signals[
            signals.supplier_cik.eq(issuer)
            & signals.signal_date.between(first, day, inclusive="left")
            & signals.use_from.le(signals.signal_date)
            & signals.use_to.ge(day)
        ]
        .sort_values("signal_date", ascending=False)
        .drop_duplicates("customer_cik")
    )
    for r in recent.head(3).itertuples():
        facts = [
            f"{label} {value:+.2f}{unit}"
            for label, value, unit in [
                ("sales YoY", r.sales_yoy, "%"),
                ("acceleration", r.accel_pp, "pp"),
                ("capex change", r.capex, "%"),
            ]
            if pd.notna(value)
        ]
        if facts:
            lines.append(
                f"Customer proxy {_symbol(r.customer_ticker)} {r.signal_date}: " + ", ".join(facts)
            )

    # V8 is a static research snapshot. A contract date is not a publication date.
    if day == SNAPSHOT:
        graph = _graph("supply-chain")
        main = graph[graph.in_main == 1]
        for own, peer in [("supplier", "customer"), ("customer", "supplier")]:
            edges = main[main[own + "_cik"] == issuer]
            names = sorted({_symbol(t) for t in edges[peer + "_ticker"]})[:5]
            if names:
                lines.append(f"Dec 28 static {peer} leads (unverified): " + ", ".join(names))
    lines.append(
        "Do not infer revenue shares or a live contract. Proxies do not change frozen scores."
    )
    return "\n".join(lines)
