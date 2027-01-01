"""Outcome-only diagnostics. This module never builds a live agent prompt."""

import numpy as np
import pandas as pd

from .fund import price_panel
from .replay import WINDOWS
from .v20 import DATA


def rank_metrics(probability, result, target):
    """Average ranks and fractional ties at the boundary of the top fifth."""
    p = probability.round(12)
    k = len(p) // 5
    edge = p.nlargest(k).iloc[-1]
    weights = p.gt(edge).astype(float)
    weights[p == edge] = (k - weights.sum()) / (p == edge).sum()
    return {
        "rank_ic": p.rank().corr(result.rank())
        if p.nunique() > 1 and result.nunique() > 1
        else np.nan,
        "top5_mean": weights @ result / k,
        "top5_hit": weights @ target / k,
        "all_mean": result.mean(),
    }


def by_date(detail):
    from .event_replay import scores

    rows, bins = [], []
    for method in ("previous", "event", "prior"):
        subset = detail[detail.method.eq("event" if method == "prior" else method)]
        for day, frame in subset.groupby("date"):
            p = frame.prior if method == "prior" else frame.probability_up
            rows.append(
                dict(
                    date=day,
                    method=method,
                    realized=frame.y.mean(),
                    **scores(frame.y, p),
                    **rank_metrics(p, frame.asset_return, frame.y),
                )
            )
        p = subset.prior if method == "prior" else subset.probability_up
        labels = pd.cut(
            p.round(12),
            [-np.inf, 0.5, 0.525, 0.55, np.inf],
            labels=["<50", "50–<52.5", "52.5–<55", "55+"],
            right=False,
        )
        for label, x in subset.groupby(labels, observed=True):
            bins.append(
                {
                    "method": method,
                    "bin_pct": label,
                    "n": len(x),
                    "mean_p": p.loc[x.index].mean(),
                    "up_rate": x.y.mean(),
                }
            )
    return pd.DataFrame(rows), pd.DataFrame(bins)


def extended(detail, market):
    """Allow later completion with a full, consistently adjusted daily panel indexed by date and ticker."""
    opens = market.Open.unstack("ticker").sort_index()
    closes = market.Close.unstack("ticker").sort_index()
    rows = []
    for day, g in detail[detail.method.eq("event")].groupby("date"):
        panel = g.set_index("ticker", verify_integrity=True)
        start = opens.index.get_loc(g.entry.iat[0])
        for col, n, threshold in [
            ("beat_qqq_65", 65, 0),
            ("touch30_252", 252, 0.30),
            ("touch30_504", 504, 0.30),
            ("touch100_504", 504, 1.0),
        ]:
            row = {"date": day, "forecast": col, "status": "pending"}
            if start + n < len(opens):
                window = opens.iloc[start : start + n + 1][[*panel.index, "QQQ"]]
                marks = closes.iloc[start : start + n][panel.index]
                if not all(
                    np.isfinite(x.to_numpy()).all() and x.gt(0).all().all() for x in [window, marks]
                ):
                    raise ValueError("Incomplete price history")
                if n == 65:
                    ret = window.iloc[-1] / window.iloc[0] - 1
                    result = ret.loc[panel.index] - ret.QQQ
                    target = (result > 0).astype(int)
                else:
                    result = marks.max() / window.iloc[0][panel.index] - 1
                    target = (result >= threshold).astype(int)
                p = panel[col]
                row.update(
                    status="scored",
                    brier=((p - target) ** 2).mean(),
                    **rank_metrics(p, result, target),
                )
            rows.append(row)
    return pd.DataFrame(rows)


def net_book(book, prices, fee=0.001):
    """Charge per dollar traded, from initial cash to final liquidation. Weights on net NAV."""
    if not 0 <= fee < 1:
        raise ValueError("Invalid fee")
    nav, traded, concentration = [1.0], 0.0, []
    held = pd.Series(0.0, index=book.columns)
    for day, entry, exit_day in WINDOWS:
        w = book.loc[day]
        if not np.isfinite(w).all() or (w < 0).any() or w.sum() > 1.0000001:
            raise ValueError("Invalid weights")
        panel = prices.loc[entry:exit_day, w.index]
        if (
            len(panel) != 21
            or not np.isfinite(panel.to_numpy()).all()
            or not panel.gt(0).all().all()
        ):
            raise ValueError("Missing opens")
        # Fixed point: the purchase amount itself depends on post-cost NAV.
        capital = nav[-1]
        for _ in range(100):
            flow = (w * capital - held).abs().sum()
            updated = nav[-1] - flow * fee
            if abs(capital - updated) < 1e-13:
                break
            capital = updated
        else:
            raise ArithmeticError("Cost iteration failed")
        traded += flow
        path = panel / panel.iloc[0] * (w * capital)
        held = path.iloc[-1]
        nav.extend((path.sum(axis=1) + capital * (1 - w.sum())).tolist())
        concentration.append((w**2).sum())
    traded += held.sum()
    nav.append(nav[-1] - held.sum() * fee)
    curve = pd.Series(nav)
    return {
        "net": nav[-1] - 1,
        "mdd": (curve / curve.cummax() - 1).min(),
        "turnover": traded,
        "fees": fee * traded,
        "max_weight": book.max().max(),
        "stock_hhi": np.mean(concentration),
    }


def costs(strategy, detail):
    """Secondary fee sensitivity. The E portfolios come from the earlier saved PM runs."""
    from .fund_replay import compare, load_trial

    saved = [load_trial(DATA / f"fund-{strategy}-{n}.json") for n in range(1, 4)]
    ledger, _, _ = compare(strategy, saved)
    prices = price_panel().Open.unstack("ticker").sort_index()
    books = {
        m: detail[detail.method.eq(m)].pivot(index="date", columns="ticker", values="exposure")
        for m in ["previous", "event"]
    }
    for arm, group in ledger[ledger.arm.str.startswith("E")].groupby("arm"):
        books["archived_" + arm] = group.pivot(index="date", columns="ticker", values="weight")
    return pd.DataFrame(
        [
            dict(method=m, gross=net_book(w, prices, 0)["net"], **net_book(w, prices))
            for m, w in books.items()
        ]
    )


def diagnostics(strategy, detail):
    daily, bins = by_date(detail)
    return {
        "per_date": daily,
        "reliability": bins,
        "cost_10bp": costs(strategy, detail),
        "long_horizon": extended(detail, price_panel()),
    }
