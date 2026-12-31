"""Score the saved GGROUP ranking and its capital allocation alternatives without new LLM calls."""

import itertools
from pathlib import Path

import numpy as np
import pandas as pd

from .event_diagnostics import net_book
from .event_replay import archive as old_archive, ensemble, scores
from .fund import check_weights, price_panel, quant_size, universe
from .ggroup25 import Experiment
from .pulse_graph import archive, live
from .pulse_inputs import DATES, SYMBOLS, TARGETS, daily, labels, rates
from .replay import WINDOWS
from .v20 import _bounded, _read

FEE = 0.001


def order(g):
    return g.sort_values(
        ["beat_ew", "expected_return", "ticker"], ascending=[False, False, True]
    ).ticker.tolist()


def choose(df, *, revision=False):
    """Freeze every weight before loading evaluation prices."""
    members = _read("pulse-members.csv").set_index("ticker").loc[SYMBOLS]
    ten = members.index[members.nonfinancial10.eq(1)].tolist()
    thirteen = members.index[members.common13.eq(1)].tolist()
    books = {}
    for i, day in enumerate(DATES):
        data = df[df.date == day]
        b = universe("v20", day)
        p = data.set_index("ticker")
        if sorted(p.index) != SYMBOLS:
            raise ValueError("Each ranking must cover 25 names")
        ranked = order(data)
        chosen = ranked[:7]

        def add(method, w, validate=True, b=b, day=day):
            if validate:
                check_weights("v20", b, w, max(0, 1 - sum(w.values())))
            books.setdefault(method, {})[day] = w

        def equal(method, picks, budget, validate=True):
            add(method, dict.fromkeys(picks, budget / len(picks)), validate)

        equal("agent7", chosen, 0.35)
        equal("agent5", ranked[:5], 0.25)
        equal("agent20", ranked[:20], 1.0)
        for method, values in {
            "confidence": (p.beat_ew - 0.5).clip(lower=0) + 0.01,
            "inverse_vol": 1 / daily(day).vol,
        }.items():
            weights = _bounded(
                values.loc[chosen].to_numpy(), 0.35, b.loc[chosen, "limit"].to_numpy()
            )
            add(method, dict(zip(chosen, weights, strict=True)))
        sized = quant_size("v20", b, chosen)
        add("v20_sizing", sized)
        add("v20_sizing35", {t: value * 0.35 / sum(sized.values()) for t, value in sized.items()})
        # Compare old and new scores with identical treatment of boundary ties.
        score = p.beat_ew.round(10)
        cut = score.nlargest(7).min()
        fractions = score.gt(cut).astype(float)
        fractions[score == cut] = (7 - fractions.sum()) / score.eq(cut).sum()
        add("agent7_fractional", (fractions[fractions > 0] * 0.05).to_dict())
        equal("equal25", SYMBOLS, 1.0, False)
        equal("equal35", SYMBOLS, 0.35, False)
        # An executable base-rate-only diagnostic with no arbitrary tie-breaking.
        cond = p.prior_beat_ew
        if revision:
            edge = cond.nlargest(7).min()
            share = cond.gt(edge).astype(float)
            share[cond == edge] = (7 - share.sum()) / cond.eq(edge).sum()
            add("python7", (share[share > 0] * 0.05).to_dict())
        else:
            group = cond.index[cond.eq(cond.max())].tolist()
            equal("prior_strong", group, 0.35, False)
        equal("agent13", [s for s in ranked if s in thirteen][:7], 0.35)
        equal("equal13_35", thirteen, 0.35)
        t = [s for s in ranked if s in ten]
        if i == 0:
            basket = t[:7]
        else:
            old = set(books["agent10_swap"][DATES[0]])
            basket = [s for s in t if s in old][:6] + [next(s for s in t if s not in old)]
        equal("agent10_swap", basket, 0.35)
        equal("equal10_35", ten, 0.35)
        jpf = members[["jpf_nov", "jpf_dec"][i]]
        add("jpf1", jpf[jpf > 0].to_dict(), False)
        for t in ["SPY", "QQQ"]:
            add(t, {t: 1.0}, False)
    for strategy in ("v20", "v17b1"):
        books[strategy] = {
            day: panel.set_index("ticker").weight.to_dict()
            for day, panel in zip(DATES, Experiment(strategy).books(), strict=True)
        }
    return {
        k: pd.DataFrame.from_dict(v, orient="index")
        .reindex(index=DATES, columns=SYMBOLS + ["SPY", "QQQ"])
        .fillna(0.0)
        for k, v in books.items()
    }


def performance(books, prices):
    rows, curves = [], {}
    for k, w in books.items():
        z = net_book(w, prices, FEE)
        segments = []
        capital = 1.0
        for day, entry, end in WINDOWS:
            mat = prices.loc[entry:end, w.columns]
            curve = capital * (1 + (mat / mat.iloc[0] - 1) @ w.loc[day])
            segments.append(curve.iloc[1:] if segments else curve)
            capital = curve.iloc[-1]
        full = pd.concat(segments)
        curves[k] = full
        universe_names = SYMBOLS
        if k in ("agent10_swap", "equal10_35", "agent13", "equal13_35", "jpf1"):
            col = "equal10_35" if k in ("agent10_swap", "equal10_35") else "equal13_35"
            universe_names = books[col].columns[books[col].iloc[0].gt(0)]
        matched = w * 0
        for day in DATES:
            matched.loc[day, universe_names] = w.loc[day].sum() / len(universe_names)
        benchmark = net_book(matched, prices, FEE)["net"]
        rows.append(
            {
                "portfolio": k,
                "nov": full.iat[20] - 1,
                "dec": full.iat[-1] / full.iat[20] - 1,
                "gross": capital - 1,
                "avg_stock": w.sum(axis=1).mean(),
                "matched_net": benchmark,
                "selection_net": z["net"] - benchmark,
                **z,
            }
        )
    return pd.DataFrame(rows).set_index("portfolio"), pd.DataFrame(curves)


def simulated_net(weights, returns, fee=FEE):
    """Exact same cost convention as net_book. Purchases, drift-adjusted rebalance and final sales."""
    u, v = weights[:, 0, :], weights[:, 1, :]
    initial = 1 / (1 + fee * u.sum(axis=1))
    before = initial * (1 + u @ returns[0])
    held = initial[:, None] * u * (1 + returns[0])
    capital = before.copy()
    for _ in range(8):
        capital = before - fee * np.abs(capital[:, None] * v - held).sum(axis=1)
    return capital * (1 + v @ returns[1] - fee * (v @ (1 + returns[1]))) - 1


def alternatives(books, prices, summary):
    rng = np.random.default_rng(20261231)
    rows = []
    for label in ["agent7", "agent10_swap"]:
        if label not in books:
            continue
        symbols = (
            SYMBOLS
            if label == "agent7"
            else books["equal10_35"].columns[books["equal10_35"].iloc[0].gt(0)].tolist()
        )
        n = len(symbols)
        w = books[label][symbols].to_numpy()
        overlap = int(((w[0] > 0) & (w[1] > 0)).sum())
        if n == 10:
            candidates = []
            for held in itertools.combinations(range(10), 7):
                for drop in held:
                    for add in sorted(set(range(10)) - set(held)):
                        a = np.zeros_like(w)
                        a[:, list(held)] = 0.05
                        a[1, drop] = 0
                        a[1, add] = 0.05
                        candidates.append(a)
            baskets = np.stack(candidates)
        else:
            # Random permutations preserve exposure, both counts and the exact overlap.
            perm = rng.random((10000, n)).argsort(axis=1)
            baskets = w[:, perm].transpose(1, 0, 2)
        ret = np.array(
            [(prices.loc[b, symbols] / prices.loc[a, symbols] - 1).values for _, a, b in WINDOWS]
        )
        trial = simulated_net(baskets, ret)
        actual = simulated_net(w[None], ret)[0]
        if abs(actual - summary.at[label, "net"]) > 1e-10:
            raise ArithmeticError("Replay mismatch")
        ties = np.abs(trial - actual) < 1e-12
        rows.append(
            {
                "portfolio": label,
                "n": len(trial),
                "overlap": overlap,
                "actual": actual,
                "median": np.median(trial),
                "q05": np.quantile(trial, 0.05),
                "q95": np.quantile(trial, 0.95),
                "below": np.mean(trial < actual - 1e-12),
                "percentile": np.mean(trial < actual - 1e-12) + 0.5 * ties.mean(),
                "positive": np.mean(trial > 0),
            }
        )
    return pd.DataFrame(rows)


def scoring(df, prices):
    base, _ = rates()
    frames = []
    for day, entry, end in WINDOWS:
        ret = prices.loc[end, SYMBOLS] / prices.loc[entry, SYMBOLS] - 1
        real = labels(ret).add_prefix("y_")
        real["ret"] = ret
        real["excess"] = ret - ret.mean()
        merged = (
            df[df.date.eq(day)].set_index("ticker").join(real, how="left", validate="one_to_one")
        )
        merged["rank"] = pd.Series(range(1, 26), index=order(df[df.date.eq(day)]))
        frames.append(merged.reset_index())
    obs = pd.concat(frames, ignore_index=True)
    for strategy in ("v20", "v17b1"):
        key = strategy + "-ggroup25"
        old = ensemble(old_archive(key))[["date", "ticker", "probability_up"]]
        obs = obs.merge(
            old.rename(columns={"probability_up": strategy}),
            on=["date", "ticker"],
            validate="one_to_one",
        )
    metrics = []
    ranked = []
    for day, g in [("both", obs), *obs.groupby("date")]:
        for target in TARGETS:
            y = g["y_" + target]
            a = scores(y, g[target])
            bs0 = ((y - base[target]) ** 2).mean()
            bsp = ((y - g["prior_" + target]) ** 2).mean()
            metrics.append(
                {
                    "period": day,
                    "target": target,
                    "n": len(g),
                    "realized": y.mean(),
                    "flat_brier": bs0,
                    "prior_brier": bsp,
                    "bss_vs_prior": 1 - a["brier"] / bsp,
                    **a,
                }
            )
        if day == "both":
            continue
        for signal in ["expected_return", "beat_ew", "prior_beat_ew", "v20", "v17b1"]:
            x = g[signal].round(10)
            if signal == "beat_ew":
                w = g["rank"].le(5).astype(float)
            else:
                edge = x.nlargest(5).min()
                w = x.gt(edge).astype(float)
                w[x == edge] = (5 - w.sum()) / x.eq(edge).sum()
            ranked.append(
                {
                    "date": day,
                    "signal": signal,
                    "rank_ic": x.rank().corr(g.ret.rank()),
                    "top5": w @ g.ret / 5,
                    "top5_excess": w @ g.excess / 5,
                    "top5_precision": w @ g.y_top5 / 5,
                }
            )
    return obs, pd.DataFrame(metrics), pd.DataFrame(ranked)


def controls(df, books, prices):
    """Distinguish tie-breaking, AI ranking and momentum conditioning at fixed 35% exposure."""
    rng = np.random.default_rng(20261231)
    # One randomly sampled seven-stock portfolio per month from the high-prior group.
    # Overlap is endogenous in this control and is charged at realized costs.
    raw = []
    tied = []
    for day in DATES:
        g = df[df.date.eq(day)].set_index("ticker").loc[SYMBOLS]
        high = np.flatnonzero(g.prior_beat_ew.eq(g.prior_beat_ew.max()).values)
        samples = high[rng.random((10000, len(high))).argsort(axis=1)[:, :7]]
        w = np.zeros((10000, 25))
        w[np.arange(len(w))[:, None], samples] = 0.05
        raw.append(w)
        ordered = order(g.reset_index())
        edge = g.loc[ordered[6]]
        score = g.beat_ew
        er = g.expected_return
        ahead = g.index[
            (score > edge.beat_ew) | ((score == edge.beat_ew) & (er > edge.expected_return))
        ]
        boundary = g.index[(score == edge.beat_ew) & (er == edge.expected_return)]
        tied.append(
            [
                list(ahead) + list(group)
                for group in itertools.combinations(boundary, 7 - len(ahead))
            ]
        )
    ret = np.array(
        [(prices.loc[b, SYMBOLS] / prices.loc[a, SYMBOLS] - 1).values for _, a, b in WINDOWS]
    )
    trials = simulated_net(np.stack(raw, axis=1), ret)
    agent = simulated_net(books["agent7"][SYMBOLS].values[None], ret)[0]
    checks = []
    for a, b in itertools.product(*tied):
        picks = np.array([[float(t in chosen) * 0.05 for t in SYMBOLS] for chosen in (a, b)])
        checks.append(
            {
                "nov": ",".join(sorted(a)),
                "dec": ",".join(sorted(b)),
                "net": simulated_net(picks[None], ret)[0],
            }
        )
    return pd.DataFrame(
        [
            {
                "n": len(trials),
                "median": np.median(trials),
                "below": np.mean(trials < agent - 1e-12),
                "q05": np.quantile(trials, 0.05),
                "q95": np.quantile(trials, 0.95),
            }
        ]
    ), pd.DataFrame(checks)


def prior_portfolios(books):
    """Old forecasts target absolute gains. Fractionally share a tied seventh place."""
    for strategy in ("v20", "v17b1"):
        p = (
            ensemble(old_archive(strategy + "-ggroup25"))
            .pivot(index="date", columns="ticker", values="probability_up")
            .round(10)
        )
        by_signal = books["agent7"] * 0.0
        for day in DATES:
            x = p.loc[day]
            edge = x.nlargest(7).min()
            w = (x > edge).astype(float)
            w[x == edge] = (7 - w.sum()) / x.eq(edge).sum()
            by_signal.loc[day, w.index] = w * 0.05
        books[strategy + "_rank7"] = by_signal


def evaluate(df, *, revision=False):
    books = choose(df, revision=revision)
    if revision:
        original = choose(archive())
        for key in ("agent7", "agent7_fractional", "v20_sizing", "v20_sizing35", "prior_strong"):
            books["old_" + key] = original[key]
    prior_portfolios(books)
    opens = price_panel().Open.unstack("ticker").sort_index()
    obs, score, rank = scoring(df, opens)
    summary, nav = performance(books, opens)
    # The high/low split is defined by the original two-level momentum prior.
    if revision:
        from .pulse_inputs import priors

        comparison = df.copy()
        for day in DATES:
            mask = df.date.eq(day)
            comparison.loc[mask, "prior_beat_ew"] = df.loc[mask, "ticker"].map(priors(day).beat_ew)
    else:
        comparison = df
    strong, ties = controls(comparison, books, opens)
    closes = price_panel().Close.unstack("ticker").sort_index()
    sub = {k: books[k] for k in ["agent13", "equal13_35", "jpf1", "agent10_swap", "equal10_35"]}
    secondary, _ = performance(sub, closes)
    reference = alternatives(sub, closes, secondary)

    return {
        "prior_random": strong,
        "tie_sensitivity": ties,
        "close_subset": secondary.reset_index(),
        "close_random": reference,
        "scores": score,
        "ranking": rank,
        "portfolio": summary.reset_index(),
        "random": alternatives(books, opens, summary),
        "stocks": obs,
        "gross_nav": nav.rename_axis("date").reset_index(),
        "weights": pd.concat(books, names=["portfolio", "date"]).reset_index(),
    }


def run(config, *, output=None, saved=None, emit=print, revision=False):
    if output and saved:
        raise ValueError("Use one input mode")
    if output:
        saved = live(config, output, revision=revision)
    tables = evaluate(archive(saved, revision=revision), revision=revision)
    for name, table in tables.items():
        if name not in ("stocks", "gross_nav", "weights"):
            emit(name)
            emit(table.to_string(index=False, float_format=lambda v: f"{v:.6f}"))
        if output:
            table.to_csv(Path(output) / f"{name}.csv", index=False)
    return tables
