"""Offline-first GGROUP review. The scorer alone opens realized returns after decisions are sealed."""

import io
from pathlib import Path

import pandas as pd

from .review_customer import signals
from .review_graph import archived, live
from .review_inputs import DATA, DAYS, asset, combine, require, snapshot

REPORT = "GGROUP25_Decision_Repair.html"


def recommendations(decisions):
    require(set(decisions) == set(DAYS), "Expected exactly 23 dates")
    rows = []
    for i, stage in decisions.items():
        fc = combine(i, stage["X"])
        prior = snapshot(i)["stocks"]
        for arm in ("J", "U", "V", "I", "R", "T", "K"):
            if arm not in stage:
                continue
            book = stage["J"] if arm in ("U", "V") else stage[arm]
            for k, pm in book["stocks"].items():
                fc0 = prior[k]["analyst"] if arm in ("R", "K") else fc[k]
                edit = stage[arm].get(k, {}) if arm in ("U", "V") else {}
                rows.append(
                    {
                        "method": arm,
                        "idx": i,
                        "code": k,
                        "weight": edit.get("weight", pm["weight"]) / 100,
                        "expected": edit.get("mu", pm["expected"]) / 100,
                        "pUp": (fc0["up"] + edit.get("dUp", 0)) / 100,
                        "pBeat": (fc0["beat"] + edit.get("dBeat", 0)) / 100,
                        "pReport": fc0["pReport"] / 100,
                        "pSurprise": fc0["pSurprise"] / 100,
                        "why": edit.get("why", pm["why"]),
                        "falsify": edit.get("cancel", pm["falsify"]),
                        "evidence": edit.get("source", pm["evidence"]),
                        "basis": fc0["why"],
                        "cash": book["cash"] / 100,
                        "cashReason": book["cash_reason"],
                    }
                )
    df = pd.DataFrame(rows)
    require({"J", "U", "V"} <= set(df.method), "Incomplete review")
    require(df.weight.between(0, 0.08).all(), "Invalid position")
    for col in ("pUp", "pBeat", "pReport", "pSurprise"):
        require(df[col].between(0, 1).all(), f"Invalid {col}")
    for _, g in df.groupby(["method", "idx"]):
        require(g.code.nunique() == len(g) == 25 and (g.weight > 0).sum() <= 20, "Invalid holdings")
        require(abs(g.weight.sum() + g.cash.iloc[0] - 1) < 1e-9, "Invalid budget")
    return df


def settled():
    df = pd.read_csv(io.BytesIO(asset("scoring/outcome.csv")))
    universe = set(pd.read_csv(DATA / "pulse-members.csv").ticker)
    calendar = asset("scoring/calendar.txt").decode().splitlines()
    sessions = {s: n for n, s in enumerate(calendar)}
    require(
        len(universe) == 25 and df.idx.unique().tolist() == DAYS and len(df) == 575, "Wrong panel"
    )
    require(not df.duplicated(["idx", "code"]).any(), "Duplicate observations")
    for _, g in df.groupby("idx"):
        require(len(g) == 25 and set(g.ticker) == universe, "Wrong universe")
    require((df.entry.map(sessions) - df.date.map(sessions)).eq(1).all(), "Entry timing")
    require((df.exit.map(sessions) - df.entry.map(sessions)).eq(20).all(), "Holding horizon")
    require(
        df.exit.max() < "2026-07-01" and df[["entryOpen", "exitOpen"]].gt(0).all().all(),
        "Price panel",
    )
    df["gross"] = df.exitOpen / df.entryOpen - 1
    df["net"] = (1 + df.gross) * 0.999 / 1.001 - 1
    df["benchmark"] = df.groupby("idx").gross.transform("mean")
    df["yUp"] = (df.gross > 0).astype(int)
    df["yBeat"] = (df.gross > df.benchmark).astype(int)
    return df


def evaluate(decisions):
    forecasts = recommendations(decisions)
    past = pd.read_csv(io.BytesIO(asset("scoring/archived.csv")))
    prices = settled()
    past = past.merge(
        prices[["idx", "code", "ticker"]], on=["idx", "code", "ticker"], validate="many_to_one"
    )
    require(len(past) == 6 * 575, "Inconsistent historical keys")
    frames = pd.concat([past.drop(columns="ticker"), forecasts], ignore_index=True)
    obs = frames.merge(prices, on=["idx", "code"], validate="many_to_one")
    require(
        len(obs) == len(frames) and not obs.duplicated(["method", "idx", "ticker"]).any(),
        "Mismatched decisions",
    )
    for label, target in [
        ("up", "yUp"),
        ("beat", "yBeat"),
        ("report", "hasReport"),
        ("surprise", "surpriseHit"),
    ]:
        obs[label] = (obs["p" + label.title()] - obs[target]) ** 2
    rows = []
    for (arm, i), g in obs.groupby(["method", "idx"]):
        ret = g.weight.dot(g.net)
        exposure = g.weight.sum()
        ew = g.net.mean()
        sector = g.groupby("sector").net.transform("mean")
        within = g.weight.dot(g.net - sector)
        between = g.weight.dot(sector - ew)
        cash = (exposure - 1) * ew
        require(abs(ret - ew - cash - between - within) < 1e-9, "Attribution does not balance")
        ic = g.expected.rank().corr(g.gross.rank()) if g.expected.nunique() > 1 else float("nan")
        rows.append(
            {
                "method": arm,
                "idx": i,
                "entry": g.entry.iloc[0],
                "exit": g.exit.iloc[0],
                "ret": ret,
                "ew": ew,
                "gap": ret - ew,
                "up": g.up.mean(),
                "beat": g.beat.mean(),
                "rankIC": ic,
                "stock": exposure,
                "cash": cash,
                "between": between,
                "within": within,
                "win": int(ret > ew + 1e-10),
            }
        )
    periods = pd.DataFrame(rows)
    require(periods.groupby("method").size().eq(23).all(), "Incomplete experiment")
    summary = periods.groupby("method").mean(numeric_only=True).drop(columns="idx")
    summary["win"] = periods.groupby("method").win.sum()
    summary[["bsReport", "bsSurprise"]] = obs.groupby("method")[["report", "surprise"]].mean()
    sg, ed = signals()
    impact = obs[obs.method.isin(["U", "V"])].merge(
        sg, on=["idx", "code", "date"], validate="many_to_one"
    )
    require((impact.supplier == impact.ticker).all(), "Customer linkage mismatch")
    return {
        "summary": summary.reset_index(),
        "periods": periods,
        "decisions": obs,
        "customer": impact,
        "connections": ed,
    }


def run(config=None, *, output=None, live_output=None, emit=print):
    if live_output and output:
        raise ValueError("Choose one output directory")
    directory = Path(live_output or output) if live_output or output else None
    if directory:
        directory.mkdir(parents=True, exist_ok=True)
        targets = [
            "summary.csv",
            "periods.csv",
            "decisions.csv",
            "customer.csv",
            "connections.csv",
            REPORT,
        ]
        require(
            not any((directory / t).exists() for t in targets), "Choose a fresh output directory"
        )
    decisions = live(config or {}, directory, emit) if live_output else archived()
    results = evaluate(decisions)
    emit(results["summary"].to_string(index=False, float_format=lambda x: f"{x:.6f}"))
    if directory:
        for name, table in results.items():
            table.to_csv(directory / (name + ".csv"), index=False, mode="x", encoding="utf-8-sig")
        if not live_output:
            with (directory / REPORT).open("xb") as stream:
                stream.write(asset(REPORT))
        emit(str(directory))
    return results


if __name__ == "__main__":
    run()
