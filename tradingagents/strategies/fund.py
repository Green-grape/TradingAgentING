"""GGROUP portfolio experiment. Inputs, account state and hard constraints only."""

import hashlib
import json
import math
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from . import v17b1, v20
from .ggroup import extra_evidence
from .ggroup25 import DATES, _signals
from .research import _filings
from .supply_chain import supply_evidence
from .v20 import _read

NAMES = ("v20", "v17b1")


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, str_strip_whitespace=True)


class Position(Strict):
    ticker: str
    target_weight: float = Field(gt=0, le=0.08)
    expected_return: float = Field(ge=-1, description="20-session expected return, decimal")
    downside: float = Field(ge=-1, le=0, description="Bear-case return, decimal")
    thesis: str = Field(min_length=1)
    invalidation: str = Field(min_length=1)


class Mandate(Strict):
    leading_sectors: list[str] = Field(min_length=1)
    emerging_sectors: list[str] = Field(min_length=1)
    positions: list[Position] = Field(max_length=20)
    cash_weight: float = Field(ge=0, le=1)
    cash_reason: str = Field(min_length=1)


class Decision(Strict):
    strategy: Literal["v20", "v17b1"]
    date: str
    arm: Literal["D", "E"]
    input_sha256: str
    account: dict[str, float]
    portfolio: Mandate


def universe(strategy, day):
    if strategy not in NAMES or day not in DATES:
        raise ValueError("Unknown GGROUP strategy or date")
    panel = _signals(strategy)
    b = panel.loc[panel.date.eq(day)].sort_values("ticker").copy()
    if len(b) != 25 or not b.liquid.eq(1).all() or not b.alive.eq(1).all():
        raise ValueError("Incomplete or untradeable panel")
    b["limit"] = np.where(b.quality.eq(1) | b.matched.eq(0), 0.05, 0.08)
    if strategy == "v17b1":
        both = b.priceOK_B.eq(1) & b.safe.eq(1)
        b["limit"] = np.minimum(
            b.limit, np.where(b.weak.eq(1), 0.025, np.where(both, 0.08, 0.0625))
        )
    return b.set_index("ticker", drop=False)


def exposures(day):
    edges = _read("customers.csv")
    edges = edges.loc[edges.date.eq(day)]
    if not edges.filed.lt(day).all() or not edges.pct.between(0, 100).all():
        raise ValueError("Invalid customer exposure")
    return edges


def check_weights(strategy, b, weights, cash, required=None):
    if len(weights) > 20 or not set(weights) <= set(b.index):
        raise ValueError("Invalid holdings or count")
    if required is not None and set(weights) != set(required):
        raise ValueError(
            f"Missing {sorted(set(required) - set(weights))}, remove {sorted(set(weights) - set(required))}. Hold exactly {sorted(required)}"
        )
    if not 0 <= cash <= 1 or not math.isclose(
        sum(weights.values()) + cash, 1, abs_tol=1e-9, rel_tol=0
    ):
        raise ValueError(f"Stock total {sum(weights.values()):.6f}, cash {cash}, need 1.0")
    selected = b.loc[list(weights)].copy()
    selected["size"] = np.array(list(weights.values()), dtype=float)
    if not selected["size"].gt(0).all() or (selected["size"] > selected.limit + 1e-9).any():
        raise ValueError(
            f"Position outside its ticker limit {selected.loc[(selected['size'] > selected.limit + 1e-9) | (selected['size'] <= 0)].index.tolist()}"
        )
    if (selected.sic.value_counts() > 4).any():
        raise ValueError("Max 4 per SIC")
    if strategy == "v17b1":
        weak = selected.loc[selected.weak.eq(1), "size"].sum()
        if weak > 0.25 + 1e-9:
            count = int(selected.weak.sum())
            raise ValueError(
                f"Weak total {weak:.6f} exceeds 0.25. {count} weak positions, required mean <= {0.25 / count:.7f}. Reduce total by at least {weak - 0.25:.6f}"
            )
    elif (selected.end.value_counts() > 6).any():
        raise ValueError("Max 6 per end market")
    for column in ("bm", "end"):
        for label, g in selected.groupby(column):
            cap = 0.25 if strategy == "v17b1" else max(0.30, 0.05 * len(g))
            if g["size"].sum() > cap + 1e-9:
                raise ValueError(
                    f"{column} {label} {list(g.index)} total {g['size'].sum():.6f} exceeds {cap}"
                )
    for buyer, links in exposures(b.date.iat[0]).groupby("buyer"):
        if (links.ticker.map(weights).fillna(0) * links.pct / 100).sum() > 0.01 + 1e-9:
            raise ValueError(f"{buyer} indirect exposure exceeds 1%")


def validate(strategy, b, pm, required=None):
    weights = {p.ticker: p.target_weight for p in pm.positions}
    if len(weights) != len(pm.positions):
        raise ValueError("Repeated ticker")
    check_weights(strategy, b, weights, pm.cash_weight, required)
    return weights


def quant_size(strategy, b, symbols):
    """C uses E's exact stock set and the original allocation algorithm."""
    if not symbols:
        return {}
    day = b.date.iat[0]
    picks = b.loc[sorted(symbols)].reset_index(drop=True)
    caps = _read("sessions.csv").set_index("date").loc[day, ["0", "1", "2", "3"]].to_numpy(float)
    if strategy == "v20":
        picks["danger"] = (picks.pdown252 + picks.pdown504) / 2
        decile = ((picks.danger.rank(pct=True) - 1e-8) * 10).astype(int)
        picks["neutral"] = picks.B.groupby(decile).rank(pct=True)
        w = v20._allocate(picks, caps, exposures(day), allow_cash=True)
    else:
        w = v17b1._size(picks, caps)
    weights = dict(zip(picks.ticker, w.tolist(), strict=True))
    check_weights(strategy, b, weights, max(0, 1 - sum(weights.values())), symbols)
    return weights


def price_panel():
    return pd.concat([_read("adjusted.csv.gz"), _read("ggroup-adjusted.csv.gz")]).set_index(
        ["date", "ticker"], verify_integrity=True
    )


def account_on(day, prior):
    """Mark the first allocation at the second signal close, never its next fill."""
    if day == DATES[0] and prior is None:
        return {"cash": 1.0}
    if day != DATES[1] or prior is None:
        raise ValueError("Prior allocation required on second signal only")
    prices = price_panel()
    values = {"cash": max(0, 1 - sum(prior.values()))}
    for ticker, w in prior.items():
        values[ticker] = (
            w * prices.at[(day, ticker), "Close"] / prices.at[("2026-11-02", ticker), "Open"]
        )
    capital = sum(values.values())
    if not np.isfinite(capital) or capital <= 0:
        raise ValueError("Bad prior account mark")
    return {t: round(v / capital, 10) for t, v in values.items()}


def factor_sheet(strategy, day):
    """One read-only comparison tool. Neither A's screen nor A's allocation is visible."""
    b = universe(strategy, day)
    rows = []
    for t, r in b.iterrows():
        f = _filings().loc[(day, r.issuer, t)]
        if not (f.period <= f.filed < day) or f.filed != r.filed:
            raise ValueError(f"Filing vintage mismatch {day} {t}")
        common = [
            t,
            r.sic,
            r.bm,
            r.end,
            r.limit,
            r.r20,
            r.vol,
            r.customer,
            r.rev,
            r.dy1,
            r.accel,
            r.filed,
            f.income / 1e6,
            f.operating_cash / 1e6,
            f.investment / 1e6,
            r.method,
        ]
        if strategy == "v20":
            extra = [
                r.D,
                r.A,
                r.sales,
                r.lead,
                int(r.customer > 0.5 or r.lead > 0),
                r.MRD,
                r.passB,
                r.pdown252,
                r.pdown504,
            ]
        else:
            extra = [
                r.dRank,
                r.aRank,
                75 * r.dRank + 25 * r.aRank,
                r.salesB,
                r.leadB,
                r.r65,
                r.valueRatio,
                r.bearRatio,
                r.debtHold,
                r.priceOK_B,
                r.safe,
                r.weak,
            ]
        rows.append(common + extra)
    header = "종목 SIC BM 최종시장 비중상한 20일수익 변동성 고객강도 EPS수정 매출YoY 가속 공시일 순익 CFO 투자지출 자료"
    header += (
        " 수요점수 업종강도 매출전망 선행계정 고객OR선행충족 역산통과 하방통과 252일하락위험 504일하락위험"
        if strategy == "v20"
        else " 수요순위 65일초과순위 합산점수 매출전망 선행계정 65일수익 가치비율 스트레스비율 차입보류 역산통과 하방통과 약군"
    )
    factors = pd.DataFrame(rows, columns=header.split()).to_csv(
        index=False, float_format="%.5g", na_rep="NA", lineterminator="\n"
    )
    links = []
    for t, r in b.iterrows():
        items = [
            v for v in supply_evidence(r.issuer, day).splitlines()[1:] if not v.endswith("unknown")
        ]
        items.append(extra_evidence(t, day).strip())
        if any(items):
            links.append(t + " | " + " ".join(items))
    return factors + "\n".join(links)


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def compact(value):
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":")
    )
