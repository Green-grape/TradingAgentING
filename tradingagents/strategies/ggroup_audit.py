"""Offline verification of the extension, starting at the archived PIT feature boundary."""

import gzip
import json

import numpy as np
import pandas as pd

from .v20 import DATA, _read

KEY = ["date", "ticker"]
RISK = [
    "D",
    "D3",
    "mv",
    "vol",
    "relVol",
    "adv",
    "r20",
    "r65",
    "r130",
    "r252",
    "prevRun",
    "shortTurn",
    "dd",
    "rev",
    "noRev",
    "sales1",
    "sales13",
    "dy1",
    "accel",
    "dm",
    "sue",
    "lead1",
    "dcap",
    "proof",
    "cashdrop",
    "quality",
    "MRD",
    "passB",
    "ro",
    "roiic",
    "adjMargin",
    "fcfy",
    "debtSales",
    "logEVS",
    "rdRatio",
    "ar_rpo",
    "ar_adv",
    "cashChange",
    "levelvol",
    "leveldd",
]
DOWNSIDE = RISK + [
    "gap",
    "gap3",
    "stress",
    "profity",
    "fcfy3",
    "marginDiff",
    "penalty",
    "hasGap",
    "adjRO",
    "adjRI",
]


def _estimate(frame, model):
    """2026 archived model, a logistic prediction and a sum of decision trees."""
    linear = frame @ model["coef"] + model["bias"][0]
    trees = np.full(len(frame), model["base"][0], dtype=float)
    offset = 0
    for size in model["size"]:
        nodes = model["nodes"][offset : offset + size]
        offset += size
        for index, row in enumerate(frame):
            node = nodes[0]
            while node[5] == 0:
                branch = 3 if row[int(node[1])] <= node[2] else 4
                node = nodes[int(node[branch])]
            trees[index] += node[0]
    return 0.6 / (1 + np.exp(-linear)) + 0.4 / (1 + np.exp(-trees))


def _sales(row, models):
    base = lead = 0.0
    for family, feature, divisor, beta in models["sales"]:
        if family != row.fam:
            continue
        value = 1 if feature == "constant" else row.get(feature, np.nan)
        if pd.isna(value):
            continue
        part = beta * np.clip(value / divisor, -2, 2)
        if feature.startswith("ar_"):
            lead += part
        else:
            base += part
    if row.method == "equity":
        lead = 0.05 * np.clip(row.indicatorGrowth, -0.5, 0.5)
    return np.clip(base + lead, -0.2, 0.25), lead


def verify():
    """Check 24 new company dates and 9 formerly screened-out model projections."""
    with gzip.open(DATA / "ggroup25-models.json.gz", "rt", encoding="utf-8") as file:
        models = json.load(file)
    ref = _read("ggroup25.csv.gz").set_index(KEY, verify_integrity=True)
    extra = _read("ggroup25-inputs.csv.gz")
    risk = _read("ggroup25-risk.csv.gz").set_index(KEY, verify_integrity=True)
    buyers = _read("ggroup25-buyers.csv.gz")
    if (
        not extra.filed.lt(extra.date).all()
        or not extra.eps_released.lt(extra.date).all()
        or not extra.eps_previous.lt(extra.date).all()
        or not buyers.filed.lt(buyers.date).all()
    ):
        raise ValueError("Late GGROUP observation")
    extra = extra.set_index(KEY, verify_integrity=True)
    if set(extra.index) != set(ref.index[ref.extended.eq(1)]) or set(risk.index) != set(
        ref.index[ref.extended.eq(1) | ref.eligible_v20.eq(0)]
    ):
        raise ValueError("Missing GGROUP factor rows")
    expected = ref.loc[extra.index]
    check = np.testing.assert_allclose
    check(extra.S / extra.prior_S - 1, extra.dy1)
    check(extra.dy1 - extra.prior_growth, extra.accel)
    diff = extra.eps_new / extra.eps_old - 1
    usable = (
        extra.eps_age.ge(5)
        & extra.eps_period.eq(extra.eps_previous_period)
        & extra.eps_old.ge(0.1)
        & extra.eps_new.gt(0)
        & diff.abs().le(0.6)
    )
    check(diff.where(usable), expected.rev_v20)
    sales = np.array([_sales(row, models) for _, row in extra.iterrows()])
    for pair in [["sales", "lead"], ["salesB", "leadB"]]:
        check(sales, expected[pair], atol=1e-12)
    for strategy, col in [("v20", "D"), ("v17b1", "demand")]:
        fields = [strategy + "_" + k for k in ("sales", "lead", "rev", "accel", "breadth", "r20")]
        score = 25 * extra.customer + extra[fields] @ [20, 15, 15, 10, 10, 5]
        check(score, expected[col])
    target = ref.loc[risk.index]
    upsides = []
    for days in ("252", "504"):
        check(_estimate(risk[DOWNSIDE].values, models["C_down" + days]), target["pdown" + days])
        for hurdle in ("30", "50", "100"):
            upsides.append(_estimate(risk[RISK].values, models["B_hit" + hurdle + days]))
    check(np.mean(upsides, axis=0), target.B)
    return len(extra), len(risk)
