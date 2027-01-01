"""Paired customer return test with a constant sleeve budget and the same manager draft."""

import io
import json
import re
from functools import lru_cache

import pandas as pd

from .review_inputs import asset, enum, frozen, model, obj, require, signed, signed_weight, txt


@lru_cache(None)
def signals():
    key = pd.read_csv(io.BytesIO(asset("keys.csv")))
    px = pd.read_csv(io.BytesIO(asset("customer/price20.csv")))
    links = pd.read_csv(io.BytesIO(asset("customer/links.csv")))
    require(
        (links.use_from <= links.signal_date).all()
        and (links.supplier_cik != links.customer_cik).all(),
        "Invalid or self-referencing link",
    )
    require(not px.duplicated(["issuer", "date"]).any(), "Duplicate prices")
    rec = []
    edges = []
    for i, g in key.groupby("idx"):
        t = g.date.iloc[0]
        require(g.date.nunique() == 1 and t == frozen(i)["asof"], "Mismatched dates")
        p = px[px.date == t].set_index("issuer")
        link = (
            links[(links.signal_date < t) & (links.use_to >= t)]
            .sort_values(["signal_date", "case_id"])
            .drop_duplicates(["supplier_cik", "customer_cik"], keep="last")
        )
        for issuer, u in link.groupby("supplier_cik"):
            name = u.supplier.iloc[0]
            k = g.loc[g.ticker == name, "code"].item()
            x = u.join(p[["r20", "ticker", "source"]], on="customer_cik")
            x["idx"] = i
            x["date"] = t
            x["code"] = k
            edges.append(x)
            rr = x.r20.dropna()
            if rr.empty:
                continue
            spy = p.loc[issuer, "spy20"]
            own = p.loc[issuer, "r20"]
            rec.append(
                {
                    "idx": i,
                    "code": k,
                    "supplier": name,
                    "date": t,
                    "nKnown": len(u),
                    "nPriced": len(rr),
                    "customer20": rr.mean(),
                    "median20": rr.median(),
                    "vsSPY": rr.mean() - spy,
                    "breadth": (rr > spy).mean(),
                    "vsSupplier": rr.mean() - own,
                    "own": own,
                    "spy": spy,
                }
            )
    out = pd.DataFrame(rec)
    ed = pd.concat(edges, ignore_index=True)
    require(
        not out.duplicated(["idx", "code"]).any()
        and not ed.duplicated(["idx", "supplier_cik", "customer_cik"]).any(),
        "Duplicate customer record",
    )
    return out, ed


def request(i, arm, v):
    m, x = v
    sg = signals()[0]
    fields = {}
    st = {}
    weight = 0
    slots = 20 - sum(r["weight"] > 0 for r in m["stocks"].values())
    for a in sg[sg.idx == i].sort_values("code").itertuples():
        k = a.code
        z = x["stocks"][k]
        r = m["stocks"][k]
        weight += r["weight"]
        slots += r["weight"] > 0
        inputs = {
            n: t
            for n, t in z["facts"].items()
            if n.split(":")[1]
            in (
                "eps.fy",
                "eps.q",
                "eps.sur",
                "price.day1",
                "price.r20",
                "sector.vsM20",
                "firm.sales",
                "firm.margin",
                "price.vsETF",
                "price.r65",
            )
        }
        if arm == "V":
            inputs[k + ":CM"] = {
                "customers": a.nKnown,
                "priced": a.nPriced,
                "mean20": round(a.customer20 * 100, 3),
                "median20": round(a.median20 * 100, 3),
                "vsSPY_pp": round(a.vsSPY * 100, 3),
                "aboveSPY_pct": round(100 * a.breadth, 2),
                "vsSupplier_pp": round(a.vsSupplier * 100, 3),
            }
        st[k] = {
            "sector": z["sector"],
            "facts": inputs,
            "up": z["analyst"]["up"],
            "beat": z["analyst"]["beat"],
            "weight": r["weight"],
            "expected": r["expected"],
            "proposal": r["why"],
        }
        fields[k] = obj(
            dUp=signed(4),
            dBeat=signed(4),
            weight=signed_weight(),
            mu={"type": "number", "minimum": -100, "maximum": 100},
            source=enum(inputs),
            why=txt,
            cancel=txt,
        )
    return model(
        i,
        "customer",
        {"budget": weight, "slots": int(slots), "stocks": st},
        obj(**fields),
        17500,
    )


def validate(q, y):
    initial = json.loads(q["messages"][1]["content"])
    err = []
    if sum(r["weight"] for r in y.values()) != initial["budget"]:
        err.append("비중 합계를 " + str(initial["budget"]) + "로 조정")
    if sum(r["weight"] > 0 for r in y.values()) > initial["slots"]:
        err.append("종목 수 제한 위반")
    for k, v in y.items():
        if v["weight"] and v["mu"] <= 0.201:
            err.append(k + " 편입 시 예상수익 0.201 초과 필요")
        if v["why"] == v["cancel"]:
            err.append(k + " 취소조건 구분")
        if (
            re.search(
                "고객|거래처|수요처|CM|buyer|customer",
                v["why"] + " " + v["cancel"],
                re.I,
            )
            and v["source"] != k + ":CM"
        ):
            err.append(
                k
                + " 고객사 관련 표현은 CM 근거를 지정한 경우만 허용. CM 자료가 없으면 해당 표현을 지운다"
            )
    for field in ["why", "cancel"]:
        if len({v[field] for v in y.values()}) < len(y) - 1:
            err.append("동일 문장 반복 금지 " + field)
    return err
