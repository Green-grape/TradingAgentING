"""Fail closed on invalid probabilities, evidence, hypotheses and portfolio limits."""

import json
import math
import re
from collections import Counter

from .review_inputs import require


def check_shape(value, schema, field="answer"):
    """Validate the closed subset of JSON Schema used by these response templates."""
    kind = schema["type"]
    if value is None and isinstance(kind, list) and "null" in kind:
        require(None in schema.get("enum", [None]), field)
        return
    if isinstance(kind, list):
        kind = next(x for x in kind if x != "null")
    if kind == "object":
        keys = schema["properties"]
        require(isinstance(value, dict) and set(value) == set(keys), f"{field} keys")
        for name, child in keys.items():
            check_shape(value[name], child, field + "." + name)
    elif kind == "string":
        require(isinstance(value, str) and len(value) >= schema.get("minLength", 0), field)
        require("enum" not in schema or value in schema["enum"], field)
    elif kind in ("integer", "number"):
        types = (int,) if kind == "integer" else (int, float)
        require(
            type(value) in types
            and schema["minimum"] <= value <= schema["maximum"]
            and math.isfinite(value),
            field,
        )
    else:
        raise ValueError(f"Unsupported response type {kind}")


def family(key):
    a = key.split(":")[-1].split(".")[0]
    if a in ("stock", "price", "tech", "etf"):
        return "price"
    if a in ("buyers", "terms"):
        return "customer"
    if a == "firm":
        return key.split(":")[-1]
    return a


def gate(i, kind, y, doc):
    errs = []

    def err(k, text):
        errs.append(k + " " + text)

    req = json.loads(doc["messages"][1]["content"])
    analysis = kind == "X"
    rr = y if analysis else y["stocks"]
    names = req["stocks"]
    if set(rr) != set(names):
        return ["종목 목록 오류"]
    if not analysis:
        n = sum(v["weight"] > 0 for v in rr.values())
        tot = sum(v["weight"] for v in rr.values()) + y["cash"]
        if tot != 100:
            errs.append(f"현금 포함 합계 {tot}을 100으로 수정한다.")
        if n > 20:
            errs.append("보유 종목 20개 초과")
    for col in ["why", "falsify"]:
        if max(Counter(re.sub(r"[\W_]+", "", r[col]) for r in rr.values()).values()) >= min(
            4, len(rr)
        ):
            errs.append(col + " 반복 제거")
    for k, r in rr.items():
        ids = [r["evidence"], r["counter"]]
        s = names[k]
        words = r["why"] + " " + r["falsify"]
        if any(ids) or analysis or r.get("weight") or kind != "R":
            if not all(a in s["facts"] for a in ids):
                err(k, "해당 회사의 실제 근거 ID 두 개 필요")
                continue
            if family(ids[0]) == family(ids[1]):
                err(k, "두 ID는 서로 다른 경제군 필요. 가격·수급·기술은 한 군")
        if not any(t and family(t) == "customer" for t in ids) and re.search(
            r"고객사|공급망|거래처|전방사|buyer|customer"
            if kind == "R"
            else r"고객|공급망|거래처|전방사|buyer|customer",
            words,
            re.I,
        ):
            err(
                k,
                "고객과 거래처 표현은 대응 ID 지정 시에만 사용, 그 외에는 표현 전체 제거",
            )
        if kind != "R" and re.search("흑자|적자|흑전|적전|현금유출", words):
            err(k, "수익성은 비율의 변화로만 표현. 절대 수준 관련 어휘는 부정문도 생략")
        if r["why"] == r["falsify"]:
            err(k, "가설과 취소 조건 중복")
        if analysis:
            fields = [a.split(":")[1] for a in ids]
            mode = r["driver"]
            if mode == "NONE" and any(r[t] for t in ("up", "beat", "surprise")):
                err(k, "NONE은 세 수정폭 0")
            if mode == "EARNED" and (
                s["age"] > 20 or not set(fields) & {"price.day1", "price.follow", "eps.sur"}
            ):
                err(
                    k,
                    "발표 20일 이내이며 당일·후속 반응·발표치 중 한 가지 인용 필요, 아니면 분류 재검토",
                )
            if mode == "REVISIONS" and not set(fields) & {"eps.fy", "eps.q"}:
                err(k, "전망 가설이면 eps.fy 또는 eps.q 인용")
            if r["surprise"] and not any(
                t.startswith(("firm.", "buyers.", "terms.")) for t in fields
            ):
                err(
                    k,
                    "실적 상회 수정 근거에는 영업·거래처 관측이 필수. 없으면 surprise 수정폭 0",
                )
            if not 0 <= s["supplement"]["surprisePrior"] + r["surprise"] <= 100:
                err(k, "수정 후 실적 확률 범위를 초과함")
            if not all(0 < req["base"][j] + r[j] < 100 for j in ["up", "beat"]):
                err(k, "승률 범위 오류")
        else:
            if r["weight"] and r["expected"] <= 0.201:
                err(k, "편입 시 20일 기대치가 비용 0.201% 초과 필요")
            if abs(r["expected"]) >= 20 and len(r["why"]) < 50:
                err(k, "단위 재검토. ±20% 이상은 근거 50자 필요")
            if "draft" in req and (
                (r["weight"] == req["draft"][k]["weight"]) != (r["reason"] == "KEEP")
            ):
                err(k, "비중 변경의 경우에만 KEEP 외 유형을 지정")
    return errs
