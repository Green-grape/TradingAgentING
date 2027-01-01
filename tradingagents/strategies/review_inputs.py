"""Build as-of packets for the 23-window review. Evaluation files stay outside the model context."""

import bisect
import copy
import csv
import hashlib
import io
import json
import re
from functools import lru_cache
from zipfile import ZipFile

from .v20 import DATA

ARCHIVE = DATA / "review-frozen.zip"
ARCHIVE_SHA = "46eb5296a383ed7f7fb27118e55ab47b85e5b8e9d8079ab4fa20e3b65bd8f5aa"
MODEL = "deepseek/deepseek-v4.1-flash-1017"


def raw(x):
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


@lru_cache(maxsize=1)
def checked_archive():
    payload = ARCHIVE.read_bytes()
    if hashlib.sha256(payload).hexdigest() != ARCHIVE_SHA:
        raise ValueError("Review inputs differ from the frozen snapshot")
    return payload


def asset(name):
    # Always read a named data member. Never extract or execute archive contents.
    with ZipFile(io.BytesIO(checked_archive())) as z:
        return z.read(name)


def require(ok, message):
    if not ok:
        raise ValueError(message)


DAYS = [*range(37, 48), *range(49, 61)]


@lru_cache(None)
def frozen(i):
    return json.loads(asset(f"p{i}.json"))


@lru_cache(None)
def snapshot(i):
    return json.loads(frozen(i)["ctrl"]["messages"][1]["content"])


def groups(i):
    sets = ["XLK XLC", "XLP XLV", "XLI XLRE", "XLF XLU", "XLY", "XLE XLB"]
    g = [[k for k, r in snapshot(i)["stocks"].items() if r["sector"] in ss.split()] for ss in sets]
    require(
        len(set(sum(g, []))) == 25 and all(2 <= len(v) <= 5 for v in g), "Unexpected sector panel"
    )
    return g


def obj(**p):
    return {"type": "object", "properties": p, "required": list(p), "additionalProperties": False}


def enum(values):
    return {"type": "string", "enum": list(values)}


def signed(n):
    return {"type": "integer", "minimum": -n, "maximum": n}


txt = {"type": "string", "minLength": 8}


def model(i, tag, packet, shape, limit):
    doc = copy.deepcopy(frozen(i)["ctrl"])
    doc["response_format"]["json_schema"].update(name=tag, schema=shape)
    doc["messages"] = [
        {"role": "system", "content": (DATA / f"review-{tag}.md").read_text(encoding="utf-8")},
        {"role": "user", "content": raw(packet)},
    ]
    doc["max_tokens"] = limit
    return doc


def rows(f):
    return list(csv.DictReader(io.StringIO(asset(f).decode("utf-8"))))


@lru_cache(None)
def timeline():
    t = asset("calendar.txt").decode("utf-8").splitlines()
    keys = rows("keys.csv")
    events = rows("earnings.csv")
    out = {}
    for row in keys:
        i = int(row["idx"])
        k = row["code"]
        s = row["date"]
        j = t.index(s)
        require(s == frozen(i)["asof"] and s < "2026-07", "Wrong as-of date")
        past = sorted(
            (
                bisect.bisect_right(t, u["reported"])
                if u["timing"] == "post-market"
                else bisect.bisect_left(t, u["reported"])
            )
            for u in events
            if u["ticker"] == row["ticker"]
            and (u["reported"] < s or (u["reported"] == s and u["timing"] == "pre-market"))
            and u["reported"] >= t[0]
        )
        require(past and past[-1] <= j, "Missing historical release")
        elapsed = j - past[-1]
        gaps = [y - x for x, y in zip(past, past[1:], strict=False)][-12:]
        pending = [x - elapsed for x in gaps if x > elapsed]
        z = snapshot(i)["stocks"][k]
        n = len(pending)
        hits = sum(x <= 20 for x in pending)
        if n:
            require(
                abs(hits / n * 100 - z["supplement"]["releasePrior"]) < 0.02,
                f"Schedule mismatch at {i}/{k}",
            )
        # Jeffreys smoothing of the schedule only. Retain the historical clock if no complete gap is left.
        freq = (hits + 0.5) / (n + 1) * 100 if n else z["supplement"]["releasePrior"]
        out[i, k] = {
            "n": n,
            "hit": hits,
            "pending": sorted(pending),
            "release": round(freq, 3),
            "startAge": elapsed,
        }
    return out


def panel(i, b):
    names = groups(i)[b]
    data = snapshot(i)
    sch = {}
    st = {}
    for k in names:
        s = copy.deepcopy(data["stocks"][k])
        s.pop("analyst")
        s["timing"] = timeline()[i, k]
        s["supplement"].pop("releasePrior")
        st[k] = s
        fields = list(s["facts"])
        sch[k] = obj(
            driver=enum(["EARNED", "UPCOMING", "REVISIONS", "DEMAND", "RELATIVE", "NONE"]),
            evidence=enum(fields),
            counter=enum(fields),
            up=signed(8),
            beat=signed(8),
            surprise=signed(8),
            why=txt,
            falsify=txt,
        )
    return model(
        i,
        "analyst",
        {"base": data["base"], "market": data["market"], "stocks": st},
        obj(**sch),
        23500,
    )


def combine(i, forecasts):
    raw0 = snapshot(i)
    res = {}
    for k, r in forecasts.items():
        v = raw0["stocks"][k]
        a = raw0["base"]
        b = v["supplement"]["surprisePrior"]
        res[k] = {
            **r,
            "up": round(a["up"] + r["up"], 5),
            "beat": round(a["beat"] + r["beat"], 5),
            "pReport": timeline()[i, k]["release"],
            "pSurprise": round(b + r["surprise"], 5),
        }
    return res


def pm(i, tag, x=None, replica=None):
    p = copy.deepcopy(snapshot(i))
    rows = p["stocks"]
    if tag != "K":
        fc = combine(i, x)
        for k, z in rows.items():
            z["analyst"] = fc[k]
            z["supplement"].pop("releasePrior")
            z["timing"] = timeline()[i, k]
    # Retain independent comparisons. Hide uncalibrated confidence scores and numeric certainty language.
    for pair, item in p["headToHead"].items():
        a, b = pair
        item["favored"] = a if item["pFirst"] > 50 else b if item["pFirst"] < 50 else "TIE"
        del item["pFirst"]
        item["why"] = re.sub(r"[+−-]?\d+(?:\.\d+)?\s*%(?!p)", "(값 생략)", item["why"])
    schema = {}
    for k, v in rows.items():
        ids = enum(v["facts"])
        fields = {}
        if tag != "I":
            fields["reason"] = enum(["KEEP", "ERROR", "CATALYST", "PEER", "RISK", "FUNDING"])
        schema[k] = obj(
            weight=signed_weight(),
            expected={"type": "number", "minimum": -100, "maximum": 300},
            evidence=ids,
            counter=ids,
            **fields,
            why=txt,
            falsify=txt,
        )
    if tag != "I":
        original = replica if tag == "T" else frozen(i)["old"]
        p["draft"] = {
            k: {n: v[n] for n in ["weight", "expected", "why"]}
            for k, v in original["stocks"].items()
        }
        p["cash"] = original["cash"]
    doc = model(
        i,
        "manager",
        p,
        obj(
            stocks=obj(**schema),
            cash={"type": "integer", "minimum": 0, "maximum": 100},
            cash_reason=txt,
            challenge=txt,
        ),
        40000,
    )
    if tag != "I":
        doc["messages"][0]["content"] += "\n" + (DATA / "review-draft.md").read_text(
            encoding="utf-8"
        )
    else:
        doc["messages"][0]["content"] += (
            "\n기업 간 비교를 바탕으로 후보를 편견 없이 처음부터 선정해 비중을 직접 결정한다."
        )
    return doc


def signed_weight():
    return {"type": "integer", "minimum": 0, "maximum": 8}
