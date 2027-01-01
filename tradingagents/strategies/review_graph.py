"""Rebuild each prompt before reading its answer. Live runs are explicit, charged and resumable."""

import copy
import hashlib
import json
from pathlib import Path
from typing import TypedDict

from .review_checks import check_shape, gate
from .review_customer import request, validate
from .review_inputs import DAYS, MODEL, asset, frozen, groups, panel, pm, raw, require


def fingerprint(packet):
    return hashlib.sha256(raw(packet).encode()).hexdigest()


def verify(kind, packet, value):
    check_shape(value, packet["response_format"]["json_schema"]["schema"])
    errors = validate(packet, value) if kind in ("U", "V") else gate(None, kind, value, packet)
    require(not errors, " / ".join(errors))


class ReviewState(TypedDict, total=False):
    X: dict
    J: dict
    U: dict
    V: dict


def steps(i, ask):
    """Use the same stage functions for live generation and verified offline replay."""

    def analysts(_state):
        answers = {}
        for n in range(len(groups(i))):
            answers.update(ask(f"X_{i}_{n}", panel(i, n)))
        return {"X": answers}

    def manager(state):
        return {"J": ask(f"J_{i}", pm(i, "J", state["X"]))}

    def challenge(state, arm):
        proposal = pm(i, "J", state["X"])
        packet = request(i, arm, (state["J"], json.loads(proposal["messages"][1]["content"])))
        return {arm: ask(f"{arm}_{i}", packet)}

    return {
        "analysts": analysts,
        "manager": manager,
        "control": lambda state: challenge(state, "U"),
        "momentum": lambda state: challenge(state, "V"),
    }


def archived():
    decisions = json.loads(asset("results/accepted.json"))
    auxiliary = json.loads(asset("customer/accepted.json"))
    fingerprints = json.loads(asset("requests.json"))
    used = set()
    result = {}
    for i in DAYS:
        original = decisions[str(i)]

        def load(name, q, original=original, i=i):
            kind = name[0]
            require(fingerprint(q) == fingerprints[name], f"Prompt or input changed for {name}")
            if kind == "X":
                answer = {k: original["X"][k] for k in groups(i)[int(name.split("_")[-1])]}
            elif kind in ("U", "V"):
                answer = auxiliary[name]
            else:
                answer = original[kind]
            verify(kind, q, answer)
            used.add(name)
            return answer

        state = {}
        for node in steps(i, load).values():
            state.update(node(state))
        state["R"] = load(f"R_{i}", frozen(i)["ctrl"])
        for arm in ("I", "K", "T"):
            state[arm] = load(f"{arm}_{i}", pm(i, arm, state["X"], state["R"]))
        result[i] = state
    require(used == set(fingerprints) and len(used) == 299, "Incomplete decision archive")
    return result


def unique(items):
    obj = dict(items)
    require(len(obj) == len(items), "Duplicate response key")
    return obj


def invoke(api, directory, name, packet, *, attempts=3):
    """No order execution. Cache only responses passing schema and domain checks."""
    path = directory / f"{name}.json"
    key = fingerprint(packet)
    if path.exists():
        prior = json.loads(path.read_text(encoding="utf8"), object_pairs_hook=unique)
        require(prior["digest"] == key, "Resume folder contains an incompatible request")
        verify(name[0], packet, prior["answer"])
        return prior["answer"]
    messages = copy.deepcopy(packet["messages"])
    for trial in range(attempts):
        ans = api.invoke(
            messages,
            response_format=packet["response_format"],
            max_tokens=min(55000, packet["max_tokens"] + 7000 * trial),
            extra_body={"reasoning": packet["reasoning"], "provider": packet["provider"]},
        )
        try:
            require(
                isinstance(ans.content, str)
                and ans.response_metadata.get("finish_reason") != "length",
                "Incomplete answer",
            )
            value = json.loads(ans.content, object_pairs_hook=unique)
            verify(name[0], packet, value)
        except (ValueError, TypeError) as exc:
            if trial + 1 == attempts:
                raise ValueError(f"{name} failed validation after {attempts} attempts") from exc
            messages = copy.deepcopy(packet["messages"])
            if (
                isinstance(ans.content, str)
                and ans.response_metadata.get("finish_reason") != "length"
            ):
                messages.append({"role": "assistant", "content": ans.content})
            messages.append(
                {
                    "role": "user",
                    "content": "지적된 오류를 수정하고 나머지 판단을 보존해 전체를 다시 제출한다. "
                    + str(exc)[:900],
                }
            )
            continue
        with path.open("x", encoding="utf8") as out:
            out.write(raw({"digest": key, "answer": value}))
        return value
    raise ValueError("Expected at least one attempt")


def live_day(i, ask):
    from langgraph.graph import END, START, StateGraph

    graph = StateGraph(ReviewState)
    for name, fn in steps(i, ask).items():
        graph.add_node(name, fn)
    graph.add_edge(START, "analysts")
    graph.add_edge("analysts", "manager")
    for name in ("control", "momentum"):
        graph.add_edge("manager", name)
        graph.add_edge(name, END)
    return graph.compile().invoke({})


def live(config, directory, emit):
    from .fund_graph import client

    directory = Path(directory)
    directory.mkdir(exist_ok=True, parents=True)
    options = {
        **config,
        "deep_think_llm": MODEL,
        "llm_provider": "openrouter",
        "deep_think_provider": "openrouter",
        "deep_think_backend_url": None,
        "backend_url": None,
        "openrouter_no_reasoning": False,
        "llm_max_retries": 0,
    }
    api = client(options, "deep", None)

    def ask(name, q):
        emit(name)
        return invoke(api, directory, name, q)

    return {i: live_day(i, ask) for i in DAYS}
