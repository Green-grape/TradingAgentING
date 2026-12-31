"""Information available to the US research graph, separate from portfolio and outcome data."""

import re
from dataclasses import dataclass

import pandas as pd

from tradingagents.agents.context import (
    EVIDENCE_ONLY,
    build_instrument_context,
    get_forecast_context_from_state,
    get_language_instruction,
)

from .supply_chain import supply_evidence

V20 = """미국 V20 수요 전이 가설
고객사의 매출 증가·가속·투자가 공급사의 주문과 선행계정에 나타나고, 현금흐름과
EPS 기대가 바뀌기 전에 주가에 반영될 여지가 있는지 검토한다.
수요 점수 100점은 고객 수요·직접 연결 25, 매출 전망 20, 선행계정 15,
EPS 수정 15, 성장 가속 10, 같은 SIC 내 성장 확산 10, 20거래일 수익률 5의 합이다.
고객의 투자액을 공급사 매출로 간주하지 않는다. 매출 전망이 양수이고 고객 강도 0.5 초과
또는 선행계정 양수인 기업 중 관측된 EPS 하향이 2% 이내이고 20일 수익률이 -10%를
넘는 표본이다. EPS 미관측의 순위는 중립이며 실적 확인으로 해석하지 않는다.
장기 하락 장벽 도달 확률과 단기 상승 확률을 구별한다."""

V17B1 = """미국 V17B.1 수요와 가격 기대 가설
두 차례 공시 뒤 TTM 매출 전망과 고객 수요를 출발점으로 삼는다. 수요 백분위 75%와
과거에 성숙한 표본으로 추정한 65거래일 QQQ 초과수익 백분위 25%를 결합한 신호다.
역산 가치평가가 요구하는 성장과 정상화 현금흐름을 비교한다. 기업 가치 대비 가격의
여유와 스트레스 상황의 하방 방어를 구별한다. 차입금 누락이나 중복 의심 시 판단을
보류한다. 두 검사를 통과해도 단기 촉매가 없으면 신뢰도를 낮춘다.
65거래일 초과수익 순위를 지정된 보유 기간의 절대 상승 확률로 바꾸지 않는다."""

TASKS = {
    "market": "최근 가격 움직임이 수요 개선을 선반영했을 가능성과 반대 증거를 설명한다. "
    "제공되지 않은 차트 지표, 시장수익률과 목표 주가는 추정하지 않는다.",
    "fundamentals": "고객 → 주문 → 매출 → 마진 → 현금흐름 단계 중 확인된 부분과 "
    "추정에 그치는 부분을 나누고, 가장 먼저 가설을 깨뜨릴 관측치를 제시한다.",
}


@dataclass(frozen=True)
class Brief:
    strategy: str
    ticker: str
    date: str
    evidence: str

    def instrument(self, ticker, day):
        if (ticker, day) != (self.ticker, self.date):
            raise ValueError("Mismatched strategy issuer or date")
        return build_instrument_context(ticker, trade_date=day) + "\n" + self.evidence


def _number(value, fmt):
    return "미관측" if pd.isna(value) else format(value, fmt)


def brief(strategy, row):
    """Only include named, signal-time fields. Neither holdings nor target weights enter here."""
    if not re.fullmatch(r"[A-Z][A-Z0-9.\-]{0,14}", row.ticker):
        raise ValueError("Invalid strategy ticker")
    if strategy in ("v20", "v20-ggroup"):
        method = V20
        facts = (
            f"수요 {row.D:.2f}/100, 매출 전망 {row.sales:+.2%}, 선행계정 {_number(row.lead, '+.4f')}, "
            f"업종 강도 {row.A:.3f}, 역산가치 통과 {bool(row.MRD)}, 하방 통과 {bool(row.passB)}, "
            f"252/504거래일 -30% 도달 추정 {row.pdown252:.1%}/{row.pdown504:.1%}."
        )
        if "customer" in row:
            facts += f" 고객 강도 {row.customer:.3f}, 업종 상태 {row.stage}."
    elif strategy == "v17b1":
        method = V17B1
        facts = (
            f"수요 백분위 {row.dRank:.2%}, 65일 초과수익 백분위 {row.aRank:.2%}, "
            f"매출 전망 {row.salesB:+.2%}, 고객 강도 {row.customer:.3f}, "
            f"선행계정 {_number(row.leadB, '+.4f')}, 65일 수익률 {_number(row.r65, '+.2%')}, "
            f"차입 검증 보류 {bool(row.debtHold)}, 역산가치 통과 {bool(row.priceOK_B)}, "
            f"하방 통과 {bool(row.safe)}, 기준 가치/시가 {_number(row.valueRatio, '.2f')}, "
            f"스트레스 가치/시가 {_number(row.bearRatio, '.2f')}."
        )
    else:
        raise ValueError("Unknown US strategy")
    evidence = (
        f"{method}\n{row.date} | {row.ticker} | CIK {int(row.issuer):010d} | {row.bm} / {row.end}\n"
        f"{facts}\nEPS 수정 {_number(row.rev, '+.2%')}, 20일 수익률 {row.r20:+.2%}, "
        f"회계 경고 {bool(row.quality)}, 재무 대조 일치 {bool(row.matched)}.\n"
        + supply_evidence(row.issuer, row.date)
        + "\n같은 고객과 공시에서 파생된 신호를 중복 집계하지 않는다. "
        "자료에 없는 최신 뉴스, 실적 발표일과 수치를 보충하지 않는다. "
        "지정된 예측 기간 안에 가격을 움직일 근거와 반증을 함께 검토한다."
    )
    if strategy == "v20-ggroup":
        from .ggroup import extra_evidence

        evidence += extra_evidence(row.ticker, row.date)
    return Brief(strategy, row.ticker, row.date, evidence)


def analyst_prompt(state, role):
    return "\n\n".join(
        [
            get_forecast_context_from_state(state),
            state["instrument_context"],
            TASKS[role],
            "근거와 시점을 밝히고 5문장 이내로 작성한다.",
            EVIDENCE_ONLY,
            get_language_instruction(),
        ]
    )


def bundled_analyst(spec, llm):
    """The same evidence goes to the native debate and the independent forecast manager."""

    def report(state):
        result = llm.invoke(analyst_prompt(state, spec.key))
        if not isinstance(result.content, str) or not result.content.strip():
            raise ValueError(f"Missing {spec.key} report")
        return {spec.report_key: result.content}

    return report
