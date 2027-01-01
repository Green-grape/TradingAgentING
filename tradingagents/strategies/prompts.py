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


def archived_brief(strategy, row):
    """Only include named, signal-time fields. Neither holdings nor target weights enter here."""
    if not re.fullmatch(r"[A-Z][A-Z0-9.\-]{0,14}", row.ticker):
        raise ValueError("Invalid strategy ticker")
    expanded = strategy in ("v20-ggroup25", "v17b1-ggroup25")
    if strategy in ("v20", "v20-ggroup", "v20-ggroup25"):
        method = V20
        if expanded:
            method = (
                V20.split("매출 전망이 양수")[0]
                + "이 표본에는 편입 조건 미달 기업도 있다. 매출 전망 양수, 고객 강도 0.5 초과 "
                "또는 선행계정 양수, 관측 EPS 수정 -2% 이상, 20일 수익률 -10% 초과를 점검한다. "
                "장기 하락 위험은 단기 방향 확률과 구분한다."
            )
        facts = (
            f"수요 {row.D:.2f}/100, 매출 전망 {row.sales:+.2%}, 선행계정 {_number(row.lead, '+.4f')}, "
            f"업종 강도 {row.A:.3f}, 역산가치 통과 {bool(row.MRD)}, 하방 통과 {bool(row.passB)}, "
            f"252/504거래일 -30% 도달 추정 {row.pdown252:.1%}/{row.pdown504:.1%}."
        )
        if expanded:
            facts += f" 고객 강도 {row.customer:.3f}."
        elif "customer" in row:
            facts += f" 고객 강도 {row.customer:.3f}, 업종 상태 {row.stage}."
    elif strategy in ("v17b1", "v17b1-ggroup25"):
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
    if expanded:
        evidence += (
            f"\n재무 기준일 {row.period}, 공시 {row.filed}. 편입과 관계없이 방향을 예측한다. "
            "미관측 EPS와 미확인 고객은 긍정 증거로 세지 않는다."
        )
        if row.extended:
            evidence += (
                " 원래 추정 표본 밖의 기업이다. 공시와 업종별 선행계정으로 보완한 "
                "확장 점수는 불확실성이 높다. 과거의 거래 관계는 주문을 보장하지 않는다."
                f" 매출 또는 영업수익 TTM 증가 {row.dy1:+.2%}, "
                f"증가율 변화 {row.accel * 100:+.2f}%p, 주된 보완 입력 {row.driver}."
            )
            if row.method == "equity":
                evidence += " 금융·보험·리츠는 보통주 순이익과 자기자본 기반 가치 대용치를 썼다."
            if row.ticker == "BRK.A":
                evidence += " 가격은 A주, EPS 변화율 관측 시 동일 발행사 B주를 참조했다."
    if strategy == "v20-ggroup" or expanded:
        from .ggroup import extra_evidence

        evidence += extra_evidence(row.ticker, row.date)
    return Brief(strategy, row.ticker, row.date, evidence)


def brief(strategy, row):
    """Translate rules to observations before debate. Never expose eligibility or weights."""
    from .research import customer_strength, evidence

    old = archived_brief(strategy, row)
    facts = old.evidence[old.evidence.index(f"{row.date} | {row.ticker} | CIK ") :]
    if strategy.startswith("v17b1"):
        method = (
            "V17B.1 · 65거래일 QQQ 대비 예상 초과수익 순위와 수요 순위를 결합한다. "
            "각 순위는 클수록 우수하다. 아래 두 계수는 곱셈용 가중치다. "
            "백분위 통과 기준, 매수 조건 또는 가격 선반영 지표로 해석하지 않는다. "
            f"점수 = 0.75 × {100 * row.dRank:.2f} + 0.25 × {100 * row.aRank:.2f} = "
            f"{75 * row.dRank + 25 * row.aRank:.2f}/100. "
            "역산가치와 스트레스 검사는 위험관리 자료다. 장기 가치와 단기 확률을 분리한다."
        )
    else:
        customer = customer_strength(row)
        either = customer > 0.50 or (pd.notna(row.lead) and row.lead > 0)
        method = (
            "V20 · 고객 수요가 선행계정과 실적 기대로 전이되는지 확인한다. "
            "수요 배점은 고객 25, 매출 20, 선행계정 15, EPS 15, 가속 10, 확산 10, 모멘텀 5다. "
            "고객 강도 > 0.5 또는 선행계정 > 0 중 하나만 충족해도 이 항목은 충족한다. "
            f"고객 강도 {customer:.4f}. 이 항목의 계산 결과는 {'충족' if either else '미충족'}이다. "
            "업종 강도나 가치평가에 별도 편입 문턱을 만들지 않는다. 장기 장벽 확률은 단기 확률과 다르다."
        )
    checks = evidence(row)
    allowed = "\n".join(f"{code} | {desc}" for code, desc in checks.items()) or "신규 근거 없음"
    rules = (
        "코드에서 계산한 조건을 재정의하지 않는다. 동일한 자료를 여러 역할이 반복해도 한 번만 센다. "
        "목표는 지정 기간의 절대 상승 확률이다. 관측된 가격 반응, 수요와 이익의 전이, "
        "공시 후 추가 가격 반응의 근거와 반증을 구분한다. "
        "단기 촉매·뉴스·감성·실적 일정의 부재는 하락 근거가 아니다. "
        "확인되지 않은 정보는 미상이다. 지지와 반박의 크기를 비교하되 근거 없이 확률을 과장하지 않는다. "
        "토론은 역할마다 핵심 근거와 반증만 8문장 이내로 기술한다. "
        "최종 검토에서는 아래 허용 목록에 있는 새 관측 중 수요 가설에 유의미한 것 하나만 "
        "review_code에 기록하고 날짜와 수치, 전이 경로를 설명한다. "
        "단순 점수·기존 위험 신호·검증 불가·판단 유보는 NONE이다. "
        "CASH_COVER와 BUYER_UP은 지지, CASH_GAP과 BUYER_DOWN은 반증 후보이다. "
        "코드 선택과 상승 확률은 별도로 판단한다."
    )
    return Brief(
        strategy,
        row.ticker,
        row.date,
        f"{method}\n{facts}\n{rules}\n허용 목록 · NONE 또는 다음 관측\n{allowed}",
    )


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
