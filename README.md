<p align="center">
  <img src="tradingagents/assets/tauric-logo.svg" width="60%" alt="Tauric Research">
</p>

# TradingAgents: Multi-Agents LLM Financial Trading Framework

<div align="center" style="line-height: 1;">
  <a href="https://arxiv.org/abs/2412.20138" target="_blank"><img alt="arXiv" src="https://img.shields.io/badge/arXiv-2412.20138-B31B1B?logo=arxiv"/></a>
  <a href="https://discord.com/invite/hk9PGKShPK" target="_blank"><img alt="Discord" src="https://img.shields.io/badge/Discord-TradingResearch-7289da?logo=discord&logoColor=white&color=7289da"/></a>
  <a href="https://x.com/TauricResearch" target="_blank"><img alt="X Follow" src="https://img.shields.io/badge/X-TauricResearch-white?logo=x&logoColor=white"/></a>
  <a href="https://github.com/TauricResearch/" target="_blank"><img alt="Community" src="https://img.shields.io/badge/GitHub_Community-TauricResearch-14C290?logo=discourse"/></a>
</div>

<br>
<div align="center">
  <a href="https://github.com/TauricResearch" target="_blank"><img alt="TradingAgents #1 Repository of the Day" src="https://trendshift.io/api/badge/repositories/16192" width="250" height="55"/></a>
</div>

## Quick Start

### Install locally

Use Python 3.11 or later. Run the commands below in a terminal on Linux, macOS, or WSL. After cloning, run the remaining steps from the repository root.

```bash
git clone https://github.com/Green-grape/TradingAgentING.git
cd TradingAgentING
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
test -f .env || cp .env.example .env
```

### Configure `.env`

Set these entries in the repository-root `.env` to match the current local setup. This profile uses OpenRouter for both model tiers, writes reports in Korean, and uses `SPY` as the benchmark.

```dotenv
TRADINGAGENTS_LLM_PROVIDER=openrouter
TRADINGAGENTS_DEEP_THINK_LLM=openai/gpt-6-luna
TRADINGAGENTS_QUICK_THINK_LLM=openai/gpt-6-luna
TRADINGAGENTS_OUTPUT_LANGUAGE=Korean
TRADINGAGENTS_MAX_DEBATE_ROUNDS=1
TRADINGAGENTS_MAX_RISK_ROUNDS=1
TRADINGAGENTS_MAX_TOOL_ROUNDS=20
TRADINGAGENTS_BENCHMARK_TICKER=SPY

TRADINGAGENTS_RESULTS_DIR=.tradingagent/results
TRADINGAGENTS_CACHE_DIR=.tradingagent/cache
TRADINGAGENTS_MEMORY_LOG_PATH=.tradingagent/memory
TRADINGAGENTS_DATA_DIR=./data

OPENROUTER_API_KEY=
ALPHA_VANTAGE_API_KEY=
FRED_API_KEY=
FMP_API_KEY=
TYPESAFE_API_KEY=
TYPESAFE_DEFAULT_MODEL=jev-latest
TYPESAFE_BASE_URL=https://openrouter.ai/api
SEC_EDGAR_USER_AGENT=
```

Fill `OPENROUTER_API_KEY` with your OpenRouter key. The current data setup also uses Alpha Vantage for market data and news, FRED for macro indicators, and FMP for dated fundamentals and insider filings. For Jev screening through OpenRouter, use an OpenRouter key in `TYPESAFE_API_KEY`. For SEC requests, enter your own name and email in `SEC_EDGAR_USER_AGENT`, for example `"Your Name your@email.example"`. `.tradingagent/memory` is the memory log file. `TRADINGAGENTS_DATA_DIR` selects the Docker host volume location. [API setup](#required-apis)

### Place the backtest data

Download both files from the [Google Drive backtest data folder](https://drive.google.com/drive/folders/18D83graHf0HZP9R5BjKjxV2G6E9ZIt7I).

| Drive file | Local path from the repository root | Used for |
| --- | --- | --- |
| `stocktwits_data.zip` | Extract into the root to create `stocktwits_data/<SYMBOL>/page_*.json`, for example `stocktwits_data/AAPL/page_00001.json`. | Historical sentiment when the `sentiment` analyst is selected. |
| `gics_ggroup_top1_results.xlsx` | `backtest_ready/targets/gics_ggroup_top1_results.xlsx` | Ticker selection. Use the `Ticker` column on the `GGROUP Top1` sheet. |

For example, if both files are in your Downloads folder, run

```bash
unzip "$HOME/Downloads/stocktwits_data.zip" -d .
cp "$HOME/Downloads/gics_ggroup_top1_results.xlsx" backtest_ready/targets/
```

The ZIP already contains the top-level `stocktwits_data/` directory. For an archive stored outside the checkout, set `TRADINGAGENTS_STOCKTWITS_ARCHIVE_DIR` to the directory that contains the per-symbol folders. Select tickers from the spreadsheet and pass them to the CLI as ticker arguments.

### Polymarket access from South Korea

The News Analyst uses Polymarket as an optional, read-only source of prediction-market data. South Korean networks may block access to Polymarket. If the data API is unreachable from your Korean server, you may need a VPN such as Proton VPN on the machine running TradingAgents. The analysis can continue with its other sources when Polymarket data is unavailable. [South Korean access restrictions](https://www.koreatimes.co.kr/business/companies/20260819/korea-moves-to-block-polymarket-over-illegal-gambling)

### Run an analysis or backtest

Run a single Research Manager forecast and save the report.

```bash
tradingagents --ticker AAPL --date 2026-12-10 --mode research --forecast-horizon 5 \
  --analysts market,sentiment,news,fundamentals --save --no-show
```

Run a single-stock weight backtest over one complete forecast window. The analysis date overlaps the archived AAPL posts.

```bash
tradingagents weight-backtest AAPL --start 2026-12-10 --end 2026-12-18 \
  --mode research --every 5 --analysts market,sentiment,news
```

The analysis report goes under `.tradingagent/results/reports/`. Each weight backtest writes `trades.csv` and `summary.json` under `.tradingagent/results/weight_backtest/<run_id>/`. [Mode rules](#execution-modes) · [Backtest options](#evaluating-decisions-over-time)

### GGROUP 25개사 투자 판단 재심과 고객 모멘텀

```sh
tradingagents us-review --output results/ggroup-review
```

저장된 DeepSeek High 판단으로 23개 구간의 수익률, 상승·초과 Brier, 순위상관, 거래처별 관측 기록을 검증합니다. 새 폴더에 CSV 5개와 한국어 HTML 보고서를 저장합니다. 기본 실행에는 API 키가 필요 없습니다.

[전략, 결과와 재현 방법](DECISION_REVIEW_KO.md)에서 575건의 기본 실험과 150건의 고객 모멘텀 추가 검토를 구분해 설명합니다. 아래 두 달 실험과 평가 기간, 투자 비중 및 비용 계산 방식이 다릅니다.

### 실적 발표·EPS 전망 수정 재검증

```sh
tradingagents us-momentum --revision
```

기본 실험과 새 버전은 다른 예측 파일을 사용한다. 새 버전은 같은 결산일의 4주 EPS 수정, 과거 버전의 발표 달력, 실적 발표 첫 거래일의 업종 대비 반응과 그 이후 최대 5거래일을 검증한다. 위 명령은 비용이 들지 않는다. 새로 모델을 호출하려면 별도 폴더와 함께 `--live-output`을 지정한다.

- 주식 35%로 편입한 7개사의 순수익률은 직전 +1.381%, 새 사전확률만 사용하면 −0.645%, 새 에이전트 −1.596%였다. 새 에이전트의 조정 효과는 −0.951%p다. 동일비중 초과 Brier는 0.251562에서 0.250425로 감소했다. 같은 50건을 50%로 예측하면 0.250000이다.
- 동일한 두 달을 여러 번 비교했다. 동결 전략은 유지한다. [입력과 시점 처리](tradingagents/strategies/data/README.md)에 자료 범위와 검증 방식을 기록했다.

### GGROUP 단기 실적 모멘텀 실험

```sh
tradingagents us-momentum
```

2026년 10월 30일과 11월 30일 종가를 기준으로 25개사를 동시에 비교한다. 드러켄밀러 방식의 산업·공급망 분석과 드리하우스 방식의 실적 분석을 병렬 실행하고, 오닐·테틀록 방식의 매니저가 사전확률을 조정한다. 다음 거래일 조정시가부터 20거래일 뒤 시가까지가 평가 구간이다. 종목별 주문이나 계좌 접근 기능은 없다.

- 주 목표는 25개사 동일가중 수익률을 초과할 확률이다. 2025년 8월~2026년 10월의 375건에서 179건이 초과했다. 직전 20일 상대강도에 따라 월별 빈도를 계산하고 전체 비율에 24개월의 가중치를 줬다. 근거가 부족하면 사전확률을 유지한다. 새 근거의 영향은 각 목표에 ±8%p 이내로 제한했다.
- 초과 확률 Brier는 단순 기준 0.254140, 조건부 기준 0.251381, 에이전트 0.251562다. 두 달 합산으로는 조건부 기준이 소폭 앞섰다. 절대 상승 Brier는 0.249284다. 5% 상승·하락, 10% 상승과 상위 5위 진입도 각각 따로 채점한다.
- 초과 확률 상위 7개사에 5%씩 배정한 모의계좌는 거래비용 반영 후 +1.3811%, 같은 35% 주식 비중으로 25개사를 균등 보유하면 −0.5368%였다. 7종목 중 3종목을 연속 보유한 무작위 1만 회 중 95.73%를 앞섰다. 13개사로 제한하면 −0.3795%, 비금융 10개사 중 7개사를 고르고 한 종목만 교체하면 −0.2892%였다.
- 같은 7개사를 V20 방식으로 배분하면 평균 주식 비중 54.5%, 비용 후 +2.0529%였다. 노출이 다르므로 비중을 35%로 맞춘 비교도 함께 제공한다. 우선순위는 초과 확률, 기대수익률, 티커순이다. 12월 마지막 한 자리의 3개 후보에 따라 누적 수익률이 +0.8966~+1.3811%로 달라진다. 이미 관측한 날짜에서 여러 방식을 비교했으므로 장기 우열을 확정할 수 없다.
- 실행 시 입력을 다시 만들고 저장된 두 날짜의 응답을 확인한다. 추가 비용 없이 [입력](tradingagents/strategies/pulse_inputs.py), [세 역할의 영문 지시문](tradingagents/strategies/pulse_graph.py), [성과와 무작위 비교](tradingagents/strategies/pulse.py)를 확인할 수 있다. `--live-output 새폴더`는 OpenRouter 유료 실행이며 `--saved 새폴더/forecasts.json`은 저장된 답변을 재사용한다. 본 실험에 사용한 모델은 `deepseek/deepseek-v4.1-flash-1017`이다. 한 번의 형식 재요청을 포함해 총 7회 약 0.0122달러가 기록됐다.


### GGROUP 25개사 공시 반응과 20일 예측 비교

```sh
tradingagents us-event v20
tradingagents us-event v17b1
```

두 명령은 저장한 응답과 입력 해시를 검증하고 로컬에서 결과를 재계산한다. 2026년 10월 30일과 11월 30일 종가까지 확인한 공시·시장 자료로 다음 시가부터 20거래일 뒤 시가까지의 상승을 예측했다. 11월 2일~12월 1일과 12월 1일~30일 조정시가를 썼다. Brier는 25개사 전부에서 계산한 확률과 상승 여부(0 또는 1)의 평균제곱오차로 낮을수록 좋다.

| 전략 | 직전 Brier → 새 Brier | 11월 새 Brier | 12월 새 Brier | 직전 → 새 누적 수익률 | 매수·매도 각각 0.10% 비용 반영 후 |
| --- | --- | --- | --- | --- | --- |
| V20 | 0.244656 → 0.2423485 | 0.234455 | 0.250242 | +1.3546% → +1.3546% | +1.1285% |
| V17B.1 | 0.246382 → 0.242209 | 0.231556 | 0.252861 | +0.9555% → +0.9555% | +0.8830% |

- 직전은 `33cb2ce`의 `review` 예측과 배분이다. `original`은 초기 확률 곱셈판, `quant`는 동결 비중, `prior`는 2,462건으로 만든 기준 확률이다. `event`는 영어로 시장·재무 분석과 강세·약세 토론을 거친 뒤 연구 매니저가 같은 사례를 세 번 예측한 평균이다. 전략별로 50개 결과를 채점했다. 언어, 입력, 반복 횟수가 함께 바뀌었다.
- 11월은 17개사, 12월은 10개사가 올랐다. 12월 직전 점수는 각각 0.240316, 0.247404로 새 점수보다 좋았다. 과거 표본 안에서 연도별 순차 검증을 한 대상은 기준 모형이다. 같은 두 판단일을 본 뒤 다시 설계했으므로 새 에이전트의 독립 검증은 남아 있다.
- 배분은 두 버전 모두 기존 `review` 규칙을 썼다. 지지하는 공시·고객 근거가 과반일 때만 기준 비중 대비 ±20%까지 바꾼다. 편입 29건과 30건에서 과반 근거가 없었고, 평균 확률도 모두 50% 이상이었다. 증액은 감액한 돈으로만 하므로 두 버전의 주식과 현금이 매일 일치했다.
- `per_date`는 실제 상승률, AUC, 수익률 순위상관과 상위 5개사 성과를 보여 준다. 경계의 동률은 남은 자리를 균등 분할한다. `reliability`는 확률대별 실제 빈도, `cost_10bp`는 순자산 기준 비중을 맞춰 최초 매수·리밸런싱 순매매·최종 매도에 각각 비용을 부과한 민감도다. 매매대금은 초기 자산 대비 매수·매도 합계, 집중도는 현금을 제외한 비중 제곱합의 두 달 평균이다. `archived_E`는 기존 전권 위임 3회에 비용만 적용한 별도 참고치다.
- `long_horizon`은 65일 QQQ 초과 및 252·504일 상승 장벽의 관측 종료 전까지 평가를 보류한다. 향후 같은 기준의 조정가격이 있으면 [extended](tradingagents/strategies/event_diagnostics.py)에 전체 일별 가격을 넘겨 평가할 수 있다.
- [입력과 출처](tradingagents/strategies/data/README.md), [특징과 시점](tradingagents/strategies/event_features.py), [프롬프트·검증](tradingagents/strategies/event_agent.py), [반복 및 비교](tradingagents/strategies/event_replay.py)를 함께 제공한다. 응답의 세 필수 수치와 자료 표식을 검증한다. 설명에 입력과 대조되지 않는 수치가 있으면 해당 문단을 가린다. 이 검사는 문장 전체의 사실성을 보장하지 않는다.
- `--live-output 새폴더`를 명시하면 OpenRouter에서 해당 전략을 유료로 다시 실행한다. 모델은 `deepseek/deepseek-v4.1-flash-1017`이다. 두 전략의 본실행 1,530회에 약 1.36달러, 별도 사전 점검 160회까지 약 1.51달러가 기록됐다. 새 실행 결과는 `--saved 새폴더/forecasts.jsonl`로 평가한다. 키와 전체 실행 로그는 저장소에 올리지 않는다.


### GGROUP 25개사 포트폴리오 비교

`us-fund`는 25개사를 함께 비교하는 모의 펀드다. 기본 실행은 저장된 매니저 판단과 가격을 읽으므로 키가 필요 없다. 기존 종목별 `full`과 독립적으로 동작한다.

```bash
tradingagents us-fund v20
tradingagents us-fund v17b1
```

| 실험 | 종목 선정 | 비중과 현금 | V20 누적 | V17B.1 누적 |
| --- | --- | --- | ---: | ---: |
| A | 퀀트 | 퀀트 | +1.355% | +0.955% |
| B | 퀀트 | 종전 PR의 확률 곱셈 | +0.059% | −0.006% |
| C | E의 종목 그대로 | 해당 집합에 퀀트 배분식 적용 | −2.161% | −1.056% |
| D | A의 종목 그대로 | 매니저가 직접 배분 | +0.911% | +0.432% |
| E | 매니저가 전 종목 비교 | 매니저가 직접 배분 | −1.586% | −0.566% |

2026년 11월 2일~12월 30일 조정시가 기준이다. C·D·E는 3회 누적 수익률의 평균이다. C는 E가 선택한 종목에 조건부로 계산한다. D와 E는 같은 회차의 연구와 토론을 공유한 뒤 서로의 결정은 보지 않고 각자 운용한다. 두 번째 판단에서는 각 계좌의 기존 주식과 현금을 11월 30일 종가로 평가해 전달한다. 기존 퀀트의 편입 조건은 E에서 강제하지 않는다. 역할과 투자 철학은 [포트폴리오 그래프](tradingagents/strategies/fund_graph.py), 한도와 공시 시점은 [검증 코드](tradingagents/strategies/fund.py)에 있다.

새 모의 실행에는 유료 모델 호출이 필요하다. 다음 첫 명령은 새 폴더를 만들어 두 달을 한 번 실행한다. 두 번째 명령은 저장된 결과만 평가한다. 매매 주문을 전송하지 않는다.

```bash
tradingagents us-fund v20 --live-output experiment-01 --no-reasoning
tradingagents us-fund v20 --saved experiment-01/decisions.json
```

### 미국 V20과 V17B.1 전략

[전략 프롬프트](tradingagents/strategies/prompts.py)와 [입력 데이터](tradingagents/strategies/data/README.md)를 함께 제공한다. 이 명령은 저장소에 포함된 단면으로 종목을 고른다. 별도의 GGROUP 목록이나 StockTwits 파일은 필요하지 않다.

| 구분 | V20 | V17B.1 |
| --- | --- | --- |
| 판단할 가설 | 고객 수요가 주문·매출·EPS로 전이되는지 점검 | 수요 개선이 가격에 반영된 정도와 하방 위험을 점검 |
| 선발 기준 | 고객 수요, 매출 전망, 선행계정, EPS, 성장 가속, 업종 확산, 모멘텀 | 수요 백분위 75%와 예상 65일 초과수익 백분위 25% |
| 추가 선별일 | 2026-12-30 | 2026-12-29 |

아래 명령은 모델 호출 없이 실행된다.

```bash
tradingagents us-strategy v20
tradingagents us-strategy v17b1 --date 2026-11-30
tradingagents us-strategy v20 --ticker STAA --date 2026-10-30 --preview --forecast-horizon 20
tradingagents us-strategy v20 --baseline
tradingagents us-strategy v17b1 --baseline
```

시장과 재무 분석가는 신호일에 맞춘 근거를 병렬로 검토한다. Bull과 Bear가 토론한 뒤 Research Manager가 조정시가 기준 수익률이 양수일 확률을 산출한다. 분석 근거에서 기존 보유 여부, 목표 비중과 실현수익률은 제외한다. 이 명령의 기본 모드는 `research`다. `--mode full`은 트레이더와 위험 토론을 거쳐 포트폴리오 매니저가 종목별 비중을 결정한다. 일반 분석과 기존 `weight-backtest`의 기본 동작은 유지한다.

다음 예제의 첫 두 명령은 설정한 LLM을 사용하므로 비용이 발생할 수 있다. 키는 로컬 환경에 보관한다. OpenRouter에서 선택적 추론을 끄려면 `--no-reasoning`을 추가한다. 마지막 명령은 저장된 예측을 오프라인에서 다시 평가한다.

```bash
tradingagents us-strategy v17b1 --ticker WAT --date 2026-10-30 --mode full --forecast-horizon 20
tradingagents us-strategy v20 --mode research --backtest forecasts.csv
tradingagents us-strategy v20 --mode research --forecasts forecasts.csv
```

두 달 평가는 10월 30일과 11월 30일에 각각 20종목을 고른다. 두 구간은 11월 2일 시가부터 12월 1일 시가까지, 이어서 12월 30일 시가까지 각각 20거래일이다. `--backtest`는 새 파일에 40건의 예측을 순서대로 저장한다. 파일이 불완전하면 평가하지 않는다. 두 전략의 월별 구성과 한도 계산은 코드로 재현한다. 종목별 모의 매매는 기존 [시뮬레이터](tradingagents/weight_backtest.py)로 계산한다.

`--allocation auto`는 새 연구 예측의 `review_code`가 있으면 `review`를 사용한다. 검증 가능한 새 공시·고객 근거와 방향이 일치할 때만 기준 비중의 ±20% 안에서 조정한다. 판단 유보와 50%는 기존 비중을 유지한다. `bounded`는 근거 검사만 생략하는 비교군이다. 종전 CSV와 종목별 `full`은 기존 `legacy` 방식을 유지하며 기준 비중에 `max(0, 예측 비중)`을 곱한다.

현금의 수익률은 0이다. 수수료·세금·슬리피지는 제외한다. 표의 수익률과 낙폭은 소수 단위이며 Sharpe0은 40개 일별 수익률을 무위험수익률 0으로 연율화한 값이다. 짧은 모의 구간으로 장기 성과를 판단하기 어렵다.

#### 원본 GGROUP 25개사로 투자 대상 제한

[원본 시트](https://docs.google.com/spreadsheets/d/1RHiKmMupfNGHIIj6dqfLIJozZny4V01J/edit)의 종목을 저장소에 함께 넣었다. 가격과 공급망 근거는 25개사 모두에 있고 동결된 V20 팩터가 있는 회사는 13개다. 11월 8개사와 12월 9개사가 적격이다. 부족한 자리는 현금으로 유지한다. 비교군 `GGROUP25`는 매월 25개사에 동일비중으로 투자한다.

```bash
tradingagents us-strategy v20-ggroup --date 2026-10-30
tradingagents us-strategy v20-ggroup --baseline
tradingagents us-strategy v20-ggroup --ticker PG --date 2026-11-30 --preview --forecast-horizon 20
tradingagents us-strategy v20 --forecasts tradingagents/strategies/data/v20-research.csv
```

위 명령은 모두 오프라인이다. 마지막 줄은 일반 V20의 실제 저장 예측 40건을 재평가한다. 제한 실험을 새로 실행할 때는 `tradingagents us-strategy v20-ggroup --backtest ggroup.csv`를 사용한다. 이 명령은 모델에 17건의 분석을 요청하며 과금될 수 있다.

### GGROUP 25개사 전수 예측

아래 두 명령은 각 전략에서 25개사 모두에 대해 보존한 종전 예측 50건을 오프라인으로 평가한다. `v20-ggroup`은 원래의 적격 종목 17건만 예측한 이전 실험이다. 25개사 모드는 기존 13개사와 공시 및 업종별 대용 지표를 추가한 12개사를 함께 다룬다. [입력과 한계](tradingagents/strategies/data/README.md)를 먼저 확인할 수 있다.

```bash
tradingagents us-strategy v20-ggroup25 --forecasts tradingagents/strategies/data/v20-ggroup25-research.csv
tradingagents us-strategy v17b1-ggroup25 --forecasts tradingagents/strategies/data/v17b1-ggroup25-research.csv
tradingagents us-strategy v20-ggroup25 --ticker BRK.A --date 2026-10-30 --preview --forecast-horizon 20
```

`--baseline`은 예측 없이 편입 규칙만 평가한다. `--backtest`와 새 CSV 경로를 지정하면 전략당 유료 예측 50건을 다시 요청한다. 편입 조건을 통과하지 못한 종목도 예측한다. 손익을 집계할 때 해당 종목의 비중은 0이다.

새 연구 결과는 다음 두 명령으로 확인한다.

```bash
tradingagents us-strategy v20-ggroup25 --forecasts tradingagents/strategies/data/v20-ggroup25-review.csv
tradingagents us-strategy v17b1-ggroup25 --forecasts tradingagents/strategies/data/v17b1-ggroup25-review.csv
```

## Latest: [Trading-R1](https://github.com/TauricResearch/Trading-R1) is now in early access

After so many requests from the community, Trading-R1 has officially launched!

<p align="center">
  <a href="https://github.com/TauricResearch/Trading-R1" target="_blank"><img src="https://raw.githubusercontent.com/TauricResearch/Trading-R1/main/assets/trading-r1.gif" alt="Trading-R1 answering a research question in the terminal" width="100%"></a>
</p>

<h3 align="center"><a href="https://github.com/TauricResearch/Trading-R1" target="_blank">Register for early access ↗</a></h3>

## News

<!-- news:start -->
- [2026-11] **Trading-R1 v0.1.0** released, and [early access](https://github.com/TauricResearch/Trading-R1) is open.
- [2026-10] **TradingAgents v0.7.1** released with decisions scored only on final closes and settled across long market holidays, a fix for model dates that could read filings made after the run date, and fixes to portfolios, prices, SEC statements and reports.
- [2026-10] **TradingAgents v0.7.0** released with runs on your own ChatGPT Plus or Pro plan, backtests scored from the first close after each decision, a note at start-up when a newer release is out, and a wheel attached to each GitHub release.

<details>
<summary>Earlier news</summary>

- [2026-10] **TradingAgents v0.6.0** released with reports saved as one HTML page, a provider per model tier so the managers and analysts can run on different models, past decisions settled for every ticker while the analysts work, and company news read from Yahoo search while Yahoo's news feed is down.
- [2026-09] **TradingAgents v0.5.2** released with parallel analysts for a faster analysis, a CLI that runs without prompts from flags such as `--ticker` and `--date`, the run's settings recorded in every report, and backtests that see only data published by each analysis date.
- [2026-09] **TradingAgents v0.5.1** released with a package layout organised by what each module holds (import paths moved), optional Jev screening of social posts, GPT-6 Sol and Luna as the default models, and fixes to run isolation and SEC EDGAR statements.
- [2026-09] **TradingAgents v0.5.0** released with point-in-time integrity across every dated path, SEC EDGAR fundamentals served as filed, backtesting over a ticker and date grid, portfolio-aware runs, and current model lineups across every provider.
- [2026-08] **TradingAgents v0.4.0** released with look-ahead / point-in-time fixes across FRED macro, social sentiment, and the decision-log memory; clearer decision signals; working CLI checkpoint resume; Trader price grounding; and the GPT-5.6 and GLM-5.3 models.
- [2026-07] **TradingAgents v0.3.1** released with correctness and stability fixes: Alpha Vantage look-ahead filtering, graph-router crash-safety, graph-shape-aware checkpoint resume, working crypto sentiment sources, a configurable LLM retry budget, Bedrock API-key auth, and Claude Sonnet 5 / Fable 5 support.
- [2026-06] **TradingAgents v0.3.0** released with a verified data-access contract, an expanded provider registry (NVIDIA, Kimi, Groq, Mistral, Bedrock, and any OpenAI-compatible endpoint), FRED and Polymarket data vendors, a current-generation model catalog, and a CI gate.
- [2026-05] **TradingAgents v0.2.5** released with the grounded Sentiment Analyst, GPT-5.5 etc. model coverage, Qwen/GLM/MiniMax dual-region support, `TRADINGAGENTS_*` env-var configurability with API-key auto-detection, remote Ollama support, non-US alpha benchmarks, and ticker path-traversal hardening.
- [2026-04] **TradingAgents v0.2.4** released with structured-output agents (Research Manager, Trader, Portfolio Manager), LangGraph checkpoint resume, persistent decision log, DeepSeek/Qwen/GLM/Azure provider support, Docker, and a Windows UTF-8 encoding fix.
- [2026-03] **TradingAgents v0.2.3** released with multi-language support, GPT-5.4 family models, unified model catalog, backtesting date fidelity, and proxy support.
- [2026-03] **TradingAgents v0.2.2** released with GPT-5.4/Gemini 3.1/Claude 4.6 model coverage, five-tier rating scale, OpenAI Responses API, Anthropic effort control, and cross-platform stability.
- [2026-02] **TradingAgents v0.2.0** released with multi-provider LLM support (GPT-5.x, Gemini 3.x, Claude 4.x, Grok 4.x) and improved system architecture.
- [2026-01] **Trading-R1** [Technical Report](https://arxiv.org/abs/2509.11420) released, with [Terminal](https://github.com/TauricResearch/Trading-R1) expected to land soon.

</details>
<!-- news:end -->

<div align="center">

🚀 [TradingAgents](#tradingagents-framework) | ⚡ [Installation & CLI](#installation-and-cli) | 🎬 [Demo](https://www.youtube.com/watch?v=90gr5lwjIho) | 📦 [Package Usage](#tradingagents-package) | 🤝 [Contributing](#contributing) | 📄 [Citation](#citation)

</div>

> 🎉 **TradingAgents** officially released! We have received numerous inquiries about the work, and we would like to express our thanks for the enthusiasm in our community.
>
> So we decided to fully open-source the framework. Looking forward to building impactful projects with you!

## TradingAgents Framework

TradingAgents is a multi-agent trading framework that mirrors the dynamics of real-world trading firms. By deploying specialized LLM-powered agents: from fundamental analysts, sentiment experts, and technical analysts, to trader, risk management team, the platform collaboratively evaluates market conditions and informs trading decisions. Moreover, these agents engage in dynamic discussions to pinpoint the optimal strategy.

<p align="center">
  <img src="assets/schema.png" style="width: 100%; height: auto;">
</p>

> TradingAgents framework is designed for research purposes. Trading performance may vary based on many factors, including the chosen backbone language models, model temperature, trading periods, the quality of data, and other non-deterministic factors. [It is not intended as financial, investment, or trading advice.](https://tauric.ai/disclaimer/)

Our framework decomposes complex trading tasks into specialized roles.

### Analyst Team
- Fundamentals Analyst: Evaluates company financials and performance metrics, identifying intrinsic values and potential red flags.
- Sentiment Analyst: Compares company news and StockTwits to assess sentiment, confidence, and implications for the forecast window.
- News Analyst: Monitors global news and macroeconomic indicators, interpreting the impact of events on market conditions.
- Market Analyst: Uses price, volume, and technical indicators such as MACD and RSI to evaluate trends, reversals, and volatility.

The selected analysts work at the same time, each on its own tools, and the research debate starts once all of their reports are in.

<p align="center">
  <img src="assets/analyst.png" width="100%" style="display: inline-block; margin: 0 2%;">
</p>

### Researcher Team
- Comprises both bullish and bearish researchers who critically assess the insights provided by the Analyst Team. Through structured debates, they balance potential gains against inherent risks.

<p align="center">
  <img src="assets/researcher.png" width="70%" style="display: inline-block; margin: 0 2%;">
</p>

### Trader Agent
- Composes reports from the analysts and researchers to make informed trading decisions, determining the timing and magnitude of trades.

<p align="center">
  <img src="assets/trader.png" width="70%" style="display: inline-block; margin: 0 2%;">
</p>

### Risk Management and Portfolio Manager
- Continuously evaluates portfolio risk by assessing market volatility, liquidity, and other risk factors. The risk management team evaluates and adjusts trading strategies, providing assessment reports to the Portfolio Manager for final decision.
- The Portfolio Manager produces the final decision in `full` mode. The weight backtest uses that decision to simulate a rebalance.

<p align="center">
  <img src="assets/risk.png" width="70%" style="display: inline-block; margin: 0 2%;">
</p>

### Execution modes

Both modes run the selected analysts in parallel, followed by the Bull/Bear debate and the Research Manager. `--mode` controls where the graph ends. [Graph setup](tradingagents/graph/setup.py)

| Mode | Execution after the Bull/Bear debate | Final output in a regular analysis |
| --- | --- | --- |
| `full` (default) | Research Manager → Trader → Aggressive, Conservative, and Neutral risk debate → Portfolio Manager | A five-level rating and, with structured output, a signed target weight from −1 (full short) to +1 (full long). |
| `research` | Research Manager → end | A structured `ResearchForecast` with `probability_up`, `rationale`, and `uncertainty`. The graph derives the final rating and target weight from the probability. |

In `research`, the rating is `Buy` above 0.5, `Sell` below 0.5, and `Hold` at 0.5. A valid structured forecast is required to finish the run. [Research Manager](tradingagents/agents/managers/research_manager.py)

### Prompt rules

The agents share one forecast objective in both modes. The target is a **strictly positive adjusted open-to-open return**. For stocks, entry is the first trading session after the analysis date and exit is `--forecast-horizon` trading sessions after entry. The default is five. Crypto forecast dates count calendar days in New York. [Forecast dates](tradingagents/forecast.py) · [Shared prompt](tradingagents/agents/context.py)

- **Information cutoff.** News, filings, and other publication-dated evidence can include after-hours and non-trading days through the calendar day before entry, inclusive in `America/New_York`. For example, when a Friday analysis enters on Monday, Sunday news is eligible. Price and indicator queries end at the last eligible completed market session. A live run can only use information already available at runtime. [Tool date limits](tradingagents/agents/tools.py)
- **Analyst reports.** The four analyst prompts ask for evidence and its implications for the forecast window. Trade ratings, orders, price targets, stops, and position sizes are reserved for the downstream decision stages. Market verifies exact values against a price snapshot. News and Fundamentals evaluate surprises, price reactions, and catalysts relevant to the forecast window. Sentiment uses prefetched company news and StockTwits and reports a sentiment score and confidence. [Market](tradingagents/agents/analysts/market_analyst.py) · [News](tradingagents/agents/analysts/news_analyst.py) · [Fundamentals](tradingagents/agents/analysts/fundamentals_analyst.py) · [Sentiment](tradingagents/agents/analysts/sentiment_analyst.py)
- **Bull/Bear debate.** Bull tests for a positive return and Bear tests for a return of zero or less. Both use the analyst reports and debate history, assess what may already be priced in, and identify evidence that could weaken their hypothesis. [Bull prompt](tradingagents/agents/researchers/bull_researcher.py) · [Bear prompt](tradingagents/agents/researchers/bear_researcher.py)
- **Research Manager forecast.** The manager checks the debate against the original analyst reports, weighs evidence by its relevance to the forecast window, and looks for shared sources to avoid double-counting. Its probability is independent of holdings and risk preferences. The prompt uses 0.5 for equal odds. With insufficient evidence, it uses a relevant base rate if supplied and otherwise falls back to 0.5 with an explanation. [Research Manager prompt](tradingagents/agents/managers/research_manager.py)
- **Trade and risk decisions in `full`.** The Trader weighs the forecast and its uncertainty alongside price structure and current exposure. The risk debaters discuss the evidence and trade-offs over the same forecast window. The Portfolio Manager sets the final rating and exposure. [Trader prompt](tradingagents/agents/trader/trader.py) · [Risk prompts](tradingagents/agents/risk_mgmt) · [Portfolio Manager prompt](tradingagents/agents/managers/portfolio_manager.py)

## Installation and CLI

### Installation

Clone the TradingAgentING fork.
```bash
git clone https://github.com/Green-grape/TradingAgentING.git
cd TradingAgentING
```

TradingAgents needs Python 3.11 or later. Create a virtual environment in any of your favorite environment managers:
```bash
conda create -n tradingagents python=3.13
conda activate tradingagents
```

Or with [uv](https://docs.astral.sh/uv/):
```bash
uv venv --python 3.13
source .venv/bin/activate
```

Install the package and its dependencies (`uv pip install .` with uv):
```bash
pip install .
```

### Docker

Alternatively, run with Docker:
```bash
cp .env.example .env  # add your API keys
docker compose run --rm tradingagents
```

After updating the repository, rebuild the image with `docker compose build`.

Results, reports, the memory log and the cache live in the `tradingagents_data` volume. To keep them in a folder on the host instead, create the folder and point `TRADINGAGENTS_DATA_DIR` at it, in `.env` or the shell: `mkdir -p data && TRADINGAGENTS_DATA_DIR=./data docker compose run --rm tradingagents`.

For local models with Ollama:
```bash
docker compose --profile ollama run --rm tradingagents-ollama
```

### Required APIs

TradingAgents supports multiple LLM providers. Set the API key for your chosen provider:

```bash
export OPENAI_API_KEY=...          # OpenAI (GPT)
export GOOGLE_API_KEY=...          # Google (Gemini)
export ANTHROPIC_API_KEY=...       # Anthropic (Claude)
export XAI_API_KEY=...             # xAI (Grok)
export DEEPSEEK_API_KEY=...        # DeepSeek
export DASHSCOPE_API_KEY=...       # Qwen (international, dashscope-intl.aliyuncs.com)
export DASHSCOPE_CN_API_KEY=...    # Qwen (China, dashscope.aliyuncs.com)
export ZHIPU_API_KEY=...           # GLM via Z.AI (international)
export ZHIPU_CN_API_KEY=...        # GLM via BigModel (China, open.bigmodel.cn)
export MINIMAX_API_KEY=...         # MiniMax (global, api.minimax.io)
export MINIMAX_CN_API_KEY=...      # MiniMax (China, api.minimaxi.com)
export OPENROUTER_API_KEY=...      # OpenRouter
export MISTRAL_API_KEY=...         # Mistral
export MOONSHOT_API_KEY=...        # Kimi (Moonshot)
export GROQ_API_KEY=...            # Groq
export NVIDIA_API_KEY=...          # NVIDIA NIM
export FRED_API_KEY=...            # FRED macro data (free, optional)
export ALPHA_VANTAGE_API_KEY=...   # Alpha Vantage
export TYPESAFE_API_KEY=...        # Jev social-post screening (optional)
```

For Azure OpenAI, copy `.env.enterprise.example` to `.env.enterprise` and fill in your credentials. With Docker, put these keys in `.env` instead: the image does not include `.env` files.

To run on your ChatGPT Plus or Pro plan instead of an API key, choose "Subscription" in the CLI's provider menu, or set `llm_provider: "chatgpt"`. Sign in once with `tradingagents login chatgpt`: it prints an address to open in your browser, which returns to this machine on `127.0.0.1`. When the browser runs on another machine, or TradingAgents runs in Docker (`docker compose run --rm tradingagents login chatgpt`), paste the address the browser ends up on. The sign-in is kept in `~/.tradingagents/chatgpt-auth.json`, and `tradingagents logout chatgpt` revokes it. Runs count toward your plan's usage limits, and the plan does not accept `temperature` or `max_tokens`.

For AWS Bedrock, install the extra with `pip install ".[bedrock]"`, set `llm_provider: "bedrock"`, configure AWS credentials (environment variables, `~/.aws/credentials`, or an IAM role) and `AWS_DEFAULT_REGION`, and use a Bedrock model ID, e.g. `us.anthropic.claude-opus-5-5`.

For local models, configure Ollama with `llm_provider: "ollama"`. The default endpoint is `http://localhost:11434/v1`; set `OLLAMA_BASE_URL` to point at a remote `ollama-serve`. Pull models with `ollama pull <name>`, and pick "Custom model ID" in the CLI for any model not listed by default.

For any other OpenAI-compatible server (vLLM, LM Studio, llama.cpp, or a custom relay), use `llm_provider: "openai_compatible"` and set the endpoint via `backend_url` (or `TRADINGAGENTS_LLM_BACKEND_URL`), e.g. `http://localhost:8000/v1` for vLLM or `http://localhost:1234/v1` for LM Studio. The model is whatever your server serves. No key is needed for local servers; set `OPENAI_COMPATIBLE_API_KEY` when the endpoint requires one.

With `TYPESAFE_API_KEY` set, TypeSafe's Jev screens StockTwits posts for relevance to the company and labels their stance as bullish, bearish, neutral, or unclear. Without the key, posts pass through unscreened. `jev-latest` moves with new releases. Set `TYPESAFE_DEFAULT_MODEL` to a versioned ID such as `jev-1.13.0` to hold it fixed across runs. To reach Jev through OpenRouter, put an OpenRouter key in `TYPESAFE_API_KEY` and set `TYPESAFE_BASE_URL=https://openrouter.ai/api`.

Alternatively, copy `.env.example` to `.env` and fill in your keys:
```bash
cp .env.example .env
```

### CLI Usage

Launch the interactive CLI:
```bash
tradingagents          # installed command
python -m cli.main     # alternative: run directly from source
```
You will see a screen where you can select your desired tickers, analysis date, LLM provider, research depth, and more. Your previous run's answers come back as the defaults, so pressing Enter accepts them. The `TRADINGAGENTS_*` variables in `.env` still skip their step entirely.

To run without questions, for a scheduled job or a script, answer the per-run steps with flags and the rest with `TRADINGAGENTS_*` variables:
```bash
export TRADINGAGENTS_LLM_PROVIDER=openai TRADINGAGENTS_QUICK_THINK_LLM=gpt-6-luna TRADINGAGENTS_DEEP_THINK_LLM=gpt-6-sol
export TRADINGAGENTS_OUTPUT_LANGUAGE=English TRADINGAGENTS_MAX_DEBATE_ROUNDS=1 TRADINGAGENTS_MAX_RISK_ROUNDS=1
tradingagents --ticker NVDA --date 2026-09-23 --analysts market,news,fundamentals --save --no-show
```
Each flag skips only its own question. Run without a terminal, a missing answer stops the run before it starts and names the flag or variable to set.

To run through the Research Manager and forecast over five trading sessions, use

```bash
tradingagents --ticker NVDA --date 2026-09-23 --mode research --forecast-horizon 5 --analysts market,sentiment,news,fundamentals --save --no-show
```

At start-up the interactive CLI mentions a newer release and notices from Tauric Research. It checks at most once a day, in the background, and sends nothing about your runs; set `TRADINGAGENTS_NO_UPDATE_CHECK=1` to turn it off. Runs without a terminal never check.

A saved report also includes `complete_report.html`, the report as one page with its sections listed beside the text, for reading in a browser, on a phone or in print. Answering the save question at the prompt also asks about the page and can open it in your browser; `--no-html` skips it, and so does `ta.save_reports(state, "NVDA", html=False)` from Python.

### Markets and tickers

TradingAgents works with any market Yahoo Finance covers, using the exchange-suffixed ticker. Company identity and the alpha benchmark resolve automatically per market.

- US: `AAPL`, `SPY`
- Hong Kong: `0700.HK` · Tokyo: `7203.T` · London: `AZN.L`
- India: `RELIANCE.NS`, `.BO` · Canada: `.TO` · Australia: `.AX`
- China A-shares: Shanghai `.SS`, Shenzhen `.SZ` (e.g. `600519.SS` for Kweichow Moutai)
- Crypto: `BTC-USD`, `ETH-USD`

<p align="center">
  <img src="assets/cli/cli_init.png" width="100%" style="display: inline-block; margin: 0 2%;">
</p>

An interface will appear showing results as they load, letting you track the agent's progress as it runs.

<p align="center">
  <img src="assets/cli/cli_news.png" width="100%" style="display: inline-block; margin: 0 2%;">
</p>

<p align="center">
  <img src="assets/cli/cli_transaction.png" width="100%" style="display: inline-block; margin: 0 2%;">
</p>

## TradingAgents Package

### Implementation Details

We built TradingAgents with LangGraph to ensure flexibility and modularity. The framework supports multiple LLM providers: OpenAI, Google, Anthropic, xAI, DeepSeek, Qwen (Alibaba DashScope, international and China endpoints), GLM (Zhipu), MiniMax (global + China), OpenRouter, Ollama for local models, Azure OpenAI for enterprise, and your own ChatGPT plan.

### Python Usage

To use TradingAgents inside your code, you can import the `tradingagents` module and initialize a `TradingAgentsGraph()` object. The `.propagate()` function will return a decision. You can run `main.py`, here's also a quick example:

```python
from tradingagents.graph.trading_graph import TradingAgentsGraph
from tradingagents.default_config import DEFAULT_CONFIG

ta = TradingAgentsGraph(debug=True, config=DEFAULT_CONFIG.copy())

# forward propagate
state, decision = ta.propagate("NVDA", "2026-09-01")
print(decision)

# the same report tree the CLI saves, under results_dir/reports
ta.save_reports(state, "NVDA")
```

You can also adjust the default configuration to set your own choice of LLMs, debate rounds, etc.

```python
from tradingagents.graph.trading_graph import TradingAgentsGraph
from tradingagents.default_config import DEFAULT_CONFIG

config = DEFAULT_CONFIG.copy()
config["llm_provider"] = "openai"        # e.g. openai, google, anthropic, deepseek, groq, ollama; openai_compatible covers any OpenAI-compatible endpoint (vLLM, LM Studio, llama.cpp, ...)
config["deep_think_llm"] = "gpt-6-sol"    # Model for complex reasoning
config["quick_think_llm"] = "gpt-6-luna"   # Model for quick tasks
config["max_debate_rounds"] = 2

ta = TradingAgentsGraph(debug=True, config=config)
_, decision = ta.propagate("NVDA", "2026-09-01")
print(decision)
```

The quick model serves the analysts, researchers, debaters and trader; the deep model serves the research and portfolio managers. Each can run on its own provider, for example the managers on Claude while the rest run on OpenAI:

```python
config["deep_think_provider"] = "anthropic"
config["deep_think_llm"] = "claude-opus-5-5"
```

A tier on its own provider uses that provider's key and default endpoint; set `quick_think_backend_url` or `deep_think_backend_url` for a local or relay endpoint. The `TRADINGAGENTS_DEEP_THINK_PROVIDER` and `TRADINGAGENTS_QUICK_THINK_PROVIDER` variables set them for the CLI, together with the tier's model variable.

Set `config["mode"] = "research"` and `config["forecast_horizon"] = 5` before constructing the graph to reproduce the research CLI example in Python. After `propagate()`, the state includes `final_probability_up`, `final_target_weight`, and the resolved forecast dates.

See `tradingagents/default_config.py` for all configuration options.

### Fundamentals as filed

`get_fundamentals` defaults to `sec_fmp` for SEC 10-K and 10-Q filers. It includes filings through the requested date in New York. EdgarTools supplies the company identity and filed financials. With `FMP_API_KEY`, FMP adds dated prices, market caps, dividends, analyst grades from completed months, and published target updates. A subscription with TipRanks point-in-time access can also supply the consensus target. Each JSON result includes `Sources`, `Calculations`, `MissingFields`, and `MarketDataStatus`. Company profile, share float, and earnings forecasts without verified historical vintages are omitted.

Set `tool_vendors["get_fundamentals"]` to `"sec_edgar"` for a filings-only overview or select `"alpha_vantage"` or `"yfinance"` for their vendor-specific overview. The detailed field mapping and comparison are in [SEC and FMP overview verification](test_codes/sec_fmp_overview_comparison.md).

Set `SHARADAR_API_KEY` to enable a fallback in `sec_fmp`. Sharadar corporate actions and unadjusted closes can fill verified dividend gaps. Sharadar fundamentals must agree with the SEC filing date, reporting period, and independently available SEC inputs. Valuation formulas use SEC financials and share counts with compatible session prices. The same JSON includes the fallback's sources and availability.

US company statements come from SEC EDGAR, which records the date every figure was filed. A run dated in the past reads the statements exactly as they stood that day: a fiscal year that has ended but has not been filed yet is not served, and a figure restated later still reads as first reported. Apple's 2008 total assets were filed as $39.6B and restated to $36.2B in 2010, so a run dated in between reads $39.6B. EDGAR needs no account or API key.

Other companies' statements come from Yahoo Finance, which dates a statement by the period it covers rather than by when it was published. A run dated today reads them; a run dated in the past is told they are withheld, since Yahoo cannot say which figures were public by then.

With `FMP_API_KEY`, historical insider transactions can use filings dated on or before the information cutoff. The fallback vendors withhold historical records when the public filing date is unavailable.

SEC asks callers to identify themselves and refuses requests that carry no contact address, so a default one is sent. Set your own so SEC can reach you rather than the project:

```bash
SEC_EDGAR_USER_AGENT="Your Name your@email.com"
```

It covers companies that file with the SEC, including foreign companies listed in the US. Anything else, such as Hong Kong or A-share listings, falls through to the next vendor in the chain. EDGAR's machine-readable filings begin in 2009, and a fourth quarter is reported as unavailable rather than derived, because filers publish it only inside the annual figure.

### Current holdings

By default the agents do not know what you hold, so their guidance is written for a reader who applies it to their own position. Pass a portfolio to have the trader, the risk analysts and the portfolio manager work against your actual book.

```python
from tradingagents.portfolio import PortfolioContext

portfolio = PortfolioContext.model_validate({
    "cash": 25000.0,
    "currency": "USD",
    "positions": [{"ticker": "NVDA", "quantity": 120, "average_price": 150.0}],
})
_, decision = ta.propagate("NVDA", "2026-09-01", portfolio=portfolio)
```

The CLI takes the same content as a JSON file: `tradingagents --portfolio my_book.json`.

An empty `positions` list means a flat book, which is different from passing nothing. A run without a portfolio is never treated as flat.

## Persistence and Recovery

TradingAgents persists two kinds of state across runs.

### Memory log

Regular `full` runs append their decisions to `~/.tradingagents/memory/trading_memory.md`. While the analysts of a later run work, TradingAgents settles logged decisions whose holding period has passed, measures realized return and benchmark-relative alpha, and generates a reflection. The Portfolio Manager reads recent same-ticker decisions and lessons from other tickers. If settlement fails, the run continues and reports the failure.

`research` runs save their run state independently of the decision memory log. A `full` weight backtest records decisions in its own run directory and excludes past decisions from its prompts.

Override the path with `TRADINGAGENTS_MEMORY_LOG_PATH`.

To settle decisions without running an analysis, for a scheduled job, call `ta.settle_all_pending()`; it returns the decisions it settled and any it could not.

### Checkpoint resume

Checkpoint resume is opt-in via `--checkpoint`. When enabled, LangGraph saves state after each node so a crashed or interrupted run resumes from the last successful step instead of starting over. The run view says whether it resumed a saved run or started fresh. Checkpoints are cleared automatically on successful completion.

Per-ticker SQLite databases live at `~/.tradingagents/cache/checkpoints/<TICKER>.db` (override the base with `TRADINGAGENTS_CACHE_DIR`). Use `--clear-checkpoints` to reset all of them before a run.

```bash
tradingagents --checkpoint           # enable for this run
tradingagents --clear-checkpoints    # reset before running
```

```python
config = DEFAULT_CONFIG.copy()
config["checkpoint_enabled"] = True
ta = TradingAgentsGraph(config=config)
_, decision = ta.propagate("NVDA", "2026-09-01")
```

## Evaluating decisions over time

For a single-stock portfolio with an agent-selected signed target
weight, use `tradingagents weight-backtest AAPL --start 2026-01-03 --end 2026-12-09 --cash 10000 --every 5 --mode full`.
The portfolio starts in cash. `--every` sets both the rebalance interval and the
forecast horizon in trading sessions, with a default of five. Analysis starts
with the first available session's closing prices and uses public information
through the pre-entry cutoff. Each decision sets a long, flat, or short target
at the next session's adjusted open. The position is valued at the adjusted
open `--every` trading sessions after entry.
The last complete forecast window determines the final valuation date.
The simulation uses adjusted prices and fractional shares, with no transaction
or short borrowing costs. `trades.csv` records decisions, fills, and realized
open-to-open returns. `summary.json` includes the portfolio return, the benchmark
return on matching entry and exit dates, and runtime. The simulation makes LLM
and market-data requests and requires a provider that supports structured output. Historical news and
other inputs may be incomplete.

| Weight backtest options | Source of the target weight |
| --- | --- |
| `--mode full` (default) | The Portfolio Manager chooses a signed weight for a single rebalance at the next open. |
| `--mode full --probability-sizing` | The Portfolio Manager returns `probability_up`. The simulator converts it to a signed weight. |
| `--mode research` | The Research Manager returns `probability_up`, and the graph converts it to a signed weight. Adding `--probability-sizing` uses the same forecast and conversion. |

Probability-based runs record `probability_up` and the signed target weight
`2 * Phi((p - 0.5) / sqrt(p * (1 - p))) - 1`, where Phi is the standard normal
CDF. A forecast of 0.5 sets a flat target. The endpoint probabilities 0 and 1
map to full short and full long exposure, respectively.

Use `run_backtest` to score full-mode decisions across a grid of tickers and dates.

```python
from tradingagents.backtest import iter_grid, run_backtest, summarize

dates = iter_grid("2026-06-01", "2026-08-01", every_n_days=7)
result = run_backtest(["NVDA", "AAPL"], dates, config | {"mode": "full"}, selected_analysts=["market", "news"])
print(summarize(result).render())
```

From the CLI:

```bash
tradingagents backtest NVDA,AAPL --start 2026-06-01 --end 2026-08-01 --every 7
```

The grid evaluator writes to its own memory log and scores each cell on realized alpha against the instrument's regional benchmark, grouped by rating. Its settlement window starts at the first close after the analysis date. Re-running with `run_id=result.run_id` skips completed cells.

## Reproducibility

TradingAgents is LLM-driven, so two runs of the same ticker and date can differ. This is expected for a research tool built on language models, not a defect. The variation comes from a few distinct sources, and it helps to separate them.

Language model sampling is non-deterministic. Even at a fixed temperature, providers do not guarantee byte-identical output across calls, and reasoning models (the default GPT-6 family, and any thinking-mode model) vary the most because their internal reasoning is itself sampled.

Live data moves. Recent news and StockTwits feeds can return different inputs on repeated runs for the same date. Historical StockTwits runs use saved messages as described below.

To reduce variation you can lower the sampling temperature. Set `temperature` in your config (or `TRADINGAGENTS_TEMPERATURE` in `.env`); lower values make models that honor it more repeatable. The current curated models are reasoning-first and largely ignore temperature, so for tighter reproducibility name a non-reasoning model in your config, or in `TRADINGAGENTS_DEEP_THINK_LLM` and `TRADINGAGENTS_QUICK_THINK_LLM`. Any model ID your provider serves is accepted, whether or not the picker lists it.

```python
config = DEFAULT_CONFIG.copy()
config["llm_provider"] = "openai"
config["temperature"] = 0.0
# Reasoning models ignore temperature. For tighter reproducibility, name a
# non-reasoning model in deep_think_llm / quick_think_llm.
```

What does not vary anymore: the analyzed company identity is resolved deterministically from the ticker before any agent runs, and the market analyst grounds exact price and indicator claims in a verified data snapshot. Earlier reports of "different companies" or fabricated price levels across runs are addressed by these two mechanisms.

### Restore local backtest data after cloning

Follow the [Quick Start](#quick-start) to install the project and set up the Drive data. To reproduce an earlier run, restore the exact StockTwits snapshot and ticker list used for that run. If it used a Sharadar TICKERS snapshot, restore its JSON and set `SHARADAR_TICKERS_ARCHIVE=/absolute/path/to/sharadar-tickers.json` in `.env`. Store any additional Capital IQ spreadsheets or WRDS extracts in a local directory such as `data/` or in a private backup.

Grid runs write to `<results_dir>/backtest/<run_id>/`. To continue a saved grid, restore that directory, including `trading_memory.md`, and repeat the original command with `--run-id <run_id>`.

Keep the raw archives and run directories in a private backup. Save the commit
ID, run command, and input snapshot version or checksum alongside any results
you want to reproduce.

### StockTwits history

StockTwits windows with an end date before today in New York read only the local archive. To approximate a single live response for pipeline testing, they select up to 30 posts published by the requested end date, then apply the date filter and optional screening. Older posts do not replace filtered or rejected posts. Historical coverage describes the observed archive interval. Undated requests use the live symbol stream. A current window with a start before today also checks for saved messages, then combines any overlapping archive data with one live response. The live response's actual message range determines how far back it reaches. Archive data remains usable if the live request fails.

The archive defaults to `stocktwits_data/<StockTwits symbol>/page_*.json` next to the repository's `tradingagents` package. Set `stocktwits_archive_dir` in the run configuration or `TRADINGAGENTS_STOCKTWITS_ARCHIVE_DIR` in the environment to use a different directory. Relative paths resolve from the project root. The collector caches up to four symbol indexes per process. Added and atomically replaced pages refresh the index on the next read. Restart the process after editing existing pages in place.

Coverage describes the saved stream. Consecutive page numbers and matching request and response cursors must connect pages before their date ranges can be treated as continuous. The first page's collection time bounds the newest observed period. Even when the last page reports no more results, the provider's retention horizon may be unknown. Missing or incomplete coverage is reported explicitly.

StockTwits date windows include both endpoints in `America/New_York`. Publication times determine which posts qualify, and duplicates use the earliest available archived copy. The collector uses the message body, username and user sentiment tag. Retrospective archives can contain edits or omit deleted and selectively retained posts, which limits point-in-time reconstruction.

Backtest results are not guaranteed to match any published figure. Returns depend on the model, the temperature, the date range, data quality, and the sampling above. Treat the framework as a research scaffold for studying multi-agent analysis, not as a strategy with a fixed, replicable return.

## Contributing

Contributions are welcome: bug fixes, documentation, and feature ideas; past contributions are credited per release in [`CHANGELOG.md`](CHANGELOG.md).

## Citation

Please reference our work if you find *TradingAgents* provides you with some help :)

```
@misc{xiao2025tradingagentsmultiagentsllmfinancial,
      title={TradingAgents: Multi-Agents LLM Financial Trading Framework},
      author={Yijia Xiao and Edward Sun and Di Luo and Wei Wang},
      year={2025},
      eprint={2412.20138},
      archivePrefix={arXiv},
      primaryClass={q-fin.TR},
      url={https://arxiv.org/abs/2412.20138},
}
```
