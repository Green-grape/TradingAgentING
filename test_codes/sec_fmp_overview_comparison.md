# SEC + FMP Company Overview 검증

기본 `get_fundamentals` 공급자는 `sec_fmp`다. Fundamentals Analyst가 등록한 도구는 기존과 같이 분석 종목과 거래일을 그래프 상태에서 주입한다. 도구가 요청한 날짜는 거래일 이내로 제한된다. Alpha Vantage `OVERVIEW`는 현재 스냅샷을 반환하고, 저장소의 Alpha Vantage 경로는 과거 날짜에서 그 스냅샷 제공을 보류한다. [Alpha Vantage OVERVIEW](https://www.alphavantage.co/documentation/#company-overview)

SEC 공시와 FMP 시장 데이터의 기준은 `AsOf` 날짜의 뉴욕 자정 직전이다. 호환 재무 금액은 USD, 주당 금액은 USD/주, 주식 수는 주 단위다. 수익률과 마진은 소수이며 배수와 애널리스트 인원수는 JSON 숫자다. 값이 없는 키는 본문에서 생략하고 `MissingFields`에 사유를 남긴다. `Sources`는 각 값의 데이터 주소와 관측일을, `Calculations`는 변환이나 계산의 공식을, `MarketDataStatus`는 개별 FMP 호출 상태를 담는다.

## 필드별 출처

| 필드 | 원천 및 계산 |
|---|---|
| `Symbol`, `Name`, `CIK`, `AssetType`, `Exchange`, `Address`, `Country`, `LatestQuarter`, `FiscalYearEnd`, `SharesOutstanding` | SEC 보고서 표지. 주식 수는 확인된 주식 클래스 기준. 회계연도 종료월은 최근 적격 10-K 기준. |
| `RevenueTTM`, `GrossProfitTTM`, `NetIncomeTTM`, `OperatingIncomeTTM`, `DepreciationAndAmortizationTTM`, `DividendPerShare`, `WeightedAverageSharesTTM`, `EPS`, `DilutedEPSTTM`, `Currency` | SEC XBRL의 12개월 값 또는 최신 FY + 당해 YTD − 비교 YTD. EPS 재구성에는 같은 기간의 공시 가중평균 주식 수를 사용한다. 매출총이익의 보완식은 동일 기간 매출 − 매출원가다. |
| `TotalAssets`, `StockholdersEquity`, `TotalDebt`, `LongTermDebt`, `ShortTermBorrowings`, `CommercialPaper`, `CashAndCashEquivalents`, `NetDebt` | SEC 최신 적격 보고기간의 잔액. 총부채는 공시 합계나 검증 가능한 구성 계정을 사용한다. 순부채는 총부채 − 현금 및 현금성자산이다. |
| `EBITDA`, `BookValue`, `RevenuePerShareTTM`, `ProfitMargin`, `OperatingMarginTTM`, `ReturnOnAssetsTTM`, `ReturnOnEquityTTM`, 분기 매출·이익 YoY | SEC 입력으로 계산. EBITDA는 영업이익 + 감가상각비, ROA·ROE 분모는 최근 보고기 말 자산·자본, Book Value는 보통주 1주당 장부가치다. |
| `PreviousClose`, `PriceDate`, `MarketCapitalization` | FMP 비조정 종가와 그 거래일의 FMP 시가총액. |
| `50DayMovingAverage`, `200DayMovingAverage`, `52WeekHigh`, `52WeekLow`, `Beta` | FMP 가격. 이동평균과 고가·저가는 기준일 전에 효력이 발생한 분할을 반영한다. Beta는 동일 월말 거래일로 맞춘 60개 월간 수익률을 사용한다. 종목은 배당 조정 종가, 비교 대상은 S&P 500 지수 종가다. |
| `PERatio`, `TrailingPE`, `PriceToSalesRatioTTM`, `PriceToBookRatio`, `EnterpriseValue`, `EVToRevenue`, `EVToEBITDA`, `DividendYield` | FMP 종가 또는 시가총액과 SEC 공시 수치를 결합. P/E는 종가 ÷ 양수인 TTM 희석 EPS, P/B는 시가총액 ÷ 양수인 자본, EV는 시가총액 + SEC 순부채다. 배당수익률은 TTM 주당 배당 ÷ 종가다. 클래스나 분할 기준을 검증할 수 없거나 계산 입력이 부족한 항목은 생략한다. |
| `DividendDate`, `ExDividendDate` | 기준일 이전에 공표된 FMP 배당 이력에서 기준일 전에 도래한 지급일과 배당락일. |
| `AnalystRatingStrongBuy`, `AnalystRatingBuy`, `AnalystRatingHold`, `AnalystRatingSell`, `AnalystRatingStrongSell` | FMP 월별 이력. 월중 데이터 유입을 막기 위해 완료된 월만 사용한다. 월별 집계가 없고 TipRanks 접근이 가능하면 발표일이 확인된 Buy/Hold/Sell을 애널리스트별로 집계한다. |
| `AnalystTargetPrice`, `AnalystPriceTargetUpdates` | 컨센서스는 TipRanks의 기준일 이전 시점 패널에서 애널리스트별 최신 목표가 중 통화 및 분할 기준이 맞는 값의 평균이다. 발표 목록은 FMP 뉴스의 공개 시각과 원문 링크를 포함하며, 최근 1년의 접근 가능한 기사 중 최대 5건을 반환한다. 뉴스의 원래 목표가는 제공 통화가 확인되지 않아 컨센서스 집계에서 제외한다. |

## 실제 FMP API 확인

| 엔드포인트 (Stable) | 프로젝트 키로 확인한 항목 |
|---|---|
| `historical-price-eod/non-split-adjusted` | HTTP 200. `date`, `adjClose`, `adjHigh`, `adjLow`는 해당 API에서 비조정 가격이다. |
| `historical-price-eod/dividend-adjusted`, `historical-price-eod/full` | HTTP 200. 종목의 `adjClose`와 벤치마크 `^GSPC`의 `close`. |
| `historical-market-capitalization` | HTTP 200. `date`, `marketCap`. |
| `splits`, `dividends` | HTTP 200. 분할 `date`, `numerator`, `denominator`와 배당 `date`, `declarationDate`, `paymentDate`. 기업과 기간에 따라 빈 배열이 반환된다. |
| `grades-historical` | HTTP 200. 날짜와 다섯 단계 `analystRatings…` 건수. |
| `price-target-news` | HTTP 200. 과거 기사까지 페이지 조회 가능. `publishedDate`, `priceTarget`, `analystName`, `analystCompany`, `newsURL`. |
| `tipranks-pit-symbol` | 과거 `date`를 받지만 현재 구독은 HTTP 402. 별도로 확인한 `tipranks-search`도 HTTP 402. 통화가 확인된 합산 `AnalystTargetPrice`는 표본에서 누락됐다. |

`Sector`, `Industry`, `Description`, `OfficialSite`는 회사별 유효일을 검증할 수 있는 이력을 확인하지 못했다. `shares-float`는 HTTP 200으로 현재 값 한 건을 반환했다. `analyst-estimates`는 HTTP 200이었지만 날짜는 회계기간 종료일이며 전망 공개일 필드는 없었다. 과거 날짜를 추가한 실제 요청도 같은 EPS 값을 반환했다. 따라서 `SharesFloat`, `ForwardEPS`, `AnalystEarningsEstimates`, `ForwardPE`, `PEGRatio`는 누락된다. `PercentInsiders`와 `PercentInstitutions`도 같은 기준으로 검증 가능한 백분율이 없다. [FMP 전망 스냅샷 설명](https://site.financialmodelingprep.com/education/calendar/build-an-earnings-revision-pressure-signal-estimate-drift-monitor) · [FMP 유통주식 수](https://site.financialmodelingprep.com/developer/docs/stable/shares-float) · [TipRanks PIT](https://site.financialmodelingprep.com/developer/docs/stable/tipranks-pit-by-symbol)

SEC 대상은 티커가 식별되는 10-K와 10-Q 공시 기업이다. FMP 이력은 개별 관측일을 기준으로 제한한다. FMP가 과거 가격이나 월별 집계를 나중에 정정한 경우의 변경 이력은 이 API에서 제공되지 않는다. EV는 확인 가능한 부채와 현금으로 계산하며 우선주, 비지배지분과 단기금융자산을 별도 보정하지 않는다.

## Alpha Vantage와 커버리지 비교

GICS 표본 25종목의 공통 55개 필드를 집계했다. 저장된 Alpha Vantage 스냅샷은 2026-12-18 뉴욕 장 마감 이후 수집했다. SEC와 SEC + FMP는 다음 날인 2026-12-19 뉴욕 자정 기준으로 조회했다. 공급자 데이터의 수집 시점, 분모와 재무 계산 정의에 따라 수치 차이가 발생할 수 있다.

| 필드 | Alpha Vantage | SEC | SEC + FMP |
|---|---:|---:|---:|
| 전체 값 / 1,375 | 1,353 | 524 | 913 |
| `200DayMovingAverage` | 25 | 0 | 25 |
| `50DayMovingAverage` | 25 | 0 | 25 |
| `52WeekHigh` | 25 | 0 | 25 |
| `52WeekLow` | 25 | 0 | 25 |
| `Address` | 25 | 25 | 25 |
| `AnalystRatingBuy` | 25 | 0 | 25 |
| `AnalystRatingHold` | 25 | 0 | 25 |
| `AnalystRatingSell` | 25 | 0 | 25 |
| `AnalystRatingStrongBuy` | 25 | 0 | 25 |
| `AnalystRatingStrongSell` | 25 | 0 | 25 |
| `AnalystTargetPrice` | 25 | 0 | 0 |
| `AssetType` | 25 | 25 | 25 |
| `Beta` | 25 | 0 | 25 |
| `BookValue` | 25 | 12 | 12 |
| `CIK` | 25 | 25 | 25 |
| `Country` | 25 | 25 | 25 |
| `Currency` | 25 | 22 | 22 |
| `Description` | 25 | 0 | 0 |
| `DilutedEPSTTM` | 25 | 22 | 22 |
| `DividendDate` | 20 | 0 | 20 |
| `DividendPerShare` | 20 | 14 | 14 |
| `DividendYield` | 20 | 0 | 14 |
| `EBITDA` | 24 | 11 | 11 |
| `EPS` | 25 | 22 | 22 |
| `EVToEBITDA` | 23 | 0 | 3 |
| `EVToRevenue` | 25 | 0 | 4 |
| `ExDividendDate` | 21 | 0 | 20 |
| `Exchange` | 25 | 25 | 25 |
| `FiscalYearEnd` | 25 | 24 | 24 |
| `ForwardPE` | 25 | 0 | 0 |
| `GrossProfitTTM` | 25 | 16 | 16 |
| `Industry` | 25 | 0 | 0 |
| `LatestQuarter` | 25 | 25 | 25 |
| `MarketCapitalization` | 25 | 0 | 25 |
| `Name` | 25 | 25 | 25 |
| `OfficialSite` | 25 | 0 | 0 |
| `OperatingMarginTTM` | 25 | 15 | 15 |
| `PEGRatio` | 25 | 0 | 0 |
| `PERatio` | 25 | 0 | 14 |
| `PercentInsiders` | 25 | 0 | 0 |
| `PercentInstitutions` | 25 | 0 | 0 |
| `PriceToBookRatio` | 25 | 0 | 11 |
| `PriceToSalesRatioTTM` | 25 | 0 | 14 |
| `ProfitMargin` | 25 | 22 | 22 |
| `QuarterlyEarningsGrowthYOY` | 25 | 22 | 22 |
| `QuarterlyRevenueGrowthYOY` | 25 | 22 | 22 |
| `ReturnOnAssetsTTM` | 25 | 19 | 19 |
| `ReturnOnEquityTTM` | 25 | 18 | 18 |
| `RevenuePerShareTTM` | 25 | 21 | 21 |
| `RevenueTTM` | 25 | 22 | 22 |
| `Sector` | 25 | 0 | 0 |
| `SharesFloat` | 25 | 0 | 0 |
| `SharesOutstanding` | 25 | 20 | 20 |
| `Symbol` | 25 | 25 | 25 |
| `TrailingPE` | 25 | 0 | 14 |

공통으로 값이 있는 주요 수치의 절대 상대 차이 중앙값이다. Alpha Vantage 값이 0인 표본은 분모에서 제외했다.

| 필드 | 비교 종목 수 | 중앙값 |
|---|---:|---:|
| `RevenueTTM` | 22 | 0.000% |
| `EPS` | 22 | 0.376% |
| `DilutedEPSTTM` | 22 | 0.132% |
| `MarketCapitalization` | 25 | 1.756% |
| `TrailingPE` | 14 | 1.672% |
| `PriceToBookRatio` | 11 | 6.716% |
| `EVToEBITDA` | 3 | 17.604% |

Alpha Vantage 공통 55개 필드 집계와 별개로, 목표주가 발표 내역은 25/25종목에서 확인했다.

2025-06-30 과거 조회로 AAPL, BRK-A, MCD, ORCL, RIVN을 점검했다. ORCL의 5월 결산, BRK-A의 클래스별 주식 수, RIVN의 음수 EPS와 P/E 생략을 확인했다. MSFT, CBRE, NVDA, AAPL을 2025-06-30 및 2026-12-19 기준으로 SEC 원본과 별도 대조했다. 최신·연간 공시 선택 16건과 비교 대상 XBRL 관측값 3,005건이 일치했다. [SEC EDGAR API](https://www.sec.gov/search-filings/edgar-application-programming-interfaces)
