# US V20 data

The bundled snapshots support offline screening, prompt previews and a two-month replay.
The executable inputs are versioned in Git. They contain derived features, model scores,
simulated holdings and normalized returns. There are no personal accounts, keys or order records.

| File | Use |
| --- | --- |
| sessions.csv | Signal dates, four market-cap band shares, expected row counts and input files |
| signals.csv.gz | 752 and 775 eligible rows at the October and November 2026 closes, before the turnover gate |
| snapshot.csv.gz | 1,586 issuers as of December 30, with repaired EPS, customer features and frozen risk estimates for eligible names |
| customers.csv | Dated customer concentration, revenue share in percent and severity |
| opening.csv | Simulated holdings at the October 30 close, used for retention and initial exposure |
| opening-move.csv | First-session growth of those holdings before the November 2 fill |
| held-paths.csv.gz | Outcome data for the 40 selected issuer-months, indexed by decision date and issuer. d0 is 1 at the next close and d1 is the following relative mark. Exit = -1 means no forced exit |
| benchmarks.csv | SPY and QQQ reference NAVs rebased at October 30. The terminal fee is on December 30 |

Historical rows carry the frozen demand score D. The daily snapshot recomputes D from customer
growth, acceleration and investment, direct links, forecast sales, leading accounts, issuer
acceleration, SIC breadth, EPS revisions and price momentum. A blends business and end-market
strength. B blends modeled upside event probabilities. pdown252 and pdown504 estimate the chance
of touching a 30% loss over each horizon. Annualized volatility is in decimals. The liquid flag
requires verified KRW 300 million turnover, estimated conservatively from the daily low and volume
in the monthly history. Historical EPS uses lagged, matched-year public estimates. Daily EPS uses
a separate 30-day comparison. The last screen starts with no holdings and is excluded from the replay.

The frozen estimates are supplied as features. Training, live universe refresh, raw vendor archives
and price paths for alternative historical selections are outside this dataset. The stock graph's
regular news, filing and market tools can still require their own access. A newly trained LLM may
know future outcomes even if the supplied evidence is dated.

## Sources and transformations

US F1 freeze and the EPS/sector repair of December 31, 2026. The research pipeline combined
[SEC filings](https://www.sec.gov/edgar/search/), [Open Source Asset Pricing](https://www.openassetpricing.com/data/),
[post-no-preference/stocks](https://www.dolthub.com/repositories/post-no-preference/stocks),
[post-no-preference/earnings](https://www.dolthub.com/repositories/post-no-preference/earnings),
Benjamin Po's daily market data, Naver turnover checks and
[ECB exchange rates](https://www.ecb.europa.eu/stats/policy_and_exchange_rates/euro_reference_exchange_rates/).
[Stock Analysis](https://stockanalysis.com/) adjusted-close ratios for December 29 and 30
extend the series from December 28. Each ratio uses one provider for both dates, including for
[SPY](https://stockanalysis.com/etf/spy/history/) and [QQQ](https://stockanalysis.com/etf/qqq/history/).
The final liquidation charge moves to the extended last close.

Changes include filtering, identifier mapping, normalization, point-in-time joins, ranking,
liquidity flags and compression. The adapted market data retain the supplied
[CC BY-SA 4.0 terms](LICENSE.txt). No provider endorsement is implied.
