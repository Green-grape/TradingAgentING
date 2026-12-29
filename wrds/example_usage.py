"""Usage after get_compustat_daily_period() and historical GICS mapping.

These examples reproduce approved September-2026 common-class share snapshots
from SEC 10-Q. Share counts are rounded to 1 million in the quarterly statements.
They are NOT guaranteed to equal shares outstanding on November 27.
"""
import pandas as pd
from issuer_market_cap import (
    fetch_proxy_prices,
    build_issuer_market_cap,
    rank_industry_group_top1,
    diagnostic_cshoq_screen,
)

# Compustat primary daily output, WITH point-in-time GICS already joined:
# compustat_daily_df: columns
# gvkey iid ticker time_d prc mve_c mve_gvkey gind ggroup ...

# SEC 10-Q evidence, share counts in SHARES (not millions).
# Do not add class B as a LISTED class: it isn't part of the base CSHOC sum.
class_ledger = pd.DataFrame([
    # Alphabet, 2026-09-30 10-Q filed 2026-10-29.
    # Class A listed (GOOGL IID=01), Class C listed (GOOG IID=03),
    # Class B unlisted, valued at Class A as 1:1 economic-share proxy.
    {"gvkey": "160329", "class_id": "A", "class_type": "LISTED",
     "shares": 5_888_000_000, "shares_asof": "2026-09-30",
     "usable_from": "2026-10-30", "price_proxy_iid": "01", "price_ratio": 1.0,
     "source": "https://www.sec.gov/Archives/edgar/data/1652044/000165204426000084/goog-20260930.htm",
     "approval_status": "APPROVED"},
    {"gvkey": "160329", "class_id": "C", "class_type": "LISTED",
     "shares": 5_578_000_000, "shares_asof": "2026-09-30",
     "usable_from": "2026-10-30", "price_proxy_iid": "03", "price_ratio": 1.0,
     "source": "https://www.sec.gov/Archives/edgar/data/1652044/000165204426000084/goog-20260930.htm",
     "approval_status": "APPROVED"},
    {"gvkey": "160329", "class_id": "B", "class_type": "UNLISTED",
     "shares": 828_000_000, "shares_asof": "2026-09-30",
     "usable_from": "2026-10-30", "price_proxy_iid": "01", "price_ratio": 1.0,
     "source": "https://www.sec.gov/Archives/edgar/data/1652044/000165204426000084/goog-20260930.htm",
     "approval_status": "APPROVED"},

    # SpaceX, 2026-09-30 10-Q filed 2026-10-22; Class B converts 1-for-1 to A.
    {"gvkey": "075821", "class_id": "A", "class_type": "LISTED",
     "shares": 8_240_000_000, "shares_asof": "2026-09-30",
     "usable_from": "2026-10-23", "price_proxy_iid": "01", "price_ratio": 1.0,
     "source": "https://www.sec.gov/Archives/edgar/data/1181412/000162828026066880/spcx-20260930.htm",
     "approval_status": "APPROVED"},
    {"gvkey": "075821", "class_id": "B", "class_type": "UNLISTED",
     "shares": 5_339_000_000, "shares_asof": "2026-09-30",
     "usable_from": "2026-10-23", "price_proxy_iid": "01", "price_ratio": 1.0,
     "source": "https://www.sec.gov/Archives/edgar/data/1181412/000162828026066880/spcx-20260930.htm",
     "approval_status": "APPROVED"},
])

# Run in the existing notebook:
# proxy_prices = fetch_proxy_prices(
#     engine, class_ledger,
#     compustat_daily_df['time_d'].min(), compustat_daily_df['time_d'].max()
# )
# issuer_daily, class_audit = build_issuer_market_cap(
#     compustat_daily_df, class_ledger, proxy_prices, gics_col='gind'
# )
# top1, all_ranked = rank_industry_group_top1(issuer_daily)
# print(top1.loc[top1.time_d.eq(pd.Timestamp('2026-11-27')),
#                  ['gics_industry_group','ticker','gvkey','issuer_market_cap_est','cap_status','rank_status']])
# audit = diagnostic_cshoq_screen(issuer_daily, shares_q, asof_date='2026-11-27')
# print(audit.loc[audit.gvkey.isin(['002176','075821','160329']),
#                 ['ticker','issuer_market_cap_est','cshoq','cshoq_proxy_to_est']])


def run_top1(compustat_daily_df, engine, shares_q=None, *, gics_col='gind'):
    """One-call integration point for the user's existing notebook output."""
    proxy_prices = fetch_proxy_prices(
        engine, class_ledger,
        compustat_daily_df['time_d'].min(), compustat_daily_df['time_d'].max(),
    )
    issuer_daily, audit = build_issuer_market_cap(
        compustat_daily_df, class_ledger, proxy_prices, gics_col=gics_col,
    )
    top1, all_ranked = rank_industry_group_top1(issuer_daily)
    coverage = top1.groupby("time_d")["gics_industry_group"].nunique()
    missing = coverage.loc[coverage < 25]
    if not missing.empty:
        import warnings
        warnings.warn(
            "Fewer than 25 GICS industry groups in result on: "
            + ", ".join(f"{d.date()} ({n}/25)" for d, n in missing.items()),
            RuntimeWarning,
            stacklevel=2,
        )
    screen = None
    if shares_q is not None:
        screen = diagnostic_cshoq_screen(
            issuer_daily, shares_q, asof_date=issuer_daily['time_d'].max()
        )
    return top1, all_ranked, issuer_daily, audit, screen
