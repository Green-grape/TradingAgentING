"""Compustat issuer-equity market cap and provisional GICS Industry Group Top-1.

Append this layer AFTER get_compustat_daily_period() and the historical GICS
classification join. Do not change or overwrite mve_gvkey.

Key design:
  1. mve_gvkey is the value of listed common classes included by the base SQL.
  2. SEC-reviewed LISTED class share counts REPLACE stale secd.CSHOC with a
     market-cap delta: (SEC shares - CSHOC) * that class's current price.
  3. SEC-reviewed UNLISTED common-class shares ADD their value, using a
     declared economic-price proxy and conversion ratio.
  4. The snapshot starts being used only from usable_from (first tradable
     valuation date *after* the filing was known); fiscal_date and RDQ are
     not reliable substitutes for publication timestamps.
  5. Issuers without a complete class audit are listed-only ESTIMATES.
     Ranks are PROVISIONAL; CSHOQ is a screening check, never an automatic
     missing-class share count.

Expected ledger columns:
  gvkey, class_id, class_type (LISTED|UNLISTED), shares, shares_asof,
  usable_from, price_proxy_iid, price_ratio, source, approval_status
  [optional valid_until: exclusive date]

The source listed share counts must refer to the shares outstanding, not
issued/authorized shares or weighted-average shares. All counts are in SHARES.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
from sqlalchemy import bindparam, text

REQUIRED_DAILY = {"gvkey", "iid", "ticker", "time_d", "prc", "mve_c", "mve_gvkey"}
REQUIRED_EVENT = {
    "gvkey", "class_id", "class_type", "shares", "shares_asof",
    "usable_from", "price_proxy_iid", "price_ratio", "source", "approval_status"
}


def _date(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, errors="raise").dt.normalize()


def _check_unique(df: pd.DataFrame, keys: list[str], name: str) -> None:
    dup = df.duplicated(keys, keep=False)
    if dup.any():
        raise ValueError(f"{name}: duplicate {keys}: {df.loc[dup, keys].head().to_dict('records')}")


def fetch_proxy_prices(engine, ledger: pd.DataFrame, start, end) -> pd.DataFrame:
    """Fetch source-day prices and shares for all ledger-listed proxy IIDs."""
    cols = ["gvkey", "iid", "time_d", "proxy_prc", "baseline_shares", "included_in_base"]
    if ledger.empty:
        return pd.DataFrame(columns=cols)
    q = text("""
        SELECT gvkey, iid, datadate AS time_d,
               prccd AS proxy_prc, cshoc AS baseline_shares,
               (curcdd = 'USD' AND tpci = '0'
                AND exchg IN ('11','12','14')
                AND prccd > 0 AND cshoc > 0) AS included_in_base
        FROM comp.secd
        WHERE gvkey IN :gvkeys AND iid IN :iids
          AND curcdd = 'USD' AND prccd > 0
          AND datadate BETWEEN :start_date AND :end_date
    """).bindparams(bindparam("gvkeys", expanding=True), bindparam("iids", expanding=True))
    with engine.connect() as con:
        prices = pd.read_sql_query(q, con, params={
            "gvkeys": sorted(ledger["gvkey"].astype(str).unique()),
            "iids": sorted(ledger["price_proxy_iid"].astype(str).unique()),
            "start_date": pd.Timestamp(start).date(),
            "end_date": pd.Timestamp(end).date(),
        })
    if not prices.empty:
        prices["gvkey"] = prices["gvkey"].astype(str).str.zfill(6)
        prices["iid"] = prices["iid"].astype(str)
        prices["time_d"] = _date(prices["time_d"])
        _check_unique(prices, ["gvkey", "iid", "time_d"], "proxy prices")
    return prices


def build_issuer_market_cap(
    primary_daily: pd.DataFrame,
    class_ledger: pd.DataFrame,
    proxy_prices: pd.DataFrame,
    *,
    gics_col: str = "gind",
    max_snapshot_age_days: Optional[int] = 180,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return issuer_daily and daily per-class audit.

    issuer_market_cap_est = mve_gvkey + listed_share_adjustment + unlisted_me.
    The estimated value is only as complete as the manually reviewed ledger.
    """
    missing = REQUIRED_DAILY.union({gics_col}) - set(primary_daily)
    if missing:
        raise ValueError(f"primary_daily missing columns: {sorted(missing)}")
    p = primary_daily.copy()
    p["gvkey"] = p["gvkey"].astype(str).str.zfill(6)
    p["iid"] = p["iid"].astype(str)
    p["time_d"] = _date(p["time_d"])
    for c in ["prc", "mve_gvkey", "mve_c"]:
        p[c] = pd.to_numeric(p[c], errors="coerce")
    if p["mve_gvkey"].isna().any() or (p["mve_gvkey"] <= 0).any():
        raise ValueError("mve_gvkey must be present and positive")
    _check_unique(p, ["gvkey", "time_d"], "primary_daily")
    # GICS hierarchy: gsector=2 digits, ggroup=4, gind=6, gsubind=8.
    # Never zfill a 4-digit group to 6 digits: 3020 -> 003020 -> 0030
    # incorrectly collapses the result into sector-level rankings.
    g = p[gics_col].astype("string").str.strip().str.replace(r"\.0$", "", regex=True)
    valid = g.str.fullmatch(r"(?:\d{4}|\d{6}|\d{8})").fillna(False)
    invalid = g.notna() & ~valid
    if invalid.any():
        examples = g.loc[invalid].drop_duplicates().head(5).tolist()
        raise ValueError(
            f"{gics_col} must contain 4-digit groups, 6-digit industries, or "
            f"8-digit subindustries, not sectors or malformed codes: {examples}"
        )
    p["gics_industry_group"] = g.str[:4].where(valid, pd.NA)

    # Verify the derived group against Compustat's original GICS field when present.
    if "ggroup" in p and gics_col != "ggroup":
        expected = p["ggroup"].astype("string").str.strip().str.replace(r"\.0$", "", regex=True)
        mismatch = (expected.str.fullmatch(r"\d{4}").fillna(False)
                    & p["gics_industry_group"].notna()
                    & expected.ne(p["gics_industry_group"]).fillna(False))
        if mismatch.any():
            sample = p.loc[mismatch, ["gvkey", "time_d", "ggroup", gics_col]].head(5)
            raise ValueError(f"GICS industry-group mismatch between {gics_col} and ggroup: "
                             f"{sample.to_dict('records')}")

    if class_ledger is None or class_ledger.empty:
        events = pd.DataFrame(columns=sorted(REQUIRED_EVENT | {"valid_until"}))
    else:
        missing = REQUIRED_EVENT - set(class_ledger)
        if missing:
            raise ValueError(f"class_ledger missing columns: {sorted(missing)}")
        events = class_ledger.copy()
        if "valid_until" not in events:
            events["valid_until"] = pd.NaT
        for c in ["gvkey", "class_id", "class_type", "price_proxy_iid"]:
            events[c] = events[c].astype(str)
        events["gvkey"] = events["gvkey"].str.zfill(6)
        for c in ["shares_asof", "usable_from", "valid_until"]:
            events[c] = _date(events[c])
        for c in ["shares", "price_ratio"]:
            events[c] = pd.to_numeric(events[c], errors="raise")
        if not events["class_type"].isin(["LISTED", "UNLISTED"]).all():
            raise ValueError("class_type must be LISTED or UNLISTED")
        if ((events["shares"] <= 0) | (events["price_ratio"] <= 0)).any():
            raise ValueError("shares and price_ratio must be positive")
        if (events["shares_asof"] > events["usable_from"]).any():
            raise ValueError("shares_asof cannot be later than usable_from")
        if not events.loc[events["class_type"].eq("LISTED"), "price_ratio"].eq(1).all():
            raise ValueError("LISTED class price_ratio must be 1; use its own IID")
        if events["source"].isna().any() or (events["source"].astype(str).str.strip() == "").any():
            raise ValueError("Source URL or auditable document ID required")
        if not events["approval_status"].eq("APPROVED").all():
            raise ValueError("Only APPROVED class snapshots may alter valuation")
        _check_unique(events, ["gvkey", "class_id", "usable_from"], "class ledger")

    result = p.copy()
    empty_audit = pd.DataFrame(columns=[
        "gvkey", "time_d", "class_id", "class_type", "shares", "shares_asof",
        "usable_from", "price_proxy_iid", "proxy_prc", "baseline_shares",
        "price_ratio", "market_cap_adjustment", "source", "class_status"
    ])
    if events.empty:
        result["listed_share_adjustment_me"] = 0.0
        result["unlisted_me_est"] = 0.0
        result["reviewed_class_count"] = 0
        result["incomplete_class_count"] = 0
        result["issuer_market_cap_est"] = result["mve_gvkey"]
        result["cap_status"] = "LISTED_ONLY_NOT_VERIFIED"
        return result, empty_audit

    prices = proxy_prices.copy()
    needed = {"gvkey", "iid", "time_d", "proxy_prc", "baseline_shares", "included_in_base"}
    if needed - set(prices):
        raise ValueError(f"proxy_prices missing columns: {sorted(needed - set(prices))}")
    prices["gvkey"] = prices["gvkey"].astype(str).str.zfill(6)
    prices["iid"] = prices["iid"].astype(str)
    prices["time_d"] = _date(prices["time_d"])
    for c in ["proxy_prc", "baseline_shares"]:
        prices[c] = pd.to_numeric(prices[c], errors="coerce")
    prices["included_in_base"] = prices["included_in_base"].fillna(False).astype(bool)
    _check_unique(prices, ["gvkey", "iid", "time_d"], "proxy_prices")

    # Small cross-product restricted to issuers in the manual class ledger.
    a = p[["gvkey", "time_d"]].merge(events, on="gvkey", how="inner")
    a = a.loc[
        (a["time_d"] >= a["usable_from"])
        & (a["time_d"] >= a["shares_asof"])
        & (a["valid_until"].isna() | (a["time_d"] < a["valid_until"]))
    ].copy()
    if a.empty:
        return build_issuer_market_cap(p, pd.DataFrame(), pd.DataFrame(), gics_col=gics_col)

    # Pick the newest disclosure snapshot available for that class on that day.
    a = (a.sort_values(["gvkey", "time_d", "class_id", "usable_from", "shares_asof"])
           .drop_duplicates(["gvkey", "time_d", "class_id"], keep="last"))
    a = a.merge(prices.rename(columns={"iid": "price_proxy_iid"}),
                on=["gvkey", "time_d", "price_proxy_iid"],
                how="left", validate="many_to_one")
    a["class_status"] = "PRICED"
    a.loc[a["proxy_prc"].isna() | (a["proxy_prc"] <= 0), "class_status"] = "MISSING_PROXY"
    bad_listed = a["class_type"].eq("LISTED") & (
        a["baseline_shares"].isna() | (~a["included_in_base"].eq(True)))
    a.loc[bad_listed, "class_status"] = "LISTED_NOT_IN_BASE"
    if max_snapshot_age_days is not None:
        age = (a["time_d"] - a["shares_asof"]).dt.days
        a.loc[age > max_snapshot_age_days, "class_status"] = "STALE_SHARES"

    listed = a["class_type"].eq("LISTED")
    a["market_cap_adjustment"] = np.where(
        a["class_status"].eq("PRICED"),
        np.where(listed,
                 (a["shares"] - a["baseline_shares"]) * a["proxy_prc"],
                 a["shares"] * a["price_ratio"] * a["proxy_prc"]),
        np.nan,
    )
    a["listed_adjustment"] = np.where(listed, a["market_cap_adjustment"], np.nan)
    a["unlisted_component"] = np.where(~listed, a["market_cap_adjustment"], np.nan)
    a["incomplete"] = a["class_status"].ne("PRICED").astype(int)

    agg = a.groupby(["gvkey", "time_d"], as_index=False).agg(
        listed_share_adjustment_me=("listed_adjustment", "sum"),
        unlisted_me_est=("unlisted_component", "sum"),
        reviewed_class_count=("class_id", "nunique"),
        incomplete_class_count=("incomplete", "sum"),
    )
    result = result.merge(agg, on=["gvkey", "time_d"], how="left", validate="one_to_one")
    for c in ["listed_share_adjustment_me", "unlisted_me_est", "reviewed_class_count", "incomplete_class_count"]:
        result[c] = result[c].fillna(0)
    for c in ["reviewed_class_count", "incomplete_class_count"]:
        result[c] = result[c].astype(int)
    result["issuer_market_cap_est"] = (
        result["mve_gvkey"] + result["listed_share_adjustment_me"] + result["unlisted_me_est"]
    )
    if (result["issuer_market_cap_est"] <= 0).any():
        raise ValueError("Resulting issuer market cap must be positive; inspect class ledger")
    result["cap_status"] = np.select(
        [result["incomplete_class_count"] > 0, result["reviewed_class_count"] > 0],
        ["INCOMPLETE_KNOWN_CLASS", "SEC_CLASS_SNAPSHOT_ESTIMATE"],
        default="LISTED_ONLY_NOT_VERIFIED",
    )
    keep = ["gvkey", "time_d", "class_id", "class_type", "shares", "shares_asof",
            "usable_from", "price_proxy_iid", "proxy_prc", "baseline_shares",
            "price_ratio", "market_cap_adjustment", "source", "class_status"]
    return result, a[keep].sort_values(["time_d", "gvkey", "class_id"]).reset_index(drop=True)


def rank_industry_group_top1(issuer_daily: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Top1 and full ranked universe. Ranks are necessarily PROVISIONAL."""
    p = issuer_daily.loc[issuer_daily["gics_industry_group"].notna()].copy()
    p = p.sort_values(["time_d", "gics_industry_group", "issuer_market_cap_est", "gvkey"],
                      ascending=[True, True, False, True])
    p["rank"] = p.groupby(["time_d", "gics_industry_group"]).cumcount() + 1
    p["rank_status"] = "PROVISIONAL_UNREVIEWED_ISSUERS_POSSIBLE"
    return p.loc[p["rank"] == 1].reset_index(drop=True), p.reset_index(drop=True)


def diagnostic_cshoq_screen(issuer_daily: pd.DataFrame, fundq_shares: pd.DataFrame, *, asof_date) -> pd.DataFrame:
    """Exploratory CSHOQ * primary price diagnostic, NOT a PIT-approved cap.

    RDQ does not guarantee that the CSHOQ share figure itself was disclosed.
    The estimated quantity also depends on CSHOQ's class-equivalent share unit.
    """
    d = pd.Timestamp(asof_date).normalize()
    p = issuer_daily.loc[issuer_daily["time_d"] == d].copy()
    if p.empty:
        raise ValueError(f"No primary_daily observations on {d.date()}")
    q = fundq_shares.copy()
    needed = {"gvkey", "fiscal_date", "rdq", "cshoq"}
    if needed - set(q):
        raise ValueError(f"fundq_shares missing: {sorted(needed - set(q))}")
    q["gvkey"] = q["gvkey"].astype(str).str.zfill(6)
    q["fiscal_date"] = _date(q["fiscal_date"])
    q["rdq"] = _date(q["rdq"])
    q["cshoq"] = pd.to_numeric(q["cshoq"], errors="coerce")
    q = (q.loc[(q["fiscal_date"] <= d) & (q["rdq"] <= d)]
          .sort_values(["gvkey", "fiscal_date", "rdq"])
          .drop_duplicates("gvkey", keep="last"))
    p = p.merge(q[["gvkey", "fiscal_date", "rdq", "cshoq"]],
                on="gvkey", how="left", validate="one_to_one")
    p["cshoq_primary_price_proxy"] = p["cshoq"] * 1_000_000 * p["prc"]
    p["cshoq_proxy_to_est"] = p["cshoq_primary_price_proxy"] / p["issuer_market_cap_est"]
    p["screen_only_not_pit"] = True
    return p.sort_values("cshoq_proxy_to_est", ascending=False)


if __name__ == "__main__":
    print("Import functions; supply the existing primary_daily and a source-backed class ledger.")
