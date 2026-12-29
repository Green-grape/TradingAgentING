#!/usr/bin/env python3
"""S&P Capital IQ Pro SPGTable Excel -> 2025-12-31 GICS level-2 top market caps.

Requires Python 3.10+ and *no third-party packages*. Reads cached Excel values,
not live SPG formula results; refresh and SAVE in Excel before running.

Usage:
  python gics_ggroup_top1.py "시총테스트.xlsx"
  python gics_ggroup_top1.py "시총테스트.xlsx" --output-dir results

Input layout, as verified in the uploaded example:
  H Entity Name, I SP_ENTITY_ID, M Exchange, N Ticker,
  O IQ_INDUSTRY_CLASSIFICATION, Q SP_CIQ_ID, T historical MarketCap (USD mn).
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
import math
from pathlib import Path
import re
import xml.etree.ElementTree as ET
import zipfile

# 2023-2025 GICS structure, level 2 (Industry Group): 25 groups.
# The SPGTable 'Industry Classification' text contains GICS names *mixed* with
# other business-taxonomy labels in nonhierarchical order. Match EXACT tokens,
# never infer the second semicolon-delimited token is the GICS group.
GGROUPS = {
    "1010": ("Energy", "Energy"),
    "1510": ("Materials", "Materials"),
    "2010": ("Industrials", "Capital Goods"),
    "2020": ("Industrials", "Commercial and Professional Services"),
    "2030": ("Industrials", "Transportation"),
    "2510": ("Consumer Discretionary", "Automobiles and Components"),
    "2520": ("Consumer Discretionary", "Consumer Durables and Apparel"),
    "2530": ("Consumer Discretionary", "Consumer Services"),
    "2550": ("Consumer Discretionary", "Consumer Discretionary Distribution and Retail"),
    "3010": ("Consumer Staples", "Consumer Staples Distribution and Retail"),
    "3020": ("Consumer Staples", "Food, Beverage and Tobacco"),
    "3030": ("Consumer Staples", "Household and Personal Products"),
    "3510": ("Health Care", "Health Care Equipment and Services"),
    "3520": ("Health Care", "Pharmaceuticals, Biotechnology and Life Sciences"),
    "4010": ("Financials", "Banks"),
    "4020": ("Financials", "Financial Services"),
    "4030": ("Financials", "Insurance"),
    "4510": ("Information Technology", "Software and Services"),
    "4520": ("Information Technology", "Technology Hardware and Equipment"),
    "4530": ("Information Technology", "Semiconductors and Semiconductor Equipment"),
    "5010": ("Communication Services", "Telecommunication Services"),
    "5020": ("Communication Services", "Media and Entertainment"),
    "5510": ("Utilities", "Utilities"),
    "6010": ("Real Estate", "Equity Real Estate Investment Trusts (REITs)"),
    "6020": ("Real Estate", "Real Estate Management and Development"),
}

NS = {"x": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


def normalize(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower().replace("&", "and"))


# A few spelling differences in Capital IQ (case/punctuation variations are
# already handled by normalize).
GROUP_LOOKUP = {normalize(name): code for code, (_, name) in GGROUPS.items()}
GROUP_LOOKUP.update({
    normalize("Equity Real Estate Investment Trusts"): "6010",
    normalize("Commercial & Professional Services"): "2020",
    normalize("Software & Services"): "4510",
})


def extract_group(industry: str) -> tuple[str, str]:
    """Return (GGROUP code, status); never guess when token matches disagree."""
    tokens = [part.strip() for part in (industry or "").split(";") if part.strip()]
    matches = {GROUP_LOOKUP[normalize(t)] for t in tokens if normalize(t) in GROUP_LOOKUP}
    if len(matches) == 1:
        return next(iter(matches)), "OK"
    if not matches:
        return "", "NO_GROUP_MATCH"
    return "", "AMBIGUOUS:" + ",".join(sorted(matches))


def get_excel_rows(path: Path):
    """Read cached SPGTable XLSX values from its sheet using stdlib ZIP/XML.

    Formula cells must have cached <v> values from a previous Excel refresh.
    """
    with zipfile.ZipFile(path) as z:
        strings = []
        if "xl/sharedStrings.xml" in z.namelist():
            tree = ET.fromstring(z.read("xl/sharedStrings.xml"))
            strings = ["".join(si.itertext()) for si in tree.findall("x:si", NS)]

        sheet_paths = [p for p in z.namelist()
                       if re.fullmatch(r"xl/worksheets/sheet\d+\.xml", p)]
        sheet_paths.sort(key=lambda s: int(re.search(r"sheet(\d+)", s).group(1)))
        found_sheet = False
        for sheet_path in sheet_paths:
            root = ET.fromstring(z.read(sheet_path))
            data = []
            for row_node in root.findall(".//x:sheetData/x:row", NS):
                row_no = int(row_node.attrib["r"])
                cells = {}
                for c in row_node.findall("x:c", NS):
                    col = re.match(r"[A-Z]+", c.attrib["r"]).group()
                    v = c.find("x:v", NS)
                    if v is not None and v.text is not None:
                        raw = v.text
                        if c.attrib.get("t") == "s":
                            try:
                                raw = strings[int(raw)]
                            except (IndexError, ValueError):
                                raw = ""
                    else:
                        is_node = c.find("x:is", NS)
                        raw = "".join(is_node.itertext()) if is_node is not None else ""
                    cells[col] = raw
                data.append((row_no, cells))

            headers = {v for _, d in data[:30] for v in d.values() if isinstance(v, str)}
            if "SPCIQ ID" not in headers or "Industry Classification" not in headers:
                continue
            found_sheet = True
            for row_no, cells in data:
                if row_no < 15 or not str(cells.get("Q", "")).startswith("IQ"):
                    continue
                yield row_no, cells
            break
        if not found_sheet:
            raise ValueError("SPGTable columns not found. Expected Q='SPCIQ ID', O='Industry Classification'.")


def parse_market_cap(value: str):
    try:
        x = float(str(value).replace(",", ""))
        return x if math.isfinite(x) and x >= 0 else None
    except (ValueError, TypeError):
        return None


def write_csv(path: Path, rows: list[dict], fields: list[str]):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description="GICS Industry Group 25개별 2025-12-31 시총 Top1")
    parser.add_argument("input_xlsx", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("."))
    args = parser.parse_args()
    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    all_rows = []
    for excel_row, c in get_excel_rows(args.input_xlsx):
        code, status = extract_group(str(c.get("O", "")))
        cap = parse_market_cap(c.get("T", ""))
        sector, group = GGROUPS.get(code, ("", ""))
        all_rows.append({
            "excel_row": excel_row,
            "company_name": str(c.get("H", "")),
            "ticker": str(c.get("N", "")),
            "exchange": str(c.get("M", "")),
            "spciq_id": str(c.get("Q", "")),
            "gics_sector": sector,
            "ggroup_code": code,
            "ggroup_name": group,
            "market_cap_usd_mn": cap if cap is not None else "",
            "market_cap_usd_bn": round(cap / 1_000, 3) if cap is not None else "",
            "mapping_status": status,
            "industry_raw": str(c.get("O", "")),
        })

    # Company-level dedup by stable SP_CIQ_ID; market cap is company-level.
    # Record which source rows win rather than adding share classes together.
    valid = [x for x in all_rows if x["mapping_status"] == "OK" and x["market_cap_usd_mn"] != ""]
    unique = {}
    for row in valid:
        entity_id = row["spciq_id"]
        prev = unique.get(entity_id)
        if prev is None or float(row["market_cap_usd_mn"]) > float(prev["market_cap_usd_mn"]):
            unique[entity_id] = row
    grouped = defaultdict(list)
    for row in unique.values():
        grouped[row["ggroup_code"]].append(row)
    for group_rows in grouped.values():
        group_rows.sort(key=lambda x: -float(x["market_cap_usd_mn"]))

    # Preserve all 25 groups, including an explicit missing status if no candidate.
    winners = []
    top5 = []
    for code, (sector, name) in GGROUPS.items():
        entries = grouped.get(code, [])
        for rank, row in enumerate(entries[:5], 1):
            top5.append({"rank": rank, **row})
        if entries:
            winners.append({"rank": 1, "group_candidate_count": len(entries), **entries[0]})
        else:
            winners.append({"rank": "", "group_candidate_count": 0, "ggroup_code": code,
                            "ggroup_name": name, "gics_sector": sector, "mapping_status": "NO_CANDIDATE"})

    reviews = [r for r in all_rows if r["mapping_status"] != "OK" or r["market_cap_usd_mn"] == ""]
    fields = ["excel_row", "company_name", "ticker", "exchange", "spciq_id",
              "gics_sector", "ggroup_code", "ggroup_name", "market_cap_usd_mn",
              "market_cap_usd_bn", "mapping_status", "industry_raw"]
    write_csv(out_dir / "gics_ggroup_all_mapped.csv", all_rows, fields)
    write_csv(out_dir / "gics_ggroup_top1.csv", winners,
              ["rank", "group_candidate_count"] + fields)
    write_csv(out_dir / "gics_ggroup_top5.csv", top5, ["rank"] + fields)
    write_csv(out_dir / "gics_ggroup_review.csv", reviews, fields)

    statuses = Counter(r["mapping_status"] for r in all_rows)
    print(f"Read {len(all_rows):,} companies; GICS mapped {statuses['OK']:,}; "
          f"market cap available {sum(r['market_cap_usd_mn'] != '' for r in all_rows):,}")
    print(f"Top1 groups: {sum(bool(w.get('ticker')) for w in winners)}/{len(GGROUPS)}")
    print(f"Manual review: {len(reviews)} rows (includes missing market cap)")
    print("NOTE: GICS codes reflect input's current classification; no historical PIT guarantee.")
    print("NOTE: cached SPG market cap is interpreted as USD millions; verify SPG settings.")
    for w in winners:
        if w.get("ticker"):
            print(f"{w['ggroup_code']}  {w['ggroup_name'][:44]:44}  "
                  f"{w['ticker']:8}  ${w['market_cap_usd_bn']:,.1f}bn")
    print(f"\nSaved CSV outputs in {out_dir.resolve()}")


if __name__ == "__main__":
    main()
