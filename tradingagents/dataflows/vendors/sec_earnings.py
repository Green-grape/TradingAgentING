"""Official earnings releases public by the inclusive New York cutoff."""

import logging
import re
from datetime import timedelta
from functools import lru_cache

from edgar import Filing, set_identity
from edgar.exceptions import EdgarError
from httpx import HTTPError
from lxml import etree, html

from tradingagents.dataflows.errors import VendorUnavailableError
from tradingagents.dataflows.vendors.sec_edgar import _cached_json, _user_agent, cik_for
from tradingagents.dataflows.vendors.sec_filing_exceptions import issuer_history
from tradingagents.dataflows.vendors.sec_overview import filing_record, overview_cutoff

logger = logging.getLogger(__name__)
_SUBMISSIONS = "https://data.sec.gov/submissions/"
_OUTLOOK = re.compile(
    r"guidance|outlook|expects? (?:full.year|adjusted)|net earnings per share", re.I
)


def _release_candidates(cik, submissions, start, cutoff):
    history = submissions["filings"]
    pages = [history["recent"]]
    for page in history.get("files", []):
        if page["filingFrom"] < cutoff.isoformat() and page["filingTo"] >= start.isoformat():
            name = page["name"]
            pages.append(_cached_json(_SUBMISSIONS + name, "submissions_" + name))

    fields = (
        "form",
        "items",
        "filingDate",
        "acceptanceDateTime",
        "accessionNumber",
        "reportDate",
        "primaryDocument",
    )
    for page in pages:
        for form, items, filed, accepted, accession, period, primary in zip(
            *(page.get(field, ()) for field in fields), strict=False
        ):
            if form != "8-K" or "2.02" not in re.split(r"[,;\s]+", items or "") or not accepted:
                continue
            filing = filing_record(cik, accession, period or filed, filed, accepted, form, primary)
            if filing and start <= filing.available < cutoff:
                yield filing


def _excerpt(content):
    """Keep opening highlights and later outlook passages with nearby context."""
    document = html.fromstring(content.encode("utf-8") if isinstance(content, str) else content)
    for element in document.xpath("//script|//style|//*[name()='ix:header' or name()='ix:hidden']"):
        element.drop_tree()
    lines = []
    for line in document.xpath(
        "//tr[not(.//tr)] | //p[not(ancestor::tr)] | "
        "//div[not(ancestor::tr) and not(descendant::div or descendant::p or descendant::table)]"
    ):
        cells = line.xpath("./th|./td") or [line]
        text = " | ".join(" ".join(cell.text_content().split()) for cell in cells)
        if text.strip(" |"):
            lines.append(text)
    if not lines:
        return " ".join(document.text_content().split())[:12000]

    opening = "\n".join(lines)[:5200]
    passages = set()
    for index, line in enumerate(lines):
        if _OUTLOOK.search(line):
            passages.update(range(max(index - 2, 0), min(index + 6, len(lines))))
    outlook = "\n".join(lines[index] for index in sorted(passages))
    return opening + ("\n\nOutlook excerpts:\n" + outlook[:6800] if outlook else "")


@lru_cache(maxsize=128)
def _earnings_exhibits(cik, company, filing):
    set_identity(_user_agent())
    report = Filing(int(cik), company, filing.form, filing.filed.isoformat(), filing.accession)
    documents = []
    for exhibit in report.sgml().attachments:
        if not re.fullmatch(r"EX-99(?:\.\d+)?", exhibit.document_type or "", re.I):
            continue
        if not (exhibit.document or "").lower().endswith((".htm", ".html", ".txt")):
            continue
        content = exhibit.content
        if content:
            try:
                excerpt = _excerpt(content)
            except (etree.ParserError, etree.XMLSyntaxError):
                continue
            if excerpt.strip():
                url = filing.url.rsplit("/", 1)[0] + "/" + exhibit.document
                documents.append(f"Exhibit: {url}\n{excerpt}")
        if len(documents) == 2:
            break
    return documents


def get_sec_earnings(ticker: str, as_of_date: str) -> str:
    """Fetch the latest Item 2.02 release in the previous 120 days, as filed."""
    cutoff = overview_cutoff(as_of_date) + timedelta(days=1)
    try:
        cik = cik_for(ticker)
        if not cik:
            return ""
        start = cutoff - timedelta(days=120)
        for issuer, issuer_cutoff in issuer_history(ticker, int(cik), cutoff):
            if issuer_cutoff <= start:
                break
            name = f"CIK{issuer:010d}.json"
            submissions = _cached_json(_SUBMISSIONS + name, "submissions_" + name)
            filing = max(
                _release_candidates(issuer, submissions, start, issuer_cutoff),
                key=lambda record: (record.accepted, record.accession),
                default=None,
            )
            if filing is None:
                continue
            heading = (
                f"SEC Form 8-K Item 2.02, accepted {filing.accepted.isoformat()}\n"
                f"SEC public filing date (America/New_York): {filing.available}\nFiling: {filing.url}"
            )
            exhibits = _earnings_exhibits(issuer, submissions.get("name", ticker), filing)
            if exhibits:
                return "\n\n".join((heading, *exhibits))
            return f"{heading}\nNo readable earnings exhibit was retrieved. Results and guidance are unverified."
        return ""
    except (VendorUnavailableError, EdgarError, HTTPError, OSError) as exc:
        logger.warning("SEC earnings release unavailable for %s (%s)", ticker, type(exc).__name__)
        return "SEC earnings release retrieval failed. Results and guidance are unverified by this source."
