"""Conservative SEC point-in-time fact selection for fundamentals experiments.

Companyfacts is entity-wide and does not expose dimensional contexts. A selected
fact is not evidence that a particular share class or price basis is compatible.
"""
from __future__ import annotations

from datetime import date, datetime
from zoneinfo import ZoneInfo

from tradingagents.dataflows.vendors import sec_edgar

SUBMISSIONS_URL = 'https://data.sec.gov/submissions/'


def submissions_by_accession(cik: str) -> dict:
    """Index current and archived filing metadata, preserving acceptance time."""
    name = f'CIK{cik}.json'
    root = sec_edgar._cached_json(SUBMISSIONS_URL + name, 'submissions_' + name)
    filings = root['filings']
    blocks = [filings['recent']]
    for item in filings.get('files', []):
        name = item['name']
        if not name.startswith(f'CIK{cik}-submissions-') or not name.endswith('.json') or '/' in name or '\\' in name:
            raise ValueError('invalid SEC submissions filename')
        blocks.append(sec_edgar._cached_json(SUBMISSIONS_URL + name, 'submissions_' + name))
    result = {}
    for block in blocks:
        for i, accession in enumerate(block.get('accessionNumber', [])):
            def field(key):
                values = block.get(key, [])
                return values[i] if i < len(values) else None
            result[accession] = {'accepted_at': field('acceptanceDateTime'),
                                 'filed_date': field('filingDate'), 'form': field('form')}
    return result


def _available(meta: dict, as_of: date) -> bool:
    # Daily decisions use only filings accepted before the decision date. This
    # is conservative for both pre-market and after-hours announcements.
    accepted = meta.get('accepted_at')
    if accepted:
        try:
            dt = datetime.fromisoformat(accepted.replace('Z', '+00:00'))
            if dt.tzinfo:
                dt = dt.astimezone(ZoneInfo('America/New_York'))
            return dt.date() < as_of
        except (ValueError, TypeError):
            return False
    try:
        return date.fromisoformat(meta['filed_date']) < as_of
    except (ValueError, TypeError, KeyError):
        return False


def select_facts(companyfacts: dict, submissions: dict, namespace: str, tag: str,
                 unit: str, as_of: str, ticker: str, cik: str) -> list[dict]:
    """Return most recent eligible filing for each exact start/end context.

    Conflicting values in the same accession/context are excluded rather than
    silently selected. Companyfacts does not retain segment dimensions.
    """
    cutoff = date.fromisoformat(as_of)
    items = companyfacts.get('facts', {}).get(namespace, {}).get(tag, {}).get('units', {}).get(unit, [])
    grouped = {}
    for f in items:
        accession = f.get('accn')
        meta = submissions.get(accession)
        if not meta or not _available(meta, cutoff) or not f.get('end'):
            continue
        try:
            if date.fromisoformat(f['end']) > cutoff:
                continue
        except ValueError:
            continue
        key = (f.get('start'), f['end'])
        grouped.setdefault(key, []).append((f, meta))
    result = []
    for (start, end), candidates in grouped.items():
        def order(pair):
            f, m = pair
            return (m.get('accepted_at') or m.get('filed_date') or '', f.get('accn') or '')
        latest = max(candidates, key=order)
        accession = latest[0]['accn']
        same = [f for f, _ in candidates if f.get('accn') == accession]
        if len({str(f.get('val')) for f in same}) != 1:
            continue
        f, meta = latest
        result.append({'ticker': ticker, 'cik': cik, 'namespace': namespace, 'tag': tag,
                       'value': f.get('val'), 'unit': unit, 'period_start': start,
                       'period_end': end, 'filed_date': meta.get('filed_date'),
                       'accepted_at': meta.get('accepted_at'), 'accession_number': accession,
                       'form': meta.get('form'), 'fiscal_year': f.get('fy'),
                       'fiscal_period': f.get('fp'), 'source': 'SEC_EDGAR',
                       'availability_policy': 'next calendar date, conservatively'})
    return sorted(result, key=lambda f: (f['period_end'], f['period_start'] or ''))
