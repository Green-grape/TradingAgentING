import pytest

from tradingagents.dataflows.vendors import sec_earnings


@pytest.mark.unit
@pytest.mark.parametrize(
    ("analysis_date", "expected_accession"),
    [
        ("2026-07-15", "0000731766-26-000121"),
        ("2026-07-16", "0000731766-26-000191"),
        ("2026-07-17", "0000731766-26-000191"),
        ("2026-07-24", "0000731766-26-000191"),
    ],
)
def test_earnings_release_uses_only_previously_accepted_item_202(
    monkeypatch, analysis_date, expected_accession
):
    rows = [
        ("8-K", "2.02,9.01", "2026-04-21", "2026-04-21T10:02:24Z", "0000731766-26-000121"),
        ("8-K", "2.02,9.01", "2026-07-16", "2026-07-16T10:00:59Z", "0000731766-26-000191"),
        ("8-K", "7.01,9.01", "2026-07-20", "2026-07-20T14:00:00Z", "0000731766-26-000195"),
        ("10-Q", "", "2026-08-10", "2026-08-10T20:07:52Z", "0000731766-26-000197"),
    ]
    recent = dict(
        zip(
            ("form", "items", "filingDate", "acceptanceDateTime", "accessionNumber"),
            zip(*rows, strict=True),
            strict=True,
        )
    )
    recent.update(reportDate=recent["filingDate"], primaryDocument=["filing.htm"] * len(rows))
    monkeypatch.setattr(sec_earnings, "cik_for", lambda _: "0000731766")
    monkeypatch.setattr(sec_earnings, "_cached_json", lambda *_: {"filings": {"recent": recent}})
    monkeypatch.setattr(
        sec_earnings,
        "_earnings_exhibits",
        lambda cik, company, filing: [f"Test exhibit for {filing.accession}"],
    )

    evidence = sec_earnings.get_sec_earnings("UNH", analysis_date)
    assert f"Test exhibit for {expected_accession}" in evidence
    assert expected_accession.replace("-", "") in evidence


@pytest.mark.unit
def test_excerpt_retains_guidance_after_opening_and_omits_hidden_values():
    exhibit = (
        "<div><p>Second quarter results</p><p>" + "x" * 5500 + "</p>"
        "<ix:hidden><p>Hidden metadata</p></ix:hidden>"
        "<table><tr><th>Full year guidance</th><th>Low</th><th>High</th></tr>"
        "<tr><td>Adjusted EPS</td><td>$19.50</td><td>$20.00</td></tr></table></div>"
    )
    excerpt = sec_earnings._excerpt(exhibit)
    assert "Second quarter results" in excerpt
    assert "Adjusted EPS | $19.50 | $20.00" in excerpt
    assert "Hidden metadata" not in excerpt


@pytest.mark.unit
@pytest.mark.parametrize(
    ("day", "issuer", "accession"),
    [
        ("2026-06-30", 34088, "0000034088-26-000065"),
        ("2026-07-02", 34088, "0000034088-26-000065"),
        ("2026-07-30", 34088, "0000034088-26-000065"),
        ("2026-07-31", 2115436, "0002115436-26-000006"),
        ("2026-08-01", 2115436, "0002115436-26-000006"),
    ],
)
def test_xom_uses_predecessor_release_until_successor_release_is_available(
    monkeypatch, day, issuer, accession
):
    def submissions(_, name):
        old = "0000034088" in name
        filed = "2026-05-01" if old else "2026-07-31"
        number = "0000034088-26-000065" if old else "0002115436-26-000006"
        recent = {
            "form": ["8-K"], "items": ["2.02,9.01"], "filingDate": [filed],
            "acceptanceDateTime": [f"{filed}T10:00:00Z"], "accessionNumber": [number],
            "reportDate": [filed], "primaryDocument": ["filing.htm"],
        }
        return {"filings": {"recent": recent}}

    monkeypatch.setattr(sec_earnings, "cik_for", lambda _: "0002115436")
    monkeypatch.setattr(sec_earnings, "_cached_json", submissions)
    monkeypatch.setattr(
        sec_earnings, "_earnings_exhibits", lambda cik, company, filing: [f"Exhibit CIK: {cik}"]
    )

    result = sec_earnings.get_sec_earnings("XOM", day)
    assert f"Exhibit CIK: {issuer}" in result
    assert accession.replace("-", "") in result
