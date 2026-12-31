"""Offline tests using the StockTwits downloader's saved page format."""

import io
import json
import os
from datetime import UTC, datetime
from unittest.mock import Mock

import pytest

from tradingagents.agents.analysts.sentiment_analyst import _build_system_message
from tradingagents.dataflows.config import run_config
from tradingagents.dataflows.vendors import stocktwits
from tradingagents.default_config import build_default_config

pytestmark = pytest.mark.unit


def _post(ident, stamp, body, sentiment=None, **extra):
    return {
        "id": ident,
        "created_at": stamp,
        "body": body,
        "user": {"username": "sample", "followers": 1000},
        "entities": {"sentiment": {"basic": sentiment} if sentiment else None},
        **extra,
    }


def _page(
    root,
    posts,
    *,
    symbol="AAPL",
    page=1,
    request=None,
    following=None,
    collected="2026-05-10T12:00:00Z",
):
    directory = root / symbol
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"page_{page:05d}.json"
    path.write_text(
        json.dumps(
            {
                "ticker": symbol,
                "page": page,
                "request_cursor": request,
                "collected_at": collected,
                "response": {
                    "symbol": {"symbol": symbol},
                    "cursor": {
                        "since": posts[0]["id"] if posts else None,
                        "more": following is not None,
                        "max": following,
                    },
                    "messages": posts,
                    "response": {"status": 200},
                },
            }
        ),
        encoding="utf-8",
    )
    return path


def _response(posts):
    return io.BytesIO(json.dumps({"messages": posts}).encode())


@pytest.fixture
def sources(tmp_path, monkeypatch):
    root = tmp_path / "stocktwits_data"
    live = Mock(side_effect=AssertionError("unexpected StockTwits API call"))
    monkeypatch.setattr(stocktwits, "urlopen", live)
    monkeypatch.setattr(stocktwits, "_utc_now", lambda: datetime(2026, 5, 10, 16, tzinfo=UTC))
    with run_config({"stocktwits_archive_dir": str(root)}):
        yield root, live


def test_historical_pages_use_publication_time_and_earliest_copy(sources):
    root, live = sources
    _page(
        root,
        [
            _post(9, "2026-05-09T04:00:00Z", "after cutoff", "Bullish"),
            _post(8, "2026-05-09T03:59:59Z", "later edit", "Bullish"),
        ],
        following=8,
    )
    _page(
        root,
        [
            _post(
                "8",
                "2026-05-09T03:59:59Z",
                "Buy &amp; hold",
                "Bearish",
                likes=1234,
                reshared_message=_post(100, "2026-05-08T10:00:00Z", "nested reshare"),
            ),
            _post(7, "2026-05-09T01:00:00+02:00", "same text"),
            _post(6, "2026-05-08T04:00:00Z", "same text"),
            _post(5, "2026-05-08T03:59:59Z", "before start"),
        ],
        page=2,
        request="8",
        collected="2026-05-10T11:00:00Z",
    )
    screen = Mock(return_value=([True] * 3, "Screened by Jev: example"))

    block = stocktwits.fetch_stocktwits_messages(
        " aapl ", start_date="2026-05-08", end_date="2026-05-08", screen=screen
    )

    live.assert_not_called()
    screen.assert_called_once_with(["Buy & hold", "same text", "same text"])
    assert block.startswith("Screened by Jev: example\n\nSource: Local StockTwits archive")
    assert "Coverage: Complete for the observed stream" in block
    assert (
        "Bullish: 0 (0%) · Bearish: 1 (33%) · Unlabeled: 2 · Total: 3 most-recent messages" in block
    )
    assert "[2026-05-08T23:59:59-04:00 · @sample · Bearish] Buy & hold" in block
    assert all(text not in block for text in ("later edit", "nested reshare", "1234", "1000"))
    prompt = _build_system_message(
        ticker="AAPL",
        start_date="2026-05-08",
        end_date="2026-05-08",
        stocktwits_block=block,
        news_block="headlines",
    )
    assert f"<start_of_stocktwits>\n{block}\n<end_of_stocktwits>" in prompt


def test_historical_reconstructs_one_page_before_screening_and_display_limit(sources):
    root, live = sources
    posts = [
        _post(ident, "2026-05-08T23:59:59Z", f"post {ident}")
        for ident in range(34, 0, -1)
    ]
    _page(root, [_post(35, "2026-05-09T04:00:00Z", "after cutoff"), *posts[:29]], following=6)
    _page(
        root,
        [*posts[29:], _post(0, "2026-05-08T03:59:59Z", "before start")],
        page=2,
        request=6,
    )
    expected = [f"post {ident}" for ident in sorted(range(5, 35), key=str)]
    screen = Mock(return_value=([False] * 29 + [True], "Screened by Jev: 1 of 30 posts"))
    block = stocktwits.fetch_stocktwits_messages(
        "AAPL", limit=1, start_date="2026-05-08", end_date="2026-05-08", screen=screen
    )

    screen.assert_called_once_with(expected)
    live.assert_not_called()
    assert "Coverage: Complete for the observed stream" in block
    assert "Total: 1 most-recent messages" in block
    assert block.endswith(f"] {expected[-1]}")


def test_historical_missing_and_outside_archive_are_offline(sources):
    root, live = sources
    args = {"start_date": "2025-01-01", "end_date": "2025-01-02"}
    fetch = stocktwits.fetch_stocktwits_messages
    assert "historical archive directory missing" in fetch("AAPL", **args)
    root.mkdir()
    assert "historical archive missing for $AAPL" in fetch("AAPL", **args)
    _page(
        root, [_post(2, "2026-05-08T10:00:00Z", "newer")], collected="2026-05-08T12:00:00Z"
    )
    out = fetch("AAPL", **args)
    assert "unavailable" in out and "Coverage: Unknown" in out and "outside archive coverage" in out
    assert "outside archive coverage" in fetch(
        "AAPL", start_date="2026-05-09", end_date="2026-05-09"
    )
    live.assert_not_called()


def test_archive_coverage_requires_cursor_links_and_allows_covered_silence(sources):
    root, live = sources
    _page(root, [_post(2, "2026-05-09T12:00:00Z", "newer")], following=2)
    _page(root, [_post(1, "2026-05-07T12:00:00Z", "older")], page=2, request=999)
    args = {"start_date": "2026-05-08", "end_date": "2026-05-08"}
    fetch = stocktwits.fetch_stocktwits_messages
    assert "coverage gap" in fetch("AAPL", **args)
    newer_and_gap = fetch("AAPL", start_date="2026-05-08", end_date="2026-05-09")
    assert "Coverage: Partial" in newer_and_gap and "newer" in newer_and_gap
    _page(root, [_post(1, "2026-05-07T12:00:00Z", "older")], symbol="AMD", page=2, request=2)
    _page(root, [_post(2, "2026-05-09T12:00:00Z", "newer")], symbol="AMD", following=2)
    out = fetch("AMD", **args)
    assert "<no StockTwits messages" in out and "Coverage: Complete" in out
    live.assert_not_called()


def test_empty_head_does_not_prove_long_term_silence(sources):
    root, live = sources
    _page(root, [])
    out = stocktwits.fetch_stocktwits_messages(
        "AAPL", start_date="2026-05-01", end_date="2026-05-02"
    )
    assert "Coverage: Unknown" in out and "unavailable" in out
    live.assert_not_called()


def test_mixed_deduplicates_sorts_and_screens_before_limiting(sources):
    root, live = sources
    unlabeled = _post(2, "2026-05-09T14:00:00Z", "archive earlier")
    del unlabeled["entities"]
    _page(
        root,
        [_post(4, "2026-05-10T10:00:00Z", "original", "Bearish"), unlabeled],
        collected="2026-05-10T11:00:00Z",
    )
    live.side_effect = None
    live.return_value = _response(
        [
            _post(7, "2026-05-10T15:00:00Z", "off topic", "Bullish"),
            _post(6, "2026-05-10T10:00:00Z", "simultaneous"),
            _post("4", "2026-05-10T10:00:00Z", "duplicate version", "Bullish"),
            _post(8, "2026-05-11T04:00:00Z", "after window"),
            _post(1, "2026-05-09T03:59:59Z", "before window"),
        ]
    )
    screen = Mock(return_value=([False, True, True, True], "Screened by Jev: 3 of 4 posts"))
    block = stocktwits.fetch_stocktwits_messages(
        "AAPL", limit=2, start_date="2026-05-09", end_date="2026-05-10", screen=screen
    )
    live.assert_called_once()
    screen.assert_called_once_with(["off topic", "original", "simultaneous", "archive earlier"])
    assert block.startswith("Screened by Jev: 3 of 4 posts")
    assert "Source: Local StockTwits archive + live API" in block
    assert "Coverage: Complete for the observed stream" in block
    assert "2 archive, 3 live, 4 combined" in block
    assert (
        "Bullish: 0 (0%) · Bearish: 1 (50%) · Unlabeled: 1 · Total: 2 most-recent messages" in block
    )
    assert block.index("] original") < block.index("] simultaneous")
    assert "] archive earlier" not in block


@pytest.mark.parametrize("failure", ["timeout", "invalid JSON", "invalid shape"])
def test_mixed_live_failure_preserves_archive(sources, failure):
    root, live = sources
    _page(
        root, [_post(3, "2026-05-08T10:00:00Z", "older"), _post(5, "2026-05-09T15:00:00Z", "saved")]
    )
    if failure == "timeout":
        live.side_effect = TimeoutError()
        reason = "live API unavailable"
    else:
        live.side_effect = None
        live.return_value = io.BytesIO(b"{" if failure == "invalid JSON" else b'{"messages": {}}')
        reason = "malformed live API response"
    out = stocktwits.fetch_stocktwits_messages(
        "AAPL", start_date="2026-05-09", end_date="2026-05-10"
    )
    assert f"Coverage: Partial ({reason}" in out and "] saved" in out
    live.assert_called_once()


def test_mixed_does_not_claim_coverage_between_disjoint_sources(sources):
    root, live = sources
    _page(root, [_post(2, "2026-05-07T18:00:00Z", "saved")], collected="2026-05-08T03:00:00Z")
    live.side_effect = None
    live.return_value = _response([_post(3, "2026-05-10T12:00:00Z", "live")])

    block = stocktwits.fetch_stocktwits_messages(
        "AAPL", start_date="2026-05-07", end_date="2026-05-10"
    )

    assert "Source: Local StockTwits archive + live API" in block
    assert "Coverage: Partial" in block
    assert "] saved" in block and "] live" in block
    live.assert_called_once()


def test_bad_pages_and_timestamps_preserve_valid_data(sources, caplog):
    root, live = sources
    p = _page(root, [])
    p.write_text("{", encoding="utf-8")
    fetch = stocktwits.fetch_stocktwits_messages
    args = {"start_date": "2026-05-08", "end_date": "2026-05-08"}
    bad = fetch("AAPL", **args)
    revision = p.parent.stat().st_mtime_ns
    assert "unavailable" in bad and "malformed or unreadable" in bad
    _page(
        root,
        [
            _post(2, "2026-05-08T12:00:00Z", "valid"),
            _post(3, "2026-05-08", "no time"),
            _post(4, "invalid", "invalid time"),
            _post(5, None, "no stamp"),
        ],
        page=2,
        request=9,
    )
    if p.parent.stat().st_mtime_ns == revision:
        os.utime(p.parent, ns=(revision, revision + 1_000_000))
    screen = Mock(return_value=([True], "screen note"))
    out = fetch("AAPL", **args, screen=screen)
    screen.assert_called_once_with(["valid"])
    assert "Coverage: Partial (historical archive has malformed or unreadable records)" in out
    assert "Skipping StockTwits archive page" in caplog.text
    live.assert_not_called()


def test_cache_indexes_ticker_and_refreshes_after_atomic_replace(sources):
    root, live = sources
    posts = [_post(2, "2026-05-08T12:00:00Z", "cached")]
    path = _page(root, posts, symbol="BTC.X")
    other = _page(root, [], symbol="AMD")
    other.write_text("{", encoding="utf-8")
    args = {"start_date": "2026-05-08", "end_date": "2026-05-08"}
    fetch = stocktwits.fetch_stocktwits_messages
    hits = stocktwits._read_archive.cache_info().hits
    assert "] cached" in fetch("btc-usd", **args)
    assert "] cached" in fetch("BTC.X", **args)
    assert stocktwits._read_archive.cache_info().hits == hits + 1
    revision = path.parent.stat().st_mtime_ns
    replacement = path.with_suffix(".tmp")
    replacement.write_text(
        path.read_text(encoding="utf-8").replace("cached", "reloaded"), encoding="utf-8"
    )
    replacement.replace(path)
    if path.parent.stat().st_mtime_ns == revision:
        os.utime(path.parent, ns=(revision, revision + 1_000_000))
    assert "] reloaded" in fetch("BTC-USD", **args)
    live.assert_not_called()


@pytest.mark.parametrize("dates", [{}, {"start_date": "2026-05-10", "end_date": "2026-05-10"}])
def test_live_uses_existing_request_without_opening_archive(sources, monkeypatch, dates):
    _, live = sources
    archive = Mock(side_effect=AssertionError("unexpected archive read"))
    monkeypatch.setattr(stocktwits, "_load_archived_stocktwits_messages", archive)
    live.side_effect = None
    live.return_value = _response(
        [
            _post(6, "2026-05-10T12:00:00Z", "latest", "Bullish"),
            _post(5, "2026-05-09T12:00:00Z", "yesterday"),
        ]
    )
    out = stocktwits.fetch_stocktwits_messages("eth-usd", timeout=1.5, **dates)
    req = live.call_args.args[0]
    assert req.full_url == "https://api.stocktwits.com/api/2/streams/symbol/ETH.X.json"
    assert req.get_header("Accept") == "application/json"
    assert req.get_header("User-agent") == stocktwits._UA
    assert live.call_args.kwargs == {"timeout": 1.5}
    assert "Source: StockTwits live API" in out and "Bullish: 1" in out
    assert ("] yesterday" in out) == (not dates)
    archive.assert_not_called()
    live.assert_called_once()


def test_relative_config_path_is_independent_of_cwd(tmp_path, monkeypatch, sources):
    root, live = sources
    _page(root, [_post(1, "2026-05-08T11:00:00Z", "saved")])
    workdir = tmp_path / "elsewhere"
    workdir.mkdir()
    monkeypatch.chdir(workdir)
    monkeypatch.setattr(stocktwits, "_PROJECT_ROOT", tmp_path)
    monkeypatch.setenv("TRADINGAGENTS_STOCKTWITS_ARCHIVE_DIR", root.name)
    with run_config(build_default_config()):
        block = stocktwits.fetch_stocktwits_messages("AAPL", end_date="2026-05-08")
    assert "] saved" in block
    live.assert_not_called()


def test_screen_flag_count_must_match_messages(sources):
    root, _ = sources
    _page(root, [_post(1, "2026-05-08T11:00:00Z", "saved")])
    with pytest.raises(ValueError, match="zip"):
        stocktwits.fetch_stocktwits_messages(
            "AAPL", end_date="2026-05-08", screen=lambda _: ([], "")
        )
