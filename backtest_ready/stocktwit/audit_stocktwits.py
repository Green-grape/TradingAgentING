"""Reproduce the offline archive audit from the repository root."""

import argparse
import csv
import json
import os
import platform
import re
import resource
import statistics
import subprocess
import sys
from bisect import bisect_left, bisect_right
from collections import Counter
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch
from zoneinfo import ZoneInfo

from tradingagents.agents import post_screen
from tradingagents.dataflows.config import run_config
from tradingagents.dataflows.vendors import stocktwits as st

DAY = timedelta(days=1)
TICK = timedelta(microseconds=1)
FROZEN_NOW = datetime(2026, 12, 20, 12, tzinfo=UTC)
NY = ZoneInfo("America/New_York")
DAY_END = "2026-12-10"
REPORT_DIR = Path(__file__).with_name("audit")
SCREENS = {"TSLA": "2026-12-09", "MSFT": DAY_END, "AAPL": DAY_END, "ADP": "2026-12-09"}
LABELS = ("Bullish", "Bearish", "unlabeled")
STANCES = ("bullish", "bearish", "neutral", "unclear")
MAX_FILES_IN_EXAMPLE = 10


def date_start(value):
    return datetime.combine(date.fromisoformat(value), time.min, UTC)


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, default=str) + "\n", encoding="utf-8")


def days_between(first, last):
    for offset in range((last - first).days + 1):
        yield first + timedelta(days=offset)


def label(post):
    tag = st._sentiment(post)
    return tag if tag in LABELS[:2] else LABELS[-1]


def mix(values, keys):
    counts = Counter(values)
    total = sum(counts.values())
    return {
        key: {
            "count": counts[key],
            "percent": round(100 * counts[key] / total, 4) if total else None,
        }
        for key in keys
    }


def merged(ranges):
    result = []
    for lower, upper in sorted(ranges):
        if result and lower <= result[-1][1]:
            result[-1] = (result[-1][0], max(result[-1][1], upper))
        else:
            result.append((lower, upper))
    return result


def numeric_id(raw):
    ident = st._message_id(raw)
    return int(ident) if ident.isascii() and ident.isdecimal() else None


class SymbolAudit:
    def __init__(self, symbol):
        self.symbol = symbol
        self.tallies = Counter()
        self.pages = []
        self.post_counts = Counter()
        self.raw_times = []
        self.collection_times = []
        self.posts = {}
        self.anonymous = []
        self.duplicate_changes = Counter()
        self.examples = {}
        self.malformed_files = []
        self.bad_records = Counter()
        self.metadata_findings = Counter()
        self.ranges = []
        self.cursor_breaks = []
        self.previous = None
        self.first_count = None
        self.terminal = None

    def example(self, kind, path, detail):
        examples = self.examples.setdefault(kind, [])
        if len(examples) < MAX_FILES_IN_EXAMPLE:
            examples.append({"file": path.name, "detail": detail})

    def add_post(self, post, collected, path, index):
        stamp = st._created_at(st._fields(post))
        if stamp is None:
            self.bad_records["invalid_record_or_publication"] += 1
            self.example("invalid_record_or_publication", path, index)
            return None
        self.raw_times.append(stamp)
        ident = st._message_id(post.get("id"))
        body = st._body(post)
        self.tallies["raw_with_discussion"] += bool(post.get("discussion"))
        self.tallies["raw_with_prices"] += bool(post.get("prices"))
        self.tallies["raw_with_media"] += bool(st._fields(post.get("entities")).get("media"))
        self.tallies["raw_with_nested_reshare"] += any(
            key in container and isinstance(container[key], dict)
            for key in (
                "reshare",
                "reshared_message",
                "retweeted_status",
                "repost",
                "reposted_message",
                "shared_message",
                "quoted_message",
                "original_message",
            )
            for container in (post, st._fields(post.get("entities")))
        )
        self.tallies["raw_with_naive_publication"] += (
            datetime.fromisoformat(post["created_at"].replace("Z", "+00:00")).tzinfo is None
        )
        invalid_fields = []
        if not ident:
            invalid_fields.append("missing_message_id")
        if not isinstance(post.get("body"), str):
            invalid_fields.append("invalid_body")
        if not isinstance(st._username(post), str) or st._username(post) == "?":
            invalid_fields.append("missing_username")
        if st._sentiment(post) not in (*LABELS[:2], None):
            invalid_fields.append("unexpected_sentiment_label")
        if collected and stamp > collected:
            invalid_fields.append("publication_after_collection")
        self.bad_records.update(invalid_fields)
        for field in invalid_fields:
            self.example(field, path, index)
        normalized = {
            "id": ident,
            "created_at": post["created_at"],
            "body": post.get("body"),
            "user": {"username": st._username(post)},
            "entities": {"sentiment": {"basic": st._sentiment(post)}},
        }
        candidate = (collected or st._LATEST, stamp, normalized)
        if not ident:
            self.anonymous.append(candidate)
            return stamp
        previous = self.posts.get(ident)
        if previous is not None:
            self.tallies["duplicates"] += 1
            for field, a, b in (
                ("publication", stamp, previous[1]),
                ("body", body, st._body(previous[2])),
                ("username", st._username(post), st._username(previous[2])),
                ("label", label(post), label(previous[2])),
            ):
                self.duplicate_changes[field] += a != b
        if previous is None or candidate[0] < previous[0]:
            self.posts[ident] = candidate
        return stamp

    def read(self, path):
        match = re.fullmatch(r"page_(\d+)\.json", path.name)
        number = int(match[1]) if match else None
        if number is not None:
            self.pages.append(number)
        self.tallies["json_files"] += 1
        self.tallies["json_bytes"] += path.stat().st_size
        try:
            record = st._fields(json.loads(path.read_bytes()))
            response = st._fields(record.get("response"))
            posts = response.get("messages")
            collected = st._timestamp(record.get("collected_at"))
            if collected is not None:
                self.collection_times.append(collected)
            if isinstance(posts, list):
                self.tallies["raw_messages"] += len(posts)
                self.post_counts[len(posts)] += 1
            if (
                not isinstance(posts, list)
                or record.get("ticker") != self.symbol
                or st._fields(response.get("response")).get("status", 200) != 200
            ):
                raise ValueError("Invalid response, status, message list or wrapper ticker")
        except (OSError, ValueError, RecursionError) as exc:
            self.malformed_files.append({"file": path.name, "reason": str(exc)})
            self.previous = None
            return
        dated = [
            stamp
            for index, post in enumerate(posts)
            if (stamp := self.add_post(post, collected, path, index)) is not None
        ]
        cursor = st._fields(response.get("cursor"))
        more = cursor.get("more")
        request = st._message_id(record.get("request_cursor"))
        following = st._message_id(cursor.get("max")) if more is True else ""
        self.terminal = {"file": path.name, "more": more, "messages": len(posts)}
        if number == 1:
            self.first_count = len(posts)
        errors = []
        if (
            type(record.get("page")) is not int
            or number is None
            or number < 1
            or number != record["page"]
        ):
            errors.append("invalid_page_number")
        if collected is None:
            errors.append("invalid_collected_at")
        if (
            "request_cursor" not in record
            or (number == 1) != (record["request_cursor"] is None)
            or (number != 1 and not request)
        ):
            errors.append("invalid_request_cursor")
        if type(more) is not bool or (
            more and (not dated or not following or following == request)
        ):
            errors.append("invalid_response_cursor")
        if len(dated) != len(posts) or (dated and collected and max(dated) > collected):
            errors.append("invalid_publication_span")
        self.metadata_findings.update(errors)
        for kind in errors:
            self.example(kind, path, {"page": number, "request_cursor": request, "max": following})
        if errors:
            self.previous = None
            return

        # Cursor linkage provides evidence about the returned stream. Elapsed
        # time between messages never breaks coverage by itself.
        previous = self.previous
        linked = bool(
            previous and previous["page"] + 1 == number and request and previous["next"] == request
        )
        if (previous and not linked) or (not previous and number != 1):
            self.cursor_breaks.append(
                {
                    "page": number,
                    "previous_valid_page": previous["page"] if previous else None,
                    "previous_next_cursor": previous["next"] if previous else None,
                    "request_cursor": request,
                }
            )
        if dated:
            lower, upper = min(dated), (collected if number == 1 else max(dated))
            keys = [numeric_id(st._fields(post).get("id")) for post in posts]
            page_min = numeric_id(cursor.get("max"))
            request_id = numeric_id(record.get("request_cursor"))
            if any(a < b for a, b in zip(dated, dated[1:], strict=False)):
                self.metadata_findings["within_page_publication_order_inversion"] += 1
                self.example("within_page_publication_order_inversion", path, number)
            if linked and previous["oldest"] and max(dated) > previous["oldest"]:
                self.metadata_findings["overlapping_or_reversed_page_publication_times"] += 1
                self.example("overlapping_or_reversed_page_publication_times", path, number)
            if all(key is not None for key in keys):
                for issue, seen in (
                    ("page_message_id_order_inversion", keys != sorted(keys, reverse=True)),
                    ("cursor_max_differs_from_last_id", page_min != keys[-1]),
                    (
                        "message_id_above_request_cursor",
                        request_id is not None and keys[0] > request_id,
                    ),
                ):
                    if seen:
                        self.metadata_findings[issue] += 1
                        self.example(issue, path, number)
            if linked and self.ranges:
                a, b = self.ranges.pop()
                lower, upper = min(a, lower), max(b, upper)
            self.ranges.append((lower, upper))
        elif number == 1:
            self.ranges.append((collected, collected))
        self.previous = {"page": number, "next": following, "oldest": min(dated, default=None)}

    def summarize(self):
        rows = sorted([*self.posts.values(), *self.anonymous], key=lambda row: row[1])
        publication_start, publication_end = (
            min(self.raw_times, default=None),
            max(self.raw_times, default=None),
        )
        coverage = merged(self.ranges)
        holes = [(left[1], right[0]) for left, right in zip(coverage, coverage[1:], strict=False)]
        daily = Counter(stamp.date() for _, stamp, _ in rows)
        first_day = min((low.date() for low, _ in coverage), default=min(daily, default=None))
        last_day = max((high.date() for _, high in coverage), default=max(daily, default=None))
        daily_rows = []
        if first_day:
            for day in days_between(
                min(first_day, min(daily, default=first_day)),
                max(last_day, max(daily, default=last_day)),
            ):
                start, end = (
                    datetime.combine(day, time.min, UTC),
                    datetime.combine(day, time.max, UTC),
                )
                complete = st._covers_window(coverage, start, end)
                overlap = any(lo <= end and hi >= start for lo, hi in coverage)
                status = (
                    "complete_observed"
                    if complete
                    else ("partial" if overlap or daily[day] else "unknown")
                )
                daily_rows.append(
                    {
                        "symbol": self.symbol,
                        "date_utc": day,
                        "messages": daily[day],
                        "coverage": status,
                    }
                )

        amounts = [row["messages"] for row in daily_rows if row["coverage"] == "complete_observed"]
        active_amounts = [row["messages"] for row in daily_rows if row["messages"]]
        missing = sorted(set(range(1, max(self.pages, default=0) + 1)) - set(self.pages))
        before = coverage[0][0] if coverage else None
        after = coverage[-1][1] if coverage else None
        raw = self.tallies["raw_messages"]
        return (
            {
                "symbol": self.symbol,
                "json_pages": self.tallies["json_files"],
                "json_bytes": self.tallies["json_bytes"],
                "raw_messages": raw,
                "unique_messages": len(rows),
                "identifiable_unique_messages": len(self.posts),
                "unidentifiable_messages_retained_separately": len(self.anonymous),
                "duplicates": self.tallies["duplicates"],
                "duplicate_rate_percent": (
                    round(100 * self.tallies["duplicates"] / raw, 6) if raw else None
                ),
                "duplicate_changes_from_earliest_seen_copy": self.duplicate_changes,
                "publication_min_utc": publication_start,
                "publication_max_utc": publication_end,
                "collection_min_utc": min(self.collection_times, default=None),
                "collection_max_utc": max(self.collection_times, default=None),
                "head_response_size": self.first_count,
                "all_response_sizes": dict(sorted(self.post_counts.items())),
                "terminal_saved_response": self.terminal,
                "missing_page_numbers": missing,
                "cursor_discontinuities": self.cursor_breaks,
                "malformed_files": self.malformed_files,
                "malformed_record_fields": self.bad_records,
                "page_metadata_findings": self.metadata_findings,
                "diagnostic_examples_by_type": self.examples,
                "extra_record_fields": {
                    key: value for key, value in self.tallies.items() if key.startswith("raw_with_")
                },
                "stem_files_with_duplicate_page_number": sorted(
                    n for n, count in Counter(self.pages).items() if count > 1
                ),
                "observed_utc_intervals": coverage,
                "uncovered_between_observed_intervals_utc_exclusive": holes,
                "uncertain_before_utc": before,
                "uncertain_after_utc": after,
                "fully_observed_utc_day_count": len(amounts),
                "fully_observed_utc_days_with_zero_posts": amounts.count(0),
                "daily_stats_complete_observed_utc_days": daily_stats(amounts),
                "daily_stats_active_utc_days_including_partial_days": daily_stats(active_amounts),
                "user_labels": mix((label(post) for _, _, post in rows), LABELS),
            },
            daily_rows,
            rows,
        )


def daily_stats(values):
    if not values:
        return None
    return {
        "days": len(values),
        "mean": round(statistics.mean(values), 4),
        "median": statistics.median(values),
        "p95_linear": percentile(values, 0.95),
        "max": max(values),
    }


def percentile(values, fraction):
    sorted_values = sorted(values)
    index = (len(sorted_values) - 1) * fraction
    lower = int(index)
    upper = min(lower + 1, len(values) - 1)
    return round(
        sorted_values[lower] + (index - lower) * (sorted_values[upper] - sorted_values[lower]), 4
    )


def intersect(left, right):
    return merged(
        [(max(a, c), min(b, d)) for a, b in left for c, d in right if max(a, c) <= min(b, d)]
    )


def cover_all(root, out):
    summaries, daily, comparisons, leakage = [], [], [], []
    selected_lengths = {1, 3, 7}
    raw_window_counts = {}
    for directory in sorted(path for path in root.iterdir() if path.is_dir()):
        scanned = SymbolAudit(directory.name)
        unexpected = []
        for path in sorted(directory.rglob("*")):
            if path.is_file():
                if (
                    path.suffix == ".json"
                    and path.parent == directory
                    and path.match("page_*.json")
                ):
                    scanned.read(path)
                else:
                    unexpected.append(str(path.relative_to(directory)))
        summary, day_rows, rows = scanned.summarize()
        summary["other_files"] = unexpected
        summaries.append(summary)
        daily.extend(day_rows)
        comparisons.extend(
            compare_at_cutoffs(directory.name, summary["observed_utc_intervals"], rows)
        )
        leakage.append(check_temporal(directory.name, summary["observed_utc_intervals"], rows))
        if directory.name in SCREENS:
            cutoff = date_start(SCREENS[directory.name]) + DAY
            raw_window_counts[directory.name] = {
                n: sum(cutoff - DAY * n <= stamp < cutoff for stamp in scanned.raw_times)
                for n in selected_lengths
            }
        print(
            f"{directory.name}: {summary['json_pages']} pages, {summary['unique_messages']} indexed posts",
            flush=True,
        )

    def common(excluded):
        data = [item for item in summaries if item["symbol"] not in excluded]
        with_posts = [item for item in data if item["publication_min_utc"] is not None]
        lower = max(item["publication_min_utc"] for item in with_posts)
        upper = min(item["publication_max_utc"] for item in with_posts)
        coverage = [(st._EARLIEST, st._LATEST)]
        for item in data:
            coverage = intersect(coverage, item["observed_utc_intervals"])
        return {
            "symbols": len(data),
            "with_publications": len(with_posts),
            "latest_first_publication_among_symbols_with_posts": {
                "utc": lower,
                "symbols": [
                    item["symbol"] for item in with_posts if item["publication_min_utc"] == lower
                ],
            },
            "earliest_last_publication_among_symbols_with_posts": {
                "utc": upper,
                "symbols": [
                    item["symbol"] for item in with_posts if item["publication_max_utc"] == upper
                ],
            },
            "common_publication_interval_utc": (lower, upper)
            if len(with_posts) == len(data) and lower <= upper
            else None,
            "common_observed_intervals_utc": coverage,
        }

    result = {
        "snapshot": str(root),
        "definition": "Continuity is evidence of the returned symbol stream via linked pages, never a claim of full platform or original content visibility.",
        "common_all": common(set()),
        "common_excluding_scco": common({"SCCO"}),
        "common_excluding_scco_nvda": common({"SCCO", "NVDA"}),
        "representative_raw_window_counts": raw_window_counts,
        "symbols": summaries,
    }
    dump(out / "coverage.json", result)
    dump(out / "distribution.json", comparisons)
    dump(out / "temporal.json", leakage)
    with (out / "daily_counts.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["symbol", "date_utc", "messages", "coverage"])
        writer.writeheader()
        writer.writerows(daily)
    return raw_window_counts


def mock_answers(ticker, body):
    """Deterministic workload fixture. Output has no financial or model validity."""
    body = body.casefold()
    relevant = re.search(rf"(?<![\w.])\$?{re.escape(ticker.casefold())}(?![\w.])", body)
    bull = bool(re.search(r"\b(buy|bull|bullish|long|calls|moon|rally|upside)\b", body))
    bear = bool(re.search(r"\b(sell|bear|bearish|short|puts|crash|downside)\b", body))
    choice = "bullish" if bull and not bear else ("bearish" if bear and not bull else "neutral")
    return {
        "about": {"type": "noul", "noul": 0.9 if relevant else 0.1},
        "stance": {"type": "choice", "choice": choice, "confidence": 0.1 if bull and bear else 0.9},
    }


def seconds_between(start, end):
    return round((end - start).total_seconds(), 3)


def distribution_metrics(ticker, posts, cutoff, coverage):
    dispositions = [
        (post, answer)
        for post in posts
        if (answer := mock_answers(ticker, st._body(post)))["about"]["noul"]
        >= post_screen._OFF_TOPIC_BELOW
    ]
    relevant = [post for post, _ in dispositions]
    displayed = relevant[:30]
    return {
        "coverage": coverage,
        "screened": len(posts),
        "screened_unique_usernames": len({st._username(post) for post in posts}),
        "screened_oldest_to_cutoff_seconds": seconds_between(st._created_at(posts[-1]), cutoff)
        if posts
        else None,
        "screened_user_labels": mix((label(post) for post in posts), LABELS),
        "mock_relevant": len(relevant),
        "mock_relevant_percent": round(100 * len(relevant) / len(posts), 4) if posts else None,
        "mock_stances_of_relevant": mix(
            (post_screen._stance(answer["stance"]) for _, answer in dispositions), STANCES
        ),
        "mock_displayed": len(displayed),
        "mock_displayed_unique_usernames": len({st._username(post) for post in displayed}),
        "mock_displayed_user_labels": mix((label(post) for post in displayed), LABELS),
    }, displayed


def coverage_status(ranges, start, end, size):
    if st._covers_window(ranges, start, end):
        return "complete_observed"
    if size or any(lo <= end and hi >= start for lo, hi in ranges):
        return "partial"
    return "unknown_unavailable"


def compare_at_cutoffs(ticker, ranges, rows):
    if not ranges:
        return []
    lo, hi = ranges[-1]
    positions = dict.fromkeys(hi - min(hi - lo, DAY * 7) * part for part in (0, 0.25, 0.75))
    # Select the one-page response in reverse time/ID order. The collector
    # subsequently formats the selected posts in reverse time, with ID ties
    # ascending.
    rows = sorted(rows, key=lambda row: (row[1], numeric_id(row[2]["id"]) or 0))
    times = [stamp for _, stamp, _ in rows]
    comparisons = []
    for cutoff in positions:
        # Match the analyst's UTC start date. Use the same timestamp for both
        # branches, so their difference measures retrieval and not look-ahead.
        start = datetime.combine(cutoff.date() - 7 * DAY, time.min, UTC)
        right = bisect_right(times, cutoff)
        full = [post for _, _, post in rows[bisect_left(times, start) : right]]
        full.sort(key=display_order)
        latest = [post for _, _, post in rows[max(0, right - 30) : right]]
        latest.sort(key=display_order)
        live = [post for post in latest if st._created_at(post) >= start]
        full_status = coverage_status(ranges, start, cutoff, len(full))
        live_ranges = [(st._created_at(latest[-1]), cutoff)] if latest else []
        live_status = coverage_status(live_ranges, start, cutoff, len(live))
        a, a_display = distribution_metrics(ticker, full, cutoff, full_status)
        b, b_display = distribution_metrics(ticker, live, cutoff, live_status)
        comparisons.append(
            {
                "symbol": ticker,
                "cutoff_utc": cutoff,
                "window_start_utc": start,
                "simulated_live_response_limit": 30,
                "simulated_live_response_size": len(latest),
                "simulated_live_response_oldest_to_cutoff_seconds": (
                    seconds_between(st._created_at(latest[-1]), cutoff) if latest else None
                ),
                "archive_complete_over_simulated_live_page_span": bool(
                    live_ranges and st._covers_window(ranges, live_ranges[0][0], cutoff)
                ),
                "A_full_archive": a,
                "B_live_equivalent": b,
                "mock_display_shared_message_ids": len(
                    {post["id"] for post in a_display} & {post["id"] for post in b_display} - {""}
                ),
            }
        )
    return comparisons


def display_order(post):
    return -st._created_at(post).timestamp(), st._message_id(post["id"])


def check_temporal(ticker, ranges, rows):
    results = []
    for iso, close_hour in (
        ("2026-07-17", 16),
        ("2026-11-27", 13),
        ("2026-12-09", 16),
        ("2026-12-10", 16),
    ):
        midnight = date_start(iso)
        start = midnight - 7 * DAY
        end = midnight + DAY - TICK
        close = datetime.combine(date.fromisoformat(iso), time(close_hour), NY).astimezone(UTC)
        open_ = datetime.combine(date.fromisoformat(iso), time(9, 30), NY).astimezone(UTC)
        window = [
            (collected, stamp, post) for collected, stamp, post in rows if start <= stamp <= end
        ]
        newest = sorted(window, key=lambda row: display_order(row[2]))[:30]
        results.append(
            {
                "analysis_date": iso,
                "assumed_session_open_utc": open_,
                "assumed_session_close_utc": close,
                "coverage": coverage_status(ranges, start, end, len(window)),
                "full_window_posts": len(window),
                "published_after_assumed_open": sum(stamp > open_ for _, stamp, _ in window),
                "published_after_assumed_close": sum(stamp > close for _, stamp, _ in window),
                "unscreened_displayed": len(newest),
                "unscreened_displayed_after_assumed_close": sum(
                    stamp > close for _, stamp, _ in newest
                ),
                "earliest_copy_collected_after_assumed_close": sum(
                    collected > close for collected, _, _ in window
                ),
                "earliest_copy_collected_after_utc_end_of_day": sum(
                    collected > end for collected, _, _ in window
                ),
            }
        )
    return {"symbol": ticker, "assumed_session_cases": results}


def no_network(*args, **kwargs):
    raise AssertionError("Unexpected network call during the offline audit")


def run_probes():
    from tradingagents.agents.analysts import sentiment_analyst as analyst
    from tradingagents.graph.propagation import Propagator

    def post(ident, stamp, body):
        return {
            "id": ident,
            "created_at": stamp,
            "body": body,
            "user": {"username": "fixture"},
            "entities": {"sentiment": {"basic": "Bullish"}},
            "reshared_message": {"created_at": "2026-12-21T00:00:00Z", "body": "NESTED_FIXTURE"},
            "likes": {"total": 123456789},
            "prices": [{"price": "987654321"}],
        }

    before_open = post(2, "2026-12-09T14:00:00Z", "$TEST BEFORE_OPEN_FIXTURE")
    after_close = post(3, "2026-12-09T22:00:00Z", "$TEST AFTER_CLOSE_FIXTURE")
    next_day = post(4, "2026-12-10T01:00:00Z", "$TEST NEXT_DAY_FIXTURE")
    old = post(1, "2026-11-25T01:00:00Z", "$TEST OLD_FIXTURE")
    state = Propagator().create_initial_state("TEST", "2026-12-09")
    prompt = []

    def capture(structured_llm, llm, messages, render, description):
        prompt.extend(message.content for message in messages)
        return "mock report"

    with TemporaryDirectory() as tmp, run_config({"stocktwits_archive_dir": tmp}):
        directory = Path(tmp) / "TEST"
        directory.mkdir()
        dump(
            directory / "page_00001.json",
            {
                "ticker": "TEST",
                "page": 1,
                "request_cursor": None,
                "collected_at": "2026-12-10T03:00:00Z",
                "response": {
                    "messages": [next_day, after_close, before_open, old],
                    "cursor": {"more": False},
                },
            },
        )
        with (
            patch.object(analyst, "bind_structured", return_value=None),
            patch.object(analyst, "invoke_structured_or_freetext", new=capture),
            patch.object(analyst, "jev_screen", return_value=None),
            patch.object(analyst.get_news, "func", return_value="offline fixture"),
            patch.object(analyst, "fetch_reddit_posts", return_value="offline fixture"),
        ):
            analyst.create_sentiment_analyst(None)(state)
        historical = re.search(
            r"<start_of_stocktwits>\n(.*?)\n<end_of_stocktwits>", prompt[0], re.S
        )[1]
        assert "AFTER_CLOSE_FIXTURE" in historical and "BEFORE_OPEN_FIXTURE" in historical
        assert not any(
            token in historical
            for token in (
                "NEXT_DAY_FIXTURE",
                "NESTED_FIXTURE",
                "123456789",
                "987654321",
                "2026-12-10T03:00:00Z",
            )
        )

        with (
            patch.object(
                st, "_utc_now", return_value=date_start("2026-12-09") + timedelta(hours=12)
            ),
            patch.object(st, "_fetch_live_stocktwits_messages", return_value=([], "")) as live,
        ):
            same_day = st.fetch_stocktwits_messages(
                "TEST", start_date="2026-12-02", end_date="2026-12-09"
            )
            assert live.call_count == 1
        assert "archive + live API" in same_day and "AFTER_CLOSE_FIXTURE" in same_day

        complete_empty = st.fetch_stocktwits_messages(
            "TEST", start_date="2026-12-08", end_date="2026-12-08"
        )
        unavailable = st.fetch_stocktwits_messages(
            "TEST", start_date="2026-11-01", end_date="2026-11-01"
        )
        partial = st.fetch_stocktwits_messages(
            "TEST", start_date="2026-11-01", end_date="2026-12-09"
        )
        no_relevant = st.fetch_stocktwits_messages(
            "TEST",
            start_date="2026-12-02",
            end_date="2026-12-09",
            screen=lambda posts: ([False] * len(posts), "Mock screening kept zero posts"),
        )
        assert (
            "<no StockTwits messages" in complete_empty
            and "Complete for the observed stream" in complete_empty
        )
        assert "<stocktwits unavailable" in unavailable and "Coverage: Unknown" in unavailable
        assert "Coverage: Partial" in partial and "BEFORE_OPEN_FIXTURE" in partial
        assert (
            "none of the 2 StockTwits messages" in no_relevant
            and "Complete for the observed stream" in no_relevant
        )

    return {
        "state_trade_date": state["trade_date"],
        "state_has_decision_timestamp": "decision_timestamp" in state,
        "historical_prompt_stocktwits_block": historical,
        "same_day_mocked_mixed_block": same_day,
        "complete_observed_with_zero_posts": complete_empty,
        "unknown_and_unavailable": unavailable,
        "partial_with_posts": partial,
        "complete_observed_with_zero_relevant_posts": no_relevant,
    }


def rss_mib():
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(rss / (1024 ** (2 if sys.platform == "darwin" else 1)), 3)


def screen_benchmark(symbol, end_date, days):
    captures = []

    class MockResponse:
        status_code = 200

        def __init__(self, payload):
            self.post = payload["state"]["post"]
            # Aggregate after the workers finish, without a shared increment.
            captures.append(len(json.dumps(payload).encode()))

        def json(self):
            return {"answers": mock_answers(symbol, self.post)}

    def offline_post(url, *, json, headers, timeout):
        assert headers == {"Authorization": "Bearer offline-audit"}
        return MockResponse(json)

    with (
        patch.dict(os.environ, {"TYPESAFE_API_KEY": "offline-audit"}),
        patch.object(post_screen, "resolve_instrument_identity", return_value={}),
        patch.object(post_screen.requests, "post", new=offline_post),
    ):
        screen = post_screen.jev_screen(symbol)
        start_date = (date.fromisoformat(end_date) - (days - 1) * DAY).isoformat()
        # Preload the archive so the interval below measures screening alone.
        st._load_archived_stocktwits_messages(symbol)
        rss_before = rss_mib()
        metrics = {}

        def timed_screen(posts):
            wall_start = perf_counter()
            keep, note = screen(posts)
            metrics["mock_screen_ms"] = round((perf_counter() - wall_start) * 1000, 3)
            metrics["unique_before_screening"] = len(posts)
            metrics["mock_relevant"] = sum(keep)
            return keep, note

        wall_start = perf_counter()
        block = st.fetch_stocktwits_messages(
            symbol, start_date=start_date, end_date=end_date, screen=timed_screen
        )
        metrics["warm_collector_with_mock_screen_ms"] = round(
            (perf_counter() - wall_start) * 1000, 3
        )
        submitted = len(captures)
        payload_bytes = sum(captures)
    return {
        "symbol": symbol,
        "end_date_utc": end_date,
        "window_days_inclusive": days,
        **metrics,
        "coverage": next(
            line.removeprefix("Coverage: ")
            for line in block.splitlines()
            if line.startswith("Coverage: ")
        ),
        "mock_displayed": sum(line.startswith("[") for line in block.splitlines()),
        "mock_classifier_http_calls": submitted,
        "serialized_mock_request_bytes": payload_bytes,
        "provider_tokens": None,
        "classifier_cache": "absent",
        "peak_rss_after_index_preload_mib": rss_before,
        "peak_process_rss_mib": rss_mib(),
    }


def cache_benchmark(root, scenario, capacity):
    symbols = sorted(path.name for path in root.iterdir() if path.is_dir())
    three_days = ["2026-12-08", "2026-12-09", DAY_END]
    scenarios = {
        "cold": [("TSLA", DAY_END)],
        "warm": [("TSLA", DAY_END)],
        "one_symbol_25": [("TSLA", three_days[i % 3]) for i in range(25)],
        "sequential_25": [(symbol, DAY_END) for symbol in symbols],
        "ticker_first_3x25": [(symbol, day) for symbol in symbols for day in three_days],
        "date_first_3x25": [(symbol, day) for day in three_days for symbol in symbols],
    }
    cache = st._read_archive
    if capacity != cache.cache_info().maxsize:
        from functools import lru_cache

        cache = lru_cache(maxsize=capacity)(cache.__wrapped__)
    parses = 0
    original = st.json.loads

    def counted(*args, **kwargs):
        nonlocal parses
        parses += 1
        return original(*args, **kwargs)

    rss_before = rss_mib()
    latencies = []
    with patch.object(st, "_read_archive", cache), patch.object(st.json, "loads", counted):
        if scenario == "warm":
            st._load_archived_stocktwits_messages("TSLA")
        before = cache.cache_info()
        initial_parses = parses
        start = perf_counter()
        for symbol, day in scenarios[scenario]:
            cell_start = perf_counter()
            begin = (date.fromisoformat(day) - 7 * DAY).isoformat()
            st.fetch_stocktwits_messages(symbol, start_date=begin, end_date=day)
            latencies.append((perf_counter() - cell_start) * 1000)
        wall = perf_counter() - start
        after = cache.cache_info()

    hits, misses = after.hits - before.hits, after.misses - before.misses
    return {
        "scenario": scenario,
        "capacity": capacity,
        "requests": len(latencies),
        "hits": hits,
        "misses": misses,
        "hit_rate_percent": round(100 * hits / len(latencies), 3),
        "evictions": misses - (after.currsize - before.currsize),
        "page_json_parse_attempts": parses - initial_parses,
        "preload_page_parses": initial_parses,
        "wall_seconds": round(wall, 6),
        "median_cell_ms": round(statistics.median(latencies), 3),
        "p95_cell_ms": percentile(latencies, 0.95),
        "peak_process_rss_mib": rss_mib(),
        "baseline_peak_rss_mib": rss_before,
    }


def repeat_overlap():
    results = []
    for ticker, last_day in SCREENS.items():
        archive = st._load_archived_stocktwits_messages(ticker)
        end = date_start(last_day) + DAY - TICK
        stops = [end - DAY, end]
        windows = [
            {post["id"] for post in archive.between(stop - 8 * DAY + TICK, stop)} for stop in stops
        ]
        first, second = windows
        results.append(
            {
                "symbol": ticker,
                "last_day": last_day,
                "classifier_calls_if_configured_successfully": len(first) + len(second),
                "distinct_symbol_posts": len(first | second),
                "second_window_repeated_ids": len(first & second),
                "second_window_ids": len(second),
            }
        )
    return results


def run_child(root, *args):
    command = [sys.executable, __file__, "--root", str(root), *map(str, args)]
    result = subprocess.run(command, capture_output=True, text=True, check=True)
    parsed = json.loads(result.stdout)
    print(parsed, flush=True)
    return parsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("stocktwits_data"))
    parser.add_argument("--output", type=Path, default=REPORT_DIR)
    parser.add_argument("--cache-child", nargs=2)
    parser.add_argument("--screen-child", nargs=3)
    parser.add_argument("--coverage-only", action="store_true")
    parser.add_argument("--benchmarks-only", action="store_true")
    parser.add_argument("--probes-only", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    with (
        run_config({"stocktwits_archive_dir": str(root)}),
        patch.object(st, "_utc_now", return_value=FROZEN_NOW),
        patch.object(st, "_fetch_live_stocktwits_messages", new=no_network),
    ):
        if args.cache_child:
            scenario, capacity = args.cache_child
            print(json.dumps(cache_benchmark(root, scenario, int(capacity))))
            return
        if args.screen_child:
            symbol, iso, days = args.screen_child
            print(json.dumps(screen_benchmark(symbol, iso, int(days))))
            return
        args.output.mkdir(parents=True, exist_ok=True)
        if args.probes_only:
            dump(args.output / "runtime_probes.json", run_probes())
            print("Runtime probes passed")
            return
        if args.benchmarks_only:
            raw_counts = json.loads((args.output / "coverage.json").read_text())[
                "representative_raw_window_counts"
            ]
        else:
            raw_counts = cover_all(root, args.output)
            dump(args.output / "runtime_probes.json", run_probes())
        if args.coverage_only:
            return

        cache = [
            run_child(root, "--cache-child", scenario, capacity)
            for scenario, capacity in (
                ("cold", 4),
                ("warm", 4),
                ("one_symbol_25", 4),
                ("sequential_25", 4),
                ("ticker_first_3x25", 4),
                ("date_first_3x25", 4),
                ("date_first_3x25", 25),
            )
        ]
        screens = []
        for symbol, iso in SCREENS.items():
            for days in (1, 3, 7):
                row = run_child(root, "--screen-child", symbol, iso, days)
                counts = raw_counts[symbol]
                row["raw_in_window"] = counts.get(days, counts.get(str(days)))
                screens.append(row)
        dump(
            args.output / "benchmarks.json",
            {
                "python": platform.python_version(),
                "platform": platform.platform(),
                "synthetic_now_utc": FROZEN_NOW,
                "cache": cache,
                "mock_screening": screens,
                "theoretical_repeat_classifications_at_current_one_request_per_post": repeat_overlap(),
            },
        )


if __name__ == "__main__":
    main()
