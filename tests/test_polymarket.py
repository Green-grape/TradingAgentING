"""Polymarket prediction-market vendor: forward-looking filtering, volume
ranking, formatting, graceful degradation, and router integration.

All API access is mocked, so these run without a network connection.
"""
import copy
import unittest
from datetime import UTC, datetime
from unittest import mock

import pytest
import requests

import tradingagents.dataflows.config as config_module
import tradingagents.default_config as default_config
from tradingagents.dataflows import router
from tradingagents.dataflows.config import set_config
from tradingagents.dataflows.vendors import polymarket


def _market(question, prob, *, volume, end_date, closed=False, wk=None):
    return {
        "question": question,
        "outcomes": '["Yes", "No"]',
        "outcomePrices": f'["{prob}", "{round(1 - prob, 4)}"]',
        "volumeNum": volume,
        "endDate": end_date,
        "closed": closed,
        "oneWeekPriceChange": wk,
    }


# One event with a mix: a high-volume open market, a closed one, a past-dated
# one, and a lower-volume open one. Far-future / far-past dates keep the test
# independent of the real clock.
_SEARCH = {
    "events": [
        {
            "markets": [
                _market("Open big?", 0.76, volume=5_000_000, end_date="2030-12-31T00:00:00Z", wk=-0.045),
                _market("Resolved already?", 1.0, volume=9_000_000, end_date="2030-12-31T00:00:00Z", closed=True),
                _market("Past event?", 0.5, volume=8_000_000, end_date="2020-01-01T00:00:00Z"),
                _market("Open small?", 0.30, volume=1_000, end_date="2030-06-30T00:00:00Z"),
            ]
        }
    ]
}


@pytest.mark.unit
class PolymarketFilterTests(unittest.TestCase):
    def test_closed_and_past_markets_are_excluded(self):
        with mock.patch.object(polymarket, "_request", return_value=_SEARCH):
            out = polymarket.get_prediction_markets("anything", limit=10)
        self.assertIn("Open big?", out)
        self.assertIn("Open small?", out)
        self.assertNotIn("Resolved already?", out)  # closed
        self.assertNotIn("Past event?", out)         # endDate in the past

    def test_ranked_by_volume(self):
        with mock.patch.object(polymarket, "_request", return_value=_SEARCH):
            out = polymarket.get_prediction_markets("anything", limit=10)
        self.assertLess(out.index("Open big?"), out.index("Open small?"))

    def test_limit_caps_results(self):
        with mock.patch.object(polymarket, "_request", return_value=_SEARCH):
            out = polymarket.get_prediction_markets("anything", limit=1)
        self.assertIn("Open big?", out)
        self.assertNotIn("Open small?", out)


@pytest.mark.unit
class PolymarketFormatTests(unittest.TestCase):
    def test_probability_volume_and_weekly_change_render(self):
        with mock.patch.object(polymarket, "_request", return_value=_SEARCH):
            out = polymarket.get_prediction_markets("anything", limit=10)
        self.assertIn("Yes 76%", out)
        self.assertIn("$5,000,000 volume", out)
        self.assertIn("resolves 2030-12-31", out)
        self.assertIn("1-week -4.5pp", out)  # -0.045 -> -4.5pp

    def test_a_long_shot_is_not_shown_as_impossible_or_certain(self):
        search = {"events": [{"markets": [
            _market("Long shot?", 0.003, volume=2_000, end_date="2030-12-31T00:00:00Z"),
            _market("Near certain?", 0.997, volume=1_000, end_date="2030-12-31T00:00:00Z"),
            _market("Tick from zero?", 0.0005, volume=900, end_date="2030-12-31T00:00:00Z"),
            _market("Tick from one?", 0.9995, volume=800, end_date="2030-12-31T00:00:00Z"),
            _market("All but settled?", 0.9999999, volume=700, end_date="2030-12-31T00:00:00Z"),
        ]}]}
        with mock.patch.object(polymarket, "_request", return_value=search):
            out = polymarket.get_prediction_markets("anything", limit=10)
        for odds in ("Yes 0.3%", "Yes 99.7%", "Yes 0.05%", "Yes 99.95%", "Yes 99.99999%"):
            self.assertIn(odds, out)

    def test_weekly_change_omitted_when_absent(self):
        # "Open small?" has wk=None -> no 1-week clause on its line.
        with mock.patch.object(polymarket, "_request", return_value=_SEARCH):
            out = polymarket.get_prediction_markets("anything", limit=10)
        small_line = next(ln for ln in out.splitlines() if "Open small?" in ln)
        self.assertNotIn("1-week", small_line)

    def test_no_matches_reports_clearly(self):
        with mock.patch.object(polymarket, "_request", return_value={"events": []}):
            out = polymarket.get_prediction_markets("obscure ticker", limit=6)
        self.assertIn("No open prediction markets", out)


@pytest.mark.unit
class PolymarketResilienceTests(unittest.TestCase):
    def test_network_error_degrades_gracefully(self):
        # An external-service hiccup must not raise into the analyst.
        with mock.patch.object(
            polymarket, "_request", side_effect=requests.RequestException("boom")
        ):
            out = polymarket.get_prediction_markets("Fed rate cut")
        self.assertIn("unavailable", out.lower())
        self.assertIn("Fed rate cut", out)


@pytest.mark.unit
def test_historical_ranking_uses_only_taker_size_through_january_31():
    cutoff = int(datetime(2026, 1, 31, 23, 59, 59, tzinfo=UTC).timestamp())

    def historical_market(name, gamma_volume, **overrides):
        return {
            **_market(name, 1.0, volume=gamma_volume, end_date="2026-03-01", closed=True),
            "createdAt": "2026-01-12T00:00:00Z",
            "closedTime": "2026-03-01T00:00:00Z",
            "conditionId": name,
            "clobTokenIds": [name + "-yes", name + "-no"],
            **overrides,
        }

    smaller = historical_market("Gamma leader", 10_000)
    larger = historical_market("Historical leader", 100, closed=False, closedTime=None)
    incomplete = historical_market("Incomplete", 100_000)
    excluded = [
        historical_market("Future market", 10_000, createdAt="2026-02-01T00:00:00Z"),
        historical_market("Already closed", 10_000, closedTime="2026-01-31T17:00:00Z"),
    ]
    trade_pages = []

    def api(path, params, **kwargs):
        if path == "public-search":
            assert params["keep_closed_markets"] == 1
            if params["page"] == 1:
                return {"events": [{"markets": [smaller, incomplete, *excluded]}],
                        "pagination": {"hasMore": True}}
            return {"events": [{"markets": [smaller, larger]}], "pagination": {"hasMore": False}}
        if path == "trades":
            assert params["taker_only"] == "true"
            condition = params["condition"]
            cursor = params.get("cursor")
            trade_pages.append((condition, cursor))
            if condition == "Incomplete":
                return {"data": [{"timestamp": cutoff, "size": 500}],
                        "pagination": {"has_more": True, "next_cursor": "repeated"}}
            if condition == "Gamma leader":
                return {"data": [{"timestamp": cutoff, "size": 20, "price": 0.9},
                                 {"timestamp": cutoff + 1, "size": 9000}],
                        "pagination": {"has_more": False}}
            assert condition == "Historical leader"
            return {
                "data": [{"timestamp": cutoff, "size": 15, "price": 0.2}],
                "pagination": {"next_cursor": None if cursor else "last-page"},
            }
        assert path == "prices-history"
        assert params["as_of"] == cutoff
        return {"data": [
            {"timestamp": cutoff + 1, "price": 0.99, "resolution_seconds": 10_800},
            {"timestamp": cutoff, "price": 1.0, "resolution_seconds": 0},
            {"timestamp": cutoff - 1, "price": 0.34, "resolution_seconds": 10_800},
        ]}

    with mock.patch.object(polymarket, "_request", side_effect=api), \
         mock.patch.object(polymarket, "datetime", wraps=datetime) as clock:
        clock.now.return_value = datetime(2026, 6, 1, tzinfo=UTC)
        output = polymarket.get_prediction_markets("Fed rate", as_of_date="20260131")

    assert output.index("Historical leader") < output.index("Gamma leader")
    assert "(30.000000 shares)" in output
    assert "(20.000000 shares)" in output
    assert output.count("Yes 34%") == 2
    assert "1 candidate markets" in output
    assert "**Incomplete**" not in output
    assert trade_pages.count(("Gamma leader", None)) == 1
    assert ("Historical leader", "last-page") in trade_pages


@pytest.mark.unit
class PolymarketRoutingTests(unittest.TestCase):
    def setUp(self):
        config_module._config = copy.deepcopy(default_config.DEFAULT_CONFIG)

    def tearDown(self):
        config_module._config = copy.deepcopy(default_config.DEFAULT_CONFIG)

    def test_category_routes_to_polymarket(self):
        self.assertEqual(
            router.get_category_for_method("get_prediction_markets"),
            "prediction_markets",
        )
        set_config({"data_vendors": {"prediction_markets": "polymarket"}})
        with mock.patch.dict(
            router.VENDOR_METHODS,
            {"get_prediction_markets": {"polymarket": lambda *a, **k: "POLY_OK"}},
            clear=False,
        ):
            out = router.route_to_vendor("get_prediction_markets", "fed", 5)
        self.assertEqual(out, "POLY_OK")


if __name__ == "__main__":
    unittest.main()
