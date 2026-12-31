"""Offline regressions against the frozen V20 inputs, with no model credentials."""

import contextlib
import hashlib
import io
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from tradingagents.v20.prompts import ROLES, comparison, prompt, signal_for, validate_signal
from tradingagents.v20.replay import metrics, monthly, replay
from tradingagents.v20.runner import review, run
from tradingagents.v20.strategy import SNAPSHOT, _read, books, demand, screen, select
from tradingagents.v20.supply_chain import supply_evidence


class V20Tests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.current = screen()

    def test_repaired_daily_book(self):
        expected = "MU CECO PWR AVGO DELL MPWR AGX FTV MRVL VSEC KMT MYRG PLTR FIX FEIM PAGP ALOY APP INSM MASS"
        self.assertEqual(self.current.ticker.tolist(), expected.split())
        self.assertAlmostEqual(self.current.iloc[0].D, 85.24503628225504)
        self.assertAlmostEqual(self.current.iloc[0].weight, 0.05591290184895635)
        self.assertEqual(self.current.rev.count(), 17)
        self.assertTrue(self.current.liquid.eq(1).all())
        self.assertAlmostEqual(self.current.weight.sum(), 1)
        self.assertLessEqual(self.current.groupby("sic").size().max(), 4)
        self.assertLessEqual(self.current.groupby("end").size().max(), 6)
        self.assertTrue(self.current.weight.le(0.08000001).all())
        warned = self.current.quality.eq(1) | self.current.matched.eq(0)
        self.assertTrue(self.current.loc[warned, "weight"].le(0.05000001).all())

    def test_rejected_and_missing_eps(self):
        raw = _read("snapshot.csv.gz")
        self.assertEqual(len(raw), 1586)
        self.assertEqual(len(demand(raw)), 744)
        raw.loc[raw.ticker == "MU", "rev"] = -0.021
        raw.loc[raw.ticker == "CECO", "r20"] = -0.10
        raw.loc[raw.ticker == "AVGO", "rev"] = -0.02
        pool = set(demand(raw).ticker)
        self.assertTrue({"FEIM", "AVGO"} <= pool)
        self.assertFalse({"MU", "CECO"} & pool)

    def test_retention_liquidity_and_customer_cap(self):
        pool = demand(_read("snapshot.csv.gz"))
        pool = pool.sort_values("D", ascending=False).reset_index(drop=True)
        pool.loc[0, "liquid"] = 0
        caps = _read("sessions.csv").iloc[-1, 1:5]
        edges = pd.DataFrame(
            [
                {
                    "date": SNAPSHOT,
                    "ticker": pool.ticker.iloc[22],
                    "buyer": "X",
                    "filed": "2026-12-01",
                    "pct": 80,
                    "severity": 0.2,
                }
            ]
        )
        picks = select(pool, caps, edges, {pool.issuer.iloc[22], pool.issuer.iloc[45]})
        self.assertNotIn(pool.ticker.iloc[0], picks.ticker.tolist())
        self.assertEqual(picks[picks.retained].ticker.tolist(), [pool.ticker.iloc[22]])
        self.assertLessEqual(picks[picks.retained].weight.iloc[0] * 0.8, 0.01000001)
        self.assertAlmostEqual(picks.weight.sum(), 1)
        with self.assertRaises(ValueError):
            select(pool, caps, edges.assign(filed="2027-01-01"))
        with self.assertRaises(ValueError):
            select(pool.head(19), caps, edges)

    def test_dated_prompt_and_failure_modes(self):
        row = self.current.iloc[0]
        evidence = signal_for(row)
        for ticker, day, kind in [
            ("MU", "2026-12-29", "stock"),
            ("NVDA", SNAPSHOT, "stock"),
            ("MU", SNAPSHOT, "crypto"),
        ]:
            with self.assertRaises(ValueError):
                validate_signal(evidence, ticker, day, kind)
        with self.assertRaises(ValueError):
            screen("2026-12-29")
        with self.assertRaises(ValueError):
            run(agent="NOTINBOOK")
        prompts = {prompt(evidence, role) for role in ROLES}
        self.assertEqual(len(prompts), 12)
        self.assertTrue(all("MU | 2026-12-30" in text and "5.5913%" in text for text in prompts))
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            run(preview="FEIM", role="bear")
        self.assertIn("EPS revision unobserved", output.getvalue())
        self.assertIn("falsify", output.getvalue())

    def test_graph_receives_one_name_and_keeps_its_own_weight(self):
        config = {"results_dir": "logs", "llm_provider": "openrouter"}
        factory = Mock()
        graph = factory.return_value
        graph.propagate.return_value = ({"final_target_weight": 0.01}, "Hold")
        signal = signal_for(self.current.iloc[0])
        rating, target, _ = review(signal, config, graph_factory=factory)
        message = comparison(signal, target)
        graph.propagate.assert_called_once_with("MU", SNAPSHOT)
        graph.save_reports.assert_called_once()
        settings = factory.call_args.kwargs["config"]
        self.assertEqual(settings["v20_signal"], signal)
        self.assertEqual(settings["llm_provider"], "openrouter")
        self.assertNotIn("v20_signal", config)
        self.assertEqual(rating, "Hold")
        self.assertIn("5.5913%", message)
        self.assertIn("+1.0000%", message)

    def test_all_historical_allocations(self):
        # The digest is from the independent EPS-repaired reference export.
        rows = pd.concat(books()).sort_values(["date", "issuer"])
        data = rows[["date", "issuer", "ticker", "weight"]].to_csv(
            index=False, float_format="%.8f", lineterminator="\n"
        )
        self.assertEqual(len(rows), 40)
        self.assertEqual(
            hashlib.sha256(data.encode()).hexdigest(),
            "0d583aaa046fa30dbc73c6e024d8f36e891236ce8c86885bd40a2f41dfb2ab3a",
        )

    def test_opt_in_review_runs_only_two_books_and_never_passes_paths(self):
        with (
            patch(
                "tradingagents.v20.runner.review", return_value=("Hold", 0.01, "report")
            ) as execute,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            run(backtest=True, agent="all", config={"results_dir": "test"})
        self.assertEqual(execute.call_count, 40)
        signals = [call.args[0] for call in execute.call_args_list]
        self.assertEqual([s["date"] for s in signals], ["2026-10-30"] * 20 + ["2026-11-30"] * 20)
        self.assertTrue(all(set(s) == {"date", "ticker", "weight", "evidence"} for s in signals))

    def test_dated_supply_chain(self):
        graph = _read("supply-chain.csv.gz")
        self.assertEqual(graph.pair_id.nunique(), 9017)
        self.assertEqual(graph.in_main.sum(), 4319)
        self.assertEqual(len(_read("relations.csv.gz")), 2732)
        self.assertEqual(len(_read("customer-signals.csv.gz")), 3014)
        early = supply_evidence(723125, "2026-10-30")
        self.assertIn("NVDA", early)
        self.assertIn("LRCX", early)
        self.assertNotIn("AAPL", early)
        self.assertNotIn("static", early)
        self.assertNotIn("2026-12-09", early)
        self.assertNotIn("2026-12-17", supply_evidence(723125, "2026-12-17"))
        latest = signal_for(self.current.iloc[0])["evidence"]
        self.assertIn("AAPL (event, 2026-12-17)", latest)
        self.assertIn("Customer proxy NVDA 2026-12-09", latest)
        self.assertIn("static", latest)

    def test_agent_veto_cash_costs_and_missing_decisions(self):
        targets = {(r.date, r.ticker): 1.0 for book in books() for r in book.itertuples()}
        np.testing.assert_allclose(replay(decisions=targets).Agent, replay().V20)
        cash = replay(decisions=dict.fromkeys(targets, -0.2)).Agent
        # Carry to Nov 2 before the rebalance. The reference NAV already includes
        # a different fee for the initial rotation into the November selections.
        opening = _read("opening.csv").merge(_read("opening-move.csv"), on="issuer")
        before_fill = opening.weight.dot(opening.relative)
        self.assertAlmostEqual(before_fill, 0.9699705545267219)
        np.testing.assert_allclose(cash.iloc[1:], before_fill * 0.999)
        key = next(iter(targets))
        targets[key] = None
        with self.assertRaises(ValueError):
            replay(decisions=targets)
        del targets[key]
        with self.assertRaises(ValueError):
            replay(decisions=targets)

    def test_replay(self):
        nav = replay()
        self.assertEqual(len(nav), 42)
        self.assertEqual(nav.index[0].date().isoformat(), "2026-10-30")
        self.assertEqual(nav.index[-1].date().isoformat(), "2026-12-30")
        np.testing.assert_allclose(nav.V20.iloc[:2], [1, 0.968763642211])
        np.testing.assert_allclose(
            metrics(nav).loc["V20"].to_numpy(),
            [-0.067453583779, -1.109007, -0.151324],
            rtol=0,
            atol=1e-6,
        )
        np.testing.assert_allclose(monthly(nav).V20, [-0.0908691463911, 0.025755987182])
