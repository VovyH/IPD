import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from prompt_distill.stopping import early_stop_decision
from prompt_distill.trainer import Experiment, dump


class State:
    def clone(self):
        return State()

    def detach(self):
        return self

    def cpu(self):
        return self


class FakeExperiment(Experiment):
    def __init__(self, out, scores, enabled=True, history=None):
        self.out = Path(out)
        self.scores = scores
        self.called = []
        self.tested = False
        self.args = SimpleNamespace(
            rounds=3, seed=42, resume=history is not None, early_stop=enabled
        )
        self.initial_state = {"x": State()}
        self.history = []
        self.current_path = "initial"
        self.current_score = {"mean": 0.4, "tasks": {}}
        self.initial_score = self.current_score
        self.base = SimpleNamespace(use_adapter=lambda path: None)
        self.writer_runtime = SimpleNamespace(calls=0)
        self.rng = random.Random(42)
        if history:
            dump(self.out / "history.json", history)
            (self.out / "optimizer.log").write_text("")
            self.current_score = history[-1]["selection"]

    def restore(self, state, model=None):
        pass

    def validate(self):
        return self.current_score

    def save_adapter(self, name):
        return str(self.out / "adapters" / name)

    def search_users(self, r):
        self.called.append(r)
        return {}

    def search_systems(self, users, r):
        return ["S0"]

    def distill(self, state, system, users, name, block_seed):
        value = self.scores.get(name, 0.4)
        return {
            "name": name,
            "adapter": str(self.out / "adapters" / name),
            "selection": {"mean": value, "tasks": {}},
        }, {"x": State()}

    def test_final(self):
        self.tested = True


def record(r, score):
    return {
        "round": r,
        "selection": {"mean": score, "tasks": {}},
        "selected_adapter": "prior",
    }


class EarlyStopTests(unittest.TestCase):
    def run_fake(self, scores, enabled=True, history=None):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        exp = FakeExperiment(d.name, scores, enabled, history)
        if history:
            with patch(
                "peft.utils.save_and_load.load_peft_weights",
                return_value={"x": State()},
            ):
                exp.run()
        else:
            exp.run()
        return exp

    def test_first_round_alone_does_not_stop(self):
        self.assertIsNone(early_stop_decision([record(1, 0.4)]))

    def test_equal_second_round_stops_without_third_search(self):
        e = self.run_fake(
            {"r1_inner": 0.6, "r1_system0": 0.7, "r2_inner": 0.65, "r2_system0": 0.66}
        )
        self.assertEqual(e.called, [1, 2])
        self.assertEqual(len(e.history), 2)
        self.assertEqual(
            e.history[-1]["selected_adapter"], e.history[0]["selected_adapter"]
        )
        self.assertEqual(e.stop_info["stopped_after_round"], 2)
        self.assertTrue(e.tested)
        self.assertTrue((e.out / "selection_locked.json").exists())

    def test_first_round_no_gain_still_runs_second(self):
        self.assertEqual(self.run_fake({}).called, [1, 2])

    def test_inner_gain_counts_as_whole_round_gain(self):
        e = self.run_fake(
            {
                "r1_inner": 0.6,
                "r1_system0": 0.7,
                "r2_inner": 0.71,
                "r2_system0": 0.71,
                "r3_inner": 0.70,
                "r3_system0": 0.7,
            }
        )
        self.assertEqual(e.called, [1, 2, 3])
        self.assertEqual(e.stop_info["stopped_after_round"], 3)

    def test_disabled_restores_fixed_round_protocol(self):
        e = self.run_fake({}, enabled=False)
        self.assertEqual(e.called, [1, 2, 3])
        self.assertEqual(e.stop_info["reason"], "max_rounds")

    def test_resume_at_plateau_never_enters_next_round(self):
        e = self.run_fake({}, history=[record(1, 0.7), record(2, 0.7)])
        self.assertEqual(e.called, [])
        self.assertEqual(e.stop_info["stopped_after_round"], 2)
        self.assertTrue(e.tested)

    def test_reject_history_that_already_passed_stop_point(self):
        with self.assertRaisesRegex(ValueError, "beyond the early-stop point"):
            self.run_fake({}, history=[record(1, 0.7), record(2, 0.7), record(3, 0.71)])

    def test_invalid_scores_rejected(self):
        with self.assertRaises(ValueError):
            early_stop_decision([record(1, 0.7), record(2, float("nan"))])


if __name__ == "__main__":
    unittest.main()
