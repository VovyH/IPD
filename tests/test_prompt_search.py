"""CPU tests for the search budget and CLI contract; no model initialization."""

import contextlib
import io
import json
import random
import tempfile
import unittest
from pathlib import Path

from prompt_distill.constants import S0, SOURCES, U0
from prompt_distill.prompt_writer import PromptSearch
from prompt_distill.trainer import check_run_config, parse_args


class Writer:
    def __init__(self):
        self.user_calls = []
        self.system_calls = []

    def instruction_writer_agent(self, system_prompt, instruction, examples_string):
        self.user_calls.append((system_prompt, instruction, examples_string))
        return f"candidate {len(self.user_calls)} {{question}}"

    def system_writer_agent(self, system, examples):
        self.system_calls.append((system, examples))
        return f"system {len(self.system_calls)}"


class SearchTests(unittest.TestCase):
    def make_search(self, error_count=6, **flags):
        args = parse_args(
            ["--out=unused"]
            + [f"--{k.replace('_', '-')}={v}" for k, v in flags.items()]
        )
        train = {t: [{"question": f"{t}-{i}"} for i in range(50)] for t in SOURCES}
        self.evaluations = []

        def evaluate(rows, system, user):
            self.evaluations.append((rows, system, user))
            wrong = [
                dict(question=e["question"], response="bad", prediction=1, label=5)
                for e in rows[:error_count]
            ]
            # Tied improvements must retain the first candidate, not the last.
            return {"accuracy": 0.5 if user == U0 else 0.7, "wrong": wrong}

        writer = Writer()
        return PromptSearch(
            writer, evaluate, train, random.Random(42), args, lambda *a, **kw: None
        )

    def test_default_user_budget_feedback_and_top_one(self):
        search = self.make_search()
        users, logs = search.search_users(1)
        self.assertEqual(len(search.writer.user_calls), 12)
        self.assertEqual(len(self.evaluations), 16)
        self.assertTrue(all(len(rows) == 50 for rows, _, _ in self.evaluations))
        for i, task in enumerate(SOURCES):
            calls = search.writer.user_calls[i * 3 : (i + 1) * 3]
            self.assertEqual(len({c[2] for c in calls}), 1)
            self.assertEqual(calls[0][2].count("<Example>"), 3)
            self.assertEqual(users[task], f"candidate {i * 3 + 1} {{question}}")
            self.assertEqual(len(logs[task]), 4)
            self.assertEqual(logs[task][0]["prompt"], U0)

    def test_system_feedback_is_per_task_and_shared_across_candidates(self):
        search = self.make_search()
        users = {t: f"{t} {{question}}" for t in SOURCES}
        systems = search.search_systems(users, 1)
        self.assertEqual(len(systems), 10)
        self.assertEqual(systems[0], S0)
        calls = search.writer.system_calls
        self.assertEqual(len(calls), 9)
        self.assertEqual(len({c[1] for c in calls}), 1)
        self.assertEqual(calls[0][1].count("<Example>"), 8)
        for t in SOURCES:
            self.assertEqual(calls[0][1].count(f"\n{t} {t}-"), 2)
        self.assertEqual([u for _, _, u in self.evaluations], list(users.values()))

    def test_custom_feedback_does_not_change_candidate_count(self):
        search = self.make_search(user_error_examples=1, system_error_examples=4)
        users, _ = search.search_users(1)
        search.search_systems(users, 1)
        self.assertEqual(len(search.writer.user_calls), 12)
        self.assertEqual(len(search.writer.system_calls), 9)
        self.assertTrue(
            all(x[2].count("<Example>") == 1 for x in search.writer.user_calls)
        )
        self.assertTrue(
            all(x[1].count("<Example>") == 16 for x in search.writer.system_calls)
        )

    def test_empty_and_insufficient_errors(self):
        for n in (0, 1):
            with self.subTest(n=n):
                search = self.make_search(error_count=n)
                users, _ = search.search_users(1)
                search.search_systems(users, 1)
                self.assertTrue(
                    all(x[2].count("<Example>") == n for x in search.writer.user_calls)
                )
                self.assertTrue(
                    all(
                        x[1].count("<Example>") == n * 4
                        for x in search.writer.system_calls
                    )
                )

    def test_zero_feedback_and_zero_candidates(self):
        search = self.make_search(user_error_examples=0, system_error_examples=0)
        users, _ = search.search_users(1)
        search.search_systems(users, 1)
        self.assertTrue(all(not x[2] for x in search.writer.user_calls))
        self.assertTrue(all(not x[1].strip() for x in search.writer.system_calls))
        search = self.make_search(user_candidates=0, system_candidates=0)
        users, _ = search.search_users(1)
        self.assertEqual(users, dict.fromkeys(SOURCES, U0))
        self.assertEqual(search.search_systems(users, 1), [S0])
        self.assertEqual(search.writer.user_calls + search.writer.system_calls, [])

    def test_invalid_user_and_duplicate_system_candidates(self):
        search = self.make_search()
        search.writer.instruction_writer_agent = lambda **kw: "missing placeholder"
        users, logs = search.search_users(1)
        self.assertEqual(users, dict.fromkeys(SOURCES, U0))
        self.assertEqual(len(self.evaluations), 4)
        self.assertTrue(all(not c["valid"] for rows in logs.values() for c in rows[1:]))
        outputs = iter(
            ["", "N/A : Format wrong", S0, "valid", "valid", "valid", "", "", ""]
        )
        search.writer.system_writer_agent = lambda *a: next(outputs)
        self.assertEqual(search.search_systems(users, 1), [S0, "valid"])


class ConfigTests(unittest.TestCase):
    def test_defaults_and_old_steps_alias(self):
        args = parse_args(["--out=x"])
        self.assertEqual(
            (args.user_error_examples, args.system_error_examples, args.steps),
            (3, 2, 10),
        )
        self.assertTrue(args.early_stop)
        self.assertEqual(parse_args(["--out=x", "--steps=7"]).steps, 7)
        self.assertEqual(parse_args(["--out=x", "--distill-steps=7"]).steps, 7)
        self.assertFalse(parse_args(["--out=x", "--no-early-stop"]).early_stop)

    def test_invalid_config_is_rejected_before_model_loading(self):
        for flag in [
            "--user-error-examples=-1",
            "--system-error-examples=-1",
            "--user-candidates=-1",
            "--system-candidates=-1",
            "--distill-steps=0",
            "--batch-size=5",
            "--train-size=1",
            "--val-size=1",
            "--rounds=0",
            "--lr=nan",
        ]:
            with (
                self.subTest(flag=flag),
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                parse_args(["--out=x", flag])

    def test_resume_historical_defaults_and_reject_changed_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = parse_args([f"--out={tmp}"])
            check_run_config(args)  # empty output directory is allowed
            old = vars(args).copy()
            old.pop("user_error_examples")
            old.pop("system_error_examples")
            Path(tmp, "config.json").write_text(json.dumps(old))
            with self.assertRaises(ValueError):
                check_run_config(args)
            args.resume = True
            check_run_config(args)
            args.system_error_examples = 4
            with self.assertRaisesRegex(ValueError, "system_error_examples"):
                check_run_config(args)


class WriterCallGraphTests(unittest.TestCase):
    def test_complete_user_and_system_analysis_rewrite_calls(self):
        import logging
        from prompt_distill.prompt_writer import OptimizationModel

        class Runtime:
            def __init__(self):
                self.messages = []
                self.answers = iter(
                    [
                        "<Analysis>user analysis</Analysis>",
                        "<improved_instruction_prompt>new {question}</improved_instruction_prompt>",
                        "<Analysis>system analysis</Analysis>",
                        "<improved_system_prompt>new system</improved_system_prompt>",
                    ]
                )

            def generate(self, messages):
                self.messages.append(messages)
                return next(self.answers)

        runtime = Runtime()
        writer = OptimizationModel(runtime, logging.getLogger("writer_regression"))
        user = writer.instruction_writer_agent(
            "TASK_SYSTEM_SENTINEL", "old {question}", "wrong example"
        )
        system = writer.system_writer_agent("TASK_SYSTEM_SENTINEL", "wrong example")
        self.assertEqual(user, "new {question}")
        self.assertEqual(system, "new system")
        self.assertEqual(len(runtime.messages), 4)
        for messages in runtime.messages:
            self.assertEqual(messages[0]["role"], "system")
            self.assertNotEqual(messages[0]["content"], "TASK_SYSTEM_SENTINEL")
            self.assertIn("TASK_SYSTEM_SENTINEL", messages[1]["content"])
        self.assertIn("user analysis", runtime.messages[1][1]["content"])
        self.assertIn("system analysis", runtime.messages[3][1]["content"])

    def test_agent_system_is_separate_from_template_system_keyword(self):
        import logging
        from types import SimpleNamespace
        from prompt_distill.prompt_writer import OptimizationModel

        captured = []

        def generate(messages):
            captured.append(messages)
            return "<Analysis>ok</Analysis>"

        writer = OptimizationModel(
            SimpleNamespace(generate=generate), logging.getLogger("writer_regression")
        )
        self.assertEqual(
            writer._generate_analysis(
                "AGENT_SYSTEM", "{system_prompt}", system_prompt="TASK_SYSTEM"
            ),
            "ok",
        )
        self.assertEqual(
            captured[0],
            [
                {"role": "system", "content": "AGENT_SYSTEM"},
                {"role": "user", "content": "TASK_SYSTEM"},
            ],
        )


if __name__ == "__main__":
    unittest.main()
