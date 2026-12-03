import json
from pathlib import Path
from prompt_distill.constants import S0
from prompt_distill.trainer import dump, emit, early_stop_decision


class Controller:
    def run(self):
        state = self.initial_state
        first_round = 1
        self.stop_info = None
        early_stop_enabled = getattr(self.args, "early_stop", True)
        history_path = self.out / "history.json"
        if self.args.resume and history_path.exists():
            from peft.utils.save_and_load import load_peft_weights

            self.history = json.loads(history_path.read_text())
            self.stop_info = early_stop_decision(self.history, early_stop_enabled)
            if (
                self.stop_info
                and self.history[-1]["round"] > self.stop_info["stopped_after_round"]
            ):
                raise ValueError(
                    "History contains rounds beyond the early-stop point; preserve this historical run and use a new output directory, or --no-early-stop for its original protocol"
                )
            latest = self.history[-1]
            state = {
                k: v.detach().cpu().clone()
                for k, v in load_peft_weights(
                    latest["selected_adapter"], device="cpu"
                ).items()
            }
            self.restore(state)
            self.current_path = latest["selected_adapter"]
            self.base.use_adapter(self.current_path)
            self.current_score = self.validate()
            assert (
                abs(self.current_score["mean"] - latest["selection"]["mean"]) < 1e-10
            ), (self.current_score, latest["selection"])
            first_round = latest["round"] + 1
            self.writer_runtime.calls = 2 * (
                self.out / "optimizer.log"
            ).read_text().count("Optimize ")
            self.rng.seed(self.args.seed + 100000 * latest["round"])
            emit(
                "resumed",
                first_round=first_round,
                checkpoint=self.current_path,
                optimizer_calls=self.writer_runtime.calls,
                selection=self.current_score,
            )
        for r in range(first_round, self.args.rounds + 1):
            if self.stop_info is not None:
                emit("early_stop_resumed", **self.stop_info)
                break
            self.restore(state)
            self.base.use_adapter(self.current_path)
            emit("round_start", round=r, selection=self.current_score)
            users = self.search_users(r)
            inner, inner_state = self.distill(
                state, S0, users, f"r{r}_inner", self.args.seed + 100 * r
            )
            accepted_inner = (
                inner["selection"]["mean"] > self.current_score["mean"] + 1e-12
            )
            if accepted_inner:
                state, self.current_path, self.current_score = (
                    inner_state,
                    inner["adapter"],
                    inner["selection"],
                )
            self.restore(state)
            self.base.use_adapter(self.current_path)
            emit(
                "inner_selection",
                round=r,
                accepted=accepted_inner,
                selection=self.current_score,
            )
            systems = self.search_systems(users, r)
            start_state = {k: v.clone() for k, v in state.items()}
            best_state, best_path, best_score = (
                state,
                self.current_path,
                self.current_score,
            )
            trials = []
            for k, (result, candidate_state) in enumerate(
                self.outer_trials(systems, start_state, users, r)
            ):
                trials.append(
                    {
                        "name": result["name"],
                        "selection": result["selection"],
                        "is_default": k == 0,
                    }
                )
                if result["selection"]["mean"] > best_score["mean"] + 1e-12:
                    best_state, best_path, best_score = (
                        candidate_state,
                        result["adapter"],
                        result["selection"],
                    )
            state, self.current_path, self.current_score = (
                best_state,
                best_path,
                best_score,
            )
            self.restore(state)
            self.base.use_adapter(self.current_path)
            record = {
                "round": r,
                "inner_accepted": accepted_inner,
                "trials": trials,
                "selected_adapter": self.current_path,
                "selection": self.current_score,
            }
            self.history.append(record)
            dump(self.out / "history.json", self.history)
            emit("round_done", **record)
            self.stop_info = early_stop_decision(self.history, early_stop_enabled)
            if self.stop_info is not None:
                emit("early_stop", **self.stop_info)
                break
        if self.stop_info is None:
            self.stop_info = {
                "reason": "max_rounds",
                "stopped_after_round": self.history[-1]["round"],
                "max_rounds": self.args.rounds,
            }
        dump(self.out / "stopping.json", self.stop_info)
        self.restore(state)
        self.final_path = self.save_adapter("final")
        dump(
            self.out / "selection_locked.json",
            {
                "adapter": self.final_path,
                "selection": self.current_score,
                "seed": self.args.seed,
                "target_used_for_selection": False,
                "stopping": self.stop_info,
            },
        )
        self.test_final()
