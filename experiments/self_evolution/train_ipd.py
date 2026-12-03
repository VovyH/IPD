import hashlib, json, logging, os, random, sys, time
from search_workers import SearchPool
from types import SimpleNamespace
from data_protocol import WORK, dataset, S0, dump, domain_schedule
import experiment_protocol
from run_transfer import schedules
from trainers import DomainExperiment
from prompt_distill.trainer import Experiment
from prompt_distill.prompt_writer import OptimizationModel
from common import emit
from runtime import Runtime
from model import load, MODEL
from evaluation_protocol import paired, DualRuntime, metadata, eval_tokens
from prompt_writers import generate_set
from round_controller import Controller
import torch


class Run(Controller, DomainExperiment):
    def __init__(self, domain, data, out, replica=False):
        self.replica = replica
        self.out = out / "peer" if replica else out
        self.retake = (
            domain == "global"
            and os.getenv("RESUME_B50_SEARCH") == "1"
            and (out / "initial_selection.json").exists()
        )
        if self.retake:
            assert not (out / "history.json").exists() and not (out / "trials").exists()
        self.out.mkdir(exist_ok=self.retake, parents=True)
        self.pool = None
        self.primary_out = out
        self.all_started = time.time()
        self.args = SimpleNamespace(
            domain=domain,
            out=str(out),
            method="ipd",
            lr=5e-5,
            steps=10,
            train_size=50,
            batch_size=16,
            sampling="cluster",
            user_candidates=3,
            system_candidates=9,
            rounds=3,
            early_stop=domain != "review",
            resume=False,
            user_error_examples=3,
            system_error_examples=2,
            model=MODEL,
            writer="selected student",
            teacher="frozen block-start student",
            dtype="bfloat16",
            backend="transformers",
            rank=16,
            lora_alpha=32,
            **metadata(domain),
        )
        if self.retake:
            assert json.loads((self.out / "config.json").read_text()) == vars(self.args)
        else:
            dump(self.out / "config.json", vars(self.args))
        self.data = data
        self.train = self.val = data.train
        self.test = data.test
        self.rng = random.Random(42)
        self.history = []
        self.peer = None
        self.local_validation = False
        self.student = load()
        self.teacher = load().requires_grad_(False)
        self.base = Runtime(self.student, eval_tokens(domain))
        self.writer_runtime = Runtime(self.student, eval_tokens(domain))
        logger = logging.getLogger(str(self.out))
        logger.setLevel(logging.INFO)
        logger.addHandler(logging.FileHandler(self.out / "optimizer.log"))
        self.writer = OptimizationModel(self.writer_runtime, logger)
        self.initial_state = self.state()
        self.defaults = {}

    def save_adapter(self, name):
        if name == "live":
            # Inference uses the live student directly, including the current optimizer update.
            return str(self.out / "live")
        path = self.primary_out / "adapters" / name
        self.student.save_pretrained(path)
        return str(path)

    def sync_peer(self):
        if self.peer:
            with torch.cuda.device(1):
                self.peer.restore(self.state())
                self.peer.base.use_adapter(self.base.path)

    def initialize(self):
        if self.retake:
            from peft.utils.save_and_load import load_peft_weights

            self.initial_path = self.current_path = str(self.out / "adapters/initial")
            self.restore(load_peft_weights(self.initial_path, device="cpu"))
            self.initial_state = self.state()
        else:
            self.current_path = self.initial_path = self.save_adapter("initial")
        self.base.use_adapter(self.initial_path)
        self.sync_peer()
        dump(self.out / "data_manifest.json", self.data.manifest)
        if self.args.domain == "global":
            dump(self.out / "excluded_train_overlaps.json", self.data.excluded)
            digest = hashlib.sha256(
                json.dumps(self.data.manifest, sort_keys=True).encode()
            ).hexdigest()
            for task in self.train:
                d = json.loads((WORK / "bootstrap" / f"{task}.json").read_text())
                assert (
                    d["manifest_digest"] == digest
                    and d["task"] == task
                    and d["seed"] == 42
                    and d["eval_batch"] == 50
                )
                assert len(d["score"]["correct"]) == len(self.train[task])
                self.defaults[task] = d["score"]
            scores = {t: v["accuracy"] for t, v in self.defaults.items()}
            self.initial_score = dict(
                mean=sum(scores.values()) / len(scores), tasks=scores
            )
        else:
            self.initial_score = self.validate()
        self.current_score = self.initial_score
        dump(self.out / "initial_selection.json", self.initial_score)
        self.optimization_started = time.time()
        emit("initial", selection=self.initial_score)

    def validate(self):
        peer = self.peer if not self.local_validation else None
        if peer:
            self.sync_peer()

        def one(exp, t):
            return exp.evaluate(self.val[t], S0, self.data.prompts[t])

        tasks = list(self.val)
        vals = paired(
            tasks, lambda t: one(self, t), (lambda t: one(peer, t)) if peer else None
        )
        self.defaults = dict(zip(tasks, vals))
        self.defaults_path = self.base.path
        scores = {t: v["accuracy"] for t, v in self.defaults.items()}
        return dict(mean=sum(scores.values()) / len(scores), tasks=scores)

    def search_users(self, r):
        self.sync_peer()
        if r == 1 and self.args.domain == "global":
            defaults = self.defaults
        elif getattr(self, "defaults_path", None) == self.current_path:
            defaults = self.defaults
        else:
            self.validate()
            defaults = self.defaults
        tasks = list(self.train)
        jobs = []
        for i, t in enumerate(tasks):
            default = self.data.prompts[t]
            examples = self.wrong_string(
                defaults[t]["wrong"], S0, default, self.args.user_error_examples
            )
            jobs.append((i, t, default, examples))
        calls = self.writer_runtime.calls
        completed = {}
        todo = []
        for i, t, default, examples in jobs:
            p = self.out / f"round_{r}_tasks" / f"{t}.json"
            if self.retake and r == 1 and p.exists():
                v = json.loads(p.read_text())
                assert len(v) == 4 and v[0] == dict(
                    prompt=default, valid=True, score=defaults[t]["accuracy"]
                )
                completed[t] = v
            else:
                todo.append(
                    dict(
                        op="user",
                        task=t,
                        round=r,
                        calls=calls + 6 * i,
                        examples=examples,
                        base_score=defaults[t]["accuracy"],
                    )
                )
        if todo and self.pool is None:
            self.pool = SearchPool(self)
        emit(
            "parallel_search",
            round=r,
            workers=len(self.pool.workers) if self.pool else 0,
            reused=len(completed),
            pending=len(todo),
        )
        if todo:
            for job, value in zip(todo, self.pool.map(todo), strict=True):
                completed[job["task"]] = value
            self.pool.release()
        vals = [completed[t] for t in tasks]
        self.writer_runtime.calls += 6 * len(tasks)
        logs = dict(zip(tasks, vals))
        dump(self.out / f"round_{r}_users.json", logs)
        return {t: max(v, key=lambda x: x["score"])["prompt"] for t, v in logs.items()}

    def search_systems(self, users, r):
        self.sync_peer()
        if self.pool is None:
            self.pool = SearchPool(self)
        tasks = list(self.train)
        vals = self.pool.map([dict(op="score", task=t, prompt=users[t]) for t in tasks])
        strings = [
            self.wrong_string(v["wrong"], S0, users[t], self.args.system_error_examples)
            for t, v in zip(tasks, vals)
        ]
        self.rng.shuffle(strings)
        fields = dict(system_prompt=S0, examples="\n".join(strings))
        # Keep group boundaries identical on one and two GPUs.
        groups = [(i, 3) for i in (0, 3, 6)]
        values = self.pool.map(
            [
                dict(
                    op="system",
                    fields=fields,
                    calls=self.writer_runtime.calls + 2 * g[0],
                )
                for g in groups
            ]
        )
        self.pool.release()
        self.writer_runtime.calls += 18
        systems = [S0]
        for group in values:
            for text in group:
                if (
                    text.strip()
                    and "N/A : Format wrong" not in text
                    and text not in systems
                ):
                    systems.append(text)
        dump(self.out / f"round_{r}_systems.json", systems)
        return systems

    def outer_trials(self, systems, state, users, r):
        jobs = list(enumerate(systems))
        self.local_validation = True
        if self.peer:
            self.restore(state)
            plan = schedules(self, S0, self.data.prompts, 1000 * r + self.args.seed)
            self.peer._plan_seed, self.peer._plan = self._plan_seed, plan

        def one(exp, job):
            k, system = job
            name = f"r{r}_system{k}"
            result, weights = exp.distill(
                state, system, users, name, self.args.seed + 1000 * r
            )
            if exp is not self:
                dump(self.out / "trials" / f"{name}.json", result)
            return result, weights

        try:
            for start in range(0, len(jobs), 2):
                yield from paired(
                    jobs[start : start + 2],
                    lambda j: one(self, j),
                    (lambda j: one(self.peer, j)) if self.peer else None,
                )
        finally:
            self.local_validation = False

    def test_final(self):
        if self.peer:
            self.sync_peer()
            self.base = DualRuntime(self.base, self.peer.base)
            for k in self.writer_runtime.usage:
                self.writer_runtime.usage[k] += self.peer.writer_runtime.usage[k]
                self.base.left.usage[k] += self.peer.base.usage[k]
        super().test_final()


class ReviewRun(Run):
    distill = Experiment.distill
    test_final = Experiment.test_final


if __name__ == "__main__":
    domain = sys.argv[1]
    torch.manual_seed(42)
    data = dataset(domain)
    experiment_protocol.batch_schedule = (
        schedules if domain == "global" else domain_schedule
    )
    cls = ReviewRun if domain == "review" else Run
    run = cls(domain, data, WORK / "runs" / f"ipd-{domain}")
    if domain == "global":
        assert torch.cuda.device_count() == 2
        with torch.cuda.device(1):
            run.peer = cls(domain, data, run.out, replica=True)
    run.initialize()
    run.run()
