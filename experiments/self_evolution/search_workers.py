"""Independent inference processes share the selected adapter storage on each GPU."""

import atexit, json, logging, multiprocessing as mp, os, traceback
from multiprocessing.connection import wait
from pathlib import Path


def worker(conn, slot, domain, out, idx):
    try:
        from data_protocol import dataset, S0, dump
        from common import emit
        from runtime import Runtime
        from model import load
        from evaluation_protocol import eval_tokens
        from prompt_writers import generate_set
        from prompt_distill.prompt_writer import OptimizationModel
        import torch

        torch.cuda.set_device(slot)
        data = dataset(domain)
        model = load(device="cpu")
        weights = conn.recv()
        model.load_state_dict(weights, strict=True, assign=True)
        model.to(torch.device("cuda", slot)).eval()
        rt = Runtime(model, eval_tokens(domain))
        wr = Runtime(model, eval_tokens(domain))
        logger = logging.getLogger(f"writer-{idx}")
        logger.setLevel(logging.INFO)
        logger.addHandler(logging.FileHandler(out / f"optimizer-worker-{idx}.log"))
        agent = OptimizationModel(wr, logger)
        conn.send(("ok", (os.getpid(), slot)))
        while True:
            msg = conn.recv()
            if msg is None:
                break
            typ = msg["op"]
            if typ == "release":
                torch.cuda.empty_cache()
                conn.send(("ok", None))
                continue
            before = [r.usage.copy() for r in (rt, wr)]
            if typ == "user":
                t = msg["task"]
                r = msg["round"]
                default = data.prompts[t]
                options = [dict(prompt=default, score=msg["base_score"], valid=True)]
                texts = generate_set(
                    agent,
                    "user",
                    dict(
                        system_prompt=S0, instruction=default, examples=msg["examples"]
                    ),
                    msg["calls"],
                    3,
                )
                for k, text in enumerate(texts):
                    valid = "{question}" in text and "N/A : Format wrong" not in text
                    score = (
                        data.predict(rt, data.train[t], S0, text)["accuracy"]
                        if valid
                        else -1
                    )
                    options.append(dict(prompt=text, score=score, valid=valid))
                    emit(
                        "user_candidate",
                        round=r,
                        task=t,
                        candidate=k,
                        score=score,
                        device=slot,
                    )
                dump(out / f"round_{r}_tasks" / f"{t}.json", options)
                value = options
            elif typ == "score":
                t = msg["task"]
                value = data.predict(rt, data.train[t], S0, msg["prompt"])
            elif typ == "system":
                value = generate_set(agent, "system", msg["fields"], msg["calls"], 3)
            else:
                raise ValueError(typ)
            diff = [
                {k: r.usage[k] - v for k, v in old.items()}
                for r, old in zip((rt, wr), before)
            ]
            torch.cuda.synchronize()
            conn.send(("ok", (value, diff)))
    except (EOFError, BrokenPipeError):
        pass
    except BaseException:
        try:
            conn.send(("error", traceback.format_exc()))
        except (EOFError, BrokenPipeError):
            pass
    finally:
        conn.close()


class SearchPool:
    def __init__(self, run):
        import torch

        self.run = run
        self.workers = {}
        ctx = mp.get_context("spawn")
        replicas = [run, run.peer] if run.peer else [run]
        # Tensors are shared via CUDA IPC. Each process has its own execution context and RNG.
        bindings = []
        for slot, exp in enumerate(replicas):
            with torch.cuda.device(slot):
                torch.cuda.synchronize()
            for j in range(2):
                conn, other = ctx.Pipe()
                proc = ctx.Process(
                    target=worker,
                    args=(other, slot, run.args.domain, run.out, slot * 2 + j),
                    daemon=True,
                )
                proc.start()
                other.close()
                self.workers[conn] = proc
                bindings.append((conn, exp))
        atexit.register(self.close)
        for conn, exp in bindings:
            conn.send(exp.student.state_dict())
        for c in self.workers:
            self.recv(c)

    def recv(self, c):
        while not c.poll(3):
            if not self.workers[c].is_alive():
                raise RuntimeError(f"worker exited {self.workers[c].exitcode}")
        status, value = c.recv()
        if status != "ok":
            raise RuntimeError(str(value))
        return value

    def map(self, jobs):
        import torch

        for slot in range(2 if self.run.peer else 1):
            with torch.cuda.device(slot):
                torch.cuda.synchronize()
        results = [None] * len(jobs)
        it = iter(enumerate(jobs))
        pending = {}

        def send(c):
            item = next(it, None)
            if item is not None:
                i, msg = item
                c.send(msg)
                pending[c] = i

        for c in self.workers:
            send(c)
        while pending:
            for c in wait(list(pending), timeout=5):
                val, usage = self.recv(c)
                results[pending.pop(c)] = val
                for rt, diff in zip((self.run.base, self.run.writer_runtime), usage):
                    for k, v in diff.items():
                        rt.usage[k] += v
                send(c)
            for c in pending:
                if not self.workers[c].is_alive():
                    raise RuntimeError("worker stopped")
        return results

    def release(self):
        for c in self.workers:
            c.send(dict(op="release"))
        for c in self.workers:
            self.recv(c)

    def close(self):
        for c, p in self.workers.items():
            try:
                c.send(None)
            except OSError:
                pass
        for c, p in self.workers.items():
            p.join(4)
            if p.is_alive():
                p.terminate()
                p.join(3)
            c.close()
        self.workers.clear()
