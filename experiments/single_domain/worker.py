"""One persistent in-container worker per GPU/domain; fail visibly, never skip a failed job."""

import argparse
import fcntl
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(path)


def terminate_group(pid):
    """Only reap the session created for this worker's child job."""
    try:
        os.killpg(pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    time.sleep(2)
    try:
        os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--domain", required=True)
    p.add_argument("--gpu", required=True)
    a = p.parse_args()
    (ROOT / "queue").mkdir(exist_ok=True)
    (ROOT / "logs").mkdir(exist_ok=True)
    lock = (ROOT / "queue" / f"{a.domain}.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    statepath = ROOT / "queue" / f"{a.domain}.json"
    state = (
        json.loads(statepath.read_text())
        if statepath.exists()
        else {"domain": a.domain, "gpu_uuid": a.gpu, "jobs": {}}
    )
    state.update(pid=os.getpid(), status="running", python=sys.executable)
    numeric_gpu = a.gpu
    if a.gpu.startswith("GPU-"):
        inventory = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=pci.bus_id,uuid", "--format=csv,noheader"],
            text=True,
        )
        devices = sorted(line.strip().split(", ") for line in inventory.splitlines())
        numeric_gpu = str([uuid for bus, uuid in devices].index(a.gpu))
    env = os.environ.copy()
    env.update(
        CUDA_VISIBLE_DEVICES=numeric_gpu,
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        PROMPT_DISTILL_MODEL_ROOT="/workspace/projects/models/backbone",
        TOKENIZERS_PARALLELISM="false",
        VLLM_WORKER_MULTIPROC_METHOD="spawn",
        PYTHONDONTWRITEBYTECODE="1",
    )
    for job in json.loads((ROOT / "queue/plan.json").read_text())[a.domain]:
        key = job["id"]
        if state["jobs"].get(key, {}).get("status") == "complete":
            continue
        if state["jobs"].get(key, {}).get("status") == "failed":
            state["status"] = "failed"
            save(statepath, state)
            return
        command = [sys.executable] + job["args"]
        log = ROOT / "logs" / f"{a.domain}_{key}.log"
        state["current"] = key
        state["jobs"][key] = {
            "status": "running",
            "started": time.time(),
            "command": command,
            "log": str(log),
        }
        save(statepath, state)
        with log.open("a") as f:
            child = subprocess.Popen(
                command,
                cwd=ROOT,
                env=dict(env, PYTHONHASHSEED=str(job.get("seed", 42))),
                stdout=f,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            state["jobs"][key]["pid"] = child.pid
            save(statepath, state)
            fatal_seen = False
            log_offset = 0
            stall_limit = int(env.get("BENCH_STALL_SECONDS", "1800"))
            exception_grace = int(env.get("BENCH_EXCEPTION_GRACE_SECONDS", "90"))
            poll_seconds = float(env.get("BENCH_POLL_SECONDS", "15"))
            while child.poll() is None:
                with log.open(errors="replace") as reader:
                    reader.seek(log_offset)
                    new_output = reader.read()
                    log_offset = reader.tell()
                fatal_seen = (
                    fatal_seen or "Traceback (most recent call last):" in new_output
                )
                silent = time.time() - log.stat().st_mtime
                state["heartbeat"] = time.time()
                state["jobs"][key]["last_log_epoch"] = log.stat().st_mtime
                if (fatal_seen and silent > exception_grace) or silent > stall_limit:
                    reason = (
                        "fatal traceback followed by stalled exit"
                        if fatal_seen
                        else "no log progress for stall limit"
                    )
                    state["jobs"][key]["failure_reason"] = reason
                    terminate_group(child.pid)
                    child.wait(timeout=15)
                    break
                save(statepath, state)
                time.sleep(poll_seconds)
            rc = child.returncode
        # Successful jobs may also leave runtime children; never overlap the next job.
        terminate_group(child.pid)
        state["jobs"][key].update(
            status="complete" if rc == 0 else "failed",
            exit_code=rc,
            finished=time.time(),
        )
        if rc:
            state["status"] = "failed"
            save(statepath, state)
            return
        save(statepath, state)
    state["status"] = "complete"
    state["finished"] = time.time()
    save(statepath, state)


if __name__ == "__main__":
    main()
