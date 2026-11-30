"""Run subject to the completed-prior-stage barrier. One persistent lane per GPU."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parent
FIRST=ROOT.parent
os.chdir(ROOT)


def await_files(files):
    while not all(f.is_file() and f.stat().st_size for f in files):
        time.sleep(30)


def result(stage,arm,seed):
    return ROOT/"runs"/stage/f"{arm}_seed{seed}"/"result.json"


def verify(stage, arm, seed):
    folder=result(stage,arm,seed).parent
    r=json.loads((folder/"result.json").read_text())
    manifest=json.loads((ROOT/"manifests"/stage/f"seed{seed}.json").read_text())
    assert manifest==json.loads((folder/"data_manifest.json").read_text())
    assert set(r["targets"]["original_U0"])=={n for n,v in manifest.items() if "test" in v}
    for task,t in r["targets"]["original_U0"].items():
        assert len(t["predictions"])==len(manifest[task]["test"])
        assert len(r["targets"]["fixed_10UP"][task]["details"])==10
    for f in folder.glob("batches_*.json"):
        v=json.loads(f.read_text())
        for task, record in v["draws"].items():
            labels,draws=record["labels"],record["indices"]
            assert all(len(x)==len(set(x))==4 for x in draws)
            if arm=="cluster":
                assert all(len({labels[i] for i in x})==4 for x in draws)
            assert len(draws)==(10 if stage=="ner" else 2)


def run_lane(lane):
    seed=42+lane
    env=os.environ.copy()
    env.update(CUDA_DEVICE_ORDER="PCI_BUS_ID",CUDA_VISIBLE_DEVICES=str(lane),
               CUDA_HOME="/usr/local/cuda-12.8",PROMPT_DISTILL_MODEL_ROOT="/workspace/projects/models/backbone",
               OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",
               PATH="/opt/venv/bin:/usr/local/cuda-12.8/bin:"+env["PATH"],
               LD_LIBRARY_PATH="/usr/local/cuda-12.8/compat:/usr/local/cuda-12.8/lib64:/opt/venv/lib/python3.12/site-packages/torch/lib:"+env.get("LD_LIBRARY_PATH",""))
    await_files([FIRST/"logs"/f"{d}_{s}.done" for d in ("medmcqa","bigbench","grounding","review")
                 for s in (42,43,44)])
    for stage in ("ner","global"):
        if stage=="global":
            await_files([ROOT/"logs"/f"ner_{a}_{s}.done" for a in ("random","cluster") for s in (42,43,44)])
        for arm in ("random","cluster"):
            if not result(stage,arm,seed).exists():
                with (ROOT/"logs"/f"{stage}_{arm}_{seed}.log").open("a") as out:
                    subprocess.run([sys.executable,"-u","run_transfer.py",stage,arm,str(seed)],
                                   env=env,stdout=out,stderr=out,check=True)
            verify(stage,arm,seed)
            (ROOT/"logs"/f"{stage}_{arm}_{seed}.done").write_text(str(time.time()))

if __name__=="__main__":
    lane=int(sys.argv[1])
    lock=(ROOT/"logs"/f"queue{lane}.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    run_lane(lane)
