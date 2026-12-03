import hashlib, json, os, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK = Path(os.environ.get("IPD_SELF_WORK", HERE / "work")).resolve()
FOLLOW = HERE.parent / "transfer"
sys.path.insert(0, str(FOLLOW))

from run_transfer import TransferData, SPECS
from common import DomainData, dump
from experiment_protocol import ROOT
from prompt_distill.constants import S0
from prompt_distill.cluster_batches import batch_schedule as domain_schedule

MANIFEST_DIGESTS = {
    "review": "ea416fbd3465c2aa2f08ccc743cf8fd2e9ad56ed8c6605b4832ecdd2f7046a48",
    "global": "f045a4aed802304cbcdde9a285965a8658f7026cb380d5e770475b89f5a43bbd",
    "bigbench": "745f7b4faa4e2a6e3956808f36ddbefe3636d475d87ef0f4b0d7264d0d277218",
    "medmcqa": "596e6077a45a63b7180601a13062737c410ac0a9d66a6a7ff19c8cef1a5531cb",
    "grounding": "9e72ab33a17824b12a03e2bc2a4d52248102659321eb15471023a5a8806bafe9",
}


def dataset(domain):
    if domain == "global":
        data = TransferData(domain, 42, 50)
    else:
        import common

        common.DOMAINS[domain] = SPECS[domain]
        data = DomainData(domain, 42, 50)
        data.task_domains = {name: domain for name in data.sources + data.targets}
    digest = hashlib.sha256(
        json.dumps(data.manifest, sort_keys=True).encode()
    ).hexdigest()
    if digest != MANIFEST_DIGESTS[domain]:
        raise ValueError(
            f"{domain}: source/target sample IDs differ from the archived run"
        )
    for task in data.targets:
        prompts = json.loads(
            (
                ROOT
                / "evaluation_prompts"
                / data.task_domains[task]
                / f"up_for_unseen_gen_{task}.json"
            ).read_text()
        )
        assert len(prompts) >= 10
    return data
