"""Single-domain paths, training budget and batch selection."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def prompt_domain(data, task):
    return data.domain


def source_label_count(experiment):
    return 4 * experiment.args.train_size


def batch_schedule(experiment, system, prompts, block_seed):
    from prompt_distill.cluster_batches import batch_schedule as domain_batches

    return domain_batches(experiment, system, prompts, block_seed)
