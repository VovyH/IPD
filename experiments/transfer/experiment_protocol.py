"""CrossNER and Global paths, training budget and batch selection."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def prompt_domain(data, task):
    return data.task_domains[task]


def source_label_count(experiment):
    return len(experiment.data.flat)


def batch_schedule(experiment, system, prompts, block_seed):
    from run_transfer import schedules

    return schedules(experiment, system, prompts, block_seed)
