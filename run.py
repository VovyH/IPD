#!/usr/bin/env python3
"""Unified CLI dispatcher for IPD and all baseline/comparison experiments.

Delegates directly to the verified experiment scripts so numerical protocols
remain 100% faithful to the archived paper results while providing a single,
consistent entry point for comparison and reproduction.
"""
import argparse
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def dispatch(cmd: list[str], cwd: Path, dry_run: bool) -> int:
    rendered = " ".join(shlex.quote(x) for x in cmd)
    print(f"[run.py] cwd={cwd}\n[run.py] cmd={rendered}", flush=True)
    if dry_run:
        return 0
    return subprocess.call(cmd, cwd=str(cwd))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="run.py",
        description="Unified entry point for IPD, MetaSPO, GEPA, LoRA-SFT, GRPO, and 9B self-evolution experiments.",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the exact underlying command and exit without executing.",
    )
    sub = p.add_subparsers(dest="suite", required=True)

    # 1. Review Analysis (0.6B + 8B)
    p_rev = sub.add_parser("review", help="Review Analysis IPD (0.6B student + 8B writer).")
    p_rev.add_argument("--sampling", choices=["cluster", "random"], default="cluster")
    p_rev.add_argument("--seed", type=int, default=42)
    p_rev.add_argument("--out", required=True)

    # 2. Single-domain benchmark (Medical / Reasoning / Grounding, 0.6B + 8B)
    p_dom = sub.add_parser("domain", help="Single-domain 0.6B comparison (IPD / MetaSPO / GEPA / SFT / Baseline).")
    p_dom.add_argument("--domain", choices=["medmcqa", "bigbench", "grounding"], required=True)
    p_dom.add_argument(
        "--method",
        choices=["ipd", "metaspo_eval", "gepa", "sft", "baseline", "smoke"],
        required=True,
    )
    p_dom.add_argument("--seed", type=int, choices=[42, 43, 44], default=42)

    # 3. Transfer (Global / CrossNER-AI, 0.6B + 8B)
    p_tr = sub.add_parser("transfer", help="Cross-task transfer 0.6B IPD (global / ner).")
    p_tr.add_argument("--domain", choices=["global", "ner"], required=True)
    p_tr.add_argument("--sampling", choices=["cluster", "random"], default="cluster")
    p_tr.add_argument("--seed", type=int, choices=[42, 43, 44], default=42)
    p_tr.add_argument("--preflight", action="store_true")

    # 4. Paired parameter-training controls (GRPO / IPD+LoRA / Direct LoRA, 0.6B)
    p_pc = sub.add_parser("paired", help="0.6B paired parameter-training controls (GRPO / LoRA).")
    p_pc.add_argument("--method", choices=["grpo", "lora"], required=True)
    p_pc.add_argument("--mode", choices=["train", "eval"], required=True)
    p_pc.add_argument("--domain", choices=["amazon", "medmcqa", "bigbench", "grounding"], required=True)
    p_pc.add_argument("--seed", type=int, choices=[42, 43, 44], default=42)

    # 5. Qwen3.5-9B self-evolution (IPD / MetaSPO / GEPA / Default)
    p_se = sub.add_parser("self-evolution", help="Qwen3.5-9B self-evolution comparison (seed 42, B50).")
    p_se.add_argument("--method", choices=["ipd", "metaspo", "gepa", "default"], required=True)
    p_se.add_argument(
        "--domain",
        choices=["review", "medmcqa", "bigbench", "grounding", "global"],
        default="global",
    )
    p_se.add_argument("--check", action="store_true", help="Run protocol check (metaspo/gepa).")
    p_se.add_argument("--mode", choices=["prepare", "work"], default="prepare", help="For --method default.")

    # 6. Summarize benchmark tables
    sub.add_parser("summarize", help="Rebuild benchmark summary tables from archived results.")

    return p


def main(argv=None) -> int:
    parser = build_parser()
    args, extra = parser.parse_known_args(argv)
    py = sys.executable

    if args.suite == "review":
        cmd = [
            py,
            str(ROOT / "train.py"),
            "--sampling",
            args.sampling,
            "--seed",
            str(args.seed),
            "--out",
            args.out,
            *extra,
        ]
        return dispatch(cmd, ROOT, args.dry_run)

    if args.suite == "domain":
        cmd = [
            py,
            str(ROOT / "experiments" / "single_domain" / "run.py"),
            "--domain",
            args.domain,
            "--method",
            args.method,
            "--seed",
            str(args.seed),
            *extra,
        ]
        return dispatch(cmd, ROOT / "experiments" / "single_domain", args.dry_run)

    if args.suite == "transfer":
        cmd = [
            py,
            str(ROOT / "experiments" / "transfer" / "run_transfer.py"),
            args.domain,
            args.sampling,
            str(args.seed),
        ]
        if args.preflight:
            cmd.append("--preflight")
        cmd.extend(extra)
        return dispatch(cmd, ROOT / "experiments" / "transfer", args.dry_run)

    if args.suite == "paired":
        cwd = ROOT / "experiments" / "paired_controls"
        if args.method == "grpo":
            cmd = [py, str(cwd / "train_grpo.py"), args.mode, args.domain, str(args.seed), *extra]
        else:
            if args.mode == "train":
                cmd = [py, str(cwd / "train_lora.py"), "train", args.domain, str(args.seed), *extra]
            else:
                cmd = [py, str(cwd / "train_lora.py"), "eval", args.domain, *extra]
        return dispatch(cmd, cwd, args.dry_run)

    if args.suite == "self-evolution":
        cwd = ROOT / "experiments" / "self_evolution"
        if args.method == "default":
            cmd = [py, str(cwd / "evaluate_default.py"), args.mode, *extra]
        else:
            script = cwd / f"train_{args.method}.py"
            cmd = [py, str(script), args.domain]
            if args.check:
                cmd.append("--check")
            cmd.extend(extra)
        return dispatch(cmd, cwd, args.dry_run)

    if args.suite == "summarize":
        cmd = [py, str(ROOT / "scripts" / "summarize_benchmarks.py"), *extra]
        return dispatch(cmd, ROOT, args.dry_run)

    parser.error(f"Unknown suite: {args.suite}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
