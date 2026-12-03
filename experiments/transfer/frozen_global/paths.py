"""Artifact directory shared by the frozen-base Global evaluation tools."""
from pathlib import Path

RESULTS_DIR = Path(__file__).resolve().parents[3] / "results/ipd/Qwen3-0.6B/global/frozen_base"
