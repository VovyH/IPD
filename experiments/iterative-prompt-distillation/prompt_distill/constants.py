import os
from pathlib import Path

S0 = "You are a helpful assistant."
SUFFIX = "<Question>{question}</Question>\nAt the end present your answer in <answer> and </answer>."
U0 = "Predict the customer's rating from 1 to 5." + SUFFIX
SOURCES = ["beauty", "game", "baby", "office"]
TARGETS = ["electronics", "pet", "sports"]
MODEL_ROOT = Path(
    os.environ.get("PROMPT_DISTILL_MODEL_ROOT", "/workspace/projects/models/backbone")
)
