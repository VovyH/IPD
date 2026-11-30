"""Stop after a complete source-optimization round without strict improvement."""

import math


def early_stop_decision(history, enabled=True):
    if not enabled:
        return None
    for previous, current in zip(history, history[1:]):
        if current["round"] != previous["round"] + 1:
            raise ValueError("Round history must be consecutive")
        old, new = previous["selection"]["mean"], current["selection"]["mean"]
        if not (math.isfinite(old) and math.isfinite(new)):
            raise ValueError("Source selection scores must be finite")
        if new <= old + 1e-12:
            return {
                "reason": "no_strict_source_improvement",
                "stopped_after_round": current["round"],
                "previous_round": previous["round"],
                "previous_source_score": old,
                "current_source_score": new,
            }
    return None
