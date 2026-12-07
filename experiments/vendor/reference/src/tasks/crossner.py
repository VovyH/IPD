"""CrossNER (text-span JSON): entity extraction with exact-set & micro-F1."""
import json
import re
from .base_task import BaseTask

INVALID = "INVALID_NER_JSON"


def parse_entities(text: str):
    try:
        m = re.search(r"\{.*\}", text, flags=re.S)
        raw = m.group(0) if m else text
        d = json.loads(raw)
        if not isinstance(d, dict) or "entities" not in d or not isinstance(d["entities"], list):
            return None
        ents = set()
        for e in d["entities"]:
            if not isinstance(e, (list, tuple)) or len(e) != 2:
                return None
            ent_text, ent_type = e
            if not isinstance(ent_text, str) or not isinstance(ent_type, str):
                return None
            ent_text = ent_text.strip()
            ent_type = ent_type.strip().lower()
            if not ent_text or not ent_type:
                return None
            ents.add((ent_text, ent_type))
        return ents
    except (ValueError, TypeError):
        return None


def canonical_entities(ents: set[tuple[str, str]]) -> str:
    return json.dumps(
        {"entities": [list(e) for e in sorted(ents)]},
        ensure_ascii=False,
        separators=(",", ":"),
    )


class CrossNER(BaseTask):
    def __init__(self, *args, benchmark="crossner", **kwargs):
        super().__init__(*args, benchmark=benchmark, **kwargs)

    def _get_task_initial_prompt(self):
        base = "Extract all named entities from the text using only the allowed entity types."
        suffix = '\n{question}\nReturn only JSON of the form {"entities":[["entity_text","type"]]}. Use {"entities":[]} if none.'
        return base + suffix, base, suffix

    def clean_response(self, response: str) -> str:
        s = response.strip()
        if s.startswith("```"):
            s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s).strip()
        if s.startswith("<answer>") and s.endswith("</answer>"):
            s = s[8:-9].strip()
        ents = parse_entities(s)
        return INVALID if ents is None else canonical_entities(ents)

    def cal_correct(self, preds, labels):
        out = []
        for p, g in zip(preds, labels):
            pe, ge = parse_entities(p), parse_entities(g)
            if pe is None or ge is None:
                out.append(0)
            elif not pe and not ge:
                out.append(1)
            else:
                tp = len(pe & ge)
                f1 = (2.0 * tp) / (len(pe) + len(ge))
                out.append(int(f1 >= 0.5))
        return out

    def entity_counts(self, preds, labels):
        tp = fp = fn = invalid = 0
        for p, g in zip(preds, labels):
            gold = parse_entities(g)
            assert gold is not None, "Invalid gold JSON"
            pred = parse_entities(p)
            if pred is None:
                invalid += 1
                fn += len(gold)
                continue
            tp += len(pred & gold)
            fp += len(pred - gold)
            fn += len(gold - pred)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
        return {"tp": tp, "fp": fp, "fn": fn, "precision": prec, "recall": rec, "micro_f1": f1, "invalid": invalid}

    def cal_metric(self, preds, labels):
        return self.entity_counts(preds, labels)["micro_f1"]
