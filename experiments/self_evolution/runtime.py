from contextlib import nullcontext
from types import SimpleNamespace
import torch
from transformers import AutoTokenizer
from model import MODEL
from writer_context import fit_writer_input


def chunks(rows, size):
    for start in range(0, len(rows), size):
        yield from bounded(rows[start : start + size])


def bounded(group):
    if len(group) > 1 and len(group) * max(map(len, group)) > 16384:
        half = len(group) // 2
        yield from bounded(group[:half])
        yield from bounded(group[half:])
    else:
        yield group


class Runtime:
    def __init__(self, model, answer_tokens=512):
        self.model = model
        self.answer_tokens = answer_tokens
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
        self.seed = 42
        self.calls = 0
        self.usage = dict(calls=0, sequences=0, input_tokens=0, output_tokens=0)
        self.enabled = True
        self.path = None

    def use_adapter(self, path):
        # Experiment.run/restore puts the corresponding snapshot in this shared student.
        self.enabled = path is not None
        self.path = path

    def messages(self, msgs):
        return self.tokenizer.apply_chat_template(
            msgs,
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
            return_dict=False,
        )

    def encode(self, system, user):
        return self.messages(
            [dict(role="system", content=system), dict(role="user", content=user)]
        )

    def generate(self, messages):
        self.calls += 1
        ids = fit_writer_input(self.messages(messages))
        return (
            self.complete([ids], temperature=1, max_tokens=1024, seed=42 + self.calls)[
                0
            ]
            .outputs[0]
            .text
        )

    @torch.inference_mode()
    def complete(self, prompts, temperature=0, max_tokens=None, seed=None):
        limit = max_tokens or self.answer_tokens
        assert prompts and all(0 < len(p) <= 16384 - limit for p in prompts)
        if seed is not None:
            torch.cuda.manual_seed(seed)
        self.model.eval()
        eos = self.model.generation_config.eos_token_id
        endings = {eos} if isinstance(eos, int) else set(eos)
        pad = self.tokenizer.pad_token_id
        opts = dict(
            max_new_tokens=limit,
            do_sample=temperature > 0,
            pad_token_id=pad,
            top_k=0,
            top_p=1.0,
            temperature=temperature or 1.0,
            repetition_penalty=1.0,
            use_cache=True,
        )
        results = []
        with nullcontext() if self.enabled else self.model.disable_adapter():
            for batch in chunks(prompts, 25 if temperature else 50):
                width = max(map(len, batch))
                ids = torch.tensor(
                    [[pad] * (width - len(x)) + x for x in batch], device="cuda"
                )
                mask = torch.tensor(
                    [[0] * (width - len(x)) + [1] * len(x) for x in batch],
                    device="cuda",
                )
                out = self.model.generate(input_ids=ids, attention_mask=mask, **opts)
                for row in out[:, width:].tolist():
                    end = next(
                        (i + 1 for i, t in enumerate(row) if t in endings), len(row)
                    )
                    tokens = row[:end]
                    text = self.tokenizer.decode(tokens, skip_special_tokens=True)
                    results.append(
                        SimpleNamespace(
                            outputs=[SimpleNamespace(text=text, token_ids=tokens)]
                        )
                    )
        self.usage["calls"] += 1
        self.usage["sequences"] += len(prompts)
        self.usage["input_tokens"] += sum(map(len, prompts))
        self.usage["output_tokens"] += sum(len(x.outputs[0].token_ids) for x in results)
        return results
