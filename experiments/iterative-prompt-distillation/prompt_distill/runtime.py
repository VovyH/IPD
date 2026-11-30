from pathlib import Path


class Runtime:
    def __init__(self, model, fraction, seed, lora=False):
        from transformers import AutoTokenizer
        from vllm import LLM

        self.tokenizer = AutoTokenizer.from_pretrained(str(model))
        self.llm = LLM(
            model=str(model),
            tokenizer=str(model),
            dtype="float16",
            max_model_len=16384,
            gpu_memory_utilization=fraction,
            max_num_batched_tokens=4096,
            max_num_seqs=64,
            enable_prefix_caching=False,
            enable_lora=lora,
            max_lora_rank=16,
            max_loras=1,
            max_cpu_loras=2,
            enforce_eager=True,
            seed=seed,
        )
        self.adapter = None
        self.adapter_id = 0
        self.seed = seed
        self.calls = 0
        self.usage = {"calls": 0, "sequences": 0, "input_tokens": 0, "output_tokens": 0}

    def use_adapter(self, path):
        from vllm.lora.request import LoRARequest

        if self.adapter is not None:
            self.llm.llm_engine.remove_lora(self.adapter.lora_int_id)
        self.adapter = None
        if path is not None:
            self.adapter_id += 1
            self.adapter = LoRARequest(
                f"adapter_{self.adapter_id}", self.adapter_id, str(Path(path).resolve())
            )

    def encode(self, system, user):
        return self.tokenizer.apply_chat_template(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
        )

    def complete(self, token_prompts, temperature=0, max_tokens=64, seed=None):
        from vllm import SamplingParams

        params = SamplingParams(
            temperature=temperature,
            max_tokens=max_tokens,
            seed=seed,
            skip_special_tokens=True,
        )
        outputs = self.llm.generate(
            [{"prompt_token_ids": x} for x in token_prompts],
            params,
            lora_request=self.adapter,
            use_tqdm=False,
        )
        self.usage["calls"] += 1
        self.usage["sequences"] += len(token_prompts)
        self.usage["input_tokens"] += sum(map(len, token_prompts))
        self.usage["output_tokens"] += sum(len(o.outputs[0].token_ids) for o in outputs)
        return outputs

    def generate(self, messages):
        self.calls += 1
        ids = self.tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, enable_thinking=False
        )
        return (
            self.complete(
                [ids], temperature=1, max_tokens=1024, seed=self.seed + self.calls
            )[0]
            .outputs[0]
            .text
        )
