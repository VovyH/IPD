import os
from transformers import AutoTokenizer
import torch
from typing import List
from vllm import LLM, SamplingParams

MODEL_DICT = {
    "llama3.1_8B": "meta-llama/Meta-Llama-3.1-8B-Instruct",
    "llama3.2_3B": "meta-llama/Llama-3.2-3B-Instruct",
    "Qwen2.5_7B": "Qwen/Qwen2.5-7B-Instruct",
    "Qwen3-8B": os.path.join(os.environ.get("PROMPT_DISTILL_MODEL_ROOT", "/data/wuyuhang/projects/models/backbone"), "Qwen3-8B"),
    "Qwen3-0.6B": os.path.join(os.environ.get("PROMPT_DISTILL_MODEL_ROOT", "/data/wuyuhang/projects/models/backbone"), "Qwen3-0.6B"),
}


class VLLM:
    def __init__(
        self,
        model_name: str,
        temperature: float,
        max_model_len: int = 16384,
        dtype: str = "float16",
        num_gpus: int = torch.cuda.device_count(),
        gpu_memory_utilization: float = 0.40,
        **kwargs,
    ):
        self.model_name = self._get_model_name(model_name)
        self.temperature = temperature
        self.params = self._create_sampling_params(max_model_len)
        self.tokenizer = self._initialize_tokenizer()
        self.model = self._initialize_model(max_model_len, dtype, num_gpus, gpu_memory_utilization)

    def _get_model_name(self, model_name: str) -> str:
        if model_name in MODEL_DICT:
            return MODEL_DICT[model_name]
        raise ValueError(f"Model {model_name} not supported.")

    def _create_sampling_params(self, max_model_len: int) -> SamplingParams:
        return SamplingParams(
            temperature=self.temperature,
            max_tokens=1024 if self.temperature > 0 else 512,
            skip_special_tokens=True,
            detokenize=True,
        )

    def _initialize_tokenizer(self) -> AutoTokenizer:
        tokenizer = AutoTokenizer.from_pretrained(self.model_name, trust_remote_code=True, truncate=True, padding=True)
        tokenizer.pad_token = tokenizer.eos_token
        return tokenizer

    def _initialize_model(
        self,
        max_model_len: int,
        dtype: str,
        num_gpus: int,
        gpu_memory_utilization: float,
    ) -> LLM:
        return LLM(
            model=self.model_name,
            tokenizer=self.model_name,
            max_model_len=max_model_len,
            dtype=dtype,
            trust_remote_code=True,
            tensor_parallel_size=1,
            enforce_eager=True,
            enable_prefix_caching=False,
            max_num_seqs=64,
            max_num_batched_tokens=4096,
            seed=int(os.environ.get("REPRO_SEED", "42")),
            gpu_memory_utilization=0.32 if "8B" in self.model_name else 0.15,
        )

    def batch_forward_func(self, batch_prompts, use_tqdm=True) -> List[str]:
        batch_prompts = self.prepare_batch_prompts(batch_prompts)
        request_outputs = self.model.generate(batch_prompts, self.params, use_tqdm=use_tqdm)
        return self.postprocess_output(request_outputs)

    def generate(self, prompt: str) -> str:
        input = self.tokenizer.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        from writer_context import fit_writer_input
        ids = self.tokenizer.encode(input, add_special_tokens=False)
        if len(ids) > 16384 - 1024:
            input = {"prompt_token_ids": fit_writer_input(ids)}
        request_outputs = self.model.generate([input], self.params)
        return self.postprocess_output(request_outputs)[0]

    def postprocess_output(self, request_outputs) -> List[str]:
        return [output.outputs[0].text for output in request_outputs]

    def prepare_batch_prompts(self, batch_prompts) -> List[str]:
        return [
            self.tokenizer.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            for prompt in batch_prompts
        ]
