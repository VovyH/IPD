from pathlib import Path
from transformers import AutoTokenizer, Qwen3_5ForCausalLM
from peft import LoraConfig, get_peft_model
import torch
import os

MODEL = os.environ.get("IPD_SELF_MODEL", str(Path.home() / "models" / "Qwen3.5-9B"))


def load(device="cuda"):
    m, info = Qwen3_5ForCausalLM.from_pretrained(
        MODEL,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        local_files_only=True,
        output_loading_info=True,
    )
    assert not any(
        info.get(k) for k in ("missing_keys", "mismatched_keys", "error_msgs")
    ), info
    return get_peft_model(
        m.to(device),
        LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0,
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
            bias="none",
            task_type="CAUSAL_LM",
        ),
    ).eval()


if __name__ == "__main__":
    torch.manual_seed(42)
    print(torch.cuda.get_device_properties(0), flush=True)
    m = load()
    tok = AutoTokenizer.from_pretrained(MODEL)
    ids = tok.apply_chat_template(
        [dict(role="user", content="What is two plus two?")],
        enable_thinking=False,
        add_generation_prompt=True,
        return_dict=False,
        return_tensors="pt",
    ).cuda()
    with torch.no_grad():
        out = m.generate(
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            max_new_tokens=8,
            do_sample=False,
        )
    print("greedy", tok.decode(out[0, ids.shape[1] :]), flush=True)
    loss = m(ids, labels=ids, use_cache=False).loss
    loss.backward()
    grad = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
    assert torch.isfinite(loss) and 0 < grad < float("inf")
    print("9B gradient smoke OK", loss.item(), grad.item(), flush=True)
