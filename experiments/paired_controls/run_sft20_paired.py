import argparse, json, math, os, random, sys, time
from pathlib import Path
from statistics import mean

import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest

PROJECT2 = Path('/data/wuyuhang/projects/project-2')
REPO = PROJECT2 / 'IPD'
sys.path[:0] = [str(REPO), str(REPO / 'experiments/vendor/reference'), str(REPO / 'experiments/paired_controls')]

from train_fast_ipd import BASE_06B, DOMAIN_DIRS, S0, digest, encode_chat, load_rows, read_json, runpath

STEPS = 20
LR = 5e-6

def run_one(domain, seed, tok, engine, lora_id_ref, ipd_runs, out_root):
    out_dir = out_root / domain / f'seed{seed}'
    out_dir.mkdir(parents=True, exist_ok=True)
    res_file = out_dir / 'result.json'
    if res_file.exists():
        print(f'[SKIP] {domain} seed{seed} already exists', flush=True)
        return read_json(res_file)

    ipd_adapter = ipd_runs / domain / f'seed{seed}' / 'adapters' / 'final'
    if not (ipd_adapter / 'adapter_model.safetensors').exists():
        raise FileNotFoundError(f'Missing IPD adapter: {ipd_adapter}')

    train_map = load_rows(domain, seed, 'train')
    sb_file = runpath(domain, seed) / 'source_batches.json'
    if sb_file.exists():
        batches = read_json(sb_file)
    else:
        rng = random.Random(seed + 1000)
        q2task = {digest(r['question']): t for t, (_, rows) in train_map.items() for r in rows}
        all_rows = [r for _, rows in train_map.values() for r in rows]
        rng.shuffle(all_rows)
        batches = []
        for s in range(STEPS):
            start = (s * 16) % len(all_rows)
            b = (all_rows + all_rows)[start:start+16]
            batches.append([{'task': q2task[digest(r['question'])], 'question_hash': digest(r['question'])} for r in b])

    by_hash = {digest(r['question']): (t, impl, r) for t, (impl, rows) in train_map.items() for r in rows}
    batches = batches[:STEPS]

    def build_pair(impl, row):
        p_ids = encode_chat(tok, S0, impl.initial_prompt.replace('{question}', row['question']))
        label = row.get('answer', row.get('answers'))
        if isinstance(label, list):
            label = next(str(x) for x in label if str(x).strip())
        target = f'<answer>{str(label).strip()}</answer>'
        t_ids = tok.encode(target, add_special_tokens=False) + [tok.eos_token_id]
        f_ids = p_ids + t_ids
        labels = [-100] * len(p_ids) + t_ids
        return torch.tensor(f_ids, dtype=torch.long), torch.tensor(labels, dtype=torch.long)

    def train_arm(arm_name, init_adapter_dir):
        t0 = time.perf_counter()
        base_m = AutoModelForCausalLM.from_pretrained(BASE_06B, dtype=torch.bfloat16, attn_implementation='sdpa').to('cuda')
        if init_adapter_dir is not None:
            m = PeftModel.from_pretrained(base_m, str(init_adapter_dir), is_trainable=True)
        else:
            lcfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias='none', task_type='CAUSAL_LM', target_modules='all-linear')
            m = get_peft_model(base_m, lcfg)
        m.train()
        opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=LR, weight_decay=0.01)
        step_losses = []
        for s_idx, b in enumerate(batches):
            opt.zero_grad()
            total_loss = 0.0
            n_items = len(b)
            for item in b:
                task, impl, row = by_hash[item['question_hash']]
                ids, lbls = build_pair(impl, row)
                ids, lbls = ids.unsqueeze(0).to('cuda'), lbls.unsqueeze(0).to('cuda')
                out = m(input_ids=ids, labels=lbls)
                loss = out.loss / n_items
                loss.backward()
                total_loss += float(out.loss.detach().cpu())
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            step_losses.append(total_loss / n_items)
        train_sec = time.perf_counter() - t0
        save_dir = out_dir / arm_name
        m.save_pretrained(str(save_dir))
        del m, base_m, opt
        torch.cuda.empty_cache()

        test_map = load_rows(domain, seed, 'test')
        sp = SamplingParams(temperature=0.0, max_tokens=2048)
        lora_id_ref[0] += 1
        lora_req = LoRARequest(f'{arm_name}_{domain}_{seed}', lora_id_ref[0], str(save_dir))
        task_scores = {}
        for task, (impl, rows) in test_map.items():
            prompts = [{'prompt_token_ids': encode_chat(tok, S0, impl.initial_prompt.replace('{question}', r['question']))} for r in rows]
            outs = engine.generate(prompts, sp, lora_request=lora_req, use_tqdm=False)
            preds = [o.outputs[0].text for o in outs]
            cleaned = impl.batch_clean_responses(preds)
            golds = [r['answer'] for r in rows]
            correct = list(map(int, impl.cal_correct(cleaned, golds)))
            task_scores[task] = sum(correct) / len(rows)
        return {
            'step_losses': step_losses,
            'step1_loss': step_losses[0],
            'mean_loss': mean(step_losses),
            'final5_loss': mean(step_losses[-5:]),
            'train_sec': train_sec,
            'task_scores': task_scores,
            'domain_mean_percent': mean(task_scores.values()) * 100.0,
        }

    direct_res = train_arm('direct_sft20', None)
    ipd_res = train_arm('ipd_sft20', ipd_adapter)
    res = {'domain': domain, 'seed': seed, 'steps': STEPS, 'direct_sft20': direct_res, 'ipd_sft20': ipd_res}
    with open(res_file, 'w') as f:
        json.dump(res, f, indent=2)
    print(f'[{domain} s{seed}] Direct SFT(20): step1={direct_res["step1_loss"]:.4f} mean={direct_res["mean_loss"]:.4f} final5={direct_res["final5_loss"]:.4f} acc={direct_res["domain_mean_percent"]:.2f}% | IPD+SFT(20): step1={ipd_res["step1_loss"]:.4f} mean={ipd_res["mean_loss"]:.4f} final5={ipd_res["final5_loss"]:.4f} acc={ipd_res["domain_mean_percent"]:.2f}%', flush=True)
    return res

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ipd-runs', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--domains', nargs='+', default=['amazon', 'medmcqa', 'bigbench'])
    ap.add_argument('--seeds', type=int, nargs='+', default=[42])
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(BASE_06B)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    engine = LLM(
        model=str(BASE_06B), dtype='bfloat16', enable_lora=True, max_lora_rank=16,
        max_loras=2, max_cpu_loras=4, gpu_memory_utilization=0.15, max_model_len=8192,
        enable_prefix_caching=False, enforce_eager=True, generation_config='vllm', seed=args.seeds[0],
    )
    lora_id_ref = [100]
    ipd_runs = Path(args.ipd_runs)
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    for d in args.domains:
        for s in args.seeds:
            run_one(d, s, tok, engine, lora_id_ref, ipd_runs, out_root)

if __name__ == '__main__':
    main()
