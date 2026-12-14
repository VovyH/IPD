#!/usr/bin/env python3
"""4x4 Joint IPD (v3 — Zero Truncation, Per-Task Independent Playbooks, Stratified Few-Shot & Dev):
  Work 1: IFEval (200 balanced RLVR-IFeval train -> 541 official full test)
  Work 2: BFCL v4 (200 clean AST ToolACE train -> 500 stratified official test: 238/119/143)
  Work 3: CrossNER (200 source train -> 431 official AI + 500 CoNLL-2003 = 931 test)
  Work 4: InstructUIE-RE (200 de-duplicated train -> 500 18-subset stratified test)
"""
import argparse
import collections
import json
import os
import random
import re
import sys
import time
import urllib.request
from pathlib import Path
from statistics import mean

import torch
import torch.nn.functional as F

if os.path.isdir('/opt/venv/lib/python3.12/site-packages'):
    sys.path.append('/opt/venv/lib/python3.12/site-packages')

from peft import LoraConfig, get_peft_model
from transformers import AutoTokenizer, Qwen3_5ForCausalLM

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / 'experiments/paired_controls'), str(REPO / 'experiments/vendor/reference')]

import run_promo_ifeval as ifeval_mod
import train_fast_ipd_4b_multibench as mb_mod
from src.tasks.crossner import parse_entities

DATA_4W = REPO / 'datasets/promo_4work'
DATA_PR = REPO / 'datasets/promo'
OUT_DIR = REPO / 'runs/promo-4work'
OUT_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_MODEL_4B = '/data/wuyuhang/projects/models/backbone/Qwen3.5-4B'
DEFAULT_MODEL_9B = '/data/wuyuhang/projects/models/backbone/Qwen3.5-9B'
S0 = 'You are a helpful assistant.'


# ---------- Work 2: BFCL v4 Task & Official-Style AST Verifier ----------
BFCL_U0 = (
    'You have access to the following tools (JSON schema):\n'
    '{tools}\n\n'
    'User request:\n{query}\n\n'
    'If one or more tools can fulfill the request with all required parameters present, return ONLY a JSON array of tool calls:\n'
    '[{"name": "<tool_name>", "arguments": {<param>: <value>, ...}}]\n'
    'If NO provided tool is relevant or required information is missing, return ONLY an empty JSON array: []\n'
    'Output raw JSON only with no explanation.'
)


def _norm_val(v):
    if isinstance(v, bool):
        return ('bool', v)
    if isinstance(v, (int, float)):
        return ('num', round(float(v), 4))
    if isinstance(v, str):
        s = v.strip().lower()
        try:
            return ('num', round(float(s), 4))
        except Exception:
            return ('str', re.sub(r'\s+', ' ', s))
    if isinstance(v, list):
        return ('list', tuple(_norm_val(x) for x in v))
    if isinstance(v, dict):
        return ('dict', tuple(sorted((str(k), _norm_val(val)) for k, val in v.items())))
    return ('other', str(v).strip().lower())


def parse_bfcl_output(text: str):
    s = text.strip()
    if s.startswith('```'):
        s = re.sub(r'^```(?:json)?\s*', '', s)
        s = re.sub(r'\s*```$', '', s).strip()
    for cand in [s] + re.findall(r'\[.*\]', s, re.S):
        try:
            obj = json.loads(cand)
            if isinstance(obj, list):
                calls = []
                for item in obj:
                    if isinstance(item, dict) and 'name' in item:
                        args = item.get('arguments', item.get('parameters', {}))
                        if isinstance(args, str):
                            try:
                                args = json.loads(args)
                            except Exception:
                                args = {}
                        if isinstance(args, dict):
                            calls.append((str(item['name']).strip(), args))
                    elif isinstance(item, dict) and len(item) == 1:
                        k, v = next(iter(item.items()))
                        if isinstance(v, dict):
                            calls.append((str(k).strip(), v))
                return calls
        except Exception:
            continue
    return None


def bfcl_is_correct(pred_text: str, ground_truth: list) -> int:
    parsed = parse_bfcl_output(pred_text)
    if parsed is None:
        return 0
    if len(ground_truth) == 0:
        return int(len(parsed) == 0)
    if len(parsed) != len(ground_truth):
        return 0
    used = set()
    for gt_call in ground_truth:
        gt_name, gt_args = next(iter(gt_call.items()))
        matched = False
        for pi, (pname, pargs) in enumerate(parsed):
            if pi in used:
                continue
            if pname != gt_name and pname.replace('.', '_') != gt_name.replace('.', '_'):
                continue
            ok = True
            for k, allowed_vals in gt_args.items():
                if not isinstance(allowed_vals, list):
                    allowed_vals = [allowed_vals]
                optional = any(x == '' for x in allowed_vals)
                if k not in pargs:
                    if not optional:
                        ok = False
                        break
                    continue
                pval_n = _norm_val(pargs[k])
                if not any(_norm_val(av) == pval_n for av in allowed_vals if av != ''):
                    ok = False
                    break
            if ok:
                used.add(pi)
                matched = True
                break
        if not matched:
            return 0
    return 1


def format_bfcl_prompt(item: dict) -> str:
    q_msg = item['question'][0][0]['content'] if isinstance(item['question'], list) else str(item['question'])
    tools_str = json.dumps(item['function'], ensure_ascii=False)
    return BFCL_U0.replace('{tools}', tools_str).replace('{query}', q_msg)


def format_bfcl_gold(ground_truth: list) -> str:
    if not ground_truth:
        return '[]'
    calls = []
    for g in ground_truth:
        fn, args = next(iter(g.items()))
        a = {}
        for k, v in args.items():
            if isinstance(v, list):
                non_empty = [vv for vv in v if vv != '']
                if non_empty:
                    a[k] = non_empty[0]
            else:
                a[k] = v
        calls.append({'name': fn, 'arguments': a})
    return json.dumps(calls, ensure_ascii=False)


# ---------- Continuous Scoring & Exact Diagnostics ----------
def score_item(item: dict, pred_text: str):
    """Returns (score_float in [0, 1], gold_diag_str)."""
    w = item['work']
    if w == 'ifeval':
        raw = item['raw']
        ok, ires = ifeval_mod.score_ifeval_item(raw, pred_text)
        kws = json.loads(raw['kwargs']) if isinstance(raw['kwargs'], str) else raw['kwargs']
        failed = [
            {'rule': iid, 'kwargs': kw}
            for iid, kw, passed in zip(raw['instruction_id_list'], kws, ires)
            if not passed
        ]
        diag = 'ALL PASSED' if ok else f'Failed constraints: {json.dumps(failed, ensure_ascii=False)}'
        return float(ok), diag

    if w == 'bfcl':
        raw = item['raw']
        ok = bfcl_is_correct(pred_text, raw['ground_truth'])
        gold_str = format_bfcl_gold(raw['ground_truth'])
        cat = raw.get('category', 'unknown')
        diag = f'Category={cat} | Gold JSON: {gold_str}'
        return float(ok), diag

    if w == 'crossner':
        impl = item['impl']
        gold = item['raw']['answer']
        cleaned = impl.batch_clean_responses([pred_text])[0]
        pe, ge = parse_entities(cleaned), parse_entities(gold)
        if pe is None or ge is None:
            f1 = 0.0
        elif not pe and not ge:
            f1 = 1.0
        else:
            tp = len(pe & ge)
            f1 = (2.0 * tp) / (len(pe) + len(ge))
        diag = f'Domain={item["subkey"]} | Gold JSON: {gold} | Pred F1={f1:.2f}'
        return float(f1), diag

    # instructuie_re
    impl = item['impl']
    gold = item['raw']['answer']
    cleaned_pred = impl.batch_clean_responses([pred_text])[0]
    cleaned_gold = impl.batch_clean_responses([gold])[0]
    pset, gset = set(cleaned_pred), set(cleaned_gold)
    if not pset and not gset:
        f1 = 1.0
    elif not pset or not gset:
        f1 = 0.0
    else:
        tp = len(pset & gset)
        f1 = (2.0 * tp) / (len(pset) + len(gset))
    diag = f'Subdataset={item["subkey"]} | Gold JSON: {gold} | Pred F1={f1:.2f}'
    return float(f1), diag


# ---------- Unified 4-Work Data Loader ----------
def load_all_4works(seed=42):
    if_train = json.loads((DATA_4W / 'ifeval_train_200.json').read_text())
    if_test = json.loads((DATA_PR / 'ifeval_test.json').read_text())

    bf_train = json.loads((DATA_4W / 'bfcl_train_200.json').read_text())
    bf_test = json.loads((DATA_4W / 'bfcl_v4_test_500.json').read_text())

    mb_train, mb_test = mb_mod.load_multibench_data(seed)
    ner_impl, _ = mb_train['crossner']
    re_impl, _ = mb_train['instructuie_re']

    # Load CrossNER 4 source domains explicitly with domain tag (for stratified dev & few-shot!)
    ner_train_items = []
    for dom in ('politics', 'science', 'music', 'literature'):
        rows = json.loads((REPO / f'datasets/crossner/{dom}.json').read_text())
        for r in rows:
            ner_train_items.append({
                'work': 'crossner',
                'subkey': dom,
                'user': ner_impl.initial_prompt.replace('{question}', r['question']),
                'raw': r,
                'impl': ner_impl,
            })

    re_raw_train = json.loads((DATA_4W / 'instructuie_re_train_200.json').read_text())
    re_train_items = []
    for r in re_raw_train:
        types_str = ', '.join(r['types'])
        q = f"Allowed relation types: {types_str}\nText: {r['sentence']}"
        triples = [[rel['head']['name'], rel['type'], rel['tail']['name']] for rel in r['relations']]
        fmt_r = {
            'question': q,
            'answer': json.dumps({'triples': triples}, ensure_ascii=False),
            'raw_relations': r['relations'],
            'dataset': r['dataset'],
        }
        re_train_items.append({
            'work': 'instructuie_re',
            'subkey': r['dataset'],
            'user': re_impl.initial_prompt.replace('{question}', q),
            'raw': fmt_r,
            'impl': re_impl,
        })

    train_4w = {
        'ifeval': [
            {'work': 'ifeval', 'subkey': r['instruction_id_list'][0], 'user': r['prompt'], 'raw': r}
            for r in if_train
        ],
        'bfcl': [
            {'work': 'bfcl', 'subkey': r['category'], 'user': format_bfcl_prompt(r), 'raw': r}
            for r in bf_train
        ],
        'crossner': ner_train_items,
        'instructuie_re': re_train_items,
    }

    ai_impl, _, _ = mb_test['crossner_ai']
    ai_rows = json.loads((DATA_4W / 'crossner_ai_431.json').read_text())
    co_impl, co_rows, _ = mb_test['crossner_conll2003']
    re_t_impl, re_t_rows, _ = mb_test['instructuie_re']

    test_4w = {
        'ifeval': if_test,
        'bfcl': bf_test,
        'crossner_ai': (ai_impl, ai_rows),
        'crossner_conll2003': (co_impl, co_rows),
        'instructuie_re': (re_t_impl, re_t_rows),
    }
    return train_4w, test_4w


def split_stratified_dev(train_4w, seed=42):
    """Build strictly held-out 8-item stratified dev slice per work (32 total) + 192-item train_pool."""
    rng = random.Random(seed)
    dev_by_work = {}
    pool_by_work = {}

    for w, items in train_4w.items():
        idxs = list(range(len(items)))
        rng.shuffle(idxs)
        by_sub = collections.defaultdict(list)
        for i in idxs:
            by_sub[items[i]['subkey']].append(i)

        chosen = []
        if w == 'bfcl':
            # 3 simple_python + 2 multiple + 3 irrelevance = 8
            for sub, k in [('simple_python', 3), ('multiple', 2), ('irrelevance', 3)]:
                chosen.extend(by_sub[sub][:k])
        elif w == 'crossner':
            # 2 per domain across all 4 source domains = 8
            for dom in ('politics', 'science', 'music', 'literature'):
                chosen.extend(by_sub[dom][:2])
        else:
            # Round-robin across distinct subkeys until 8 items
            keys = sorted(by_sub.keys())
            rng.shuffle(keys)
            ptr = {k: 0 for k in keys}
            while len(chosen) < 8:
                progressed = False
                for k in keys:
                    if len(chosen) >= 8:
                        break
                    if ptr[k] < len(by_sub[k]):
                        chosen.append(by_sub[k][ptr[k]])
                        ptr[k] += 1
                        progressed = True
                if not progressed:
                    break

        chosen_set = set(chosen)
        dev_by_work[w] = [items[i] for i in chosen]
        pool_by_work[w] = [items[i] for i in idxs if i not in chosen_set]
        assert len(dev_by_work[w]) == 8 and len(pool_by_work[w]) == len(items) - 8
    return dev_by_work, pool_by_work


def encode_chat(tok, sys_prompt, user_prompt):
    txt = tok.apply_chat_template(
        [{'role': 'system', 'content': sys_prompt}, {'role': 'user', 'content': user_prompt}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    return tok.encode(txt, add_special_tokens=False)


@torch.no_grad()
def hf_generate(model, tok, prefixes, adapter_name, max_new_tokens=256, temp=0.0, bs=16):
    if adapter_name is not None and hasattr(model, 'set_adapter'):
        model.set_adapter(adapter_name)
    model.eval()
    pad_id, eos_id = tok.pad_token_id, tok.eos_token_id
    order = sorted(range(len(prefixes)), key=lambda i: len(prefixes[i]), reverse=True)
    out_ids, out_texts = [None] * len(prefixes), [None] * len(prefixes)
    for pos in range(0, len(order), bs):
        chunk_idx = order[pos:pos + bs]
        chunk = [prefixes[i] for i in chunk_idx]
        max_len = max(len(x) for x in chunk)
        inp = torch.full((len(chunk), max_len), pad_id, dtype=torch.long, device='cuda')
        mask = torch.zeros((len(chunk), max_len), dtype=torch.long, device='cuda')
        for r, ids in enumerate(chunk):
            inp[r, max_len - len(ids):] = torch.tensor(ids, dtype=torch.long, device='cuda')
            mask[r, max_len - len(ids):] = 1
        kw = dict(
            input_ids=inp, attention_mask=mask, max_new_tokens=max_new_tokens,
            pad_token_id=pad_id, eos_token_id=eos_id, use_cache=True,
        )
        if temp > 0:
            kw.update(do_sample=True, temperature=temp, top_p=0.95)
        else:
            kw.update(do_sample=False)
        gen = model.generate(**kw)
        for r, oi in enumerate(chunk_idx):
            ans = gen[r, max_len:].tolist()
            if eos_id in ans:
                ans = ans[:ans.index(eos_id) + 1]
            out_ids[oi] = ans
            out_texts[oi] = tok.decode(ans, skip_special_tokens=True)
        del inp, mask, gen
        torch.cuda.empty_cache()
    return out_ids, out_texts


def eval_all_4works(model, tok, test_4w, tag, adapter_name=None, reuse_ifeval_tag=None, bs_short=32, bs_if=16):
    t0 = time.monotonic()
    scores = {}

    # 1. IFEval (541 official prompts)
    cached_if = REPO / 'runs/promo-ifeval' / f'{reuse_ifeval_tag}_result.json' if reuse_ifeval_tag else None
    if cached_if and cached_if.exists():
        d_if = json.loads(cached_if.read_text())
        scores['ifeval_prompt'] = d_if['prompt_strict_acc']
        scores['ifeval_inst'] = d_if['inst_strict_acc']
        print(f'[{tag}] Reused IFEval ({reuse_ifeval_tag}): Prompt={scores["ifeval_prompt"]:.2f}%, Inst={scores["ifeval_inst"]:.2f}%', flush=True)
    else:
        rows = test_4w['ifeval']
        prefs = [encode_chat(tok, S0, r['prompt']) for r in rows]
        _, txts = hf_generate(model, tok, prefs, adapter_name, max_new_tokens=1024, temp=0.0, bs=bs_if)
        (OUT_DIR / f'{tag}_ifeval_preds.json').write_text(json.dumps(txts, indent=2, ensure_ascii=False))
        p_ok, i_ok, i_tot = 0, 0, 0
        for r, tx in zip(rows, txts):
            ok, ires = ifeval_mod.score_ifeval_item(r, tx)
            p_ok += ok
            i_ok += sum(ires)
            i_tot += len(ires)
        scores['ifeval_prompt'] = p_ok / len(rows) * 100.0
        scores['ifeval_inst'] = i_ok / i_tot * 100.0
        print(f'[{tag}] IFEval ({len(rows)}): Prompt={scores["ifeval_prompt"]:.2f}% ({p_ok}/{len(rows)}) | Inst={scores["ifeval_inst"]:.2f}% ({i_ok}/{i_tot})', flush=True)

    # 2. BFCL v4 (500 stratified official prompts)
    bf_rows = test_4w['bfcl']
    bf_prefs = [encode_chat(tok, S0, format_bfcl_prompt(r)) for r in bf_rows]
    _, bf_txts = hf_generate(model, tok, bf_prefs, adapter_name, max_new_tokens=256, temp=0.0, bs=bs_short)
    (OUT_DIR / f'{tag}_bfcl_preds.json').write_text(json.dumps(bf_txts, indent=2, ensure_ascii=False))
    by_cat = collections.defaultdict(lambda: [0, 0])
    tot_ok = 0
    for r, tx in zip(bf_rows, bf_txts):
        ok = bfcl_is_correct(tx, r['ground_truth'])
        tot_ok += ok
        by_cat[r['category']][0] += ok
        by_cat[r['category']][1] += 1
    scores['bfcl'] = tot_ok / len(bf_rows) * 100.0
    scores['bfcl_sub'] = {k: round(v[0] / v[1] * 100.0, 2) for k, v in sorted(by_cat.items())}
    print(f'[{tag}] BFCL v4 ({len(bf_rows)}): {scores["bfcl"]:.2f}% ({tot_ok}/{len(bf_rows)}) | sub={scores["bfcl_sub"]}', flush=True)

    # 3. CrossNER (AI 431 + CoNLL-2003 500 = 931)
    for kname in ('crossner_ai', 'crossner_conll2003'):
        impl, rows = test_4w[kname]
        prefs = [encode_chat(tok, S0, impl.initial_prompt.replace('{question}', r['question'])) for r in rows]
        _, txts = hf_generate(model, tok, prefs, adapter_name, max_new_tokens=128, temp=0.0, bs=bs_short)
        (OUT_DIR / f'{tag}_{kname}_preds.json').write_text(json.dumps(txts, indent=2, ensure_ascii=False))
        golds = [r.get('answer', r.get('answers')) for r in rows]
        cleaned = impl.batch_clean_responses(txts)
        scores[kname] = float(impl.cal_metric(cleaned, golds)) * 100.0
    scores['crossner'] = (scores['crossner_ai'] + scores['crossner_conll2003']) / 2.0
    n_ner = len(test_4w['crossner_ai'][1]) + len(test_4w['crossner_conll2003'][1])
    print(f'[{tag}] CrossNER ({n_ner}): {scores["crossner"]:.2f}% (AI={scores["crossner_ai"]:.2f}%, CoNLL={scores["crossner_conll2003"]:.2f}%)', flush=True)

    # 4. InstructUIE-RE (500)
    re_impl, re_rows = test_4w['instructuie_re']
    re_prefs = [encode_chat(tok, S0, re_impl.initial_prompt.replace('{question}', r['question'])) for r in re_rows]
    _, re_txts = hf_generate(model, tok, re_prefs, adapter_name, max_new_tokens=128, temp=0.0, bs=bs_short)
    (OUT_DIR / f'{tag}_re_preds.json').write_text(json.dumps(re_txts, indent=2, ensure_ascii=False))
    re_golds = [r.get('answer', r.get('answers')) for r in re_rows]
    re_cleaned = re_impl.batch_clean_responses(re_txts)
    scores['instructuie_re'] = float(re_impl.cal_metric(re_cleaned, re_golds)) * 100.0
    print(f'[{tag}] InstructUIE-RE ({len(re_rows)}): {scores["instructuie_re"]:.2f}%', flush=True)

    scores['macro_4work'] = mean([scores['ifeval_prompt'], scores['bfcl'], scores['crossner'], scores['instructuie_re']])
    scores['eval_sec'] = time.monotonic() - t0
    (OUT_DIR / f'{tag}_result.json').write_text(json.dumps(scores, indent=2, ensure_ascii=False))
    print(f'=== [{tag}] 4-WORK MACRO AVG = {scores["macro_4work"]:.2f}% | eval={scores["eval_sec"]/60:.2f}m ===', flush=True)
    return scores


def copy_lora_weights(model):
    sd = model.state_dict()
    with torch.no_grad():
        for k, v in sd.items():
            if '.student.' in k:
                tk = k.replace('.student.', '.teacher.')
                if tk in sd:
                    sd[tk].copy_(v)


def snapshot_student_weights(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if '.student.' in k}


def load_student_weights(model, snap):
    sd = model.state_dict()
    with torch.no_grad():
        for k, v in snap.items():
            sd[k].copy_(v.to(sd[k].device))


def call_api_task_optimizer(api_cfg, work_name, cur_rules, errs):
    """Per-task independent optimizer with FULL UNTRUNCATED failure inputs, outputs, and exact gold diagnostics."""
    err_blocks = []
    for idx, e in enumerate(errs[-3:], 1):
        err_blocks.append(
            f'--- Failure Case {idx} ---\n'
            f'[Full Input]\n{e["user"]}\n'
            f'[Model Wrong Prediction]\n{e["pred"]}\n'
            f'[Exact Ground Truth / Failure Diagnosis]\n{e["diag"]}'
        )
    task_desc = {
        'ifeval': 'verifiable instruction following (exact formatting, counting, casing, keywords, punctuation, delimiters, language)',
        'bfcl': 'JSON function/tool calling (single tool, multi-tool selection, and strict [] refusal when no tool exactly matches or required params are missing)',
        'crossner': 'cross-domain JSON named entity extraction {"entities":[["entity_text","type"],...]} (use {"entities":[]} if none; never return bare [])',
        'instructuie_re': 'multi-domain JSON relation triple extraction {"triples":[["head","relation","tail"],...]} (use {"triples":[]} if none; exact head->tail direction)',
    }[work_name]

    prompt = (
        f'You are optimizing a task-specific Playbook for ONLY ONE task: [{work_name}] ({task_desc}).\n'
        f'Current rules ({len(cur_rules)}/6):\n' + json.dumps(cur_rules, indent=2, ensure_ascii=False) + '\n\n'
        'Recent complete failure cases (full input, wrong prediction, and exact ground truth/diagnosis):\n'
        + '\n\n'.join(err_blocks) + '\n\n'
        'Analyze the exact root causes of these failures and return ONLY a valid JSON object:\n'
        '{"rules": [4 to 6 concrete, actionable, task-specific rules that directly fix these failure patterns without hurting already-correct behaviors]}.\n'
        'Do NOT include rules for other tasks. Do NOT wrap in markdown fences.'
    )
    payload = json.dumps({
        'model': api_cfg['model'],
        'messages': [{'role': 'user', 'content': prompt}],
        'temperature': 0.3,
        'max_tokens': 1000,
    }).encode('utf-8')
    req = urllib.request.Request(
        api_cfg['base'].rstrip('/') + '/chat/completions',
        data=payload,
        headers={
            'Content-Type': 'application/json',
            'Authorization': f"Bearer {api_cfg['key']}",
            'Connection': 'close',
        },
    )
    # Strict max_retries=1: fail immediately on any API error or timeout
    resp = urllib.request.urlopen(req, timeout=120).read().decode('utf-8')
    content = json.loads(resp)['choices'][0]['message']['content'].strip()
    m = re.search(r'\{.*\}', content, re.S)
    if not m:
        raise RuntimeError(f'API optimizer ({work_name}) returned non-JSON: {content[:300]}')
    obj = json.loads(m.group(0))
    new_rules = [str(x).strip() for x in obj.get('rules', cur_rules) if str(x).strip()][:6]
    return new_rules if new_rules else cur_rules


def distill_step(model, opt, verified_pairs, correct_pairs, lam_rkl=0.12, beta_anc=0.15):
    model.train()
    opt.zero_grad()

    def seq_kl(entries, mode):
        total = 0.0
        n = len(entries)
        if n == 0:
            return 0.0
        for e in entries:
            ans = e['ans']
            if not ans:
                continue
            cp, cq = e['stu_pref'], e['tea_pref']
            w_mult = float(e.get('w_mult', 1.0))
            p_ids = torch.tensor([cp + ans], dtype=torch.long, device='cuda')
            L = len(ans)
            if mode == 'fkl':
                q_ids = torch.tensor([cq + ans], dtype=torch.long, device='cuda')
                with torch.no_grad():
                    model.set_adapter('teacher')
                    t_logp = F.log_softmax(model(input_ids=q_ids).logits[0, -L - 1:-1, :].float(), dim=-1)
                    t_p = t_logp.exp()
                model.set_adapter('student')
                s_logp = F.log_softmax(model(input_ids=p_ids).logits[0, -L - 1:-1, :].float(), dim=-1)
                loss = w_mult * (t_p * (t_logp - s_logp)).sum(dim=-1).mean() / n
                loss.backward()
                total += float(loss.detach())
                del q_ids, t_logp, t_p, s_logp, loss
            elif mode == 'rkl':
                q_ids = torch.tensor([cq + ans], dtype=torch.long, device='cuda')
                with torch.no_grad():
                    model.set_adapter('teacher')
                    t_logp = F.log_softmax(model(input_ids=q_ids).logits[0, -L - 1:-1, :].float(), dim=-1)
                model.set_adapter('student')
                s_logp = F.log_softmax(model(input_ids=p_ids).logits[0, -L - 1:-1, :].float(), dim=-1)
                loss = w_mult * lam_rkl * (s_logp.exp() * (s_logp - t_logp)).sum(dim=-1).mean() / n
                loss.backward()
                total += float(loss.detach())
                del q_ids, t_logp, s_logp, loss
            elif mode == 'anc':
                with torch.no_grad():
                    with model.disable_adapter():
                        b_logp = F.log_softmax(model(input_ids=p_ids).logits[0, -L - 1:-1, :].float(), dim=-1)
                model.set_adapter('student')
                s_logp = F.log_softmax(model(input_ids=p_ids).logits[0, -L - 1:-1, :].float(), dim=-1)
                loss = w_mult * beta_anc * (s_logp.exp() * (s_logp - b_logp)).sum(dim=-1).mean() / n
                loss.backward()
                total += float(loss.detach())
                del b_logp, s_logp, loss
            del p_ids
            torch.cuda.empty_cache()
        return total

    fkl_entries = [{'stu_pref': x['stu_pref'], 'tea_pref': x['tea_pref'], 'ans': x['tea_ans']} for x in verified_pairs]
    rkl_entries = [{'stu_pref': x['stu_pref'], 'tea_pref': x['tea_pref'], 'ans': x['stu_ans']} for x in verified_pairs]
    anc_entries = [{'stu_pref': x['stu_pref'], 'tea_pref': x['stu_pref'], 'ans': x['stu_ans'], 'w_mult': x.get('w_mult', 1.0)} for x in correct_pairs]

    lf = seq_kl(fkl_entries, 'fkl')
    lr = seq_kl(rkl_entries, 'rkl')
    la = seq_kl(anc_entries, 'anc')
    gnorm = float(torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0))
    opt.step()
    model.eval()
    return lf + lr + la, gnorm


def run_ipd_4work(args, train_4w, test_4w):
    rng = random.Random(args.seed)
    works = ['ifeval', 'bfcl', 'crossner', 'instructuie_re']
    caps = {'ifeval': 512, 'bfcl': 256, 'crossner': 128, 'instructuie_re': 128}
    shot_limits = {'ifeval': 3, 'bfcl': 3, 'crossner': 4, 'instructuie_re': 3}

    dev_by_work, train_pool = split_stratified_dev(train_4w, seed=args.seed)
    print(
        'Stratified 32-query dev split:',
        {w: dict(collections.Counter(x['subkey'] for x in dev_by_work[w])) for w in works},
        flush=True,
    )

    tok = AutoTokenizer.from_pretrained(args.model_4b)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    base = Qwen3_5ForCausalLM.from_pretrained(
        args.model_4b, dtype=torch.bfloat16, attn_implementation='sdpa', local_files_only=True
    ).cuda()
    cfg = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0,
        target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'],
        bias='none', task_type='CAUSAL_LM',
    )
    model = get_peft_model(base, cfg, adapter_name='student')
    model.add_adapter('teacher', cfg)
    copy_lora_weights(model)
    model.set_adapter('student')
    for n, p in model.named_parameters():
        p.requires_grad_('.student.' in n)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)

    api_cfg = {'model': args.api_model, 'base': args.api_base, 'key': args.api_key}

    # Independent per-task Playbooks (ZERO cross-task format interference!)
    playbooks = {
        'ifeval': [
            'Carefully check every single constraint (word/sentence/paragraph counts, bullet count, forbidden/required words, casing, punctuation, delimiters, language) before finishing.',
            'When asked for no commas, replace commas with short sentences or semicolons; when asked for an exact end phrase, output nothing after it.',
            'When asked for exact JSON, double quotes around the whole response, or two responses separated by ******, follow the exact surface format with zero extra prose.',
        ],
        'bfcl': [
            'Output ONLY a raw JSON array [{"name": "<tool_name>", "arguments": {...}}] or [] with no markdown fences or explanation.',
            'Check tool functionality and EVERY required parameter strictly: if the tool measures a different metric/domain (e.g. scoring vs assists, grocery vs bakery) or any required argument is missing from the user request, return [] immediately.',
            'Never invent, guess, or fabricate missing required parameter values; pass exact parameter names and JSON types defined in the tool schema.',
        ],
        'crossner': [
            'Output ONLY raw JSON of the form {"entities":[["entity_text","type"],...]} with no markdown fences or commentary; if no entities exist, output {"entities":[]} (never bare []).',
            'Use ONLY entity types from the Allowed entity types list, always preferring the most specific domain type (e.g. politician/scientist/researcher/writer/musicalartist over person; country over location).',
            'Extract exact contiguous text spans as written in the text without splitting compound names, awards, algorithms, or organizations.',
        ],
        'instructuie_re': [
            'Output ONLY raw JSON of the form {"triples":[["head","relation","tail"],...]} with no markdown fences or commentary; if none apply, output {"triples":[]}.',
            'Use ONLY relation types from the Allowed relation types list and verify exact head-to-tail directionality strictly supported by the sentence.',
            'Copy entity spans verbatim from the text without paraphrasing or adding unstated triples.',
        ],
    }

    # Subclass-keyed full untruncated few-shot pools: solved_slots[work][subkey] = {'user': full, 'resp': full}
    solved_slots = {w: collections.OrderedDict() for w in works}
    err_buf = {w: [] for w in works}
    best_tea_dev = {w: -1.0 for w in works}
    best_stu_macro = -1.0
    best_student_sd = snapshot_student_weights(model)
    best_step = 0
    dev_history = []

    def add_solved(item, resp_text):
        w = item['work']
        # Keep complete untruncated examples; skip unusually huge IFEval essays (>1800 chars) to stay fast without truncating
        if w == 'ifeval' and len(resp_text) > 1800:
            return
        sk = item['subkey']
        slots = solved_slots[w]
        slots[sk] = {'user': item['user'], 'resp': resp_text.strip()}
        slots.move_to_end(sk)
        while len(slots) > shot_limits[w]:
            slots.popitem(last=False)

    def build_tea_pref(item, rules_for_work):
        w = item['work']
        sys_p = S0 + '\n\nTask Guidelines:\n' + '\n'.join(f'- {r}' for r in rules_for_work)
        shots = list(solved_slots[w].values())
        if shots:
            ex_blocks = [
                f'### Verified Example {idx}\nInput:\n{e["user"]}\nOutput:\n{e["resp"]}'
                for idx, e in enumerate(shots, 1)
            ]
            user_p = '\n\n'.join(ex_blocks) + f'\n\n### Now Solve:\n{item["user"]}'
        else:
            user_p = item['user']
        return encode_chat(tok, sys_p, user_p)

    def eval_work_dev(w, use_teacher, rules_for_work):
        sub = dev_by_work[w]
        prefs = [
            build_tea_pref(x, rules_for_work) if use_teacher else encode_chat(tok, S0, x['user'])
            for x in sub
        ]
        _, txts = hf_generate(
            model, tok, prefs, 'teacher' if use_teacher else 'student',
            max_new_tokens=caps[w], temp=0.0, bs=4,
        )
        scores_list, details = [], []
        for it, tx in zip(sub, txts):
            sc, diag = score_item(it, tx)
            scores_list.append(sc)
            details.append((it, tx, sc, diag))
        return mean(scores_list), details

    def eval_all_dev_student(step_label):
        nonlocal best_stu_macro, best_student_sd, best_step
        per_w = {}
        all_details = {}
        for w in works:
            sc_w, det_w = eval_work_dev(w, False, playbooks[w])
            per_w[w] = sc_w
            all_details[w] = det_w
        macro = mean(per_w.values())
        improved = macro >= best_stu_macro
        if improved:
            best_stu_macro = macro
            best_student_sd = snapshot_student_weights(model)
            best_step = step_label
            copy_lora_weights(model)
        dev_history.append({'step': step_label, 'stu_macro': round(macro * 100, 2), 'per_work': {k: round(v * 100, 2) for k, v in per_w.items()}, 'best': improved})
        print(
            f'[v3 Dev step {step_label}] stu_macro={macro*100:.1f}% (best={best_stu_macro*100:.1f}% @step {best_step}) '
            + ' '.join(f'{w}={per_w[w]*100:.1f}%' for w in works),
            flush=True,
        )
        return per_w, all_details

    t_start = time.monotonic()
    total_fixes = 0
    fixes_by_work = collections.Counter()

    for step in range(1, args.steps + 1):
        ts = time.monotonic()
        if step == 1 or step % 10 == 0:
            per_w_stu, all_dev_det = eval_all_dev_student(step)
            if step == 1:
                for w in works:
                    for it, tx, sc, diag in all_dev_det[w]:
                        if sc >= 0.85:
                            add_solved(it, tx)
                        else:
                            err_buf[w].append({'user': it['user'], 'pred': tx, 'diag': diag})
                    # Initialize baseline teacher dev score per work
                    t_base, _ = eval_work_dev(w, True, playbooks[w])
                    best_tea_dev[w] = t_base
                print('[v3 step 1] initial tea_dev:', {w: f'{best_tea_dev[w]*100:.1f}%' for w in works}, 'shots:', {w: len(solved_slots[w]) for w in works}, flush=True)

            # Per-task independent Playbook evolution + per-task dev-gate
            for w in works:
                if not err_buf[w]:
                    continue
                cand_rules = call_api_task_optimizer(api_cfg, w, playbooks[w], err_buf[w])
                t_cand, _ = eval_work_dev(w, True, cand_rules)
                acc = t_cand >= best_tea_dev[w]
                if acc:
                    playbooks[w] = cand_rules
                    best_tea_dev[w] = t_cand
                print(f'  [Playbook {w} @step {step}] tea_cand={t_cand*100:.1f}% vs best={best_tea_dev[w]*100:.1f}% accepted={acc} rules={len(playbooks[w])}', flush=True)

        # Balanced 4x4 batch: 4 items per work = 16 items
        correct_pairs, verified_pairs = [], []
        step_corr, step_need_fix = 0, 0
        for w in works:
            sub = rng.sample(train_pool[w], 4)
            stu_prefs = [encode_chat(tok, S0, it['user']) for it in sub]
            stu_ids, stu_txts = hf_generate(model, tok, stu_prefs, 'student', max_new_tokens=caps[w], temp=1.0, bs=4)
            need_idx = []
            stu_scores = []
            for i, (it, sid, stx) in enumerate(zip(sub, stu_ids, stu_txts)):
                sc, diag = score_item(it, stx)
                stu_scores.append((sc, diag))
                is_good = (sc >= 0.999) if w in ('ifeval', 'bfcl') else (sc >= 0.85)
                if is_good:
                    step_corr += 1
                    # Extra Base Anchor protection for BFCL irrelevance [] predictions!
                    w_mult = 2.5 if (w == 'bfcl' and it['subkey'] == 'irrelevance') else 1.0
                    correct_pairs.append({'stu_pref': stu_prefs[i], 'stu_ans': sid, 'w_mult': w_mult})
                    add_solved(it, stx)
                else:
                    step_need_fix += 1
                    need_idx.append(i)

            if need_idx:
                w_items = [sub[i] for i in need_idx]
                tea_prefs = [build_tea_pref(it, playbooks[w]) for it in w_items]
                tea_ids, tea_txts = hf_generate(model, tok, tea_prefs, 'teacher', max_new_tokens=caps[w], temp=0.0, bs=len(need_idx))
                for wi, tpref, tid, ttx in zip(need_idx, tea_prefs, tea_ids, tea_txts):
                    s_sc, s_diag = stu_scores[wi]
                    t_sc, _ = score_item(sub[wi], ttx)
                    # High-precision teacher distillation gate:
                    # binary tasks: exact pass (1.0); extraction tasks: teacher F1 >= 0.80 AND >= student F1 + 0.20
                    if w in ('ifeval', 'bfcl'):
                        tea_ok = (t_sc >= 0.999)
                    else:
                        tea_ok = (t_sc >= 0.80) and (t_sc >= s_sc + 0.20)
                    if tea_ok:
                        verified_pairs.append({
                            'stu_pref': stu_prefs[wi], 'tea_pref': tpref,
                            'stu_ans': stu_ids[wi], 'tea_ans': tid,
                        })
                        fixes_by_work[w] += 1
                        if t_sc >= 0.85:
                            add_solved(sub[wi], ttx)
                    else:
                        err_buf[w].append({'user': sub[wi]['user'], 'pred': stu_txts[wi], 'diag': s_diag})
                        if len(err_buf[w]) > 12:
                            err_buf[w] = err_buf[w][-12:]

        loss_val, gnorm = (0.0, 0.0)
        if verified_pairs:
            total_fixes += len(verified_pairs)
            loss_val, gnorm = distill_step(model, opt, verified_pairs, correct_pairs, lam_rkl=args.lam_rkl, beta_anc=args.beta_anc)
        print(
            f'[v3 IPD step {step}/{args.steps}] good={step_corr}/16 fixes={len(verified_pairs)}/{step_need_fix} '
            f'total_fixes={total_fixes} {dict(fixes_by_work)} loss={loss_val:.3f} gnorm={gnorm:.2f} sec={time.monotonic()-ts:.1f}s',
            flush=True,
        )

    # Final post-step dev evaluation & Best-Dev checkpoint restore
    eval_all_dev_student(args.steps + 1)
    load_student_weights(model, best_student_sd)
    train_min = (time.monotonic() - t_start) / 60.0
    tag = f'ipd_4b_v3_4work_t{args.steps}_s{args.seed}'
    model.set_adapter('student')
    model.save_pretrained(str(OUT_DIR / f'{tag}_adapter'))
    print(
        f'[v3 IPD] Training done in {train_min:.2f}m (total_fixes={total_fixes}, per_work={dict(fixes_by_work)}, '
        f'restored best_dev @step {best_step} = {best_stu_macro*100:.1f}%). Evaluating all 4 benchmarks...',
        flush=True,
    )
    scores = eval_all_4works(model, tok, test_4w, tag, adapter_name='student', reuse_ifeval_tag=None, bs_short=32, bs_if=16)
    scores['train_min'] = train_min
    scores['total_fixes'] = total_fixes
    scores['fixes_by_work'] = dict(fixes_by_work)
    scores['best_dev_step'] = best_step
    scores['best_dev_macro'] = round(best_stu_macro * 100.0, 2)
    scores['dev_history'] = dev_history
    scores['final_playbooks'] = playbooks
    (OUT_DIR / f'{tag}_result.json').write_text(json.dumps(scores, indent=2, ensure_ascii=False))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=['eval_4b', 'eval_9b', 'ipd_4b'], required=True)
    p.add_argument('--steps', type=int, default=40)
    p.add_argument('--lr', type=float, default=5e-6)
    p.add_argument('--lam-rkl', type=float, default=0.12)
    p.add_argument('--beta-anc', type=float, default=0.15)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--model-4b', default=DEFAULT_MODEL_4B)
    p.add_argument('--model-9b', default=DEFAULT_MODEL_9B)
    p.add_argument('--api-model', default='codex/deepseek-v4-flash')
    p.add_argument('--api-base', default='http://172.17.0.1:18892/v1')
    p.add_argument('--api-key', default=os.environ.get('OPENAI_API_KEY', ''))
    args = p.parse_args()

    train_4w, test_4w = load_all_4works(args.seed)
    if args.mode in ('eval_4b', 'eval_9b'):
        mpath = args.model_4b if args.mode == 'eval_4b' else args.model_9b
        tag = f'default_{args.mode[-2:]}_v2'
        reuse_tag = f'default_{args.mode[-2:]}'
        tok = AutoTokenizer.from_pretrained(mpath)
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        model = Qwen3_5ForCausalLM.from_pretrained(mpath, dtype=torch.bfloat16, attn_implementation='sdpa', local_files_only=True).cuda()
        eval_all_4works(model, tok, test_4w, tag, adapter_name=None, reuse_ifeval_tag=reuse_tag, bs_short=32 if args.mode == 'eval_4b' else 16)
    else:
        run_ipd_4work(args, train_4w, test_4w)


if __name__ == '__main__':
    main()
