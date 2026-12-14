#!/usr/bin/env python3
import argparse, collections, json, os, random, re, sys, time, urllib.request
from pathlib import Path
from statistics import mean
import torch
import torch.nn.functional as F

sys.path.append('/opt/venv/lib/python3.12/site-packages')
from peft import LoraConfig, get_peft_model
from transformers import AutoTokenizer, Qwen3_5ForCausalLM

REPO = Path('/data/wuyuhang/projects/project-2/IPD')
DATA_DIR = REPO / 'datasets/promo'
OUT_DIR = REPO / 'runs/promo-ifeval'
OUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_4B = '/data/wuyuhang/projects/models/backbone/Qwen3.5-4B'
MODEL_9B = '/data/wuyuhang/projects/models/backbone/Qwen3.5-9B'
S0 = 'You are a helpful assistant.'


def count_words(text: str) -> int:
    return len(re.findall(r'\w+', text))


def count_sentences(text: str) -> int:
    sents = [s.strip() for s in re.split(r'(?<=[.!?])\s+', text.strip()) if s.strip()]
    return max(len(sents), 1 if text.strip() else 0)


def check_relation(actual: int, target: int, relation: str) -> bool:
    if relation == 'less than':
        return actual < target
    if relation == 'at least':
        return actual >= target
    return actual == target


def detect_lang_simple(text: str, lang: str) -> bool:
    try:
        import langdetect
        return langdetect.detect(text) == lang
    except Exception:
        t = text.strip()
        if not t:
            return False
        if lang in ('zh', 'zh-cn', 'zh-tw'):
            return len(re.findall(r'[\u4e00-\u9fff]', t)) >= 10
        if lang == 'ja':
            return len(re.findall(r'[\u3040-\u30ff]', t)) >= 5
        if lang == 'ko':
            return len(re.findall(r'[\uac00-\ud7af]', t)) >= 5
        if lang == 'ru':
            return len(re.findall(r'[\u0400-\u04ff]', t)) >= 10
        if lang == 'ar':
            return len(re.findall(r'[\u0600-\u06ff]', t)) >= 10
        if lang == 'hi':
            return len(re.findall(r'[\u0900-\u097f]', t)) >= 10
        if lang == 'th':
            return len(re.findall(r'[\u0e00-\u0e7f]', t)) >= 10
        if lang == 'he':
            return len(re.findall(r'[\u0590-\u05ff]', t)) >= 10
        if lang == 'el':
            return len(re.findall(r'[\u0370-\u03ff]', t)) >= 10
        low = ' ' + re.sub(r'[^a-zA-Z\u00c0-\u00ff]+', ' ', t.lower()) + ' '
        sw = {
            'en': [' the ', ' and ', ' is ', ' of ', ' to '],
            'es': [' el ', ' la ', ' de ', ' que ', ' en ', ' los '],
            'fr': [' le ', ' la ', ' de ', ' et ', ' les ', ' des '],
            'de': [' der ', ' die ', ' das ', ' und ', ' ist ', ' ein '],
            'it': [' il ', ' la ', ' di ', ' che ', ' per ', ' con '],
            'pt': [' de ', ' que ', ' para ', ' com ', ' uma '],
        }
        if lang in sw:
            return sum(1 for w in sw[lang] if w in low) >= 2
        return True


def check_instruction(iid: str, kw: dict, resp: str, prompt: str = '') -> bool:
    if isinstance(kw, str):
        try:
            kw = json.loads(kw)
        except Exception:
            kw = {}
    kw = {k: v for k, v in (kw or {}).items() if v is not None} if isinstance(kw, dict) else {}
    r = resp.strip()
    if not r:
        return False

    if iid == 'punctuation:no_comma':
        return ',' not in r

    if iid == 'detectable_format:number_highlighted_sections':
        n = int(kw.get('num_highlights', 1))
        hl = re.findall(r'\*[^*\n]+\*', r)
        return len(hl) >= n

    if iid == 'detectable_format:number_bullet_lists':
        n = int(kw.get('num_bullets', 1))
        bullets = re.findall(r'^\s*(?:\*|-)\s+\S', r, re.M)
        return len(bullets) == n

    if iid == 'detectable_format:constrained_response':
        opts = ['My answer is yes.', 'My answer is no.', 'My answer is maybe.']
        return any(o in r for o in opts)

    if iid == 'detectable_format:multiple_sections':
        splitter = str(kw.get('section_spliter', 'Section')).strip()
        n = int(kw.get('num_sections', 2))
        pat = re.compile(rf'(?:^|\n)\s*(?:#+\s*)?(?:\*\*)?{re.escape(splitter)}\s+\d+', re.I)
        return len(pat.findall(r)) >= n

    if iid == 'detectable_format:json_format':
        s = r
        if s.startswith('```'):
            s = re.sub(r'^```(?:json)?\s*', '', s)
            s = re.sub(r'\s*```$', '', s).strip()
        try:
            json.loads(s)
            return True
        except Exception:
            return False

    if iid == 'detectable_format:title':
        return bool(re.search(r'<<[^<>\n]+>>', r))

    if iid == 'detectable_content:number_placeholders':
        n = int(kw.get('num_placeholders', 1))
        return len(re.findall(r'\[[^\[\]\n]+\]', r)) >= n

    if iid == 'detectable_content:postscript':
        marker = str(kw.get('postscript_marker', 'P.S.')).strip()
        return marker.lower() in r.lower()

    if iid == 'length_constraints:number_words':
        return check_relation(count_words(r), int(kw.get('num_words', 100)), kw.get('relation', 'at least'))

    if iid == 'length_constraints:number_paragraphs':
        n = int(kw.get('num_paragraphs', 2))
        paras = [p.strip() for p in re.split(r'\s*\*\s*\*\s*\*\s*', r) if p.strip()]
        return len(paras) == n

    if iid == 'length_constraints:number_sentences':
        return check_relation(count_sentences(r), int(kw.get('num_sentences', 3)), kw.get('relation', 'at least'))

    if iid == 'length_constraints:nth_paragraph_first_word':
        n_paras = int(kw.get('num_paragraphs', 2))
        nth = int(kw.get('nth_paragraph', 1))
        fw = str(kw.get('first_word', '')).strip().lower()
        paras = [p.strip() for p in re.split(r'\n\s*\n', r) if p.strip()]
        if len(paras) != n_paras or nth < 1 or nth > len(paras):
            return False
        words = re.findall(r'[A-Za-z0-9]+', paras[nth - 1])
        return bool(words and words[0].lower() == fw)

    if iid == 'keywords:existence':
        low = r.lower()
        return all(str(w).lower() in low for w in (kw.get('keywords') or []))

    if iid == 'keywords:forbidden_words':
        low = r.lower()
        return all(not re.search(rf'\b{re.escape(str(w).lower())}\b', low) for w in (kw.get('forbidden_words') or []))

    if iid == 'keywords:frequency':
        w = str(kw.get('keyword', '')).lower()
        cnt = len(re.findall(rf'\b{re.escape(w)}\b', r.lower()))
        return check_relation(cnt, int(kw.get('frequency', 1)), kw.get('relation', 'at least'))

    if iid == 'keywords:letter_frequency':
        ch = str(kw.get('letter', 'a')).lower()
        cnt = r.lower().count(ch)
        return check_relation(cnt, int(kw.get('let_frequency', 1)), kw.get('let_relation', 'at least'))

    if iid == 'change_case:english_capital':
        return r == r.upper() and any(c.isalpha() for c in r)

    if iid == 'change_case:english_lowercase':
        return r == r.lower() and any(c.isalpha() for c in r)

    if iid == 'change_case:capital_word_frequency':
        words = re.findall(r'\b[A-Z]{2,}\b', r)
        return check_relation(len(words), int(kw.get('capital_frequency', 1)), kw.get('capital_relation', 'at least'))

    if iid == 'startend:end_checker':
        ep = str(kw.get('end_phrase', '')).strip()
        return r.rstrip().lower().endswith(ep.lower())

    if iid == 'startend:quotation':
        return len(r) >= 2 and r[0] == '"' and r[-1] == '"'

    if iid == 'combination:two_responses':
        parts = [p.strip() for p in r.split('******') if p.strip()]
        return len(parts) == 2 and parts[0].lower() != parts[1].lower()

    if iid == 'combination:repeat_prompt':
        p2r = str(kw.get('prompt_to_repeat', '')).strip()
        return r.lower().startswith(p2r.lower()) and len(r) > len(p2r)

    if iid == 'language:response_language':
        return detect_lang_simple(r, str(kw.get('language', 'en')).lower())

    return False


def score_ifeval_item(item, resp: str):
    kws = item['kwargs']
    if isinstance(kws, str):
        kws = json.loads(kws)
    res = [check_instruction(iid, kw, resp, item['prompt'])
           for iid, kw in zip(item['instruction_id_list'], kws)]
    return int(all(res)), res


def build_synthetic_train(seed=42, n=200):
    rng = random.Random(seed)
    topics = [
        'solar panel maintenance', 'indoor herb gardening', 'remote team meetings', 'urban cycling safety',
        'beginner coffee roasting', 'backing up family photos', 'packing for winter travel', 'learning basic chess',
        'organizing a home workshop', 'choosing running shoes', 'reducing household food waste', 'baking sourdough bread',
        'starting a neighborhood book club', 'maintaining a freshwater aquarium', 'planning a weekend camping trip',
        'ergonomic desk setup', 'composting kitchen scraps', 'caring for cast iron skillets', 'saving electricity in summer',
        'writing clear bug reports', 'preparing for a job interview', 'training a new puppy', 'reading nutrition labels',
        'building a small emergency kit', 'budgeting for groceries', 'maintaining bicycle brakes', 'storing winter coats',
        'hosting a board game night', 'taking sharp smartphone photos', 'stretching after a long flight',
    ]
    rule_builders = [
        lambda t: ('Write a short guide about ' + t + '. Do not use any commas in your entire response.', ['punctuation:no_comma'], [{}]),
        lambda t: ('Explain ' + t + ' and highlight at least 3 key sections using markdown single-asterisk emphasis like *this*.', ['detectable_format:number_highlighted_sections'], [{'num_highlights': 3}]),
        lambda t: ('List tips for ' + t + ' using exactly 4 markdown bullet points starting with *.', ['detectable_format:number_bullet_lists'], [{'num_bullets': 4}]),
        lambda t: ('Summarize ' + t + ' as a valid JSON object only, with no text outside the JSON.', ['detectable_format:json_format'], [{}]),
        lambda t: ('Write a brief overview of ' + t + ' and include a title wrapped in double angular brackets like <<Title>>.', ['detectable_format:title'], [{}]),
        lambda t: ('Draft a reusable checklist template for ' + t + ' containing at least 3 bracketed placeholders such as [item].', ['detectable_content:number_placeholders'], [{'num_placeholders': 3}]),
        lambda t: ('Give friendly advice on ' + t + ' and finish with a postscript starting with P.S.', ['detectable_content:postscript'], [{'postscript_marker': 'P.S.'}]),
        lambda t: ('Write an explanation of ' + t + ' in less than 70 words.', ['length_constraints:number_words'], [{'num_words': 70, 'relation': 'less than'}]),
        lambda t: ('Write an explanation of ' + t + ' with at least 140 words.', ['length_constraints:number_words'], [{'num_words': 140, 'relation': 'at least'}]),
        lambda t: ('Describe ' + t + ' in exactly 3 paragraphs separated by the markdown divider ***.', ['length_constraints:number_paragraphs'], [{'num_paragraphs': 3}]),
        lambda t: ('Explain ' + t + ' in less than 4 sentences.', ['length_constraints:number_sentences'], [{'num_sentences': 4, 'relation': 'less than'}]),
        lambda t: ('Discuss ' + t + ' without ever using the words "easy" or "simple".', ['keywords:forbidden_words'], [{'forbidden_words': ['easy', 'simple']}]),
        lambda t: ('Write about ' + t + ' and make sure to include the words "budget" and "schedule".', ['keywords:existence'], [{'keywords': ['budget', 'schedule']}]),
        lambda t: ('Explain ' + t + ' and use the word "check" at least 3 times.', ['keywords:frequency'], [{'keyword': 'check', 'frequency': 3, 'relation': 'at least'}]),
        lambda t: ('Write a short note on ' + t + ' in ALL CAPITAL LETTERS ONLY.', ['change_case:english_capital'], [{}]),
        lambda t: ('Write a short note on ' + t + ' using strictly all lowercase letters with no capitals.', ['change_case:english_lowercase'], [{}]),
        lambda t: ('Explain ' + t + ' and include at least 4 words in ALL CAPITAL LETTERS.', ['change_case:capital_word_frequency'], [{'capital_frequency': 4, 'capital_relation': 'at least'}]),
        lambda t: ('Give a brief tip on ' + t + ' and end your response with the exact phrase: Have a great day!', ['startend:end_checker'], [{'end_phrase': 'Have a great day!'}]),
        lambda t: ('Write a concise summary of ' + t + ' and wrap your entire response in double quotation marks.', ['startend:quotation'], [{}]),
        lambda t: ('Give two distinct perspectives on ' + t + ', separated by six asterisks: ******', ['combination:two_responses'], [{}]),
        lambda t: ('First repeat the request below word for word without change, then give your answer on ' + t + '.\nRequest: Share three practical tips.', ['combination:repeat_prompt'], [{'prompt_to_repeat': 'Share three practical tips.'}]),
        lambda t: ('Organize your advice on ' + t + ' into 3 sections labeled Section 1, Section 2, and Section 3.', ['detectable_format:multiple_sections'], [{'section_spliter': 'Section', 'num_sections': 3}]),
        lambda t: ('Write 2 paragraphs separated by a blank line about ' + t + '. The second paragraph must start with the word "Next".', ['length_constraints:nth_paragraph_first_word'], [{'num_paragraphs': 2, 'nth_paragraph': 2, 'first_word': 'Next'}]),
        lambda t: ('Write a note about ' + t + ' where the letter "q" appears at least 3 times.', ['keywords:letter_frequency'], [{'letter': 'q', 'let_frequency': 3, 'let_relation': 'at least'}]),
        lambda t: ('Answer whether ' + t + ' is worth doing by including one of: My answer is yes. / My answer is no. / My answer is maybe.', ['detectable_format:constrained_response'], [{}]),
    ]
    items = []
    for i in range(n):
        t = topics[i % len(topics)]
        b1 = rule_builders[i % len(rule_builders)]
        p1, iids1, kws1 = b1(t)
        if i % 2 == 1 and iids1[0] not in (
            'detectable_format:json_format', 'change_case:english_capital',
            'change_case:english_lowercase', 'startend:quotation', 'combination:repeat_prompt',
        ):
            p1 += ' Also, do not use any commas anywhere in your response.'
            iids1 = iids1 + ['punctuation:no_comma']
            kws1 = kws1 + [{}]
        items.append({'key': f'syn_{i}', 'prompt': p1, 'instruction_id_list': iids1, 'kwargs': kws1})
    rng.shuffle(items)
    return items


def encode_chat(tok, sys_prompt, user_prompt):
    txt = tok.apply_chat_template(
        [{'role': 'system', 'content': sys_prompt}, {'role': 'user', 'content': user_prompt}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    return tok.encode(txt, add_special_tokens=False)


@torch.no_grad()
def hf_generate(model, tok, prefixes, adapter_name, max_new_tokens=1024, temp=0.0, bs=16):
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
        kw = dict(input_ids=inp, attention_mask=mask, max_new_tokens=max_new_tokens,
                  pad_token_id=pad_id, eos_token_id=eos_id, use_cache=True)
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


def eval_ifeval(model, tok, tag, bs=16, max_new_tokens=1024, adapter_name=None):
    rows = json.loads((DATA_DIR / 'ifeval_test.json').read_text())
    t0 = time.monotonic()
    prefixes = [encode_chat(tok, S0, r['prompt']) for r in rows]
    _, texts = hf_generate(model, tok, prefixes, adapter_name, max_new_tokens=max_new_tokens, temp=0.0, bs=bs)
    (OUT_DIR / f'{tag}_raw_preds.json').write_text(json.dumps(texts, indent=2, ensure_ascii=False))
    p_ok, i_ok, i_tot = 0, 0, 0
    per_rule = collections.defaultdict(lambda: [0, 0])
    for r, txt in zip(rows, texts):
        ok, ires = score_ifeval_item(r, txt)
        p_ok += ok
        i_ok += sum(ires)
        i_tot += len(ires)
        for iid, v in zip(r['instruction_id_list'], ires):
            per_rule[iid][0] += int(v)
            per_rule[iid][1] += 1
    p_acc = p_ok / len(rows) * 100.0
    i_acc = i_ok / i_tot * 100.0
    sec = time.monotonic() - t0
    res = {
        'tag': tag, 'n_prompts': len(rows), 'prompt_correct': p_ok, 'prompt_strict_acc': p_acc,
        'n_instructions': i_tot, 'inst_correct': i_ok, 'inst_strict_acc': i_acc,
        'eval_sec': sec,
        'per_rule': {k: round(v[0] / v[1] * 100, 2) for k, v in sorted(per_rule.items())},
    }
    (OUT_DIR / f'{tag}_result.json').write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print(f'[{tag}] IFEval FULL (541): Prompt-Strict={p_ok}/541 ({p_acc:.2f}%) | Inst-Strict={i_ok}/{i_tot} ({i_acc:.2f}%) | eval={sec/60:.2f}m', flush=True)
    return res


def copy_lora_weights(model):
    sd = model.state_dict()
    with torch.no_grad():
        for k, v in sd.items():
            if '.student.' in k:
                tk = k.replace('.student.', '.teacher.')
                if tk in sd:
                    sd[tk].copy_(v)


def call_api_optimizer(api_cfg, rules, hint, errors):
    err_txt = '\n'.join(
        f"- Constraints: {e['iids']}\n  Prompt: {e['prompt']}\n  Failed output: {e['pred']}"
        for e in errors[:8]
    )
    prompt = (
        'You are optimizing concise instruction-following rules for an LLM student evaluated on strict verifiable formatting constraints.\n'
        f'Current rules ({len(rules)}/6): {json.dumps(rules, ensure_ascii=False)}\n'
        f'Current hint: {hint}\n'
        f'Recent student failures:\n{err_txt}\n\n'
        'Return ONLY a JSON object: {"rules": [up to 6 crisp, generalizable constraint-following rules], "hint": "one short reminder"}. '
        'Cover exact counting (words/sentences/paragraphs/bullets), strict case/punctuation (no commas, all caps/lowercase), '
        'exact markers (***, ******, <<title>>, P.S., JSON-only, quotes), and forbidden/required keywords. No markdown fences.'
    )
    payload = json.dumps({
        'model': api_cfg['model'],
        'messages': [{'role': 'user', 'content': prompt}],
        'temperature': 0.3,
        'max_tokens': 512,
    }).encode()
    req = urllib.request.Request(
        api_cfg['base'].rstrip('/') + '/chat/completions',
        data=payload,
        headers={'Content-Type': 'application/json', 'Authorization': f"Bearer {api_cfg['key']}"},
    )
    resp = urllib.request.urlopen(req, timeout=120).read().decode()
    content = json.loads(resp)['choices'][0]['message']['content'].strip()
    m = re.search(r'\{.*\}', content, re.S)
    if not m:
        raise RuntimeError(f'API optimizer returned non-JSON: {content[:200]}')
    obj = json.loads(m.group(0))
    return [str(x).strip() for x in obj.get('rules', rules) if str(x).strip()][:6], str(obj.get('hint', hint)).strip()


def distill_step(model, opt, tok, verified_pairs, correct_pairs, lam_rkl=0.25, beta_anc=0.04):
    model.train()
    opt.zero_grad()

    def seq_kl(c_p_list, c_q_list, ans_list, mode):
        total, n = 0.0, len(ans_list)
        for cp, cq, ans in zip(c_p_list, c_q_list, ans_list):
            if not ans:
                continue
            ans_t = ans[:512]
            p_ids = torch.tensor([cp + ans_t], dtype=torch.long, device='cuda')
            q_ids = torch.tensor([cq + ans_t], dtype=torch.long, device='cuda')
            L = len(ans_t)
            if mode == 'fkl':
                with torch.no_grad():
                    model.set_adapter('teacher')
                    t_logp = F.log_softmax(model(input_ids=q_ids).logits[0, -L - 1:-1, :].float(), dim=-1)
                    t_p = t_logp.exp()
                model.set_adapter('student')
                s_logp = F.log_softmax(model(input_ids=p_ids).logits[0, -L - 1:-1, :].float(), dim=-1)
                loss = (t_p * (t_logp - s_logp)).sum(dim=-1).mean() / n
                loss.backward()
                total += float(loss.detach())
                del t_logp, t_p, s_logp, loss
            elif mode == 'rkl':
                with torch.no_grad():
                    model.set_adapter('teacher')
                    t_logp = F.log_softmax(model(input_ids=q_ids).logits[0, -L - 1:-1, :].float(), dim=-1)
                model.set_adapter('student')
                s_logp = F.log_softmax(model(input_ids=p_ids).logits[0, -L - 1:-1, :].float(), dim=-1)
                loss = lam_rkl * (s_logp.exp() * (s_logp - t_logp)).sum(dim=-1).mean() / n
                loss.backward()
                total += float(loss.detach())
                del t_logp, s_logp, loss
            elif mode == 'anc':
                with torch.no_grad():
                    with model.disable_adapter():
                        b_logp = F.log_softmax(model(input_ids=p_ids).logits[0, -L - 1:-1, :].float(), dim=-1)
                model.set_adapter('student')
                s_logp = F.log_softmax(model(input_ids=p_ids).logits[0, -L - 1:-1, :].float(), dim=-1)
                loss = beta_anc * (s_logp.exp() * (s_logp - b_logp)).sum(dim=-1).mean() / n
                loss.backward()
                total += float(loss.detach())
                del b_logp, s_logp, loss
            del p_ids, q_ids
            torch.cuda.empty_cache()
        return total

    lf = seq_kl([x['stu_pref'] for x in verified_pairs], [x['tea_pref'] for x in verified_pairs], [x['tea_ans'] for x in verified_pairs], 'fkl')
    lr = seq_kl([x['stu_pref'] for x in verified_pairs], [x['tea_pref'] for x in verified_pairs], [x['stu_ans'] for x in verified_pairs], 'rkl')
    la = seq_kl([x['stu_pref'] for x in correct_pairs], [x['stu_pref'] for x in correct_pairs], [x['stu_ans'] for x in correct_pairs], 'anc') if correct_pairs else 0.0
    gnorm = float(torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0))
    opt.step()
    model.eval()
    return lf + lr + la, gnorm


def run_ipd_4b(args):
    rng = random.Random(args.seed)
    train_items = build_synthetic_train(seed=args.seed, n=200)
    dev_slice = train_items[:16]
    tok = AutoTokenizer.from_pretrained(MODEL_4B)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    base = Qwen3_5ForCausalLM.from_pretrained(MODEL_4B, dtype=torch.bfloat16, attn_implementation='sdpa', local_files_only=True).cuda()
    cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0,
                     target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'],
                     bias='none', task_type='CAUSAL_LM')
    model = get_peft_model(base, cfg, adapter_name='student')
    model.add_adapter('teacher', cfg)
    copy_lora_weights(model)
    model.set_adapter('student')
    for n, p in model.named_parameters():
        p.requires_grad_('.student.' in n)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=5e-6, weight_decay=0.0)

    api_cfg = {'model': args.api_model, 'base': args.api_base, 'key': args.api_key}
    rules = ['Strictly obey every explicit formatting, length, punctuation, keyword, and casing constraint without adding preamble or commentary.']
    hint = 'Verify counts, forbidden/required words, exact delimiters, and casing before finishing.'
    err_buf = []
    best_stu_dev = -1.0
    best_tea_dev = -1.0

    def build_tea_prompts(items, cur_rules, cur_hint):
        sys_p = S0 + '\n\nStrict Constraint Guidelines:\n' + '\n'.join(f'- {r}' for r in cur_rules) + f'\n\nReminder: {cur_hint}'
        return [encode_chat(tok, sys_p, it['prompt']) for it in items]

    t_start = time.monotonic()
    for step in range(1, args.steps + 1):
        ts = time.monotonic()
        if step == 1 or step % 10 == 0:
            dev_stu_p = [encode_chat(tok, S0, it['prompt']) for it in dev_slice]
            _, dev_stu_txt = hf_generate(model, tok, dev_stu_p, 'student', max_new_tokens=640, temp=0.0, bs=16)
            stu_acc = mean(score_ifeval_item(it, tx)[0] for it, tx in zip(dev_slice, dev_stu_txt))
            if stu_acc >= best_stu_dev:
                copy_lora_weights(model)
                best_stu_dev = stu_acc
            if step == 1:
                for it, tx in zip(dev_slice, dev_stu_txt):
                    if not score_ifeval_item(it, tx)[0]:
                        err_buf.append({'prompt': it['prompt'], 'iids': it['instruction_id_list'], 'pred': tx})
            if err_buf:
                cand_rules, cand_hint = call_api_optimizer(api_cfg, rules, hint, err_buf[-8:])
                _, dev_tea_txt = hf_generate(model, tok, build_tea_prompts(dev_slice, cand_rules, cand_hint), 'teacher', max_new_tokens=640, temp=0.0, bs=16)
                tea_acc = mean(score_ifeval_item(it, tx)[0] for it, tx in zip(dev_slice, dev_tea_txt))
                accepted = tea_acc >= best_tea_dev
                if accepted:
                    rules, hint, best_tea_dev = cand_rules, cand_hint, tea_acc
                print(f'[IPD IFEval step {step}] dev stu={stu_acc*100:.1f}% tea_cand={tea_acc*100:.1f}% accepted={accepted} rules={len(rules)}', flush=True)

        batch = rng.sample(train_items, 12)
        stu_prefs = [encode_chat(tok, S0, it['prompt']) for it in batch]
        stu_ids, stu_txts = hf_generate(model, tok, stu_prefs, 'student', max_new_tokens=640, temp=1.0, bs=12)
        correct_pairs, wrong_idx = [], []
        for i, (it, sid, stx) in enumerate(zip(batch, stu_ids, stu_txts)):
            if score_ifeval_item(it, stx)[0]:
                correct_pairs.append({'stu_pref': stu_prefs[i], 'stu_ans': sid})
            else:
                wrong_idx.append(i)
        verified_pairs = []
        if wrong_idx:
            w_items = [batch[i] for i in wrong_idx]
            tea_prefs = build_tea_prompts(w_items, rules, hint)
            tea_ids, tea_txts = hf_generate(model, tok, tea_prefs, 'teacher', max_new_tokens=640, temp=0.0, bs=len(wrong_idx))
            for wi, tpref, tid, ttx in zip(wrong_idx, tea_prefs, tea_ids, tea_txts):
                if score_ifeval_item(batch[wi], ttx)[0]:
                    verified_pairs.append({'stu_pref': stu_prefs[wi], 'tea_pref': tpref, 'stu_ans': stu_ids[wi], 'tea_ans': tid})
                else:
                    err_buf.append({'prompt': batch[wi]['prompt'], 'iids': batch[wi]['instruction_id_list'], 'pred': stu_txts[wi]})
        loss_val, gnorm = (0.0, 0.0)
        if verified_pairs:
            loss_val, gnorm = distill_step(model, opt, tok, verified_pairs, correct_pairs)
        print(f'[IPD IFEval step {step}/{args.steps}] corr={len(correct_pairs)}/12 fixes={len(verified_pairs)}/{len(wrong_idx)} loss={loss_val:.3f} gnorm={gnorm:.2f} sec={time.monotonic()-ts:.1f}s', flush=True)

    train_min = (time.monotonic() - t_start) / 60.0
    print(f'[IPD IFEval] Training done in {train_min:.2f}m. Evaluating full IFEval (541)...', flush=True)
    res = eval_ifeval(model, tok, f'ipd_4b_t{args.steps}_s{args.seed}', bs=16, max_new_tokens=1024, adapter_name='student')
    res['train_min'] = train_min
    res['final_rules'] = rules
    res['final_hint'] = hint
    (OUT_DIR / f'ipd_4b_t{args.steps}_s{args.seed}_result.json').write_text(json.dumps(res, indent=2, ensure_ascii=False))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=['eval_4b', 'eval_9b', 'ipd_4b'], required=True)
    p.add_argument('--steps', type=int, default=25)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--api-model', default='codex/deepseek-v4-flash')
    p.add_argument('--api-base', default='http://172.17.0.1:18892/v1')
    p.add_argument('--api-key', default='')
    args = p.parse_args()
    if args.mode in ('eval_4b', 'eval_9b'):
        mpath = MODEL_4B if args.mode == 'eval_4b' else MODEL_9B
        bs = 16 if args.mode == 'eval_4b' else 4
        tok = AutoTokenizer.from_pretrained(mpath)
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        model = Qwen3_5ForCausalLM.from_pretrained(mpath, dtype=torch.bfloat16, attn_implementation='sdpa', local_files_only=True).cuda()
        eval_ifeval(model, tok, f'default_{args.mode[-2:]}', bs=bs, max_new_tokens=1024)
    else:
        run_ipd_4b(args)


if __name__ == '__main__':
    main()
