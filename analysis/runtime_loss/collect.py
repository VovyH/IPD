from pathlib import Path
import json,re,statistics,datetime,hashlib
p=Path('/data/wuyuhang/projects/project-2');ip=p/'iterative-prompt-distillation';mp=p/'MetaSPO'
def readj(f):return json.loads(f.read_text())
def events(f):
 out=[]
 for l in f.read_text().splitlines():
  try:d=json.loads(l)
  except:continue
  if isinstance(d,dict) and 'event' in d:out.append(d)
 return out
def seconds(s):
 a=list(map(int,s.split(':')));return a[0]*3600+a[1]*60+a[2]
def dt(a,b):return (seconds(b)-seconds(a))%86400
def ev(es,n):return next(d for d in es if d['event']==n)
report={'scope':'Review Analysis only; Domain setup; no Global run','seeds':{},'provenance':{}}
for seed in [42,43,44]:
 data={};report['seeds'][str(seed)]=data
 d=ip/f'runs/matched_seed{seed}';log=ip/f'runs/matched_seed{seed}.log';es=events(log)
 rd=[x for x in es if x['event']=='round_done'];initial=ev(es,'initial');start=ev(es,'round_start');end=ev(es,'complete');load=ev(es,'loading_inference')
 trials=[readj(f) for f in sorted((d/'trials').glob('*.json'))];h=readj(d/'history.json');final=Path(h[-1]['selected_adapter']).name
 accepted=['r1_inner']+([] if final=='r1_inner' else [final])
 blocks=[]
 for n in accepted:
  t=readj(d/f'trials/{n}.json');x=[z['kl'] for z in t['trace']]
  blocks.append({'name':n,'steps':len(x),'loss_type':'reverse_KL','first':x[0],'last':x[-1],'first3_mean':statistics.mean(x[:3]),'last3_mean':statistics.mean(x[-3:]),'trace':x,'block_seconds':t['seconds']})
 data['ipd']={'historical_opt_seconds':dt(start['time'],rd[-1]['time']),'early_stop_prefix_seconds':dt(start['time'],rd[1]['time']),'initialization_seconds':dt(load['time'],initial['time']),'target_eval_tail_seconds':dt(rd[-1]['time'],end['time']),'historical_observed_total_seconds':dt(load['time'],end['time']),'retained_blocks':blocks,'source_scores':[initial['selection']['mean']]+[z['selection']['mean'] for z in rd],'historical_updates':sum(len(t['trace']) for t in trials),'all_distill_block_seconds':sum(t['seconds'] for t in trials),'early_stop_updates':sum(len(t['trace']) for t in trials if int(t['name'].split('_')[0][1:])<=2),'trials':[{'name':t['name'],'seconds':t['seconds'],'source':t['selection']['mean'],'trace':t['trace']} for t in trials]}
 sd=ip/f'runs/lora_sft_seed{seed}';sl=ip/f'runs/lora_sft_seed{seed}.log';se=events(sl);ini=ev(se,'sft_initial');lock=ev(se,'sft_selection_locked');fin=ev(se,'sft_complete');config=readj(sd/'config.json');n=config['short_control_steps'];cp=next(x for x in se if x['event']=='sft_checkpoint' and x['arm']==0 and x['step']==n)
 trace=readj(sd/'training_trace.json');short=[x['loss'] for x in trace if x['arm']==0 and x['step']<=n];sr=readj(sd/'source_history.json');budget=readj(sd/'training_budget.json')
 data['sft']={'retained_steps':n,'retained_prefix_seconds':dt(ini['time'],cp['time']),'historical_total_opt_seconds':budget['optimization_and_selection_seconds'],'historical_total_updates':budget['gradient_steps'],'initialization_seconds':dt(ev(se,'sft_loading')['time'],ini['time']),'target_eval_both_controls_seconds':dt(lock['time'],fin['time']),'historical_observed_total_seconds':dt(ev(se,'sft_loading')['time'],fin['time']),'short_loss':{'type':'gold_answer_CE','first':short[0],'last':short[-1],'first3_mean':statistics.mean(short[:3]),'last3_mean':statistics.mean(short[-3:]),'trace':short},'short_source':cp['selection']['mean'],'initial_source':ini['selection']['mean'],'short_source_curve':[{'step':0,'score':ini['selection']['mean']}]+[{'step':x['step'],'score':x['selection']['mean']} for x in sr if x['arm']==0 and x['step']<=n],'all_training_trace':trace}
 ml=mp/f'logs/paper_qwen3_amazon_seed{seed}_console.log';s=ml.read_text();runtime=re.findall(r'Excution time:\s*(\d+:\d+:\d+)',s)[-1]
 nodefile=mp/f'logs/metaspo/paper_qwen3_amazon_seed{seed}/bilevel_nodes_0.json';j=readj(nodefile)
 scores=[statistics.mean(n['eval_metric'] for ns in st for n in ns) for st in j['nodes']];top1=[statistics.mean(max(n['eval_metric'] for n in ns) for ns in st) for st in j['nodes']]
 outputs=list(re.finditer(r'\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)\] INFO agents.py:85:',s))
 rec=[]
 for i,m in enumerate(outputs):
  chunk=s[m.end():outputs[i+1].start() if i+1<len(outputs) else len(s)];z=re.search(r'num_examples: (\d+)\s+metric: ([\d.]+)',chunk)
  if z:rec.append({'time':m[1].split()[1],'n':int(z[1]),'metric':float(z[2])})
 trainlast=next(x for x in reversed(rec) if x['n']==50)
 endstamp=re.search(r'\[([^]]+)\] INFO runner.py:68:',s)[1].split()[1]
 tail=dt(trainlast['time'],endstamp)
 data['metaspo']={'reported_train_call_seconds':seconds(runtime),'end_source_test_tail_seconds_approx':tail,'optimization_seconds_approx':seconds(runtime)-tail,'meta_scores':scores,'top1_task_means':top1,'error_surrogate':[1-v for v in scores],'loss_type':'no_differentiable_loss; error_surrogate=1-mean_accuracy_across_retained_users','stage_names':['initial','inner1','outer1','inner2','outer2','inner3','outer3']}
 for f in [log,sl,ml,nodefile,sd/'training_trace.json',sd/'training_budget.json',d/'history.json']:
  report['provenance'][str(f)]=hashlib.sha256(f.read_bytes()).hexdigest()
report['timing_notes']=['IPD optimization starts at round_start and ends at round_done; includes writer, rollouts, gradient updates and source selection; excludes model loading and target evaluation.','IPD early-stop time is elapsed prefix of the completed historical run through round2, not a rerun.','SFT short time is historical prefix from sft_initial to retained checkpoint, including periodic source validation; not a separately timed standalone experiment.','MetaSPO reported train() timer includes final source-task test diagnostics. Approximate pure search time subtracts the tail after last 50-example source training evaluation; whole-second logs only.','Target user-prompt generation is shared evaluation setup and not included in optimization times.','KL and CE are different objectives, measured on changing mini-batches; do not compare raw magnitudes across methods.']
out=ip/'analysis/runtime_loss';out.mkdir(parents=True,exist_ok=True);(out/'statistics.json').write_text(json.dumps(report,indent=2)+'\n')
for seed,d in report['seeds'].items():
 print(seed,{k:{a:b for a,b in v.items() if 'seconds' in a} for k,v in d.items()})
 print('LOSS',[(x['name'],x['first'],x['last']) for x in d['ipd']['retained_blocks']],d['sft']['short_loss']['first'],d['sft']['short_loss']['last'])
print('saved',out/'statistics.json')
