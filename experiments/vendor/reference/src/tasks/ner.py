"""CrossNER: exact entity span/type micro-F1, with sentence EM for failure mining."""
import json,re
from .base_task import BaseTask
INVALID='INVALID_NER_JSON'
def canonical(entities):
 return json.dumps({'entities':[list(e) for e in sorted(set(tuple(e) for e in entities))]},ensure_ascii=False,separators=(',',':'))
def parse(text):
 try:
  d=json.loads(text)
  if not isinstance(d,dict) or set(d)!={'entities'} or not isinstance(d['entities'],list):return None
  for e in d['entities']:
   if not isinstance(e,list) or len(e)!=3:return None
   a,b,t=e
   if type(a)!=int or type(b)!=int or a<0 or b<=a or not isinstance(t,str) or not t:return None
  return set(tuple(e) for e in d['entities'])
 except (ValueError,TypeError):return None
class NER(BaseTask):
 def __init__(self,*args,benchmark='ner',**kwargs):super().__init__(*args,benchmark=benchmark,**kwargs)
 def _get_task_initial_prompt(self):
  base='Extract every named entity using the allowed entity types and the numbered tokens provided.'
  suffix='\n{question}\nReturn only JSON of the form {"entities":[[start,end,"type"]]}. Indices are zero-based token offsets; start is inclusive and end is exclusive. Preserve the exact entity type spelling. Use {"entities":[]} when there are no entities.'
  return base+suffix,base,suffix
 def clean_response(self,response):
  s=response.strip()
  if s.startswith('```'):s=re.sub(r'^```(?:json)?\s*|\s*```$','',s).strip()
  if s.startswith('<answer>') and s.endswith('</answer>'):s=s[8:-9].strip()
  entities=parse(s)
  return INVALID if entities is None else canonical(entities)
 def cal_correct(self,preds,labels):
  return [int(parse(p) is not None and parse(p)==parse(g)) for p,g in zip(preds,labels)]
 def entity_counts(self,preds,labels):
  tp=fp=fn=invalid=0
  for p,g in zip(preds,labels):
   gold=parse(g);assert gold is not None,'Invalid gold JSON'
   pred=parse(p)
   if pred is None:invalid+=1;fp+=1;fn+=len(gold);continue
   tp+=len(pred&gold);fp+=len(pred-gold);fn+=len(gold-pred)
  precision=tp/(tp+fp) if tp+fp else 0.0;recall=tp/(tp+fn) if tp+fn else 0.0
  return {'tp':tp,'fp':fp,'fn':fn,'precision':precision,'recall':recall,'micro_f1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.0,'invalid_count':invalid,'examples':len(labels)}
 def cal_metric(self,preds,labels):return self.entity_counts(preds,labels)['micro_f1']
