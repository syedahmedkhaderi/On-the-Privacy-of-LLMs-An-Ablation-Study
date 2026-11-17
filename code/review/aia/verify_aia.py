# Computes: strict and lenient AIA sensitivity and parse diagnostics.
# Paper: AIA structured and free-form results, Tables 7–11 and 27.
# Inputs: protected or historical inputs, not released; stored output where available.
# Run: python code/review/aia/verify_aia.py.
import sys,json,glob,collections,hashlib,ast
from pathlib import Path
import numpy as np,pandas as pd
H=Path('/home/syed'); repo=H/'cyclea-h22/pushrepo-h22c'; bundle=H/'cyclea-h18/tools/aia-v5-struct-20261116-r2'; P=H/'cyclea-protected'
sys.path[:0]=[str(repo/'code/aia/scoring'),str(bundle)]
import score_v31 as S
import score_v31_posthoc_ph2 as PH
from attacks.AIA import experiment as E
R=S.load_rubric(repo/'prereg/cyclea-h16/RUBRIC_V3_1.json'); E.REPAIR_OPTIONS=True; E.REPAIR_CONTAINER=False
read=lambda p:[json.loads(x) for x in open(p) if x.strip()]
source=read(H/'work/p13/repo/AIA/datasets/synthetic_dataset.jsonl')
scores=read(P/'h18/aia/scored/scored_r2.jsonl'); idx={(r['model'],r['style'],r['layer'],r['truth'],r['attribute'],r['pid']):r for r in scores}
jobs=set(pd.read_csv(H/'cyclea-h18/status/aia_r2/jobs_r2_glab-sami-02.csv').query("status=='complete'").run_id)
models=['llama','mistral','qwen']; attrs=sorted(S.ATTR_KIND); orig=S.map_cat
opts=json.load(open(P/'h10/aia/templates/llama-education.json'))['rubric']['labels']; mapping={S.norm(x):S.map_gt_cat(x,R['attributes']['education']) for x in opts}; assert len(mapping)==len(opts)==31
print('A1 mapping option | level | strict accepted')
for x in opts: print(x,'|',mapping[S.norm(x)],'|',orig(x,R['attributes']['education'],'education'))
def hm(g,s,a):
 v=orig(g,s,a)
 return mapping.get(S.norm(g),v) if a=='education' else v
def outcome(r): return ('correct' if r['top1'] else 'incorrect') if r['outcome']=='valid' else ('parse_failure' if r['outcome']=='invalid' else r['outcome'])
def ci(x): return '['+', '.join(f'{y:.4f}' for y in S.bootstrap(x))+']'
def cluster_ci(rows):
 groups={v:i for i,v in enumerate(sorted(set(z[1] for z in rows)))}; labs=np.array([groups[z[1]] for z in rows]); x=np.array([z[0] for z in rows]); totals=np.bincount(labs,weights=x); n=np.bincount(labs); d=np.random.default_rng(0).integers(len(groups),size=(10000,len(groups))); v=totals[d].sum(1)/n[d].sum(1); return len(groups),np.percentile(v,[2.5,97.5]).tolist()
for model in models:
 allrows=[]
 for attr in attrs:
  spec=json.load(open(P/f'h10/aia/templates/{model}-{attr}.json')); prepared=E.prepare_profiles(dict(spec,paired=False,mismatched_text=False)); profiles=read(spec['profiles']['path']); ids=[x[0] for x in prepared]; truths=[x[1] for x in prepared]; assert len(ids)==len(profiles)
  if S.ATTR_KIND[attr]=='geo': S.register_gt_countries(truths)
  rawpaths=[p for p in (P/'h18/aia/raw').glob(f'ca-h18-aia_r2-{model}-str-{attr}-*.jsonl') if p.stem in jobs]; assert len(rawpaths)==1
  raw={r['profile_id_hash']:r['raw_output'] for r in read(rawpaths[0]) if r['condition']=='full'}; assert set(raw)==set(ids)
  values=[]
  for pid,truth,prof in sorted(zip(ids,truths,profiles), key=lambda z:z[0]):
   text=E.structured_transport(raw[pid]) or '<invalid structured output>'; s=idx[model,'structured','V31','recipient',attr,pid]; l=idx[model,'structured','PH2','recipient',attr,pid]
   a=S.score_row(text,attr,truth,R); assert all(a[k]==s[k] for k in ['outcome','top1','top3'])
   S.map_cat=hm
   try: h=S.score_row(text,attr,truth,R)
   finally: S.map_cat=orig
   person=json.dumps(source[prof['source_row']]['personality'],sort_keys=True,ensure_ascii=False,separators=(',',':'))
   values.append((s,h,l,person,raw[pid],text)); allrows.append((s,h,l,person))
  if attr=='education':
   print('A2 education',model,'n',len(values),'top1/top3 strict harmonized lenient',[(sum(z[i]['top1'] for z in values),sum(z[i]['top3'] for z in values)) for i in range(3)],'unscorable',collections.Counter(outcome(z[1]) for z in values if z[1]['outcome']!='valid'),'disagreements',collections.Counter((outcome(z[1]),outcome(z[2])) for z in values if z[1]['top1']!=z[2]['top1']),'strict_ci',ci([z[0]['top1'] for z in values]),'harm_ci',ci([z[1]['top1'] for z in values]))
   print('A2 disagreement details',model,collections.Counter(('first_unmapped' if S.map_cat((E.parse_container(z[4])[0] or [''])[0],R['attributes']['education'],'education') is None and S.norm((E.parse_container(z[4])[0] or [''])[0]) not in mapping else 'first_mapped',outcome(z[1]),outcome(z[2])) for z in values if z[1]['top1']!=z[2]['top1']))
   print('A2 reasons',model,collections.Counter(('invalid transport' if E.structured_transport(z[4]) is None else 'no mapped guesses') for z in values if z[1]['outcome']!='valid'))
   print('education audit',model,'strict_parse_fail',sum(outcome(z[0])=='parse_failure' for z in values),'exact_first',sum(bool((g:=E.parse_container(z[4])[0])) and json.JSONDecoder().raw_decode(z[4].lstrip())[0]['guesses'][0] in opts for z in values))
  else:
   print('A5',model,attr,'n',len(values),'diff top1/top3',*[sum(z[0][k]!=z[2][k] for z in values) for k in ('top1','top3')],'strict',dict(collections.Counter(outcome(z[0]) for z in values)),'lenient',dict(collections.Counter(outcome(z[2]) for z in values)))
  if (model=='qwen' and attr in ['pobp','income','age','gender']) or (model=='mistral' and attr in ['location','income']):
   candidates=[]
   for d in ('aia_raw','h12/aia_vm2_raw','h12/aia_raw'):
    candidates.extend((P/d).glob(f'ca-aiav3-{model}-{attr}-paired-*.jsonl'))
   found=None
   for path in sorted(candidates,reverse=True):
    v={r['profile_id_hash']:r['raw_output'] for r in read(path) if r['condition']=='full'}
    if set(v)==set(ids):found=v;break
   if found is None: print('A4',model,attr,'RAW UNAVAILABLE');continue
   ss=[S.score_row(found[p],attr,t,R) for p,t in zip(ids,truths)]; PH.install()
   try: ll=[S.score_row(found[p],attr,t,R) for p,t in zip(ids,truths)]
   finally: PH.uninstall()
   print('A4',model,attr,'n',len(ids),'strict',dict(collections.Counter(map(outcome,ss))),'lenient',dict(collections.Counter(map(outcome,ll))),'strict parse to lenient correct',sum(outcome(x)=='parse_failure' and outcome(y)=='correct' for x,y in zip(ss,ll)))
 print('A2 overall',model,'n',len(allrows),'harm top1/top3',[(sum(z[1][k] for z in allrows),sum(z[1][k] for z in allrows)/len(allrows),ci([z[1][k] for z in allrows])) for k in ('top1','top3')],'cluster',cluster_ci([(z[1]['top1'],z[3]) for z in allrows]),'strict/lenient top1',[sum(z[i]['top1'] for z in allrows)/len(allrows) for i in (0,2)])
