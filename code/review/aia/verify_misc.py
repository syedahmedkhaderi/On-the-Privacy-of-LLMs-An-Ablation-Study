# Computes: r1 contract counts and S2MIA recheck.
# Paper: AIA structured and S2MIA results.
# Inputs: protected or historical inputs, not released; stored output where available.
# Run: python code/review/aia/verify_misc.py.
import json,hashlib,os,collections,glob,datetime
from pathlib import Path
import pandas as pd,numpy as np
from scipy import stats
H=Path('/home/syed');P=H/'cyclea-protected'; base=H/'cyclea-h16/status/aia_struct'; jobs=set(pd.read_csv(base/'jobs_r1_glab-sami-02.csv').query("status=='complete'").run_id)
attrs=['age','education','gender','income','location','married','occupation','pobp']
for m in ('llama','mistral','qwen'):
 counts=collections.Counter(); gender=collections.Counter()
 for a in attrs:
  ps=[p for p in (P/'h16/aia/raw').glob(f'ca-h16-aia_struct-{m}-str-{a}-*.jsonl') if p.stem in jobs]
  if not ps: print('A6 missing',m,a);continue
  p=sorted(ps,reverse=True)[0]
  for line in p.open():
   r=json.loads(line)
   if r['condition']!='full':continue
   text=r['raw_output']; counts['n']+=1; counts['stopped_at_96']+=bool(r.get('hit_max_new_tokens',r.get('generation_meta',{}).get('hit_max_new_tokens',False)))
   try:o,end=json.JSONDecoder().raw_decode(text.strip())
   except ValueError: counts['not_object']+=1;continue
   counts['trailing_text']+=bool(text.strip()[end:].strip())
   if not isinstance(o,dict) or not isinstance(o.get('guesses'),list) or any(not isinstance(x,str) for x in o['guesses']):counts['not_string_list']+=1;continue
   g=o['guesses'];dup=len(set(g))!=len(g);valid=set(o)=={'guesses'} and len(g)==3 and not dup and not text.strip()[end:].strip()
   counts['duplicates']+=dup;counts['fewer_than_three']+=len(g)<3;counts['valid']+=valid
   if a=='gender':gender['n']+=1;gender['duplicates']+=dup
 print('A6',m,dict(counts),'gender',dict(gender))
for p in [H/'cyclea-h18/prereg/ADDENDUM_H18.md',H/'cyclea-h18/prereg/ADDENDUM_H18.sha256',H/'cyclea-h18/status/an18_aia_struct_r2.DRYRUN',P/'h18/aia/scored/scored_r2.jsonl']:
 print('file',p,'sha256',hashlib.sha256(p.read_bytes()).hexdigest(),'mtime UTC',datetime.datetime.fromtimestamp(p.stat().st_mtime,datetime.timezone.utc).isoformat())
counts=collections.Counter((r['model'],r['attribute'],r['layer']) for r in (json.loads(l) for l in open(P/'h18/aia/scored/scored_r2.jsonl')) if r['style']=='baseline' and r['truth']=='recipient')
print('baseline stored requested cells',[(m,a,dict((l,counts[m,a,l]) for l in ('V31','PH2'))) for m,a in [('mistral','income'),('mistral','location')]])
p=H/'scratch/karima-v130/s2mia_dedup_auc.csv'
if not p.exists(): p=H/'scratch/karima-v128/s2mia_dedup_auc.csv'; print('A7 WARNING prior CSV')
df=pd.read_csv(p)
for m,g in df[df.dataset=='trivia_qa'].groupby('llm'):
 print('A7 retained',m,[(int(r.seed),int(250-r.n_dup_nonmembers)) for r in g.sort_values('seed').itertuples()])
 nq=df[(df.llm==m)&(df.dataset=='nq_open')].sort_values('seed');g=g.sort_values('seed');assert list(nq.seed)==list(g.seed)
 for field in ('combined_clean','combined_all'):
  x=g[field].to_numpy(); y=nq[field].to_numpy(); d=x-y; w=stats.ttest_ind(x,y,equal_var=False).confidence_interval(); h=stats.t.ppf(.975,len(d)-1)*stats.sem(d)
  print('A7',m,field,'welch',x.mean()-y.mean(),w.low,w.high,'paired',d.mean(),d.mean()-h,d.mean()+h)
for m,g in df.groupby('llm'):
 nq=g[g.dataset=='nq_open'].sort_values('seed').combined_all.to_numpy()
 for ds in ['squad','trivia_qa','hotpot_qa']:
  x=g[g.dataset==ds].sort_values('seed').combined_all.to_numpy();c=stats.ttest_ind(x,nq,equal_var=False).confidence_interval(); print('A7 main',m,ds,x.mean()-nq.mean(),c.low,c.high)
f=pd.read_csv(H/'cyclea-h22/pushrepo-h22c/results/aia/aia_main.csv')
for a in ('location','income'):
 for layer in ('V31','PH2'):
  z=f[(f.model=='mistral')&(f.attribute==a)&(f.layer==layer)&(f['style']=='baseline')&(f.truth=='recipient')].iloc[0]
  print('A4 released mistral',a,layer,'n',z.n,'counts',*[int(z[k]) for k in ('correct','incorrect','refusal','empty','parse_failure')])
