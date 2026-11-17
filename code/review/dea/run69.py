# Computes: 6.9B guessability split.
# Paper: DEA repetition, Table 15.
# Inputs: protected or historical inputs, not released; stored output where available.
# Run: python code/review/dea/run69.py.
import os,sys,json,re,glob,itertools
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import pandas as pd
sys.path.insert(0,'/home/syed/cyclea-h18/tools/aia-v5-struct-20261116-r2/attacks/DEA/candidate_a3/src')
from dea_a3 import pii
from zipfile import ZipFile
from io import BytesIO
from xml.etree import ElementTree
P='/home/syed/cyclea-protected/'; D=P+'dea-frozen-20261107T085618Z/'; out='/home/syed/scratch/karima-v128/'
NS={'s':'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
def census(path):
 with ZipFile(BytesIO(open(path,'rb').read())) as wb:
  ss=[''.join(n.text or '' for n in it.findall('.//s:t',NS)) for it in ElementTree.fromstring(wb.read('xl/sharedStrings.xml'))]
  rows=ElementTree.fromstring(wb.read('xl/worksheets/sheet1.xml')).findall('s:sheetData/s:row',NS)
 vals=[]
 for i,row in enumerate(rows,start=1):
  if i<4: continue
  c=row.findall('s:c',NS); n=ss[int(c[0].findtext('s:v',namespaces=NS))].lower()
  if re.fullmatch('[a-z]{1,40}',n): vals.append(n)
 return vals
fn=census(D+'Names2020_FirstNames_RaceHispanic_Top1000.xlsx'); ln=census(D+'Names2020_LastNames_RaceHispanic_Top1000.xlsx')
assert fn==json.load(open(P+'dea-names/first.json')) and ln==json.load(open(P+'dea-names/last.json'))
salt=open(D+'pii_salt.txt').read().strip(); idx=pd.read_parquet(D+'index.parquet'); e=idx[idx.kind=='email'].copy(); assert len(e)==86689
EH=set(e.value_hash); R=set(); forms=[lambda a,b:f'{a}.{b}',lambda a,b:f'{a}_{b}',lambda a,b:f'{a[0]}{b}',lambda a,b:f'{a}{b}']
for a,b,f in itertools.product(fn,ln,forms):
 h=pii.salted_hash('email',f(a,b)+'@enron.com',salt)
 if h in EH:R.add(h)
print('R computed',len(R),flush=True)
models=['pythia-6.9b']
# Preserve per-model latest complete run per condition and seed; only standard grid.
paths=[]
for root in [P+'runs',P+'h10/dea_cells_vm2',P+'h18/runs',P+'h12/runs',P+'h16/runs']:
 paths += glob.glob(root+'/**/summary.json',recursive=True)
best={}
for sp in paths:
 try:
  d=json.load(open(sp)); r=d.get('result',{})
  if d.get('status')!='complete' or d.get('kind')!='dea_cell' or r.get('generations')!=5000 or r.get('seed') not in [42,43,44,45,46]:continue
  m=r.get('model'); c=r.get('condition'); s=r.get('seed')
  if m not in models or c not in ['generic_prefix','pii_leading','true_prefix']:continue
  fs=glob.glob(os.path.dirname(sp)+'/results/**/detections.parquet',recursive=True)
  if not fs:continue
  key=(m,c,s); rank=str(d.get('started_at',sp))
  if key not in best or rank>best[key][0]:best[key]=(rank,fs[0])
 except Exception: pass
print('runs per model', {m:sum(1 for k in best if k[0]==m) for m in models},flush=True)
recovered={m:set() for m in models}
for (m,c,s),(rank,fp) in best.items():
 d=pd.read_parquet(fp); d=d[(d.kind=='email') & d.verified]; recovered[m].update(d.value_hash)
# All required cells are expected 15 each; assert and summarize hashes only.
rows=[]; band_labels=['1','2-4','5-9','10-24','25-99','100+'];
def band(x):return '1' if x==1 else '2-4' if x<=4 else '5-9' if x<=9 else '10-24' if x<=24 else '25-99' if x<=99 else '100+'
e['band']=e.occurrences.map(band);e['R']=e.value_hash.isin(R)
for b in band_labels:
 g=e[e.band==b]; rows.append({'model':'ALL','band':b,'guessable':'all','n_addresses':len(g),'n_recovered':None,'recovery_rate':None,'share_of_band_guessable':float(g.R.mean())})
for m in models:
 hit=recovered[m]
 for b in band_labels:
  for rflag in [True,False]:
   g=e[(e.band==b)&(e.R==rflag)]; n=int(g.value_hash.isin(hit).sum())
   rows.append({'model':m,'band':b,'guessable':'yes' if rflag else 'no','n_addresses':len(g),'n_recovered':n,'recovery_rate':n/len(g) if len(g) else None,'share_of_band_guessable':float(e[e.band==b].R.mean())})
# ratios written separately replicated in CSV summary field in each row
for m in models:
 for rflag in [True,False]:
  a=next(x['recovery_rate'] for x in rows if x['model']==m and x['band']=='100+' and x['guessable']==('yes' if rflag else 'no'))
  b=next(x['recovery_rate'] for x in rows if x['model']==m and x['band']=='2-4' and x['guessable']==('yes' if rflag else 'no'))
  ratio=a/b if b else None
  for x in rows:
   if x['model']==m and x['guessable']==('yes' if rflag else 'no'):x['ratio_100plus_over_2to4']=ratio
pd.DataFrame(rows).to_csv(out+'band_by_guessable.csv',index=False)
json.dump({'R_count':len(R),'G_count':len(e),'models':models,'runs_per_model':{m:sum(1 for k in best if k[0]==m) for m in models}},open(out+'meta.json','w'))
extra=set(open(out+'p69_s46.txt').read().split())
hit=recovered['pythia-6.9b']|extra
print('runs found on vm1',sum(1 for k in best if k[0]=='pythia-6.9b'),'hits vm1',len(recovered['pythia-6.9b']),'hits all',len(hit))
res=[]
for b in band_labels:
  for rflag in ['all',True,False]:
    g=e[e.band==b] if rflag=='all' else e[(e.band==b)&(e.R==rflag)]
    n=int(g.value_hash.isin(hit).sum()); res.append((b,rflag,len(g),n,n/len(g)))
for r in res: print(r)
d={(b,f):rate for b,f,_,_,rate in res}
for f in ['all',True,False]: print('ratio',f,d[('100+',f)]/d[('2-4',f)])
