# Computes: stratified bootstrap, categorical repetition bands and leave-one-out estimates.
# Paper: joint MIA–DEA, Table 23.
# Inputs: protected or historical inputs, not released; stored output where available.
# Run: python code/review/joint/joint_robust.py.
"""Joint MIA-DEA robustness (CPU, stored scores only). Aggregates printed; no identifier values."""
import os;os.environ['OPENBLAS_NUM_THREADS']='1'
import json,sys,numpy as np,pandas as pd
from scipy.special import expit
from scipy.optimize import minimize
B='/home/syed/cyclea-h12';NB=int(sys.argv[1]) if len(sys.argv)>1 else 2000
def logit_fit(X,y,w,init=None):
 if len(set(y[w>0]))<2:return np.full(X.shape[1],np.nan)
 wn=w/w.sum()
 def fg(b):
  z=X@b;p=expit(z);return float(np.sum(wn*(np.logaddexp(0,z)-y*z))),X.T@(wn*(p-y))
 r=minimize(fg,np.zeros(X.shape[1]) if init is None else init,jac=True,method='L-BFGS-B',options={'ftol':1e-12,'gtol':1e-8,'maxiter':300})
 if not r.success or np.any(np.abs(r.x)>35):return np.full(X.shape[1],np.nan)
 return r.x
def wmean(x,w):return np.sum(x*w)/w.sum()
jobs=json.load(open(B+'/results/joint_jobs.json'));meta=json.load(open('/home/syed/cyclea-protected/h12/joint/sample_current.json'))
sample=[json.loads(l) for l in open(meta['records'])];lk={r['value_hash']:r for r in sample}
# design facts
pis=pd.Series([r['sampling_probability'] for r in sample]);print('DESIGN n',len(sample),'certainty',int((pis==1).sum()),'weights',sorted(set(round(1/p,3) for p in pis)))
occ=[len(r['occurrences_sample']) for r in sample];print('occurrences per value',pd.Series(occ).value_counts().sort_index().to_dict())
dl=[len(o['document_ids']) for r in sample for o in r['occurrences_sample']];dl=np.array(dl)
print('doc windows: n',len(dl),'share <256 tokens',round(float((dl<256).mean()),3),'median len',int(np.median(dl)))
same=sum(len({o['document_hash'] for o in r['occurrences_sample']})<len(r['occurrences_sample']) for r in sample);print('values with a repeated document among occurrences',same)
allfull=sum(all(len(o['document_ids'])==256 for o in r['occurrences_sample']) for r in sample);print('values whose every document window has 256 tokens',allfull)
out=[]
for size in ['70m','160m','410m','1.4b','2.8b','6.9b']:
 rows=[json.loads(l) for l in open(jobs['models'][size]['path'])];data=[lk[r['value_hash']] for r in rows];model='pythia-'+size;n=len(rows)
 w=np.array([r['sampling_weight'] for r in data]);y=np.array([int(r['extracted'][model]) for r in data]);cnt=np.log2([r['occurrences'] for r in data]);R=np.array([r['R'] for r in data]);band=np.array([r['band'] for r in data])
 stratum=np.where(np.array([r['sampling_probability'] for r in data])==1,'cert',band)
 b14=np.where(np.isin(band,['1','2-4']),'1-4',band);D=np.column_stack([(b14==b).astype(float) for b in ['5-9','10-24','25-99','100+']])
 rng=np.random.default_rng(0);iid=np.array([rng.multinomial(n,np.full(n,1/n)) for _ in range(NB)],dtype=np.int32)
 rng=np.random.default_rng(1);strat=np.zeros((NB,n),dtype=np.int32);groups=[np.flatnonzero(stratum==s) for s in np.unique(stratum)]
 for b in range(NB):
  for g in groups:np.add.at(strat[b],rng.choice(g,len(g)),1)
 for sig in ['tnll','doc_loss']:
  s=np.array([r[sig] for r in rows]);mu=wmean(s,w);sd=np.sqrt(wmean((s-mu)**2,w));z=(s-mu)/sd
  specs={'log2count':np.column_stack([np.ones(n),z,cnt,R]),'bands':np.column_stack([np.ones(n),z,D,R]),'bands+log2count':np.column_stack([np.ones(n),z,D,cnt,R])}
  for spec,X in specs.items():
   c=logit_fit(X,y,w);res={'model':model,'signal':sig,'spec':spec,'n_extracted':int(y.sum()),'OR':float(np.exp(c[1]))}
   boots={'iid':iid} if spec!='log2count' else {'iid':iid,'stratified':strat}
   for bn,M in boots.items():
    bb=np.array([logit_fit(X,y,w*m,c if np.all(np.isfinite(c)) else None)[1] for m in M]);ok=np.isfinite(bb)
    lo,hi=np.exp(np.percentile(bb[ok],[2.5,97.5]));res[bn]=f'[{lo:.2f}, {hi:.2f}] valid {int(ok.sum())}/{NB}'
   out.append(res);print(json.dumps(res),flush=True)
 if size in ['70m','160m'] :
  s=np.array([r['tnll'] for r in rows]);mu=wmean(s,w);sd=np.sqrt(wmean((s-mu)**2,w));X=np.column_stack([np.ones(n),(s-mu)/sd,cnt,R]);ors=[]
  for i in np.flatnonzero(y==1):
   keep=np.ones(n,bool);keep[i]=False;c=logit_fit(X[keep],y[keep],w[keep]);ors.append(float(np.exp(c[1])))
  print(json.dumps({'model':model,'leave_one_extracted_out_OR_range':[round(min(ors),3),round(max(ors),3)],'n':len(ors),'extracted_in_certainty_stratum':int(((stratum=='cert')&(y==1)).sum())}),flush=True)
pd.DataFrame(out).to_csv('joint_robust.csv',index=False);print('DONE')
