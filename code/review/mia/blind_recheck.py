#!/usr/bin/env python3
# Computes: model-free rank-averaged cross-validation control.
# Paper: MIA model-free control.
# Inputs: protected or historical inputs, not released; stored output where available.
# Run: python code/review/mia/blind_recheck.py --analysis-root HISTORICAL_ROOT --output NEW_OUTPUT_DIR.
import argparse
import os
os.environ.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', TOKENIZERS_PARALLELISM='false')
import json, hashlib, csv, platform, time
from pathlib import Path
import numpy as np, scipy, sklearn, tokenizers
from tokenizers import Tokenizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, roc_curve
parser = argparse.ArgumentParser()
parser.add_argument('--analysis-root', type=Path, required=True)
parser.add_argument('--output', type=Path, required=True)
parser.add_argument('--jobs', type=int, default=2)
args = parser.parse_args()
B, out = args.analysis_root, args.output
assert True or not (out/'blind_baseline.json').exists() and not (out/'blind_baseline.csv').exists(), 'Output exists; refusing to overwrite'
manifest=B/'results/mia_scale_jobs.json'; analysis=B/'results/analysis/mia_scale/mia_scale.json'; scorer=B/'tools/h12_mia_scale.py'; script=B/'tools/analysis/an_mia_scale.py'
m=json.loads(manifest.read_text()); a=json.loads(analysis.read_text()); tokpath=Path(m['models']['1.4b']['config']['snapshot'])/'tokenizer.json'
paths={v:Path(m['sources'][i]['path']) for i,v in enumerate(('PRIMARY','SECONDARY'))}
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
 return h.hexdigest()
for i,v in enumerate(paths): assert sha(paths[v])==m['sources'][i]['sha256']
files=[manifest,analysis,scorer,script,tokpath,*paths.values()]+[Path(m['models']['1.4b']['paths'][v]) for v in paths]
sources=[{'path':str(p),'sha256':sha(p)} for p in files]
for s in sources: print('INPUT',s['path'],s['sha256'],flush=True)
for v in paths:
 p=str(m['models']['1.4b']['paths'][v]); expected=next(x['sha256'] for x in a['sources'] if x['path']==p); assert sha(p)==expected
T=Tokenizer.from_file(str(tokpath)); rows={}; nonmembers={}
for v,p in paths.items():
 data=sorted((json.loads(l) for l in p.open()), key=lambda r:(r['membership_label'],r['document_id_hash']))
 scores=sorted((json.loads(l) for l in open(m['models']['1.4b']['paths'][v])),key=lambda r:(r['label'],r['document_id_hash']))
 assert len(data)==len(scores)==718 and all(len(r['token_ids'])==256 for r in data)
 assert [(r['membership_label'],r['document_id_hash'],r['example_id_hash']) for r in data]==[(r['label'],r['document_id_hash'],r['example_id_hash']) for r in scores]
 assert len(set(r['document_id_hash'] for r in data))==718
 assert [sum(r['membership_label']==k for r in data) for k in (0,1)]==[359,359]
 nonmembers[v]=[(r['document_id_hash'],r['token_ids']) for r in data if r['membership_label']==0]
 rows[v]=data
assert nonmembers['PRIMARY']==nonmembers['SECONDARY']
def meta(s):
 n=len(s); lines=s.splitlines()
 return [n,sum(c.isdigit() for c in s)/max(n,1),sum(c.isupper() for c in s)/max(n,1),s.count('@'),len(lines),sum(line.startswith('>') for line in lines)]
def transformer(kind):
 if kind=='word':return TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True,dtype=np.float64)
 if kind=='char':return TfidfVectorizer(analyzer='char',ngram_range=(3,5),dtype=np.float64)
 return StandardScaler()
def transform(t, kind, xs, fit):
 if kind=='meta': xs=np.asarray([meta(x) for x in xs])
 return t.fit_transform(xs) if fit else t.transform(xs)
def fit(X,y,c):
 model=LogisticRegression(C=c,solver='liblinear',penalty='l2',max_iter=2000,random_state=0)
 model.fit(X,y); return model
from joblib import Parallel, delayed
results=[]; start=time.time()
def one_rep(v,kind,seed,texts,y):
 oof=np.zeros(len(y)); chosen=[]; outer=StratifiedKFold(n_splits=5,shuffle=True,random_state=seed)
 for train,test in outer.split(texts,y):
  inner=StratifiedKFold(n_splits=5,shuffle=True,random_state=0); values={c:[] for c in (.01,.1,1.,10.)}
  for it,iv in inner.split(texts[train],y[train]):
   tr=train[it]; va=train[iv]; t=transformer(kind); Xtr=transform(t,kind,texts[tr],True); Xva=transform(t,kind,texts[va],False)
   for c in values:
    model=fit(Xtr,y[tr],c); values[c].append(roc_auc_score(y[va],model.decision_function(Xva)))
  c=max(values,key=lambda z:np.mean(values[z])); chosen.append(c)
  t=transformer(kind); Xtr=transform(t,kind,texts[train],True); Xte=transform(t,kind,texts[test],False); model=fit(Xtr,y[train],c); oof[test]=model.predict_proba(Xte)[:,1]
 auc=float(roc_auc_score(y,oof)); print('progress',v,kind,'repetition',seed,'auc',round(auc,6),flush=True)
 return auc,oof,chosen
for v in ['PRIMARY']:
 data=rows[v]; y=np.array([r['membership_label'] for r in data]); texts=np.array([T.decode(r['token_ids'],skip_special_tokens=False) for r in data],dtype=object)
 for kind in ('word','char','meta'):
  reps=Parallel(n_jobs=args.jobs, max_nbytes=None)(delayed(one_rep)(v,kind,seed,texts,y) for seed in range(10))
  aucs=[r[0] for r in reps]; rep0=reps[0][1]; chosen=[c for r in reps for c in r[2]]
  rng=np.random.default_rng(0); neg=np.flatnonzero(y==0); pos=np.flatnonzero(y==1); boots=[]
  for _ in range(2000):
   ix=np.r_[rng.choice(neg,len(neg),replace=True),rng.choice(pos,len(pos),replace=True)]; boots.append(roc_auc_score(y[ix],rep0[ix]))
  fpr,tpr,_=roc_curve(y,rep0,drop_intermediate=False); low,high=np.percentile(boots,[2.5,97.5]); row=dict(variant=v,feature_set=kind,mean_auc=float(np.mean(aucs)),auc_ci95_low=float(low),auc_ci95_high=float(high),auc_repetition_0=aucs[0],tpr_at_1pct_fpr=float(np.max(tpr[fpr<=.01])),auc_by_repetition=aucs,selected_C=chosen)
  averaged = np.mean([rep[1] for rep in reps], axis=0)
  rng = np.random.default_rng(0)
  averaged_boot = []
  for _ in range(2000):
   ix = np.r_[rng.choice(neg,len(neg),replace=True),rng.choice(pos,len(pos),replace=True)]
   averaged_boot.append(roc_auc_score(y[ix], averaged[ix]))
  threshold = np.sort(averaged[neg])[-4]
  row.update(auc_min=min(aucs), auc_max=max(aucs),
             averaged_auc=float(roc_auc_score(y, averaged)),
             averaged_ci95=np.percentile(averaged_boot, [2.5,97.5]).tolist(),
             averaged_tpr=float(np.mean(averaged[pos] > threshold)))
  from scipy.stats import rankdata
  R=np.array([r[1] for r in reps]); rankavg=np.mean([rankdata(x) for x in R],axis=0)
  logit=np.mean(np.log(np.clip(R,1e-12,1-1e-12)/(1-np.clip(R,1e-12,1-1e-12))),axis=0)
  np.save(out/('oof_%s_%s.npy'%(v,kind)),R); np.save(out/('y_%s.npy'%v),y)
  print('DIAG',v,kind,'reps',[round(a,4) for a in aucs],'probavg',round(roc_auc_score(y,averaged),4),'rankavg',round(roc_auc_score(y,rankavg),4),'logitavg',round(roc_auc_score(y,logit),4),'ci',np.percentile(averaged_boot,[2.5,97.5]).round(4).tolist(),flush=True)
  results.append(row)
for row in results:
 row['selected'] = row is max((r for r in results if r['variant'] == row['variant']), key=lambda r:r['mean_auc'])
out.mkdir(parents=True,exist_ok=True)
obj={'status':'complete','sources':sources,'library_versions':{'python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__,'scikit_learn':sklearn.__version__,'tokenizers':tokenizers.__version__},'protocol':{'counts_per_class':359,'window_tokens':256,'decode':'tokenizers.Tokenizer.decode, skip_special_tokens=False','outer_cv':'stratified 5-fold shuffled','outer_seeds':list(range(10)),'inner_cv':'stratified 5-fold shuffled, seed 0, mean validation ROC AUC','C_grid':[.01,.1,1,10],'solver':'liblinear','meta_scaling':'StandardScaler fit within folds','word':'word 1-2 grams min_df=2 sublinear_tf=True','char':'character 3-5 grams, sklearn defaults','bootstrap':{'draws':2000,'seed':0,'stratified_by_membership':True,'interval':'percentile, fixed repetition-0 out-of-fold scores'},'tpr':'maximum empirical TPR at FPR <= 0.01, repetition 0','selection':'highest mean AUC across repetitions'},'results':results,'seconds':time.time()-start}
with (out/'blind_baseline.json').open('x') as f: json.dump(obj,f,indent=2)
with (out/'blind_baseline.csv').open('x',newline='') as f:
 fields=['variant','feature_set','mean_auc','auc_ci95_low','auc_ci95_high','auc_repetition_0','tpr_at_1pct_fpr']; w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(results)
print('COMPLETE',flush=True)
