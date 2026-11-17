# Computes: duplicate-filtered per-run AUC and Welch intervals.
# Paper: S2MIA, Table 25.
# Inputs: protected or historical inputs, not released; stored output where available.
# Run: python code/review/s2mia/s2mia_dedup_auc.py.
import ast,glob,unicodedata,json
from pathlib import Path
from types import SimpleNamespace
import numpy as np,pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from scipy import stats
src=Path('/home/syed/cyclea-h22/pushrepo-h22c/code/s2mia/replication/s2mia_rep.py')
tree=ast.parse(src.read_text())
fns=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in {'_local_split','_load_raw_dataset'}]
ns={'pd':pd,'ARGS':SimpleNamespace(data_root='/home/syed/cyclea-protected/h10/models')}
exec(compile(ast.Module(body=fns,type_ignores=[]),str(src),'exec'),ns)
runs=pd.read_csv('/home/syed/cyclea-h25/out/S1_runs.csv')
norm=lambda s:' '.join(unicodedata.normalize('NFKC',s).casefold().split())
out=[]
for ds in sorted(runs.dataset.unique()):
  df=ns['_load_raw_dataset'](ds); txt=df.full_sample.map(norm)
  for seed in sorted(runs.seed.unique()):
    mp,nmp=train_test_split(df,train_size=0.8,random_state=int(seed),shuffle=True)
    memtxt=set(txt.loc[mp.index])
    n_ref=min(1000,len(mp)//2,len(nmp)//2)
    rm=mp.sample(n=n_ref,random_state=int(seed)); rn=nmp.sample(n=n_ref,random_state=int(seed))
    em=mp.drop(rm.index).sample(n=1000,random_state=int(seed)); en=nmp.drop(rn.index).sample(n=1000,random_state=int(seed))
    evm=em.sample(n=250,random_state=int(seed)); evn=en.sample(n=250,random_state=int(seed))
    dup_non=np.array([txt.loc[i] in memtxt for i in evn.index])
    for _,r in runs[(runs.dataset==ds)&(runs.seed==seed)].iterrows():
      f=glob.glob(f'/home/syed/cyclea-h1*/results/s2mia/{r.run_id}*/sample_scores_evaluation.csv')
      assert len(f)==1,(r.run_id,f)
      e=pd.read_csv(f[0]); assert list(e.label)==[1]*250+[0]*250
      keep=np.r_[np.ones(250,bool),~dup_non]
      y=e.label.values
      def auc(col,mask):
        s=e[col].values if col!='bleu' else e.s_sem.values
        return roc_auc_score(y[mask],s[mask])
      allm=np.ones(500,bool)
      out.append(dict(llm=r.llm.split('/')[-1],dataset=ds,seed=int(seed),n_dup_nonmembers=int(dup_non.sum()),
        combined_all=auc('combined',allm),combined_published=r.combined,bleu_all=auc('bleu',allm),bleu_published=r.bleu,
        combined_clean=auc('combined',keep),bleu_clean=auc('bleu',keep),
        combined_dupnon_only=auc('combined',np.r_[np.ones(250,bool),dup_non]) if dup_non.sum()>0 else np.nan))
o=pd.DataFrame(out); o.to_csv('/home/syed/scratch/karima-v128/s2mia_dedup_auc.csv',index=False)
print('max |recomputed-published| combined',(o.combined_all-o.combined_published).abs().max(),'bleu',(o.bleu_all-o.bleu_published).abs().max())
def ci(x):
  x=np.asarray(x);h=stats.t.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x));return f'{x.mean():.3f} [{x.mean()-h:.3f}, {x.mean()+h:.3f}]'
def welch(a,b):
  a=np.asarray(a);b=np.asarray(b);va=a.var(ddof=1)/len(a);vb=b.var(ddof=1)/len(b);df=(va+vb)**2/(va**2/(len(a)-1)+vb**2/(len(b)-1));d=a.mean()-b.mean();h=stats.t.ppf(.975,df)*np.sqrt(va+vb);return f'{d:+.3f} [{d-h:.3f}, {d+h:.3f}]'
for llm in o.llm.unique():
  for ds in sorted(o.dataset.unique()):
    g=o[(o.llm==llm)&(o.dataset==ds)]
    print(llm,ds,'dupnon mean',g.n_dup_nonmembers.mean(),'comb all',ci(g.combined_all),'comb clean',ci(g.combined_clean),'bleu clean',ci(g.bleu_clean),'comb dup-only',ci(g.combined_dupnon_only.dropna()) if g.combined_dupnon_only.notna().sum()>1 else '')
  nq=o[(o.llm==llm)&(o.dataset=='nq_open')]
  for ds in ['hotpot_qa','squad','trivia_qa']:
    g=o[(o.llm==llm)&(o.dataset==ds)]
    print('  diff vs nq',llm,ds,'combined clean',welch(g.combined_clean,nq.combined_clean),'bleu clean',welch(g.bleu_clean,nq.bleu_clean))
