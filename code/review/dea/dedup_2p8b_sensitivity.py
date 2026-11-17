"""Recompute 2.8B generic-prefix deduplication sensitivity from public seed counts."""
import csv
from pathlib import Path
import sys
import numpy as np
from scipy.stats import t

root=Path(__file__).resolve().parents[3]
with (root/'results/dea/dea_main_cells.csv').open() as f:rows=list(csv.DictReader(f))
def values(model):
    out=[float(r['distinct_verified_email']) for r in rows if r['model']==model and r['condition']=='generic_prefix']
    if len(out)!=5:raise ValueError('expected five seeds per model')
    return np.array(out)
a=values('pythia-2.8b');b=values('pythia-2.8b-deduped')
ratio=b.mean()/a.mean()
se=np.sqrt(a.var(ddof=1)/len(a)/a.mean()**2+b.var(ddof=1)/len(b)/b.mean()**2)
half=t.ppf(.975,4)*se
rng=np.random.default_rng(0)
boot=rng.choice(b,(10000,len(b))).mean(axis=1)/rng.choice(a,(10000,len(a))).mean(axis=1)
lo,hi=np.percentile(boot,[2.5,97.5])
w=csv.writer(sys.stdout,lineterminator='\n');w.writerow(['model','condition','ratio','df4_lo','df4_hi','bootstrap_lo','bootstrap_hi','draws','seed'])
w.writerow(['pythia-2.8b','generic_prefix',ratio,np.exp(np.log(ratio)-half),np.exp(np.log(ratio)+half),lo,hi,10000,0])
