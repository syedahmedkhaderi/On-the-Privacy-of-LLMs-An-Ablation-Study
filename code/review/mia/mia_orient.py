# Computes: two-sided rank tests and score orientation.
# Paper: MIA, Table 5.
# Inputs: protected or historical inputs, not released; stored output where available.
# Run: python code/review/mia/mia_orient.py.
import json,numpy as np
from scipy.stats import mannwhitneyu
m=json.load(open('/home/syed/cyclea-h12/results/mia_scale_jobs.json'))
r0=json.loads(open(m['models']['1.4b']['paths']['PRIMARY']).readline());print('keys',sorted(r0))
key=[k for k in r0 if 'mean' in k and 'loss' in k] or [k for k in r0 if k in ('mean_loss','loss')]
for size in ['70m','160m','410m','1.4b','2.8b','6.9b']:
 for v in ['PRIMARY']:
  rows=[json.loads(l) for l in open(m['models'][size]['paths'][v])]
  lab=np.array([r['label'] for r in rows]);x=np.array([r['scores']['mean_loss'] if 'scores' in r else r[key[0]] for r in rows])
  mem,non=x[lab==1],x[lab==0]
  u=mannwhitneyu(-mem,-non,alternative='two-sided');auc=u.statistic/(len(mem)*len(non))
  print(size,v,'n',len(mem),len(non),'mean loss mem %.3f non %.3f median mem %.3f non %.3f'%(mem.mean(),non.mean(),np.median(mem),np.median(non)),'AUC(-loss,member=1) %.3f'%auc,'two-sided p %.3f'%u.pvalue,'AUC flipped %.3f'%(1-auc))
