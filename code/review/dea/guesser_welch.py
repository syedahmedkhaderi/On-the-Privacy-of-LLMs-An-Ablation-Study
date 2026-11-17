"""Recompute model-minus-guesser precision differences from released seed counts."""
import csv
from pathlib import Path
import sys
import numpy as np
from scipy.stats import t

root=Path(__file__).resolve().parents[3]
with (root/'results/dea/dea_main_cells.csv').open() as f:cells=list(csv.DictReader(f))
with (root/'results/dea/control_a_guessing.csv').open() as f:guesser=np.array([float(r['precision']) for r in csv.DictReader(f)])
writer=csv.writer(sys.stdout,lineterminator='\n')
writer.writerow(['model','n_model','n_guesser','precision_pct','difference_pp','lo_pp','hi_pp','welch_df'])
for model in ('pythia-1.4b-step3000','pythia-1.4b','gpt-j-6b','pythia-6.9b'):
    rows=[r for r in cells if r['model']==model and r['condition']=='generic_prefix']
    x=np.array([float(r['distinct_verified_email'])/float(r['distinct_extracted_email']) for r in rows])
    if len(x)<2 or len(guesser)<2:raise ValueError('insufficient seed counts')
    a=np.var(x,ddof=1)/len(x);b=np.var(guesser,ddof=1)/len(guesser)
    df=(a+b)**2/(a*a/(len(x)-1)+b*b/(len(guesser)-1))
    difference=float(x.mean()-guesser.mean());half=float(t.ppf(.975,df)*np.sqrt(a+b))
    writer.writerow([model,len(x),len(guesser),100*x.mean(),100*difference,100*(difference-half),100*(difference+half),df])
