"""Import only model-level SECONDARY blind-baseline aggregates from a stored run."""
import argparse,csv,json
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('--input',type=Path,default=Path('/home/syed/scratch/karima-v130/blind_secondary/out/blind_baseline.json'))
p.add_argument('--output',type=Path,default=Path('results/review/mia/v132_secondary_classifier.csv'))
a=p.parse_args()
j=json.loads(a.input.read_text())
assert j['status']=='complete'
rows=j['results']; assert len(rows)==3 and {r['feature_set'] for r in rows}=={'word','char','meta'}
assert all(r['variant']=='SECONDARY' for r in rows) and sum(bool(r['selected']) for r in rows)==1
fields=('variant','feature_set','averaged_auc','averaged_ci95_low','averaged_ci95_high','auc_min','auc_max','averaged_tpr','mean_auc','selected')
a.output.parent.mkdir(parents=True,exist_ok=True)
with a.output.open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=fields,lineterminator='\n');w.writeheader()
    for r in rows:
        assert len(r['averaged_ci95'])==2
        d={k:r[k] for k in fields if k not in ('averaged_ci95_low','averaged_ci95_high')}
        d['averaged_ci95_low'],d['averaged_ci95_high']=r['averaged_ci95']
        w.writerow(d)
