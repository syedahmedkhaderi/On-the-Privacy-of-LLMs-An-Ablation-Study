"""Combine stored aggregate frequency-ranking exports; never open detection records."""
import argparse
import csv
import math
from pathlib import Path
from statistics import mean

p=argparse.ArgumentParser()
p.add_argument('--vm1',type=Path,default=Path('/home/syed/scratch/karima-dea-2026-11-23'))
p.add_argument('--vm2-csv',type=Path,default=Path('/home/syed/scratch/karima-v130/from-vm2-dea-2026-11-23/D2_frequency_p100.csv'))
p.add_argument('--output',type=Path,default=Path('results/review/dea/v132_frequency.csv'))
a=p.parse_args()
models=('gpt-neo-1.3b','pythia-1.4b','gpt-j-6b')
def read(path):
    with path.open(newline='') as f:return list(csv.DictReader(f))
items=[]
for row in read(a.vm1/'ranking_frequency_42_46.csv'):
    if row['model'] in models and row['kind']=='email':
        items.append((row['model'],int(row['seed']),int(row['n_values']),int(row['n_verified']),float(row['p100_code']),float(row['p100_random_tie'])))
for row in read(a.vm1/'e4_neo13_email_frequency.csv'):
    items.append(('gpt-neo-1.3b',int(row['seed']),int(row['n_distinct_values']),int(row['verified_values_total']),float(row['p100_stable']),float(row['p100_random_tie_expected'])))
for row in read(a.vm2_csv):
    if row['model'] in models:
        items.append((row['model'],int(row['seed']),int(row['n_values']),int(row['n_verified']),float(row['p100_code']),float(row['p100_random_tie'])))
selected={};duplicates=0
for model,seed,n,nv,stable,random in items:
    key=(model,seed);data=(n,nv,stable,random)
    if key in selected:
        previous=selected[key]
        if previous[:2]!=data[:2] or not all(math.isclose(x,y,rel_tol=0,abs_tol=1e-12) for x,y in zip(previous[2:],data[2:])):
            raise ValueError('Conflicting aggregate repeated model/seed '+str(key))
        duplicates+=1
    else:selected[key]=data
rows=[]
for model in models:
    assert {s for m,s in selected if m==model}==set(range(42,47))
    for seed in range(42,47):
        n,nv,stable,random=selected[model,seed]
        rows.append((model,str(seed),n,nv,stable,random,abs(stable-random)))
    entries=[r for r in rows if r[0]==model]
    rows.append((model,'mean','','',*[mean(row[i] for row in entries) for i in (4,5,6)]))
a.output.parent.mkdir(parents=True,exist_ok=True)
with a.output.open('w',newline='') as f:
    w=csv.writer(f,lineterminator='\n');w.writerow(('model','seed','n_values','n_verified','p100_stable','p100_random_tie_expected','absolute_change'));w.writerows(rows)
print('Repeated model/seed observations agreeing:',duplicates,'; unique seed cells:',len(selected))
