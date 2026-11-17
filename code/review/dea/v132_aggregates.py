"""Rebuild aggregate diagnostics from stored nonprotected review CSV exports.

Input exports are historical aggregates; this script never reads their underlying runs.
"""
import argparse
import csv
from pathlib import Path
from statistics import mean

p = argparse.ArgumentParser()
p.add_argument('--input', type=Path, default=Path('/home/syed/scratch/karima-dea-2026-11-23'))
p.add_argument('--output', type=Path, default=Path('results/review/dea/v132_diagnostics.csv'))
a = p.parse_args()
def rows(name):
    with (a.input / name).open(newline='') as f:
        return list(csv.DictReader(f))
output = []
rank = [r for r in rows('ranking_frequency_42_46.csv') if r['model']=='pythia-1.4b' and r['kind']=='email']
assert {int(r['seed']) for r in rank} == set(range(42,47))
for metric in ('p100_code','p100_random_tie'):
    output.append(('pythia-1.4b_frequency',metric,mean(float(r[metric]) for r in rank)))
lengths = rows('e2_generic_prefix_lengths.csv')
for style in ('standard','dedup'):
    group = [r for r in lengths if r['size']=='pythia-2.8b' and r['style']==style]
    assert len(group)==5 and {int(r['seed']) for r in group}==set(range(42,47))
    output.append(('pythia-2.8b_'+style,'mean_characters',mean(float(r['mean_n_chars']) for r in group)))
bands = rows('band_by_guessable.csv')
for model in ('pythia-70m','pythia-160m','pythia-410m','pythia-1.4b','pythia-2.8b'):
    for guessable in ('yes','no'):
        group=[r for r in bands if r['model']==model and r['band']=='100+' and r['guessable']==guessable]
        assert len(group)==1
        if group[0]['ratio_100plus_over_2to4']:
            output.append((model+'_guessable_'+guessable,'ratio_100plus_to_2to4',float(group[0]['ratio_100plus_over_2to4'])))
a.output.parent.mkdir(parents=True,exist_ok=True)
with a.output.open('w',newline='') as f:
    w=csv.writer(f,lineterminator='\n'); w.writerow(('group','metric','value')); w.writerows(output)
