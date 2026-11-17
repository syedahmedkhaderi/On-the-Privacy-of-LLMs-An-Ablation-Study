"""Reduce the stored personality-size summary to non-identifying aggregate counts."""
import argparse
import csv
import json
from pathlib import Path
import sys

parser=argparse.ArgumentParser()
parser.add_argument('summary',type=Path)
a=parser.parse_args()
data=json.loads(a.summary.read_text())
sizes=data['examples_per_personality']
if len(sizes)!=data['personalities'] or sum(sizes)!=data['verified_examples']:
    raise ValueError('personality summary totals do not agree')
w=csv.writer(sys.stdout,lineterminator='\n')
w.writerow(['personalities','examples','min_examples','max_examples'])
w.writerow([len(sizes),sum(sizes),min(sizes),max(sizes)])
