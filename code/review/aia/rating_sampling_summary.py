"""Extract only aggregate sampling settings from a stored AIA audit summary."""
import argparse
import csv
import json
from pathlib import Path
import re
import sys
p=argparse.ArgumentParser();p.add_argument('audit',type=Path);a=p.parse_args()
sampling=json.loads(a.audit.read_text())['sampling']
match=re.fullmatch(r'Random within each model/attribute, five without replacement, default_rng\((\d+)\), then shuffle (\d+) records',sampling)
if not match:raise ValueError('unexpected sampling description')
w=csv.writer(sys.stdout,lineterminator='\n');w.writerow(['seed','per_model_attribute','sample_size']);w.writerow([int(match.group(1)),5,int(match.group(2))])
