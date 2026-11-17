"""Extract the aggregate prompt comparison from the stored VM reproduction report."""
import argparse
import csv
from pathlib import Path
import re
import sys

parser=argparse.ArgumentParser();parser.add_argument('report',type=Path);args=parser.parse_args()
text=args.report.read_text()
matches=re.findall(r'zero differences for ([\d,]+) prompts for each tested key',text)
if len(matches)!=1:raise ValueError('expected one unambiguous tokenizer-gate summary')
w=csv.writer(sys.stdout,lineterminator='\n');w.writerow(['prompts_per_tested_key','differences']);w.writerow([int(matches[0].replace(',','')),0])
