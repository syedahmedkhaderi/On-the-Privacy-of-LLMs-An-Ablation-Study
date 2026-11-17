"""Aggregate rank-averaged PRIMARY word OOF scores with a stratified bootstrap.

Input is a local directory of numeric OOF predictions and binary labels; only the
three aggregate statistics are emitted. The bootstrap follows blind_recheck.py.
"""
import argparse
import csv
from pathlib import Path
import sys
import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

parser=argparse.ArgumentParser()
parser.add_argument('input',type=Path)
args=parser.parse_args()
y=np.load(args.input/'y_PRIMARY.npy',allow_pickle=False)
scores=np.load(args.input/'oof_PRIMARY_word.npy',allow_pickle=False)
if scores.ndim!=2 or scores.shape[1]!=len(y):raise ValueError('unexpected OOF shape')
ranks=np.mean([rankdata(row) for row in scores],axis=0)
neg=np.flatnonzero(y==0);pos=np.flatnonzero(y==1)
rng=np.random.default_rng(0);samples=[]
for _ in range(2000):
    idx=np.r_[rng.choice(neg,len(neg),replace=True),rng.choice(pos,len(pos),replace=True)]
    samples.append(roc_auc_score(y[idx],ranks[idx]))
lo,hi=np.percentile(samples,[2.5,97.5])
w=csv.writer(sys.stdout,lineterminator='\n')
w.writerow(['variant','feature_set','auc','lo','hi','draws','seed'])
w.writerow(['PRIMARY','word',roc_auc_score(y,ranks),lo,hi,2000,0])
