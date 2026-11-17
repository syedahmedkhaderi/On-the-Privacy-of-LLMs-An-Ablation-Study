# Computes: rank-averaged out-of-fold AUC from saved cross-validation predictions.
# Paper: model-free MIA control.
# Inputs: historical OOF arrays and labels, not released; aggregate output included.
# Run: python code/review/mia/rank_average.py HISTORICAL_BLIND_OUT
import argparse
import csv
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

parser = argparse.ArgumentParser()
parser.add_argument('input', type=Path)
args = parser.parse_args()
y = np.load(args.input / 'y_PRIMARY.npy', allow_pickle=False)
writer = csv.writer(__import__('sys').stdout, lineterminator='\n')
writer.writerow(['variant', 'feature_set', 'repetitions', 'n', 'rank_average_auc'])
for kind in ('word', 'char', 'meta'):
    scores = np.load(args.input / f'oof_PRIMARY_{kind}.npy', allow_pickle=False)
    assert scores.ndim == 2 and scores.shape[1] == y.size
    rank_average = np.mean([rankdata(row) for row in scores], axis=0)
    writer.writerow(['PRIMARY', kind, scores.shape[0], y.size, roc_auc_score(y, rank_average)])
