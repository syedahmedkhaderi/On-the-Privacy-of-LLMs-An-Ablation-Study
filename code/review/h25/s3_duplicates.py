# Computes: S2MIA normalized duplicate counts.
# Paper: AIA structured or S2MIA review analyses.
# Inputs: protected inputs and historical artifacts, not released; aggregate outputs included.
# Run: python code/review/h25/s3_duplicates.py (historical paths required).
import ast
from collections import Counter
import glob
from pathlib import Path
from types import SimpleNamespace
import unicodedata

import pandas as pd
from sklearn.model_selection import train_test_split

from h24_io import csv_out, record

root = Path.home() / "cyclea-h25"
repo = Path.home() / "cyclea-h22/pushrepo-h22c"
source = repo / "code/s2mia/replication/s2mia_rep.py"
snapshot = Path.home() / "cyclea-protected/h10/models"
tree = ast.parse(source.read_text())
functions = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in {"_local_split", "_load_raw_dataset"}]
ns = {"pd": pd, "ARGS": SimpleNamespace(data_root=snapshot)}
exec(compile(ast.Module(body=functions, type_ignores=[]), str(source), "exec"), ns)
runs_file = root / "out/S1_runs.csv"
runs = pd.read_csv(runs_file)
paths = [source, runs_file, Path(__file__)]
rows = []

def overlap(lhs, rhs):
    left, right = Counter(lhs), Counter(rhs)
    shared = left.keys() & right.keys()
    return len(shared), sum(left[k] for k in shared), sum(right[k] for k in shared)

for dataset in sorted(runs.dataset.unique()):
    files = [Path(p) for p in sorted(glob.glob(str(snapshot / f"hf-cache-{dataset}-*/datasets--*/snapshots/*/*/train-*.parquet")))]
    assert files and len({p.parents[1] for p in files}) == 1
    paths.extend(files)
    df = ns["_load_raw_dataset"](dataset)
    text = df.full_sample.map(lambda s: " ".join(unicodedata.normalize("NFKC", s).casefold().split()))
    for seed in sorted(runs.seed.unique()):
        m, n = train_test_split(df.index, train_size=0.8, random_state=int(seed), shuffle=True)
        phase, left, right = 'pool', m, n
        assert len(set(left).intersection(right)) == 0
        distinct, n_mem, n_non = overlap(text.loc[left], text.loc[right])
        rows.append(dict(dataset=dataset,seed=int(seed),phase=phase,member_n=len(left),nonmember_n=len(right),shared_distinct=distinct,member_rows=n_mem,nonmember_rows=n_non))
csv_out(root / "out", "S3_duplicates", rows)
record(root / "out", paths)

