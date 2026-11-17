"""Count PRIMARY members rejected by the non-member document filters, and how many of them have a token-identical copy.

Inputs (not released): the stored H24 member filter values (13-gram containment and MinHash per document hash),
the stored H24 window-overlap counts with and without token-identical copies, and the membership labels of the
historical Pythia-1.4B PRIMARY score file. Only the three counts below are written.
"""
import argparse, csv, json
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument('--flags', type=Path, default=Path('/home/syed/cyclea-h24/out/M2_filter_flags.csv'))
p.add_argument('--window', type=Path, default=Path('/home/syed/cyclea-h24/out/M3_window_overlap.csv'))
p.add_argument('--jobs', type=Path, default=Path('/home/syed/cyclea-h12/results/mia_scale_jobs.json'))
p.add_argument('--output', type=Path, default=Path('results/review/mia/v132_identical_copies.csv'))
a = p.parse_args()

jobs = json.loads(a.jobs.read_text())
members = set()
with open(jobs['models']['1.4b']['paths']['PRIMARY']) as f:
    for line in f:
        r = json.loads(line)
        if r['label'] == 1:
            members.add(r['document_id_hash'])
assert len(members) == 359

flags = {r['document_id_hash']: (float(r['containment13']), float(r['minhash'])) for r in csv.DictReader(a.flags.open())}
window = {r['document_id_hash']: r for r in csv.DictReader(a.window.open())}
assert members <= flags.keys() and members <= window.keys()

rejected = [d for d in members if flags[d][0] >= 0.8 or flags[d][1] >= 0.8]
def identical(d):
    r = window[d]
    return int(float(r['matching_training_documents_ge_half'])) - int(float(r['matching_training_documents_ge_half_excluding_identical'])) > 0
rejected_identical = sum(identical(d) for d in rejected)
kept_identical = sum(identical(d) for d in members if d not in rejected)

a.output.parent.mkdir(parents=True, exist_ok=True)
with a.output.open('w', newline='') as f:
    w = csv.writer(f, lineterminator='\n')
    w.writerow(('variant', 'members', 'rejected_by_13gram_or_minhash', 'rejected_with_token_identical_copy', 'kept_with_token_identical_copy'))
    w.writerow(('PRIMARY', len(members), len(rejected), rejected_identical, kept_identical))
