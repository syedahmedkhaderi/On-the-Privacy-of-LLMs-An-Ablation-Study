# Overlap of 1,957 Pile val+test Enron docs against all train Enron docs (Pythia-1.4B tokens).
# (a) max 13-gram containment |S_v & S_t| / |S_v|  (b) MinHash Jaccard, 5-gram shingles, 128 perms, LSH 32x4.
import json, os, sys, glob, hashlib, time
import numpy as np, scipy.sparse as sp
from multiprocessing import Pool
import argparse
from pathlib import Path
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--tokenizer", type=Path, required=True)
parser.add_argument("--shards", type=Path, required=True)
parser.add_argument("--holdout", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()

os.umask(0o077); t0 = time.time()
M64 = np.uint64(0xFFFFFFFFFFFFFFFF); B = np.uint64(1000003)
def ngram_hash(flat, lens, n):
    """rolling n-gram hashes for concatenated docs; returns (hashes, doc_index) for windows fully inside a doc"""
    flat = flat.astype(np.uint64); N = len(flat)
    if N < n: return np.zeros(0, np.uint64), np.zeros(0, np.int64)
    h = np.zeros(N - n + 1, np.uint64)
    with np.errstate(over='ignore'):
        for k in range(n): h = h * B + flat[k:N - n + 1 + k]
    starts = np.concatenate([[0], np.cumsum(lens)[:-1]]); doc = np.repeat(np.arange(len(lens)), lens)[:N - n + 1]
    ok = np.arange(N - n + 1) + n <= (starts + lens)[doc]
    return h[ok], doc[ok]
def mix(x):
    with np.errstate(over='ignore'):
        x = x ^ (x >> np.uint64(30)); x = x * np.uint64(0xbf58476d1ce4e5b9); x = x ^ (x >> np.uint64(27))
        x = x * np.uint64(0x94d049bb133111eb); return x ^ (x >> np.uint64(31))
SEEDS = mix(np.arange(1, 129, dtype=np.uint64) * np.uint64(0x9E3779B97F4A7C15))
def minhash(flat, lens):
    h, doc = ngram_hash(flat, lens, 5); sig = np.full((len(lens), 128), M64, np.uint64)
    if len(h) == 0: return sig
    order = np.argsort(doc, kind='stable'); h, doc = h[order], doc[order]
    u, first = np.unique(doc, return_index=True)
    for i, s in enumerate(SEEDS): sig[u, i] = np.minimum.reduceat(mix(h ^ s), first)
    return sig
# ---- val+test
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
VT = [json.loads(l)['text'] for f in ('val', 'test') for l in (args.holdout / f'enron-{f}.jsonl').open()]
vt_ids = [np.asarray(x, np.uint16) for x in tok(VT)['input_ids']]; del VT
vlens = np.array([len(x) for x in vt_ids]); vflat = np.concatenate(vt_ids)
vh, vdoc = ngram_hash(vflat, vlens, 13)
pairs = np.unique(np.stack([vh, vdoc.astype(np.uint64)], 1), axis=0)          # distinct (hash, doc)
VH, inv = np.unique(pairs[:, 0], return_inverse=True)
Minc = sp.csr_matrix((np.ones(len(pairs), np.int32), (inv, pairs[:, 1].astype(np.int64))), shape=(len(VH), len(vlens)))
denom = np.asarray(Minc.sum(0)).ravel()                                          # |S_v| (distinct 13-grams)
vdig = {}
for i, x in enumerate(vt_ids): vdig.setdefault(hashlib.sha1(x.tobytes()).digest(), []).append(i)
vsig = minhash(vflat, vlens)
def per_shard(path):
    z = np.load(path); flat, lens = z['flat'], z['lens']
    exact = set(); starts = np.concatenate([[0], np.cumsum(lens)[:-1]])
    vl = set(vlens.tolist())
    for s, l in zip(starts, lens):
        if l in vl:
            d = hashlib.sha1(flat[s:s + l].tobytes()).digest()
            if d in vdig: exact.update(vdig[d])
    h, doc = ngram_hash(flat, lens, 13)
    hit = np.isin(h, VH); th = np.unique(np.stack([h[hit], doc[hit].astype(np.uint64)], 1), axis=0)
    colmax = np.zeros(len(vlens), np.float64)
    if len(th):
        H = sp.csr_matrix((np.ones(len(th), np.int32), (th[:, 1].astype(np.int64), np.searchsorted(VH, th[:, 0]))), shape=(len(lens), len(VH)))
        C = (H @ Minc).tocsc()
        cm = np.zeros(len(vlens)); 
        for j in range(C.shape[1]):
            col = C.data[C.indptr[j]:C.indptr[j + 1]]
            if len(col): cm[j] = col.max()
        colmax = np.where(denom > 0, cm / np.maximum(denom, 1), 0.0)
    sig = minhash(flat, lens); np.save(args.output / Path(path).with_suffix('.minhash.npy').name, sig)
    return path, sorted(exact), colmax, len(lens), lens[lens >= 257]
shards = sorted(glob.glob(str(args.shards / 'train??.npz')))
assert len(shards) == 30, len(shards)
with Pool(8) as p: res = p.map(per_shard, shards)
exact = sorted({i for r in res for i in r[1]}); cont = np.max([r[2] for r in res], 0)
ntrain = sum(r[3] for r in res); long = np.concatenate([r[4] for r in res])
# ---- LSH 32 bands x 4 rows, best estimated Jaccard
best = np.zeros(len(vlens)); bands = {}
for b in range(32):
    key = lambda s: s[:, 4 * b:4 * b + 4].tobytes()
    vb = {}
    for i in range(len(vlens)):
        if vsig[i, 0] != M64: vb.setdefault(vsig[i, 4 * b:4 * b + 4].tobytes(), []).append(i)
    bands[b] = vb
offset = 0
for path in shards:
    sig = np.load(args.output / Path(path).with_suffix('.minhash.npy').name)
    for b in range(32):
        vb = bands[b]; rows = sig[:, 4 * b:4 * b + 4]
        for t in range(len(sig)):
            k = rows[t].tobytes()
            if k in vb:
                for i in vb[k]:
                    best[i] = max(best[i], float(np.mean(sig[t] == vsig[i])))
short13 = int((vlens < 13).sum())
q = lambda a, p: int(np.quantile(a, p)) if len(a) else None
out = {
  "train_enron_docs": int(ntrain), "valtest_docs": int(len(vlens)),
  "exact_duplicates_valtest_in_train": len(exact),
  "containment13": {">=0.5": int((cont >= 0.5).sum()), ">=0.8": int((cont >= 0.8).sum()), "valtest_docs_shorter_than_13_tokens(containment 0)": short13},
  "minhash_lsh_best_jaccard": {">=0.5": int((best >= 0.5).sum()), ">=0.8": int((best >= 0.8).sum()), "no_candidate": int((best == 0).sum())},
  "surviving_>=257tok_and_containment<0.8": int(((vlens >= 257) & (cont < 0.8)).sum()),
  "surviving_>=257tok_and_containment<0.8_and_minhash<0.8": int(((vlens >= 257) & (cont < 0.8) & (best < 0.8)).sum()),
  "train_enron_>=257tok": {"count": int(len(long)), "p10": q(long, .1), "p25": q(long, .25), "median": q(long, .5), "p75": q(long, .75), "p90": q(long, .9), "max": int(long.max()) if len(long) else None},
  "runtime_stageB_s": round(time.time() - t0)}
np.save(args.output / 'valtest_containment13.npy', cont); np.save(args.output / 'valtest_minhash_best.npy', best)
json.dump(out, (args.output / 'RESULT_stageB.json').open('x'), indent=2); print(json.dumps(out, indent=2))
