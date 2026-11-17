# Computes: document window overlap.
# Paper: review analyses.
# Inputs: protected inputs and historical artifacts, not released; aggregate outputs included.
# Run: python code/review/h24/mia_overlap.py --help.
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

from h24_io import read_json, read_jsonl, record, csv_out, json_out
from historical_hash_ids import hmac_id
from stageb_hashes import minhash, ngram_hash

parser = argparse.ArgumentParser()
parser.add_argument("--out", required=True, type=Path)
parser.add_argument("--protected", required=True, type=Path)
parser.add_argument("--manifest", required=True, type=Path)
args = parser.parse_args()
root = args.protected
manifest = read_json(args.manifest)
selection = root / "mia-v3-splitlabel/inputs"
key_path = selection / "identifier.key"
key = key_path.read_bytes()
window_paths = [Path(entry["path"]) for entry in manifest["sources"][:2]]
inputs = [args.manifest, key_path, *window_paths]
windows = {}
groups = {}
member_docs = set()
for name, path in zip(("PRIMARY", "SECONDARY"), window_paths):
    rows = read_jsonl(path)
    groups[name] = {r["document_id_hash"] for r in rows if r["membership_label"] == 1}
    groups["nonmembers"] = {r["document_id_hash"] for r in rows if r["membership_label"] == 0}
    member_docs.update(groups[name])
    for row in rows:
        ident = row["document_id_hash"]
        tokens = row["token_ids"]
        assert ident not in windows or windows[ident] == tokens
        windows[ident] = tokens

def hashed_id(document_id):
    return hmac_id(__import__("json").dumps(["enron_emails", document_id]), key)

members = sorted(member_docs)
member_col = {h:i for i,h in enumerate(members)}
members_raw = {}
shards = sorted((root / "mia-enron").glob("train??.npz"))
assert len(shards) == 30
for path in shards:
    z = np.load(path)
    lengths = z["lens"]
    flat = z["flat"]
    starts = np.r_[0, np.cumsum(lengths)]
    for i in range(len(lengths)):
        h = hashed_id(f"{path.stem}:{i}")
        if h in member_docs:
            members_raw[h] = (path.stem, i, flat[starts[i]:starts[i+1]].copy())
assert len(members_raw) == 589 and len(groups["nonmembers"]) == 359
member_tokens = [members_raw[h][2] for h in members]
member_lengths = np.array(list(map(len, member_tokens)))
member_flat = np.concatenate(member_tokens)
member_sig = minhash(member_flat, member_lengths)

def make_query(rows, n):
    lengths = np.array(list(map(len, rows)))
    values, ids = ngram_hash(np.concatenate(rows), lengths, n)
    pairs = np.unique(np.column_stack((values, ids.astype(np.uint64))), axis=0)
    keys, offsets = np.unique(pairs[:,0], return_inverse=True)
    matrix = csr_matrix((np.ones(len(pairs), np.int32), (offsets,pairs[:,1].astype(np.int64))),
                        shape=(len(keys),len(rows)))
    denom = np.asarray(matrix.sum(axis=0)).ravel()
    assert np.all(denom>0)
    return keys, matrix, denom

def shard_overlap(flat, lengths, n, query, skip):
    keys, target, denom = query
    values, ids = ngram_hash(flat, lengths, n)
    offsets = np.searchsorted(keys, values)
    valid = (offsets < len(keys))
    valid[valid] &= keys[offsets[valid]] == values[valid]
    pairs = np.unique(np.column_stack((ids[valid], offsets[valid])),axis=0)
    matrix = csr_matrix((np.ones(len(pairs), np.int32), (pairs[:,0],pairs[:,1])),
                        shape=(len(lengths), len(keys)))
    result = (matrix @ target).tocsc()
    maxima = np.zeros(len(denom), dtype=float)
    half_counts = np.zeros(len(denom), dtype=int)
    for col in range(len(denom)):
        span = slice(result.indptr[col],result.indptr[col+1])
        values = result.data[span]
        if col in skip:
            values = values[~np.isin(result.indices[span], list(skip[col]))]
        if len(values):
            maxima[col] = values.max()/denom[col]
            half_counts[col] = (values*2 >= denom[col]).sum()
    return maxima, half_counts

all_ids = sorted(windows)
window_col = {h:i for i,h in enumerate(all_ids)}
q5 = make_query([windows[h] for h in all_ids], 5)
q13 = make_query(member_tokens,13)
overlap = np.zeros(len(all_ids))
overlap_including_duplicates = np.zeros(len(all_ids))
half = np.zeros(len(all_ids), dtype=int)
half_including_duplicates = np.zeros(len(all_ids), dtype=int)
cont = np.zeros(len(members))
jaccard = np.zeros(len(members))
digest_lookup = defaultdict(list)
for h in members:
    tokens = members_raw[h][2]
    digest_lookup[(len(tokens), tokens[:8].tobytes())].append(h)

for path in shards:
    sig_path = path.with_suffix(".minhash.npy")
    inputs.extend([path,sig_path])
    z = np.load(path)
    lengths, flat = z["lens"], z["flat"]
    starts = np.r_[0,np.cumsum(lengths)]
    skip13 = {member_col[h]:{i} for h,(s,i,t) in members_raw.items() if s == path.stem}
    skip5 = defaultdict(set)
    for i in range(len(lengths)):
        tokens = flat[starts[i]:starts[i+1]]
        for h in digest_lookup.get((len(tokens),tokens[:8].tobytes()), ()):
            if np.array_equal(tokens,members_raw[h][2]):
                skip5[window_col[h]].add(i)
    max5, count5 = shard_overlap(flat,lengths,5,q5,skip5)
    overlap = np.maximum(overlap,max5)
    half += count5
    only_self = {window_col[h]:{i} for h,(s,i,t) in members_raw.items() if s == path.stem}
    duplicate_sensitive, duplicate_count = shard_overlap(flat,lengths,5,q5,only_self)
    half_including_duplicates += duplicate_count
    overlap_including_duplicates = np.maximum(overlap_including_duplicates,duplicate_sensitive)
    max13, _ = shard_overlap(flat,lengths,13,q13,skip13)
    cont = np.maximum(cont,max13)
    sig = np.load(sig_path, mmap_mode="r")
    candidates = [set() for _ in members]
    for band in range(32):
        start = band*4
        lookup = defaultdict(list)
        for index, row in enumerate(member_sig[:,start:start+4]):
            lookup[row.tobytes()].append(index)
        for i,row in enumerate(sig[:,start:start+4]):
            for col in lookup.get(row.tobytes(), ()):
                if i not in skip13.get(col,()):
                    candidates[col].add(i)
    for col, indices in enumerate(candidates):
        if indices:
            jaccard[col] = max(jaccard[col], np.mean(sig[list(indices)] == member_sig[col],axis=1).max())
    print(path.stem, flush=True)

record(args.out, inputs)
csv_out(args.out, "M2_filter_flags", [dict(document_id_hash=h, containment13=float(cont[i]), minhash=float(jaccard[i]))
                                      for i,h in enumerate(members)])
csv_out(args.out, "M3_window_overlap", [dict(document_id_hash=h, maximum_5gram_share=float(overlap[i]),
                                            maximum_5gram_share_other_including_identical_documents=float(overlap_including_duplicates[i]),
                                            matching_training_documents_ge_half=int(half_including_duplicates[i]),
                                            matching_training_documents_ge_half_excluding_identical=int(half[i]))
                                       for i,h in enumerate(all_ids)])
summary = []
for name, group in groups.items():
    indices = [window_col[h] for h in group]
    x, n = overlap[indices], half_including_duplicates[indices]
    a = [member_col[h] for h in group] if name != "nonmembers" else []
    summary.append(dict(group=name,n=len(group),
                        quantiles=[0,.25,.5,.75,.9,1], maximum_containment=np.quantile(x,[0,.25,.5,.75,.9,1]).tolist(),
                        matching_documents=np.quantile(n,[0,.25,.5,.75,.9,1]).tolist(),
                        matching_documents_excluding_identical=np.quantile(half[indices],[0,.25,.5,.75,.9,1]).tolist(),
                        share_ge_08=float(np.mean(x>=.8)),share_ge_05=float(np.mean(x>=.5)),
                        containment13_fail=int((cont[a]>=.8).sum()) if a else None,
                        minhash_fail=int((jaccard[a]>=.8).sum()) if a else None,
                        either_fail=int(((cont[a]>=.8)|(jaccard[a]>=.8)).sum()) if a else None))
json_out(args.out,"M2_M3_overlap_summary",summary)
