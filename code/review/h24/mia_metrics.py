# Computes: membership overlap and filter variants.
# Paper: review analyses.
# Inputs: protected inputs and historical artifacts, not released; aggregate outputs included.
# Run: python code/review/h24/mia_metrics.py --help.
import argparse
from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

from h24_io import read_json, read_jsonl, record, csv_out, json_out
from historical_mia_scale import metrics, SCORES
from historical_hash_ids import hmac_id

parser = argparse.ArgumentParser()
parser.add_argument("--out", type=Path, required=True)
parser.add_argument("--repo", type=Path, required=True)
parser.add_argument("--manifest", type=Path, required=True)
parser.add_argument("--protected", type=Path, required=True)
parser.add_argument("--original-bundle", type=Path, action="append", required=True)
parser.add_argument("--full-scale-table",type=Path,required=True)
parser.add_argument("--overlap", action="store_true")
args = parser.parse_args()
manifest = read_json(args.manifest)
paths = [Path(row["path"]) for row in manifest["sources"][:2]]
variants = ("PRIMARY", "SECONDARY")
raw = {}
inputs = [args.manifest, *paths]
for size, model in manifest["models"].items():
    raw[size] = {}
    for variant, path in model["paths"].items():
        path = Path(path)
        inputs.append(path)
        raw[size][variant] = pd.DataFrame(read_jsonl(path)).set_index("document_id_hash").sort_values(["label","document_id_hash"])
cohorts = {v:raw["1.4b"][v] for v in variants}
member = {v:list(df.index[df.label == 1]) for v,df in cohorts.items()}
nonmember = list(cohorts["PRIMARY"].index[cohorts["PRIMARY"].label == 0])
assert nonmember == list(cohorts["SECONDARY"].index[cohorts["SECONDARY"].label == 0])
union = sorted(set(member["PRIMARY"]) | set(member["SECONDARY"]))
assert len(union) == 589 and len(nonmember) == 359
n_boot = 10000

def scores(size,variant,score):
    d = raw[size][variant]
    if score == "zlib_ratio":
        return -d.nll_total / d.zlib_bytes
    if score == "ref_ratio":
        return -d.mean_loss / raw["70m"][variant].mean_loss
    return -d[score]

def interval(values):
    return [float(t) for t in np.percentile(values,[2.5,97.5])]

def weights(labels,rng):
    draws = np.ones((n_boot+1,len(labels)),dtype=np.int16)
    for c in (0,1):
        ix = np.flatnonzero(labels == c)
        draws[1:,ix] = rng.multinomial(len(ix), np.full(len(ix),1/len(ix)),size=n_boot)
    return draws

historical = {}
rng = np.random.default_rng(0)
for variant in variants:
    historical[variant] = weights(cohorts[variant].label.to_numpy(),rng)
pub = args.repo / "results/mia/mia_scale.csv"
inputs.append(pub)
inputs.append(args.full_scale_table)
published = pd.read_csv(args.full_scale_table).set_index(["size","variant","score"])
repro = []
for size in raw:
    for v in variants:
        assert raw[size][v].index.equals(cohorts[v].index)
        for s in SCORES:
            if size == "70m" and s == "ref_ratio":
                continue
            matrix = metrics(scores(size,v,s),raw[size][v].label,historical[v])
            if (size,v,s) not in published.index:
                continue
            row = published.loc[(size,v,s)]
            diffs = {}
            for i,k in enumerate(["roc_auc","tpr_1pct_fpr"]):
                vals = [matrix[0,i], *interval(matrix[1:,i])]
                for stat, value in zip([k,k+"_lo",k+"_hi"],vals):
                    diffs[stat+"_matches_3dp"] = round(value,3) == round(row[stat],3)
            repro.append(dict(size=size,variant=v,score=s,**diffs))
if not args.overlap:
    csv_out(args.out,"M2_scale_reproduction",repro)

if not args.overlap:
    original = {}
    for size, folder in zip(("1.4b","6.9b"),args.original_bundle):
        original[size] = {}
        for variant, prefix in zip(variants,("prim","seco")):
            matches = list((folder/"runs/restricted").glob(f"ca-miaprim-{prefix}-pythia-{size.replace('.', '_')}-*/scores.jsonl"))
            assert len(matches)==1
            inputs.extend(matches)
            original[size][variant] = pd.DataFrame(read_jsonl(matches[0])).set_index("document_id_hash")

    legacy_rng = np.random.default_rng(0)
    legacy_draws = np.array([[legacy_rng.integers(0,359,359) for _ in range(3)] for b in range(n_boot)])
    legacy = {}
    for size, groups in original.items():
        aucs = []
        for j,v in enumerate(variants,1):
            m = -groups[v].loc[member[v],"mean_nll"].to_numpy()
            n = -groups[v].loc[nonmember,"mean_nll"].to_numpy()
            sample = np.ones((n_boot+1,718),dtype=np.int16)
            for i,(neg,a,b) in enumerate(legacy_draws,1):
                sample[i,:359] = np.bincount(neg,minlength=359)
                sample[i,359:] = np.bincount(a if j==1 else b,minlength=359)
            aucs.append(metrics(np.r_[n,m],np.r_[np.zeros(359,int),np.ones(359,int)],sample)[:,0])
        legacy[size] = aucs[1] - aucs[0]
    rng = np.random.default_rng(0)
    joint = {}
    for ids,new in ((union,1),(nonmember,0)):
        joint.update(zip(ids,np.vstack([np.ones(len(ids),dtype=np.int16),
                    rng.multinomial(len(ids),np.full(len(ids),1/len(ids)),size=n_boot).astype(np.int16)]).T))
    vw = {v:np.stack([joint[i] for i in cohorts[v].index],axis=1) for v in variants}
    deltas = []
    for size in raw:
        for s in ("mean_loss","min_k_10"):
            values = [metrics(scores(size,v,s),raw[size][v].label,vw[v])[:,0] for v in variants]
            diff = values[1] - values[0]
            old = {"1.4b": [.059,.148],"6.9b": [.069,.156]}.get(size) if s=="mean_loss" else None
            expected = {"1.4b": .103,"6.9b": .112}.get(size) if s=="mean_loss" else None
            deltas.append(dict(size=size,score=s,delta=diff[0],lo=interval(diff[1:])[0],hi=interval(diff[1:])[1],
                               published_point=expected,published_lo=old[0] if old else None,published_hi=old[1] if old else None,
                               original_point=legacy[size][0] if old else None,original_ci95=interval(legacy[size][1:]) if old else None))
    csv_out(args.out,"M6",deltas)

    prep_root = args.protected / "mia-v3-splitlabel"
    metadata = prep_root / "prep-primary-E1/preparation.json"
    prep = read_json(metadata)
    restrict = set(prep["sensitivity"]["containment_lt_0.5"]["primary"]["nonmember_example_ids"])
    restricted = [h for h in nonmember if cohorts["PRIMARY"].loc[h,"example_id_hash"] in restrict]
    assert len(restricted) == 311
    keypath = prep_root / "inputs/identifier.key"
    candidate_files = [prep_root / "inputs" / f for f in ("members_primary_E1.jsonl","holdout459.jsonl","members.jsonl")]
    inputs += [metadata,keypath,*candidate_files]
    key = keypath.read_bytes()
    lengths = {}
    target = set(union) | set(restricted)
    for path in candidate_files:
        with path.open() as stream:
            for line in stream:
                row = json.loads(line)
                h = hmac_id(json.dumps(["enron_emails",row["document_id"]]),key)
                if h in target:
                    lengths[h] = len(row["token_ids"])
                if len(lengths)==len(target):
                    break
    assert set(lengths) == target

    def sensitivity_counts(ids, bins):
        return [np.flatnonzero(np.array([lengths[i] for i in ids]) >= lo) if hi is None else
                np.flatnonzero((np.array([lengths[i] for i in ids])>=lo)&(np.array([lengths[i] for i in ids])<hi))
                for lo,hi in bins]

    edges = prep["length_deciles"]["edges"]
    # prepare.decile_of uses bisect_right on interior edges.
    bins = list(zip(edges[:-1],edges[1:]))
    bins[-1] = (bins[-1][0],None)
    negative_bins = sensitivity_counts(restricted,bins)
    assert [len(ix) for ix in negative_bins] == prep["sensitivity"]["containment_lt_0.5"]["primary"]["per_decile"]
    sensitivity = []
    for v in variants:
        positive_bins = sensitivity_counts(member[v],bins)
        mw = np.empty(len(member[v]))
        for mi,ni in zip(positive_bins,negative_bins):
            mw[mi] = len(ni)/len(mi)
        # Historical loop order matters for exact percentile reproduction.
        rng = np.random.default_rng(0)
        mi_draws = np.empty((n_boot,len(member[v])),dtype=int)
        ni_draws = np.empty((n_boot,len(restricted)),dtype=int)
        for b in range(n_boot):
            mi_draws[b] = np.concatenate([rng.choice(ix,len(ix)) for ix in positive_bins])
            ni_draws[b] = np.concatenate([rng.choice(ix,len(ix)) for ix in negative_bins])
        ids = restricted + member[v]
        labels = np.r_[np.zeros(len(restricted),int),np.ones(len(member[v]),int)]
        sample = np.ones((n_boot+1,len(ids)),dtype=float)
        for b in range(n_boot):
            sample[b+1,:len(restricted)] = np.bincount(ni_draws[b],minlength=len(restricted))
            sample[b+1,len(restricted):] = np.bincount(mi_draws[b],minlength=len(member[v]))
        sample[:,len(restricted):] *= mw
        pinned = read_json(args.repo/"paper_numbers/provenance_counts.json")["values"]
        for size in raw:
            for s in SCORES:
                if size=="70m" and s=="ref_ratio":
                    continue
                value = metrics(scores(size,v,s).loc[ids],labels,sample)[:,0]
                old = {}
                original_value = None
                if v=="PRIMARY" and size in ("1.4b","6.9b") and s in ("mean_loss","min_k_20"):
                    pkey = next(k for k in pinned if k.startswith("mia_analysis") and size in k)
                    old = pinned[pkey]["sensitivity_containment_lt_0.5_PRIMARY"]["metrics"][s]
                    old_column = {"mean_loss":"mean_nll","min_k_20":"min_k_20_mean_nll"}[s]
                    original_value = metrics(-original[size][v].loc[ids,old_column],labels,sample)[:,0]
                sensitivity.append(dict(size=size,variant=v,score=s,n_members=len(member[v]),n_nonmembers=len(restricted),
                                        auc=value[0],lo=interval(value[1:])[0],hi=interval(value[1:])[1],
                                        published_auc=old.get("roc_auc_weighted"),published_ci95=old.get("roc_auc_ci95"),
                                        original_auc=original_value[0] if original_value is not None else None,
                                        original_ci95=interval(original_value[1:]) if original_value is not None else None))
    csv_out(args.out,"M4",sensitivity)
    inputs.append(args.repo/"paper_numbers/provenance_counts.json")
else:
    filter_flags = pd.read_csv(args.out/"M2_filter_flags.csv").set_index("document_id_hash")
    overlap = pd.read_csv(args.out/"M3_window_overlap.csv").set_index("document_id_hash")
    filtered = []
    split = []
    correlations = []
    for v in variants:
        f = filter_flags.loc[member[v]]
        keep = f.index[(f.containment13<.8)&(f.minhash<.8)].tolist()
        ids = nonmember + keep
        y = cohorts[v].loc[ids].label.to_numpy()
        w = weights(y,np.random.default_rng(0))
        for size in raw:
            for s in SCORES:
                if size=="70m" and s=="ref_ratio":
                    continue
                mat = metrics(scores(size,v,s).loc[ids],y,w)
                filtered.append(dict(size=size,variant=v,score=s,n_members=len(keep),n_nonmembers=len(nonmember),
                                auc=mat[0,0],auc_lo=interval(mat[1:,0])[0],auc_hi=interval(mat[1:,0])[1],
                                tpr_1pct=mat[0,1],tpr_lo=interval(mat[1:,1])[0],tpr_hi=interval(mat[1:,1])[1]))
    v = "SECONDARY"
    for group,test in [("passing",overlap.maximum_5gram_share<.8),("failing",overlap.maximum_5gram_share>=.8)]:
        ids = nonmember + [h for h in member[v] if test[h]]
        y = cohorts[v].loc[ids].label.to_numpy()
        w = weights(y,np.random.default_rng(0))
        for size in raw:
            for s in ("mean_loss","min_k_10"):
                values = metrics(scores(size,v,s).loc[ids],y,w)[:,0]
                split.append(dict(size=size,group=group,score=s,n_members=int(y.sum()),n_nonmembers=len(nonmember),
                                  auc=values[0],lo=interval(values[1:])[0],hi=interval(values[1:])[1]))
    for group,ids in [("SECONDARY",member[v]),("nonmembers",nonmember)]:
        a = overlap.loc[ids,"maximum_5gram_share"].to_numpy()
        indices = np.random.default_rng(0).integers(len(ids),size=(2000,len(ids)))
        xrank = rankdata(a[indices],axis=1)
        xrank -= xrank.mean(axis=1,keepdims=True)
        for size in raw:
            b = scores(size,v,"mean_loss").loc[ids].to_numpy()
            yrank = rankdata(b[indices],axis=1)
            yrank -= yrank.mean(axis=1,keepdims=True)
            values = (xrank*yrank).sum(axis=1)/np.sqrt((xrank**2).sum(axis=1)*(yrank**2).sum(axis=1))
            correlations.append(dict(size=size,group=group,spearman=spearmanr(a,b).statistic,lo=interval(values)[0],hi=interval(values)[1]))
    csv_out(args.out,"M2",filtered)
    csv_out(args.out,"M3_split",split)
    csv_out(args.out,"M3_spearman",correlations)

record(args.out,inputs)
