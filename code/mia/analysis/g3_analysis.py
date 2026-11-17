"""G3: pre-registered analyses per PREREG_G_20261108.md. Outputs metrics only."""
import sys,os,json,math,hashlib,datetime; sys.dont_write_bytecode=True
import numpy as np
from scipy.stats import rankdata
import argparse
from pathlib import Path
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--bundle", type=Path, required=True)
parser.add_argument("--protected", type=Path, required=True)
parser.add_argument("--prereg", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
sys.path.insert(0,str(args.bundle))
from attacks.MIA import prepare as P
from attacks.MIA.hash_ids import hmac_id
F=str(args.protected)+"/"; BR=str(args.bundle)+"/"
RID={"PRIMARY":"ca-miaprim-prim-pythia-1_4b-vm1g1-20261108T175000Z","SECONDARY":"ca-miaprim-seco-pythia-1_4b-vm1g1-20261108T175000Z"}
PREP={"PRIMARY":"prep-primary-E1","SECONDARY":"prep-secondary-E1"}
sha=lambda p:hashlib.sha256(open(p,"rb").read()).hexdigest()
SC=("mean_loss","min_k_20"); KEY={"mean_loss":"mean_nll","min_k_20":"min_k_20_mean_nll"}
def load(v):
    p=BR+f"runs/restricted/{RID[v]}/scores.jsonl"; R=[json.loads(l) for l in open(p)]
    return p,R
def auc(m,n,w=None):
    # P(member > nonmember)+0.5 ties; m,n arrays of scores (higher=member-like); w member weights
    allv=np.concatenate([m,n]); rk=rankdata(allv)  # average ranks
    if w is None:
        return (rk[:len(m)].sum()-len(m)*(len(m)+1)/2)/(len(m)*len(n))
    # weighted: sum_i w_i * (#n below + 0.5 ties)/ (sum w * len n)
    ns=np.sort(n); lo=np.searchsorted(ns,m,"left"); hi=np.searchsorted(ns,m,"right")
    return float((w*(lo+0.5*(hi-lo))).sum()/(w.sum()*len(n)))
def tpr1(m,n):
    k=int(math.floor(0.01*len(n))); s4=np.sort(n)[::-1][k]   # (k+1)-th highest non-member
    return float((m>s4).mean()), int((n>s4).sum())
D={}; scores={}; ids={}
for v in RID:
    p,R=load(v); D[v]={"scores_path":p,"scores_sha256":sha(p)}
    m=[r for r in R if r["membership_label"]==1]; n=[r for r in R if r["membership_label"]==0]
    D[v].update(rows_members=len(m),rows_nonmembers=len(n),tokens_per_doc=sorted({r["token_count_scored"] for r in R}),
      nonfinite=sum(not math.isfinite(r[k]) for r in R for k in KEY.values()))
    ids[v]=(sorted(r["document_id_hash"] for r in n),sorted(r["document_id_hash"] for r in m))
    scores[v]={s:{"m":np.array([-r[KEY[s]] for r in sorted(m,key=lambda r:r["document_id_hash"])]),"n":np.array([-r[KEY[s]] for r in sorted(n,key=lambda r:r["document_id_hash"])])} for s in SC}
assert ids["PRIMARY"][0]==ids["SECONDARY"][0], "non-member sets differ"
mem_overlap=len(set(ids["PRIMARY"][1])&set(ids["SECONDARY"][1]))
# validate AUC implementation against runner summary
chk={}
for v in RID:
    sm=json.load(open(F+f"runs/{RID[v]}/summary.json"))["result"]; D[v]["summary_sha256"]=sha(F+f"runs/{RID[v]}/summary.json")
    for s in SC:
        mine=round(auc(scores[v][s]["m"],scores[v][s]["n"]),4); run=sm["metrics"][s]["roc_auc"]; chk[f"{v}/{s}"]=(mine,run)
        assert abs(mine-run)<1e-4,(v,s,mine,run)
    D[v]["runner"]=sm["metrics"]; D[v]["started_finished"]=None
# --- Analysis 1: delta AUC, B=10000 seed 0
B=10000; rng=np.random.default_rng(0)
nN=len(ids["PRIMARY"][0]); nM=len(ids["PRIMARY"][1]); assert nN==nM==359
boot={v:{s:np.empty(B) for s in SC} for v in RID}; bt={v:{s:np.empty(B) for s in SC} for v in RID}
for b in range(B):
    ni=rng.integers(0,nN,nN); mi={"PRIMARY":rng.integers(0,nM,nM)}; mi["SECONDARY"]=rng.integers(0,nM,nM)
    for v in RID:
        for s in SC:
            mm=scores[v][s]["m"][mi[v]]; nn=scores[v][s]["n"][ni]
            boot[v][s][b]=auc(mm,nn); bt[v][s][b]=tpr1(mm,nn)[0]
ci=lambda x:[float(np.percentile(x,2.5)),float(np.percentile(x,97.5))]
out={"schema":"cycleA.mia.primary_analysis.v1","prereg":{"file":"runs/tracking/MIA/PREREG_G_20261108.md","sha256":sha(args.prereg)},
 "generated_utc":datetime.datetime.utcnow().isoformat()+"Z","bootstrap":{"B":B,"seed":0,"rng":"numpy.random.default_rng","ci":"percentile 2.5/97.5"},
 "n_per_class":nM,"nonmember_sets_identical":True,"member_overlap_primary_vs_secondary":mem_overlap,"runner_auc_check_4dp":chk,"variants":{},"delta_auc_secondary_minus_primary":{}}
for v in RID:
    vv={"run_id":RID[v],"scores_sha256":D[v]["scores_sha256"],"summary_sha256":D[v]["summary_sha256"],"rows":{"member":D[v]["rows_members"],"nonmember":D[v]["rows_nonmembers"]},"tokens_per_doc":D[v]["tokens_per_doc"],"nonfinite":D[v]["nonfinite"],"metrics":{}}
    for s in SC:
        m,n=scores[v][s]["m"],scores[v][s]["n"]; t,k=tpr1(m,n)
        r=D[v]["runner"][s]
        vv["metrics"][s]={"roc_auc":float(auc(m,n)),"roc_auc_ci95":ci(boot[v][s]),
         "tpr_at_1pct_fpr":t,"tpr_ci95":ci(bt[v][s]),"nonmembers_above_threshold":k,"realised_fpr":k/len(n),"max_allowed_nonmembers":int(math.floor(0.01*len(n))),
         "runner_tpr_at_1pct_fpr":r["tpr_at_1pct_fpr"],"runner_tpr_ci95":r["tpr_at_1pct_fpr_ci_95_document_bootstrap"],
         "ap_balanced":r["pr_auc_balanced_sample"],"ap_1pct_prevalence":r["pr_auc_at_1pct_prevalence"]}
    out["variants"][v]=vv
for s in SC:
    d=boot["SECONDARY"][s]-boot["PRIMARY"][s]
    pt=auc(scores["SECONDARY"][s]["m"],scores["SECONDARY"][s]["n"])-auc(scores["PRIMARY"][s]["m"],scores["PRIMARY"][s]["n"])
    out["delta_auc_secondary_minus_primary"][s]={"point":float(pt),"ci95":ci(d),"boot_mean":float(d.mean()),"frac_boot_gt_0":float((d>0).mean())}
# --- Analysis 2: containment<0.5 sensitivity, PRIMARY variant, weighted, stratified bootstrap seed 0
prep=json.load(open(F+"mia-v3-splitlabel/prep-primary-E1/preparation.json"))
edges=prep["length_deciles"]["edges"]; sens=prep["sensitivity"]["containment_lt_0.5"]["primary"]
key=open(F+"mia-v3-splitlabel/inputs/identifier.key","rb").read()
ident=lambda did:(lambda d:(d,hmac_id(f"window:42:{d}",key)))(hmac_id(json.dumps(["enron_emails",did]),key))
doclen={}; rank_of={}
for fn in("members_primary_E1.jsonl","holdout459.jsonl"):
    for l in open(F+"mia-v3-splitlabel/inputs/"+fn):
        r=json.loads(l); d,rk=ident(r["document_id"]); doclen[d]=len(r["token_ids"]); rank_of[d]=rk
dec=lambda d:P.decile_of(doclen[d],edges)
_,R=load("PRIMARY"); srt=sorted(R,key=lambda r:r["document_id_hash"])
mrows=[r for r in srt if r["membership_label"]==1]; nrows=[r for r in srt if r["membership_label"]==0]
restr=set(sens["nonmember_example_ids"]); assert len(restr)==311
nkeep=[i for i,r in enumerate(nrows) if r["example_id_hash"] in restr]; assert len(nkeep)==311
nd=np.array([dec(nrows[i]["document_id_hash"]) for i in nkeep]); md=np.array([dec(r["document_id_hash"]) for r in mrows])
cnt_n=np.bincount(nd,minlength=10); cnt_m=np.bincount(md,minlength=10)
assert list(cnt_n)==sens["per_decile"], (list(cnt_n),sens["per_decile"])
assert all(cnt_m>0)
wdec=cnt_n/cnt_m; wm=wdec[md]
srng=np.random.default_rng(0); sens_out={"definition":"weighted members, stratified bootstrap by decile, seed 0, B=10000","n_restricted_nonmembers":int(len(nkeep)),"n_members":int(len(mrows)),
  "nonmembers_per_decile":cnt_n.tolist(),"members_per_decile":cnt_m.tolist(),"member_weight_per_decile":[float(x) for x in wdec],"metrics":{}}
for s in SC:
    m=scores["PRIMARY"][s]["m"]; n=scores["PRIMARY"][s]["n"][nkeep]
    sens_out["metrics"][s]={"roc_auc_weighted":float(auc(m,n,wm)),"unweighted_all_359_members_vs_restricted_nonmembers":float(auc(m,n))}
bs={s:np.empty(B) for s in SC}
mi_by=[np.where(md==d)[0] for d in range(10)]; ni_by=[np.where(nd==d)[0] for d in range(10)]
for b in range(B):
    mi=np.concatenate([srng.choice(ix,len(ix)) for ix in mi_by]); nj=np.concatenate([srng.choice(ix,len(ix)) for ix in ni_by])
    for s in SC:
        bs[s][b]=auc(scores["PRIMARY"][s]["m"][mi],scores["PRIMARY"][s]["n"][nkeep][nj],wm[mi])
for s in SC: sens_out["metrics"][s]["roc_auc_ci95"]=ci(bs[s])
out["sensitivity_containment_lt_0.5_PRIMARY"]=sens_out
args.output.mkdir(parents=True,exist_ok=True)
op=str(args.output/"mia-v3-primary-analysis.json")
fd=os.open(op,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
with os.fdopen(fd,"w") as f: json.dump(out,f,indent=1)
print(op,sha(op)); print(json.dumps(out,indent=1))
