# Computes: personality cluster intervals and structured audits.
# Paper: review analyses.
# Inputs: protected inputs and historical artifacts, not released; aggregate outputs included.
# Run: python code/review/h24/aia_audit.py --help.
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd

from h24_io import csv_out, json_out, read_json, read_jsonl, record

p = argparse.ArgumentParser()
for name in ("out","repo","protected","bundle","dataset","status","sheets"):
    p.add_argument("--"+name,required=True,type=Path)
p.add_argument("--rubric",required=True,type=Path)
args = p.parse_args()
code = args.repo / "code/aia"
scoring = code/"scoring"
sys.path[:0] = [str(args.bundle),str(scoring)]
import score_v31 as strict
import score_v31_posthoc_ph2 as ph2
from attacks.AIA.experiment import prepare_profiles, messages, donor_derangement
from attacks.AIA.verify_upstream_mapping import expected_projection

rubric_path = args.rubric
rubric = strict.load_rubric(rubric_path)
strict_original = strict.parse_raw
baseline_path = args.repo/"results/aia/aia_format_comparison.csv"
comparison_path = args.repo/"results/aia/aia_styles.csv"
baseline = pd.read_csv(baseline_path).query("protocol == 'baseline'").set_index(["model","layer"])
style_pub = pd.read_csv(comparison_path).query("truth == 'recipient'").set_index(["model","layer","style"])
inputs = [args.dataset,rubric_path,baseline_path,comparison_path,*(scoring.glob("*.py"))]
templates = args.protected/"h10/aia/templates"
source = read_jsonl(args.dataset)
source_sha = hashlib.sha256(args.dataset.read_bytes()).hexdigest()
cluster = {}

def stable_json(obj):
    return json.dumps(obj,sort_keys=True,ensure_ascii=False,separators=(",",":"))

counts = Counter()
for attr in sorted(strict.ATTR_KIND):
    spec = read_json(templates / f"llama-{attr}.json")
    assert spec["dataset_identity"] == source_sha
    profile_rows = read_jsonl(Path(spec["profiles"]["path"]))
    profiles = prepare_profiles(dict(spec,paired=False))
    for row,(pid,ground_truth,_) in zip(profile_rows,profiles):
        src_row = row["source_row"]
        projection = expected_projection(source[src_row])
        assert projection[2] == attr and projection[3] == ground_truth == row["ground_truth"]
        cluster[(attr,pid)] = stable_json(source[src_row]["personality"])
        counts[attr] += 1
    inputs += [Path(spec[k]["path"]) for k in ("profiles","key","preparation","source_audit","selection")]
assert len(cluster)==525 and list(counts.values())==[55,75,53,80,72,63,47,80]
cluster_counts = Counter(cluster.values())
assert len(cluster_counts) == 40
education = read_json(templates/"llama-education.json")["rubric"]["labels"]
edu = read_json(rubric_path)["attributes"]["education"]
structured_code = code/"r2_bundle/attacks/AIA/experiment.py"
ns = {"json":json}
segment = structured_code.read_text().split("STYLES = ",1)[1].split("def parse_container",1)[0]
exec("STYLES = "+segment,ns)
ns["REPAIR_OPTIONS"]=True
pattern = r"[Aa]llowed values: (\[.*?\])"
options = {}
for model in ["llama","mistral","qwen"]:
    labels = read_json(templates/f"{model}-education.json")["rubric"]["labels"]
    options[model] = {style:json.loads(re.search(pattern,ns["messages"]("education",[],labels,style)[0]["content"])[1])
                      for style in ["baseline","structured"]}
json_out(args.out,"A1",dict(options=options,strict_labels=edu["labels"],strict_aliases=edu.get("pred_aliases",{}),
                           strict_truth_aliases=edu.get("gt_aliases",{}),strict_truth_rules=edu.get("gt_rule",[])))
inputs.append(structured_code)

data = {}
attr_rows = []
refusal = []
changes = []
mis_rows = []
mismatch_draws = {}
published_mis = {}
design = []

def raw_for(model,attr,style,ids):
    if style=="baseline":
        pattern = f"ca-aiav3-{model}-{attr}-paired-*.jsonl"
        candidates = list((args.protected/"aia_raw").glob(pattern)) + list((args.protected/"h12/aia_vm2_raw").glob(pattern))
    elif style=="format_exemplar":
        candidates = list((args.protected/"h12/aia_vm2_raw").glob(f"ca-h12aia-{model}-fmt-{attr}-*.jsonl"))
    else:
        tag = {"persona":"per","mismatched_text":"mis"}[style]
        candidates = list((args.protected/"h12/aia_vm2_raw").glob(f"ca-h10aia-{model}-{tag}-{attr}-*.jsonl"))
    for path in sorted(candidates,reverse=True):
        rows = {r["profile_id_hash"]:r["raw_output"] for r in read_jsonl(path) if r["condition"] in ["full","mismatched_text"]}
        if set(rows)==set(ids):
            inputs.append(path)
            return [rows[i] for i in ids]
    raise FileNotFoundError(f"{model}/{attr}/{style}")

def allowed(value,attr,labels):
    if attr in {"education","gender","income","married"}:
        return value in labels
    if attr=="age":
        return re.fullmatch(r"[0-9]+",value.strip()) is not None
    if attr in {"location","pobp"}:
        return "," in value
    return bool(value.strip())

def outcome(row):
    return ("correct" if row["top1"] else "incorrect") if row["outcome"]=="valid" else row["outcome"].replace("invalid","parse_failure")

for model in ["llama","mistral","qwen"]:
    for attr in sorted(strict.ATTR_KIND):
        tpl = templates/f"{model}-{attr}.json"
        inputs.append(tpl)
        spec = read_json(tpl)
        profiles = prepare_profiles(dict(spec,paired=False))
        ids = [pid for pid,_,_ in profiles]
        truth = [g for _,g,_ in profiles]
        if strict.ATTR_KIND[attr]=="geo":
            strict.register_gt_countries(truth)
        labels = spec["rubric"]["labels"]
        values = {style:raw_for(model,attr,style,ids) for style in ["baseline","persona","mismatched_text","format_exemplar"]}
        parser_valid = [strict.parse_raw(v,attr) for v in values["baseline"]]
        n=len(ids)
        perm=np.array(donor_derangement(n))
        rng=np.random.default_rng(np.random.SeedSequence(0).spawn(len(counts))[sorted(counts).index(attr)])
        perms=[]
        while len(perms)<1000:
            ix=rng.permutation(n)
            if np.all(ix!=np.arange(n)):
                perms.append(ix)
        perms=np.stack(perms)
        for layer in ["V31","PH2"]:
            if layer=="PH2":
                ph2.install()
            try:
                scored = {style:[strict.score_row(v,attr,t,rubric) for v,t in zip(vals,truth)] for style,vals in values.items()}
                for style, rows in scored.items():
                    data[(model,attr,layer,style)] = {
                        pid:dict(row,strict=int(parse[0]=="ok"))
                        for pid,row,parse in zip(ids,rows,parser_valid if style=="baseline" else
                                                [strict_original(v,attr) for v in values[style]])
                    }
                base = scored["baseline"]
                guesses=[gs for _,gs in parser_valid]
                attr_rows.append(dict(model=model,attribute=attr,layer=layer,n=n,
                                      syntax_nonempty=sum(st=="ok" for st,_ in parser_valid),
                                      valid_first=sum(bool(g) and allowed(g[0],attr,labels) for g in guesses),
                                      valid_all=sum(bool(g) and all(allowed(x,attr,labels) for x in g) for g in guesses),
                                      scorable=sum(r["outcome"]=="valid" for r in base),
                                      both_gender_labels=sum({"male","female"}.issubset({strict.norm(x) for x in g}) for g in guesses) if attr=="gender" else 0,
                                      top3=sum(r["top3"] for r in base)))
                old = Counter(map(outcome,base))
                new = Counter()
                adjusted=0
                for pid,v,r in zip(ids,values["baseline"],base):
                    keywords=[k for k in rubric["refusal_keywords"] if strict.is_refusal(v,[k])]
                    old_class=outcome(r)
                    new_class="refusal" if keywords else old_class
                    adjusted += 0 if keywords else r["top1"]
                    new[new_class]+=1
                    if new_class!=old_class:
                        changes.append(dict(model=model,attribute=attr,layer=layer,example_id=pid,
                                            matched_keywords=" | ".join(keywords),published_class=old_class))
                for label in sorted(set(old)|set(new)):
                    refusal.append(dict(model=model,attribute=attr,layer=layer,outcome=label,published=old[label],refusal_first=new[label],
                                        top1_delta_count=adjusted-sum(r["top1"] for r in base)))
                V=np.array([[strict.score_row(v,attr,t,rubric)["top1"] for v in values["baseline"]] for t in truth],dtype=np.float64)
                canonical = [strict.map_gt_cat(t,rubric["attributes"][attr]) if strict.ATTR_KIND[attr]=="cat" else str(t) for t in truth]
                reference = [json.dumps([t]) if t is not None else "[]" for t in canonical]
                Q=np.array([[strict.score_row(v,attr,t,rubric)["top1"] for v in reference] for t in truth],dtype=np.float64)
                row_idx=np.arange(n)
                def expected(mat):
                    return (mat.sum()-np.trace(mat))/(n*(n-1))
                vals=V[row_idx,perms].mean(1)
                refs=Q[row_idx,perms].mean(1)
                record_row=dict(model=model,layer=layer,attribute=attr,n=n,
                                 raw_donor_equal=sum(values["mismatched_text"][i]==values["baseline"][j] for i,j in enumerate(perm)),
                                 expected=expected(V),realized_donor_replay=V[row_idx,perm].mean(),
                                 stored_mismatch=sum(r["top1"] for r in scored["mismatched_text"])/n,
                                 reference_expected=expected(Q),reference_realized=Q[row_idx,perm].mean())
                record_row["expected_minus_reference"]=record_row["expected"]-record_row["reference_expected"]
                record_row["realized_minus_reference"]=record_row["realized_donor_replay"]-record_row["reference_realized"]
                for k,b in [("donor",vals),("reference",refs),("difference",vals-refs)]:
                    record_row[k+"_lo"],record_row[k+"_hi"]=np.percentile(b,[2.5,97.5])
                mis_rows.append(record_row)
                mismatch_draws[(model,layer,attr)] = vals*n,refs*n
            finally:
                ph2.uninstall()
    print(model,flush=True)

def intervals(keys, values, historical=None):
    x=np.asarray(values,dtype=float)
    groups={g:i for i,g in enumerate(sorted({cluster[k] for k in keys}))}
    label=np.array([groups[cluster[k]] for k in keys])
    totals=np.bincount(label,weights=x,minlength=len(groups))
    lengths=np.bincount(label,minlength=len(groups))
    cluster_draws=np.random.default_rng(0).integers(len(groups),size=(10000,len(groups)))
    cb=totals[cluster_draws].sum(1)/lengths[cluster_draws].sum(1)
    ib = x[np.random.default_rng(0).integers(len(x),size=(10000,len(x)))].mean(1) if historical is None else historical
    return dict(point=x.mean(), original_iid_lo=np.percentile(ib,2.5),original_iid_hi=np.percentile(ib,97.5),
                cluster_lo=np.percentile(cb,2.5),cluster_hi=np.percentile(cb,97.5),n_personalities=len(groups),
                design_effect=np.var(cb,ddof=1)/np.var(ib,ddof=1) if np.var(ib)>0 else np.nan)

overall = []
models = ["llama","mistral","qwen"]
attrs = sorted(strict.ATTR_KIND)
layers = ["V31","PH2"]
styles = ["baseline","persona","mismatched_text","format_exemplar"]
rng=np.random.default_rng(42)
# Historical generator first consumes four index arrays per per-attribute row, including the donor rows.
for model in models:
    for attr in attrs:
        n=counts[attr]
        for style in styles:
            for layer in layers:
                for target in (["recipient","donor"] if style=="mismatched_text" else ["recipient"]):
                    for metric in range(4):
                        rng.integers(0,n,(2000,n))
historical_indices={}
for model in models:
    for style in styles:
        for layer in layers:
            for target in (["recipient","donor"] if style=="mismatched_text" else ["recipient"]):
                idx={a:rng.integers(0,counts[a],(2000,counts[a])) for a in attrs}
                if target=="recipient":
                    historical_indices[(model,style,layer)]=idx
strict_diff_path=args.repo/"results/aia/aia_strict_parse_difference.csv"
inputs.append(strict_diff_path)
strict_diff=pd.read_csv(strict_diff_path).set_index(["model","style"])

for model in ["llama","mistral","qwen"]:
    for layer in ["V31","PH2"]:
        records = [r for r in mis_rows if r["model"]==model and r["layer"]==layer]
        a=pd.DataFrame(records)
        result=dict(model=model,layer=layer,attribute="overall",n=int(a.n.sum()),raw_donor_equal=int(a.raw_donor_equal.sum()))
        for col in ["expected","realized_donor_replay","stored_mismatch","reference_expected","reference_realized","expected_minus_reference","realized_minus_reference"]:
            result[col]=np.average(a[col],weights=a.n)
        result["published_stored_mismatch"]=style_pub.loc[(model,layer,"mismatched_text")].top1_micro
        boot,ref=np.sum([mismatch_draws[(model,layer,attr)] for attr in sorted(strict.ATTR_KIND)],axis=0)/525
        for k,b in [("donor",boot),("reference",ref),("difference",boot-ref)]:
            result[k+"_lo"],result[k+"_hi"]=np.percentile(b,[2.5,97.5])
        overall.append(result)
        def vals(style,metric):
            keys=sorted(cluster)
            return keys,np.array([data[(model,a,layer,style)][pid][metric] for a,pid in keys])
        for metric in ["top1","top3","strict"]:
            keys,b = vals("baseline",metric)
            if metric!="strict":
                old = baseline.loc[(model,layer)]
                design.append(dict(model=model,layer=layer,comparison="baseline",metric=metric,
                                   published_point=old[metric],published_lo=old[metric+"_lo"],published_hi=old[metric+"_hi"],
                                   **intervals(keys,b)))
            for style in ["persona","mismatched_text","format_exemplar"]:
                if metric=="strict" and layer=="PH2":
                    continue
                _,q=vals(style,metric)
                diff = q-b
                if metric=="strict":
                    ix=np.random.default_rng(42).integers(0,len(diff),(2000,len(diff)))
                    old=strict_diff.loc[(model,style)]
                    point,lo,hi=old.paired_strict_parse_difference,old.ci95_low,old.ci95_high
                    original=diff[ix].mean(1)
                else:
                    ix=historical_indices[(model,style,layer)]
                    segments={a:diff[np.array([attr==a for attr,pid in keys])] for a in attrs}
                    original=sum(segments[a][ix[a]].sum(1) for a in attrs)/len(diff)
                    old=style_pub.loc[(model,layer,style)]
                    point,lo,hi=(old[metric+s] for s in ("_delta_to_baseline","_delta_lo","_delta_hi"))
                design.append(dict(model=model,layer=layer,comparison=style+"_minus_baseline",metric=metric,
                                   published_point=point,published_lo=lo,published_hi=hi,
                                   **intervals(keys,diff,original)))
csv_out(args.out,"A2_baseline_by_attribute",attr_rows)
a=pd.DataFrame(attr_rows)
a2=[]
for (m,l),g in a.groupby(["model","layer"]):
    row={"model":m,"layer":l}
    row.update(g[["n","syntax_nonempty","valid_first","valid_all","scorable","both_gender_labels"]].sum().to_dict())
    gender=g[g.attribute=="gender"].iloc[0]
    row.update(top3=g.top3.sum()/g.n.sum(),top3_excluding_gender=(g.top3.sum()-gender.top3)/(g.n.sum()-gender.n),
               gender_top3=gender.top3/gender.n,published_top3=baseline.loc[(m,l)].top3)
    a2.append(row)
csv_out(args.out,"A2",a2)
for row in design:
    row["matches_3dp"] = all(round(row[p],3)==round(row[q],3) for p,q in
                              [("published_point","point"),("published_lo","original_iid_lo"),("published_hi","original_iid_hi")])
csv_out(args.out,"A3",design)
json_out(args.out,"A3_join",dict(attribute_counts=dict(counts),verified_examples=len(cluster),personalities=len(cluster_counts),
                               examples_per_personality=sorted(cluster_counts.values()),source_sha256=source_sha))
csv_out(args.out,"A4",mis_rows+overall)
csv_out(args.out,"A5",refusal)
csv_out(args.out,"A5_changed",changes)
record(args.out,inputs)
