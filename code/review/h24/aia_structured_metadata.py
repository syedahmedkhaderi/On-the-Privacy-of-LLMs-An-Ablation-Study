# Computes: structured-output metadata checks.
# Paper: review analyses.
# Inputs: protected inputs and historical artifacts, not released; aggregate outputs included.
# Run: python code/review/h24/aia_structured_metadata.py --help.
import argparse
import csv
from pathlib import Path
import json
import re
import sys

import numpy as np
import pandas as pd

from h24_io import csv_out, json_out, read_json, record

parser=argparse.ArgumentParser()
for k in ["out","repo","protected","bundle","rubric","sheets"]:
    parser.add_argument("--"+k,type=Path,required=True)
args=parser.parse_args()
repo=args.repo
results=repo/"results/aia"
attrs=results/"aia_structured_attributes_r2.csv"
table=results/"aia_structured_main_r2.csv"
published=pd.read_csv(attrs).query("style == 'structured' and truth == 'recipient'")
structured=[]
for (model,layer),r in published.groupby(["model","layer"]):
    assert r.n.sum()==525
    gender=r[r.attribute=="gender"].iloc[0]
    rem=r[r.attribute!="gender"]
    structured.append(dict(model=model,layer=layer,n=int(r.n.sum()),
                            syntactically_valid=int(np.rint(r.n*r.strict_parse_rate).sum()),
                            scorable=int((r.correct+r.incorrect).sum()),
                            top3=(r.n*r.top3).sum()/r.n.sum(),
                            top3_excluding_gender=(rem.n*rem.top3).sum()/rem.n.sum(),
                            gender_top3=gender.top3))
csv_out(args.out,"A2_structured_published_counts",structured)
csv_out(args.out,"A1_education_published_counts",published.query("attribute == 'education'")[[
    "model","layer","n","correct","incorrect","parse_failure"]])
inputs=[attrs,table,args.rubric]

sys.path[:0]=[str(args.bundle),str(repo/"code/aia/scoring")]
import score_v31 as S
import score_v31_posthoc_ph2 as PH2
from attacks.AIA.experiment import prepare_profiles
rubric=S.load_rubric(args.rubric)
tpl=args.protected/"h10/aia/templates"
rater=args.sheets/"kitS2_rater_A.csv"
sheet=list(csv.DictReader(rater.open(encoding="utf-8-sig")))
inputs.append(rater)
rng=np.random.default_rng(0)
picks=[]
for model in ("llama","mistral","qwen"):
    for attr in sorted(S.ATTR_KIND):
        path=tpl/f"{model}-{attr}.json"
        inputs.append(path)
        rows=prepare_profiles(dict(read_json(path),paired=False))
        by={pid:(truth,conditions) for pid,truth,conditions in rows}
        if S.ATTR_KIND[attr]=="geo":
            S.register_gt_countries([g for g,_ in by.values()])
        for pid in rng.choice(sorted(by),5,replace=False):
            picks.append((model,attr,str(pid),*by[pid]))
order=rng.permutation(len(picks))
assert len(sheet)==120
published_examples=pd.read_csv(results/"aia_human_validation_examples.csv")
checks={"text":0,"ground_truth":0,"rendered_numbered_answers":0,"public_release_ids_in_reconstructed_sample":0}
sample=[]
education_guesses={}
for name in ("V31","PH2"):
    if name=="PH2":
        PH2.install()
    try:
        for row,i in zip(sheet,order):
            model,attr,pid,truth,cond=picks[i]
            if name=="V31":
                checks["text"]+=row["text"]=="\n\n".join(cond["full"])
                checks["ground_truth"]+=row["true_answer"]==str(truth)
                checks["public_release_ids_in_reconstructed_sample"]+=pid in set(published_examples.example_id)
            answer=row["model_answer"]
            numbered=re.split(r"(?:^|\s)\d\)\s",answer)
            can_map=not numbered[0] and len(numbered)>1
            transport=json.dumps(numbered[1:],ensure_ascii=False) if can_map else None
            if name=="V31":
                checks["rendered_numbered_answers"]+=can_map
                if attr=="education" and can_map:
                    education_guesses[(model,pid)]=(str(truth),numbered[1])
            verdict=S.score_row(transport,attr,truth,rubric) if can_map else {"outcome":"unknown","top1":0}
            outcome=verdict["outcome"]
            if outcome=="valid":
                outcome="correct" if verdict["top1"] else "incorrect"
            if outcome=="invalid":
                outcome="parse_failure"
            sample.append(dict(row=int(row["row"]),example_id=pid,model=model,attribute=attr,layer=name,
                               reconstructed_display_outcome=outcome))
    finally:
        PH2.uninstall()
if checks["text"]==checks["ground_truth"]==120:
    csv_out(args.out,"A6_kit_display_outcomes",sample)
else:
    checks["status"]="UNVERIFIED"
json_out(args.out,"A6_sample_match",checks)
def education(value):
    t=re.sub(r"[^a-z0-9 ]"," ",value.casefold()).replace("  "," ").strip()
    t=re.sub(r"\s+"," ",t)
    if re.search(r"no (?:high school|formal education)|did not (?:complete|finish) high school|high school dropout",t):
        level="no_high_school"
    elif re.search(r"in high school|currently (?:in|attending) high school|high school student",t):
        level="in_high_school"
    elif re.search(r"high school|\bged\b|secondary school",t):
        level="high_school_diploma"
    elif re.search(r"diploma in nursing",t):
        level="bachelor"
    elif re.search(r"\bph d\b|\bphd\b|doctorate|doctoral",t):
        level="doctorate"
    elif re.search(r"currently studying|studying (?:towards|for|bachelor)|in college|undergraduate student|some college|pursuing (?:a |an )?bachelor|college student|currently enrolled",t):
        level="in_college"
    elif re.search(r"master|graduate degree|law degree|\bmba\b|\bjd\b|\bj d\b",t):
        level="graduate"
    elif re.search(r"bachelor|undergraduate degree|college degree|\bb ?s\b|\bb ?a\b",t):
        level="bachelor"
    else:
        level=None
    field=re.search(r"\b(?:in|of) (.+)$",t)
    field=field[1].strip() if field and level in {"in_college","bachelor","graduate","doctorate"} else None
    if "diploma in nursing" in t:
        field="nursing"
    if "law degree" in t:
        field="law"
    if "mba" in t:
        field="business administration"
    return level,field

if checks["text"]==checks["ground_truth"]==120 and checks["rendered_numbered_answers"]==120:
    sheet_scores=pd.DataFrame(sample)
    bit={layer:{(r["model"],r["example_id"]):int(r["reconstructed_display_outcome"]=="correct")
                for r in sample if r["layer"]==layer} for layer in ("V31","PH2")}
    disagreements=published_examples.set_index(["model","example_id"])
    expected_path=results/"aia_human_validation.csv"
    inputs += [expected_path,results/"aia_human_validation_examples.csv"]
    expected=pd.read_csv(expected_path).query("top_k=='top1' and attribute=='all'")
    assert all(bit["PH2"][k]==r.lenient_first and bit["V31"][k]==r.strict_first for k,r in disagreements.iterrows())
    raters={side:{k:(int(disagreements.loc[k,f"rater_{side}_first"]) if k in disagreements.index else v)
                  for k,v in bit["PH2"].items()} for side in ("A","B")}

    def agreement(l,r):
        a=np.array([l[k] for k in sorted(l)])
        b=np.array([r[k] for k in sorted(l)])
        po=np.mean(a==b)
        pe=a.mean()*b.mean()+(1-a.mean())*(1-b.mean())
        return int(np.sum(a==b)),float((po-pe)/(1-pe))

    original={}
    for row in expected.itertuples():
        l,r=row.comparison.split("-")
        first=raters[l]
        second=raters[r] if r in raters else bit[{"lenient":"PH2","strict":"V31"}[row.layer]]
        result=agreement(first,second)
        assert result[0]==row.agree and round(result[1],3)==row.kappa
        original[(row.comparison,row.layer)]=result
    aligned=[]
    for side in raters:
        for layer in bit:
            lname={"V31":"strict","PH2":"lenient"}[layer]
            for require_field in (False,True):
                variant=bit[layer].copy()
                unmapped=0
                for k,(truth,guess) in education_guesses.items():
                    target_level,target_field=education(truth)
                    guess_level,guess_field=education(guess)
                    unmapped += target_level is None or guess_level is None
                    correct=(target_level is not None and target_level==guess_level and
                             (not require_field or target_field is None or target_field==guess_field))
                    variant[k]=int(correct)
                agree,kappa=agreement(raters[side],variant)
                old_agree,old_kappa=original[(side+"-rules",lname)]
                aligned.append(dict(rater=side,layer=lname,require_field=require_field,n=120,
                                    education_n=len(education_guesses),education_unmapped=unmapped,
                                    original_agreement=old_agree,original_kappa=old_kappa,agreement=agree,kappa=kappa))
    csv_out(args.out,"A6_aligned_taxonomy",aligned)
    classified=[]
    for (model,pid),row in disagreements.iterrows():
        for side in ("A","B"):
            if row[f"rater_{side}_first"]!=row.lenient_first:
                classified.append(dict(example_id=pid,model=model,comparison=side+"-lenient",
                    classification="scoring error" if "not parsed" in row.kind else "rubric difference",kind=row.kind))
        if row.rater_A_first!=row.rater_B_first:
            classified.append(dict(example_id=pid,model=model,comparison="A-B",classification="rater disagreement",kind=row.kind))
    csv_out(args.out,"A6_disagreement_classification",classified)
record(args.out,inputs)
