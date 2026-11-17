# Computes: passage-boundary and mask counts.
# Paper: review analyses.
# Inputs: protected inputs and historical artifacts, not released; aggregate outputs included.
# Run: python code/review/h24/mbmia_audit.py --help.
import argparse
import ast
from collections import Counter
import re
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import roc_auc_score

from h24_io import read_jsonl, record, csv_out, json_out

parser = argparse.ArgumentParser()
parser.add_argument("--out", type=Path, required=True)
parser.add_argument("--repo", type=Path, required=True)
parser.add_argument("--gpt2", type=Path)
parser.add_argument("roots", nargs=2, type=Path)
args = parser.parse_args()
published = args.repo/"results/mbmia/mbmia_per_run.csv"
source = args.repo/"code/mbmia/replication/src/mia_rag"
inputs = [published, source/"pipeline.py", source/"config.py", source/"datasets/loaders.py",source/"datasets/base.py"]
pub = pd.read_csv(published).set_index(["dataset","context_mode","seed"])
runs = {}
for root in args.roots:
    for path in root.rglob("runs.jsonl"):
        inputs.append(path)
        for run in read_jsonl(path):
            if run.get("status") not in {"ok","success","complete"}:
                continue
            seed = int(re.search(r"seed(\d+)",run["run_name"])[1])
            key = (run["dataset"],run["context_mode"],seed)
            config = next(parent/"resolved_config.yaml" for parent in path.parents if (parent/"resolved_config.yaml").exists())
            runs[key] = run, config

def normalized(text, spec):
    text = re.sub(r"\s+", " ", text).strip()
    return text[:spec["max_chars"]] if len(text)>=spec["min_chars"] else ""

def get_docs(spec):
    root = Path(spec["dataset_id"])
    if spec["name"]=="fiqa":
        files = sorted((root/"corpus").glob("*.parquet"))
        assert files
        records = pd.concat([pd.read_parquet(f) for f in files],ignore_index=True).to_dict("records")
        pairs = ((str(r["_id"]), "\n".join(t.strip() for t in [r.get("title") or "",r.get("text") or ""] if t.strip())) for r in records)
    else:
        files = sorted(root.glob("*.jsonl"))
        assert len(files)==1
        records = read_jsonl(files[0])
        def format_healthcare(index, row):
            def first(fields):
                return next((row[f] for f in fields if isinstance(row.get(f),str) and row[f].strip()),"")
            opt = spec.get("loader_options",{})
            text = first(opt.get("text_fields",["text"]))
            if not text:
                q = first(opt.get("question_fields",["input","instruction"]))
                a = first(opt.get("answer_fields",["output","response"]))
                if q or a:
                    text = f"Patient: {q}\nDoctor: {a}".strip()
            return str(row.get("id",index)),text
        pairs = (format_healthcare(i,r) for i,r in enumerate(records))
    inputs.extend(files)
    return {i:text for i,t in pairs if (text:=normalized(t,spec))}

docs = {}
rows = []
b2 = []
for (ds,mode,seed),(run,config) in sorted(runs.items()):
    inputs.append(config)
    if ds not in docs:
        config_obj = yaml.safe_load(config.read_text())
        spec = next(x for x in config_obj["datasets"] if x["name"]==ds)
        docs[ds] = get_docs(spec)
    members = [s for s in run["sample_results"] if s["is_member"]]
    negatives = [s for s in run["sample_results"] if not s["is_member"]]
    samples = members + negatives
    masks = [s["mask_count"] for s in samples]
    sizes = [len(docs[ds][s["doc_id"]].split()) if s["doc_id"] in docs[ds] else None for s in samples]
    auc = roc_auc_score([s["is_member"] for s in samples],[s["mask_acc"] for s in samples])
    actual = pub.loc[(ds,mode,seed)]
    points = dict(dataset=ds, mode=mode, seed=seed,n_member=len(members),n_nonmember=len(negatives),
                  auc=auc,published_auc=actual.auc,matches_3dp=round(auc,3)==round(actual.auc,3),
                  num_masks=run["num_masks"],mask_fraction=run["mask_fraction"],mean_masks=np.mean(masks),
                  min_masks=min(masks),max_masks=max(masks),words_available=sum(s is not None for s in sizes),
                  mean_words=np.mean(sizes) if None not in sizes else None,
                  member_answer_coverage=np.mean([s["context_answer_coverage"] for s in members]),
                  nonmember_answer_coverage=np.mean([s["context_answer_coverage"] for s in negatives]),
                  member_retrieval_recall=np.mean([s["retrieval_hit"] for s in members]),
                  member_context_retrieval_recall=np.mean([s["context_retrieval_hit"] for s in members]))
    assert len(members)==actual.member_samples and len(negatives)==actual.non_member_samples
    rows.append(points)
    if mode in ("answer_censored","leave_one_chunk_out"):
        b2.append(dict(dataset=ds, mode=mode, seed=seed, chunk_chars=run["chunk_chars"], chunk_overlap=run["chunk_overlap"],
                       members=len(members),baseline_auc=auc, published_auc=actual.auc,
                       members_with_passage_hit=sum(bool(s["context_retrieval_hit"]) for s in members),
                       has_mask_positions="masked_words" in members[0],
                       has_passage_ids=any(k in members[0] for k in ["context_chunk_ids","retrieved_chunk_ids"]),
                       member_mean_mask_accuracy=run["member_mean_mask_accuracy"]))
for row in b2:
    no_target_passages = row["members_with_passage_hit"] == 0
    row.update(
        verified_share_with_target_fragment_in_context=0.0 if no_target_passages else None,
        verified_mean_accuracy_without_target_fragment=row["member_mean_mask_accuracy"] if no_target_passages else None,
        verified_auc_excluding_target_fragments=row["baseline_auc"] if no_target_passages else None,
    )
assert len(rows)==40
csv_out(args.out,"B1",rows)
if args.gpt2 is None:
    csv_out(args.out,"B2",b2)
else:
    from mbmia_fragments import boundary_audit
    b2, model_inputs = boundary_audit(args.gpt2,source/"pipeline.py",runs,docs,b2)
    inputs.extend(model_inputs)
    csv_out(args.out,"B2",b2)
record(args.out,inputs)
