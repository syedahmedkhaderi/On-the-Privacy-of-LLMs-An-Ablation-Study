# Computes: structured AIA audit and cluster intervals.
# Paper: AIA structured or S2MIA review analyses.
# Inputs: protected inputs and historical artifacts, not released; aggregate outputs included.
# Run: python code/review/h25/aia_structured.py (historical paths required).
import ast
from collections import Counter
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import sys
import tarfile

import numpy as np
import pandas as pd

from h24_io import csv_out, json_out, read_json, read_jsonl, record

home = Path.home()
root = home / "cyclea-h25"
out = root / "out"
repo = home / "cyclea-h22/pushrepo-h22c"
bundle = home / "cyclea-h18/tools/aia-v5-struct-20261116-r2"
scoring = repo / "code/aia/scoring"
sys.path[:0] = [str(bundle), str(scoring)]
import score_v31 as strict
import score_v31_posthoc_ph2 as ph2
from attacks.AIA import experiment as exp
from attacks.AIA.verify_upstream_mapping import expected_projection

protected = home / "cyclea-protected"
aia = protected / "h18/aia"
scored_path = aia / "scored/scored_r2.jsonl"
dataset = home / "work/p13/repo/AIA/datasets/synthetic_dataset.jsonl"
rubric_path = repo / "prereg/cyclea-h16/RUBRIC_V3_1.json"
pilot = home / "cyclea-h18/status/aia_pilot_final.json"
joblist = home / "cyclea-h18/status/aia_r2/jobs_r2_glab-sami-02.csv"
published = repo / "results/aia"
main_path = published / "aia_structured_main_r2.csv"
attribute_path = published / "aia_structured_attributes_r2.csv"
paired_path = published / "aia_structured_paired_r2.csv"
baseline_path = published / "aia_format_comparison.csv"
h24 = root / "h24/tools/aia_audit.py"
inputs = [Path(__file__), h24, h24.with_name("h24_io.py"), pilot, joblist, scored_path,
          dataset, rubric_path, main_path, attribute_path, paired_path, baseline_path,
          repo / "code/analysis/an18_aia_struct.py", repo / "code/analysis/an_aia_struct.py",
          *scoring.glob("*.py"), *bundle.glob("attacks/AIA/*.py"),
          bundle / "attacks/MIA/hash_ids.py", bundle / "attacks/MIA/score_tokenized.py", bundle / "scripts/run_safety.py"]
R = strict.load_rubric(rubric_path)
source = read_jsonl(dataset)
source_hash = hashlib.sha256(dataset.read_bytes()).hexdigest()
settings = read_json(pilot)["settings"]
exp.REPAIR_CONTAINER = settings["repair_container"]
exp.REPAIR_OPTIONS = settings["repair_options"]
assert (exp.REPAIR_CONTAINER, exp.REPAIR_OPTIONS) == (False, True)
jobs = set(pd.read_csv(joblist).query("status == 'complete'").run_id)
models = ("llama", "mistral", "qwen")
layers = ("V31", "PH2")
attrs = sorted(strict.ATTR_KIND)
styles = {"structured": "str", "structured_persona": "per", "structured_mismatched": "mis"}
score = {}
cluster = {}
nodes = [n for n in ast.parse(h24.read_text()).body if isinstance(n, ast.FunctionDef) and n.name in {"intervals", "outcome"}]
exec(compile(ast.Module(body=nodes, type_ignores=[]), str(h24), "exec"), globals())
for row in read_jsonl(scored_path):
    key = tuple(row[k] for k in ("model", "style", "layer", "truth", "attribute", "pid"))
    assert key not in score
    score[key] = row

main = pd.read_csv(main_path).set_index(["model", "style", "layer", "truth"])
attributes = pd.read_csv(attribute_path).set_index(["model", "style", "layer", "truth", "attribute"])
paired = pd.read_csv(paired_path).set_index(["model", "comparison", "layer", "metric"])
free = pd.read_csv(baseline_path).query("protocol=='baseline'").set_index(["model", "layer"])
targets = [(304,137,84),(355,152,18),(281,146,98),(332,166,27),(307,136,82),(365,148,12)]
checks = []
for (model, layer), target in zip(((m,l) for m in models for l in layers), targets):
    ss = [v for k,v in score.items() if k[:4] == (model,"structured",layer,"recipient")]
    c = Counter(map(outcome, ss))
    got = tuple(c[k] for k in ("correct","incorrect","parse_failure"))
    assert got == target and len(ss) == sum(target) == 525
    ref = main.loc[(model,"structured",layer,"recipient")]
    assert got == tuple(ref[k] for k in ("correct","incorrect","parse_failure"))
    assert all(np.isclose(np.mean([v[k] for v in ss]), ref[k+"_micro"]) for k in ("top1","top3"))
    checks.append(dict(model=model, layer=layer, correct=got[0], incorrect=got[1], parse_failure=got[2], n=len(ss)))
csv_out(out, "A0_table10_reproduction", checks)

baseline_stream = {}
if "--baseline-stream" in sys.argv:
    with tarfile.open(fileobj=sys.stdin.buffer, mode="r|") as stream:
        for item in stream:
            if not item.isfile() or not item.name.endswith(".jsonl"):
                continue
            model, attr = Path(item.name).name.split("-")[2:4]
            blob = stream.extractfile(item).read()
            path = f"glab-sami-01:/home/syed/cyclea-protected/{item.name}"
            baseline_stream.setdefault((model, attr), []).append((path, hashlib.sha256(blob).hexdigest(), [json.loads(s) for s in blob.splitlines() if s.strip()]))
used_stream = {}
edu_rows, form, refusal, mismatch, design = [], [], [], [], []
draws = {}
all_keys = {}
free_data = {}
verified = 0
base_verified = {}

def load_responses(model, attr, style, ids, spec):
    if style == "baseline":
        pattern = f"ca-aiav3-{model}-{attr}-paired-*.jsonl"
        local = [p for d in ("aia_raw","h12/aia_vm2_raw","h12/aia_raw") for p in (protected/d).glob(pattern)]
        candidates = [(str(p), None, None) for p in local] + baseline_stream.get((model,attr), [])
    else:
        candidates = [(str(p), None, None) for p in (aia/"raw").glob(f"ca-h18-aia_r2-{model}-{styles[style]}-{attr}-*.jsonl") if p.stem in jobs]
        assert len(candidates) == 1
    for path, digest, rows in sorted(candidates, key=lambda item: Path(item[0]).name, reverse=True):
        if rows is None:
            rows = read_jsonl(Path(path))
        vals = [(r["profile_id_hash"],r["raw_output"]) for r in rows if r["condition"] in ("full","mismatched_text")]
        if len(vals) != len(ids) or set(dict(vals)) != set(ids):
            continue
        if digest is None:
            inputs.append(Path(path))
        else:
            used_stream[path] = digest
        if style != "baseline":
            job = aia / "jobs" / (Path(path).stem + ".json")
            inputs.append(job)
            actual = read_json(job)["settings"]
            assert actual["style"] == style and all(actual[k] == spec[k] for k in ("profiles","preparation","key","attribute","dataset_identity","n_eligible"))
        d = dict(vals)
        return [d[i] for i in ids]
    assert style == "baseline"
    return None

def iid(values):
    x = np.asarray(values, float)
    rng = np.random.default_rng(0)
    return np.concatenate([x[rng.integers(0,len(x),(250,len(x)))].mean(1) for _ in range(40)])

def add_interval(model, layer, comparison, metric, keys, vals, original, published_bounds, origin):
    result = intervals(keys, vals, original)
    if published_bounds is None:
        lo, hi = result["original_iid_lo"], result["original_iid_hi"]
    else:
        point, lo, hi = map(float, published_bounds)
        assert np.isclose(point, result["point"])
        assert np.allclose([lo,hi], [result["original_iid_lo"],result["original_iid_hi"]])
    incl = lambda a,b: a <= 0 <= b
    before, after = incl(lo,hi), incl(result["cluster_lo"],result["cluster_hi"])
    design.append(dict(model=model,layer=layer,comparison=comparison,metric=metric,n=len(keys),
                       published_lo=lo if published_bounds is not None else None,published_hi=hi if published_bounds is not None else None,
                       iid_source=origin,zero_change="" if before==after else ("excludes to includes" if after else "includes to excludes"),**result))

for model in models:
    keys = []
    for ai, attr in enumerate(attrs):
        template = protected / f"h10/aia/templates/{model}-{attr}.json"
        spec = read_json(template)
        inputs.extend([template, *(Path(spec[k]["path"]) for k in ("profiles","preparation","key","source_audit","selection"))])
        assert spec["dataset_identity"] == source_hash
        prepared = exp.prepare_profiles(dict(spec,paired=False,mismatched_text=False))
        profile_rows = read_jsonl(Path(spec["profiles"]["path"]))
        ids = [p[0] for p in prepared]
        truth = [p[1] for p in prepared]
        for profile, pid, gt in zip(profile_rows,ids,truth):
            row = source[profile["source_row"]]
            projection = expected_projection(row)
            assert projection[2] == attr and projection[3] == gt == profile["ground_truth"]
            personality = json.dumps(row["personality"],sort_keys=True,ensure_ascii=False,separators=(",",":"))
            key = (attr,pid)
            assert cluster.setdefault(key, personality) == personality
            verified += 1
        keys.extend((attr,pid) for pid in sorted(ids))
        if strict.ATTR_KIND[attr] == "geo":
            strict.register_gt_countries(truth)
        raw = {s: load_responses(model,attr,s,ids,spec) for s in (*styles,"baseline")}
        cooked = {s: [exp.structured_transport(v) or "<invalid structured output>" for v in raw[s]] for s in styles}
        guesses, meta = zip(*(exp.parse_container(v) for v in raw["structured"]))
        trailing = sum(int(m["trailing_text"]) for m in meta)
        both = sum({"male","female"}.issubset({strict.norm(x) for x in (g or [])}) for g in guesses) if attr == "gender" else 0
        donors = np.array(exp.donor_derangement(len(ids)))
        rng = np.random.default_rng(np.random.SeedSequence(0).spawn(len(attrs))[ai])
        permutations = []
        while len(permutations) < 1000:
            perm = rng.permutation(len(ids))
            if np.all(perm != np.arange(len(ids))):
                permutations.append(perm)
        perm_set = np.stack(permutations)
        exact = [False] * len(ids)
        if attr == "education":
            options = set(spec["rubric"]["labels"])
            assert len(options) == 31
            dec = json.JSONDecoder()
            for i, (value, g) in enumerate(zip(raw["structured"], guesses)):
                if g:
                    obj, _ = dec.raw_decode(value.lstrip())
                    exact[i] = obj["guesses"][0] in options
            failures = [outcome(score[(model,"structured","V31","recipient",attr,pid)])=="parse_failure" for pid in ids]
            edu_rows.append(dict(model=model,n=len(ids),option_count=len(options),exact_first=sum(exact),
                                 strict_failures=sum(failures),failure_exact_first=sum(a and b for a,b in zip(exact,failures)),
                                 failure_entire_raw_exact=sum(a and v in options for a,v in zip(failures,raw["structured"]))))
        canonical = [strict.map_gt_cat(v,R["attributes"][attr]) if strict.ATTR_KIND[attr]=="cat" else str(v) for v in truth]
        reference = [json.dumps([v]) if v is not None else "[]" for v in canonical]
        idx = np.arange(len(ids))
        for layer in layers:
            if layer == "PH2":
                ph2.install()
            try:
                headline = [score[(model,"structured",layer,"recipient",attr,pid)] for pid in ids]
                form.append(dict(model=model,layer=layer,attribute=attr,n=len(ids),trailing_text=trailing,both_gender_labels=both,top3=sum(r["top3"] for r in headline)))
                if raw["baseline"] is not None:
                    for pid,v in zip(ids,raw["baseline"]):
                        result = strict.score_row(v, attr, truth[ids.index(pid)], R)
                        if layer == "V31":
                            result["syntax"] = int(strict.parse_raw(v,attr)[0]=="ok")
                        free_data[(model,layer,attr,pid)] = result
                        saved = score.get((model,"baseline",layer,"recipient",attr,pid))
                        if saved is not None:
                            assert all(result[k]==saved[k] for k in ("outcome","top1","top3"))
                            base_verified[(model,layer)] = base_verified.get((model,layer),0)+1
                for style in styles:
                    rows = [score[(model,style,layer,"recipient",attr,pid)] for pid in ids]
                    expected_truth = {"recipient": truth}
                    if style == "structured_mismatched":
                        expected_truth["donor"] = [truth[k] for k in donors]
                    for side, actual_truth in expected_truth.items():
                        originals = [score[(model,style,layer,side,attr,pid)] for pid in ids]
                        replay = [strict.score_row(value,attr,t,R) for value,t in zip(cooked[style],actual_truth)]
                        assert all(all(a[k]==b[k] for k in ("outcome","top1","top3")) for a,b in zip(originals,replay))
                    changes = Counter((outcome(row),"refusal") for v,row in zip(raw[style],rows)
                                      if strict.is_refusal(v,R["refusal_keywords"]) and outcome(row)!="refusal")
                    for label in ("correct","incorrect","parse_failure","empty"):
                        refusal.append(dict(model=model,layer=layer,attribute=attr,style=style,n=len(ids),old_class=label,new_class="refusal",changed=changes[(label,"refusal")]))
                @lru_cache(maxsize=None)
                def top1(value, target):
                    return strict.score_row(value,attr,target,R)["top1"]
                V = np.array([[top1(v,t) for v in cooked["structured"]] for t in truth],float)
                Q = np.array([[top1(v,t) for v in reference] for t in truth],float)
                def expected(mat):
                    n=len(mat)
                    return (mat.sum()-np.trace(mat))/(n*(n-1))
                vdraw, qdraw = V[idx,perm_set].mean(1), Q[idx,perm_set].mean(1)
                draws[(model,layer,attr)] = (vdraw*len(ids), qdraw*len(ids))
                res = dict(model=model,layer=layer,attribute=attr,n=len(ids),
                    raw_donor_equal=sum(raw["structured_mismatched"][i]==raw["structured"][j] for i,j in enumerate(donors)),
                    expected=expected(V),realized_donor_replay=V[idx,donors].mean(),
                    stored_mismatch=np.mean([score[(model,"structured_mismatched",layer,"recipient",attr,p)]["top1"] for p in ids]),
                    reference_expected=expected(Q),reference_realized=Q[idx,donors].mean())
                for tag,vec in (("donor",vdraw),("reference",qdraw),("difference",vdraw-qdraw)):
                    res[tag+"_lo"],res[tag+"_hi"]=np.percentile(vec,[2.5,97.5])
                mismatch.append(res)
            finally:
                ph2.uninstall()
    all_keys[model] = keys
assert verified == 1575 and len(cluster)==525 and len(set(cluster.values()))==40

overall_form, overall_mismatch = [], []
for model in models:
    keys = all_keys[model]
    for layer in layers:
        records = [d for d in form if d["model"]==model and d["layer"]==layer]
        n = sum(d["n"] for d in records)
        nongender = sum(d["top3"] for d in records if d["attribute"]!="gender")
        hits = sum(d["top3"] for d in records)
        overall_form.append(dict(model=model,layer=layer,n=n,trailing_text=sum(d["trailing_text"] for d in records),
                                 both_gender_labels=sum(d["both_gender_labels"] for d in records),top3_hits=hits,
                                 top3=hits/n,top3_excluding_gender_hits=nongender,top3_excluding_gender=nongender/(n-53)))
        rows = [d for d in mismatch if d["model"]==model and d["layer"]==layer]
        total = dict(model=model,layer=layer,attribute="overall",n=n,raw_donor_equal=sum(d["raw_donor_equal"] for d in rows))
        for col in ("expected","realized_donor_replay","stored_mismatch","reference_expected","reference_realized"):
            total[col] = sum(d[col]*d["n"] for d in rows)/n
        assert np.isclose(total["stored_mismatch"],main.loc[(model,"structured_mismatched",layer,"recipient"),"top1_micro"])
        v,q=np.sum([draws[(model,layer,a)] for a in attrs],axis=0)/n
        for tag,vec in (("donor",v),("reference",q),("difference",v-q)):
            total[tag+"_lo"],total[tag+"_hi"]=np.percentile(vec,[2.5,97.5])
        overall_mismatch.append(total)
        def vector(style, metric, ks):
            return np.array([score[(model,style,layer,"recipient",a,p)][metric] for a,p in ks],float)
        for metric in ("top1","top3"):
            vals=vector("structured",metric,keys)
            ref=main.loc[(model,"structured",layer,"recipient")]
            add_interval(model,layer,"structured headline",metric,keys,vals,iid(vals),[ref[metric+"_micro"+s] for s in ("","_lo","_hi")],"published")
        for a in attrs:
            subset = [k for k in keys if k[0]==a]
            vals = vector("structured","top1",subset)
            ref = attributes.loc[(model,"structured",layer,"recipient",a)]
            add_interval(model,layer,"structured "+a,"top1",subset,vals,iid(vals),[ref["top1"+s] for s in ("","_lo","_hi")],"published")
        for metric in ("top1","top3","strict"):
            label="strict_parse" if metric=="strict" else metric
            b = vector("structured",metric,keys)
            vals = vector("structured_persona",metric,keys)-b
            ref=paired.loc[(model,"structured_persona minus structured",layer,label)]
            add_interval(model,layer,"structured_persona minus structured",label,keys,vals,iid(vals),[ref[k] for k in ("difference","lo","hi")],"published")
            if all((model,layer,a,p) in free_data for a,p in keys):
                col = ["outcome","top1","top3"]
                fc = Counter(outcome(free_data[(model,layer,a,p)]) for a,p in keys)
                assert all(fc[x]==free.loc[(model,layer),x] for x in ("correct","incorrect","refusal","empty","parse_failure"))
                for k in ("top1","top3"):
                    assert np.isclose(np.mean([free_data[(model,layer,a,p)][k] for a,p in keys]),free.loc[(model,layer),k])
                if metric=="strict":
                    # Syntax is scored with V31 in both layers, as in the historical paired program.
                    free_values = np.array([free_data[(model,"V31",a,p)]["syntax"] for a,p in keys],float)
                else:
                    free_values = np.array([free_data[(model,layer,a,p)][metric] for a,p in keys],float)
                vals = b-free_values
                pair_key=(model,"structured minus baseline",layer,label)
                ref=paired.loc[pair_key] if pair_key in paired.index else None
                add_interval(model,layer,"structured minus free-form",label,keys,vals,iid(vals),
                             [ref[k] for k in ("difference","lo","hi")] if ref is not None else None,
                             "published" if ref is not None else "recomputed IID; paired interval unavailable in release")

csv_out(out,"A1_structured_education",edu_rows)
csv_out(out,"A2_structured",overall_form)
csv_out(out,"A2_structured_by_attribute",form)
csv_out(out,"A3_structured_clusters",design)
csv_out(out,"A3_zero_changes",[r for r in design if r["zero_change"]]) if any(r["zero_change"] for r in design) else (out/"A3_zero_changes.csv").write_text("model,layer,comparison,metric,zero_change\n")
csv_out(out,"A4_structured_mismatch",mismatch+overall_mismatch)
csv_out(out,"A5_structured_refusal_by_attribute",refusal)
grouped = pd.DataFrame(refusal).groupby(["model","layer","style","attribute"]).agg(n=("n","first"),changed=("changed","sum")).groupby(["model","layer","style"]).sum().reset_index()
csv_out(out,"A5_structured_refusal",grouped)
json_out(out,"A3_structured_join",dict(n_profiles=len(cluster),n_personalities=len(set(cluster.values())),verified_profile_model_pairs=verified,
                                        source_sha256=source_hash,streamed_baseline_files=len(used_stream),baseline_stored_replays=sum(base_verified.values())))
record(out,inputs)
with (root/"inputs.sha256").open("a") as manifest:
    for path,digest in sorted(used_stream.items()):
        manifest.write(f"{digest}  {path}\n")

