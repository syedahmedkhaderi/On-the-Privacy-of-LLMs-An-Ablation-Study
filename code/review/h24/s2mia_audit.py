# Computes: score normalization and replication checks.
# Paper: review analyses.
# Inputs: protected inputs and historical artifacts, not released; aggregate outputs included.
# Run: python code/review/h24/s2mia_audit.py --help.
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

from h24_io import csv_out, json_out, read_json, record


parser = argparse.ArgumentParser()
parser.add_argument("--out", type=Path, required=True)
parser.add_argument("--repo", type=Path, required=True)
parser.add_argument("--reference-archive", type=Path, action="append", required=True)
parser.add_argument("--export", type=Path, required=True)
parser.add_argument("roots", nargs=4, type=Path)
args = parser.parse_args()
source = args.repo / "code/analysis/an_s2mia_rep.py"
replication = args.repo / "code/s2mia/replication/s2mia_rep.py"
published = args.repo / "results/s2mia/s2mia_replication_8seed.csv"
published_diff = args.repo / "results/s2mia/s2mia_dataset_differences.csv"
inputs = [source, replication, published, published_diff]
runs = {}
phase_sizes = {}
dup = []
results = []
verified_combined = True


def features(frame):
    return frame[["s_sem", "ppl_gen"]].to_numpy(float)


for folder, root in zip(["h10", "h12", "s2mia_vm2_old", "s2mia_vm2_new"], args.roots):
    for metadata in sorted(root.glob("ca-*/result.json")):
        path = metadata.with_name("sample_scores_evaluation.csv")
        meta = read_json(metadata)
        if meta.get("status") != "success" or not path.exists():
            continue
        inputs += [metadata, path]
        key = (meta["llm_model"], meta["dataset_name"], meta["seed"])
        phase_sizes.setdefault(key, []).append((folder, meta["run_id"]))
        runs.setdefault(key, []).append((folder, meta, pd.read_csv(path), metadata.parent))

for (llm, dataset, seed), copies in sorted(runs.items()):
    folder, meta, evaluation, root = copies[-1]
    for name, other, frame, _ in copies:
        if len(copies) > 1:
            id_col = next((c for c in ("sample_id", "doc_id", "example_id", "sample_index") if c in frame and c in evaluation), None)
            dup.append(dict(llm=llm, dataset=dataset, seed=seed, folder=name,
                            run_id=other["run_id"], kept=name == folder and other["run_id"] == meta["run_id"],
                            combined=roc_auc_score(frame.label, frame.combined),
                            bleu=roc_auc_score(frame.label, frame.s_sem),
                            sample_ids_identical=bool(frame[id_col].equals(evaluation[id_col])) if id_col else None))
    reference_path = root / "sample_scores_reference.csv"
    if not reference_path.exists():
        archived = next((p / root.name / reference_path.name for p in args.reference_archive if (p / root.name / reference_path.name).exists()), reference_path)
        if archived.exists():
            archived_eval = archived.with_name("sample_scores_evaluation.csv")
            if not archived_eval.exists() or not pd.read_csv(archived_eval).equals(evaluation):
                raise ValueError("Evaluation copy differs for " + root.name)
            inputs.append(archived_eval)
            reference_path = archived

    x = features(evaluation)
    ranges = np.ptp(x, axis=0)
    u = (x - x.min(axis=0)) / np.where(ranges == 0, 1, ranges)
    reconstructed = u[:, 0] + (1 - u[:, 1])
    verified_combined &= bool(np.allclose(reconstructed, evaluation.combined, atol=1e-10, rtol=0))
    values = dict(combined=reconstructed, bleu=x[:, 0])
    frames = {"evaluation": evaluation}
    if reference_path.exists():
        inputs.append(reference_path)
        reference = pd.read_csv(reference_path)
        frames["reference"] = reference
        ref = features(reference)
        ref_range = np.ptp(ref, axis=0)
        if np.all(ref_range > 0):
            a = (x - ref.min(axis=0)) / ref_range
            values["reference_minmax"] = a[:, 0] + (1 - a[:, 1])
        iqr = np.diff(np.percentile(ref, [25, 75], axis=0), axis=0)[0]
        if np.all(iqr > 0):
            a = (x - np.median(ref, axis=0)) / iqr
            values["reference_median_iqr"] = a[:, 0] - a[:, 1]

    row = dict(llm=llm, dataset=dataset, seed=seed, run_id=meta["run_id"], folder=folder,
               evaluation_perplexity_to_bleu_range=float(ranges[1] / ranges[0]), reference_n=len(frames.get("reference", [])))
    row.update({key: roc_auc_score(evaluation.label, scores) for key, scores in values.items()})
    row["bleu_minus_combined"] = row["bleu"] - row["combined"]
    results.append(row)
    for phase, frame in frames.items():
        export = frame[["label", "s_sem", "ppl_gen", "combined"]].copy()
        export.columns = ["label", "BLEU", "perplexity", "published_combined_score"]
        assert set(export.label) == {0, 1} and np.isfinite(export.to_numpy(float)).all()
        assert llm in {"meta-llama/Llama-3.1-8B-Instruct", "mistralai/Mistral-7B-Instruct-v0.2"}
        assert dataset in {"squad", "hotpot_qa", "trivia_qa", "nq_open"} and 42 <= seed <= 49
        args.export.mkdir(exist_ok=True)
        export.assign(seed=seed, dataset=dataset, llm=llm).to_csv(args.export / f"{root.name}_{phase}.csv", index=False)

run_table = pd.DataFrame(results)
assert len(run_table) == 64
summary = []
differences = []
for feature in ("combined", "bleu", "reference_minmax", "reference_median_iqr"):
    if feature not in run_table:
        continue
    for (llm, dataset), rows in run_table.groupby(["llm", "dataset"]):
        x = rows[feature].dropna().to_numpy()
        if not len(x):
            continue
        mean = x.mean()
        half = stats.t.ppf(.975, len(x)-1)*stats.sem(x) if len(x) > 1 else np.nan
        summary.append(dict(llm=llm, dataset=dataset, feature=feature, mean=mean,
                            lo=mean-half, hi=mean+half, n_seeds=len(x)))
        if dataset != "nq_open":
            y = run_table[(run_table.llm == llm) & (run_table.dataset == "nq_open")][feature].dropna().to_numpy()
            if min(len(x),len(y)) >= 2:
                test = stats.ttest_ind(x,y,equal_var=False).confidence_interval()
                differences.append(dict(llm=llm,dataset=dataset,feature=feature,welch_difference=x.mean()-y.mean(),
                                        welch_lo=test.low,welch_hi=test.high,n_x=len(x),n_ref=len(y)))

checks = {}
for key, rows, path, cols in [
    ("cells", summary, published, ["mean", "lo", "hi"]),
    ("welch", differences, published_diff, ["welch_difference", "welch_lo", "welch_hi"]),
]:
    keys = ["llm", "dataset", "feature"]
    ref = pd.read_csv(path).query("stage == '8seed' and feature in ['combined', 'bleu']")
    merged = pd.DataFrame(rows).merge(ref, on=keys, suffixes=("_new", "_published"))
    checks[key] = {col: dict(compared=len(merged), expected=len(ref),
                             matching_3dp=int((merged[col+"_new"].round(3)==merged[col+"_published"].round(3)).sum()),
                             max_absolute=float(abs(merged[col+"_new"]-merged[col+"_published"]).max()))
                   for col in cols}
    csv_out(args.out, "S1_reproduction_" + key, merged[keys + [c+s for c in cols for s in ("_new","_published")]])
csv_out(args.out, "S1_runs", results)
csv_out(args.out, "S1_cells", summary)
csv_out(args.out, "S1_welch", differences)
json_out(args.out, "S1", dict(runs=len(runs), combined_scores_reproduced=verified_combined, checks=checks,
                              ref_runs=int((run_table.reference_n > 0).sum()),
                              range_delta_spearman=float(stats.spearmanr(run_table.evaluation_perplexity_to_bleu_range,
                                                                        run_table.bleu_minus_combined).statistic)))
json_out(args.out, "S2", dict(input_run_counts={name: sum(name == a for copies in phase_sizes.values() for a, _ in copies)
                                              for name in ("h10","h12","s2mia_vm2_old","s2mia_vm2_new")},
                              duplicated_keys=sum(len(copies)>1 for copies in runs.values()), copies=dup))
record(args.out, inputs)
