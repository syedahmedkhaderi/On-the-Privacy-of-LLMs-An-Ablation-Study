# Numeric verification

check_paper_numbers.py checks MANUSCRIPT_TRACE.csv by default. It re-reads result rows, JSON metadata, protocol source lines and literal configuration assignments, evaluates formulas, and applies the declared rounding or bound rule. Unmatched claims cause failure. --assets-only reads ASSET_TRACE.csv.gz and checks every retained numeric rendered-table cell.

The trace is pinned to the manuscript hash in manuscript_sources.json and is regenerated for the submitted version. The manuscript and bibliography hashes and reference keys are recorded there. The manuscript and bibliography stay outside the repository. trace_manuscript.py accepts their external paths; semantic_mappings.py assigns the model, condition, metric and statistic for each numerical claim. Reviewed source expressions are preserved only when scope, normalized semantic context, numeric position and printed value agree; wording changes were reviewed separately. Sentence numbers alone never justify reuse. Table and figure numbers come from the supplied TEX; Tables 3 and 4 are the factor matrix and notation respectively.

Statuses distinguish direct results, formulas, protocol constants, cited external values, and unmatched claims. All protocol evidence identifies its source line, JSON pointer or configuration assignment. protocol_fragments.json preserves selected nonsensitive lines from frozen preparation scripts and the source hashes; it also identifies three author-defined illustrative constants. provenance_counts.json contains only whitelisted aggregate counts and metadata from the execution machines. No raw text, identifier records, outputs, keys or rating sheets are included.

nearest:N means ordinary rounding to N decimal places, allowing either exact-halfway convention. bound:upper and bound:lower check stated inequalities. about:N allows one displayed unit for explicitly approximate claims. These rules are declared per claim. Nearest-number substitutions never count as evidence.

For v1.31 and v1.32, Tables 7, 10 and 11 use personality-level intervals from results/review/aia/h24_A3.csv and results/review/aia/h25_A3_structured_clusters.csv. Example-level sensitivity intervals retain their original sources. AIA human-validation claims trace to the released agreement CSV, disagreement examples and aggregate provenance metadata. There is no pending exception.

artifact_map.json supplies one row per paper table and figure. coverage.json gives actual extraction and class counts. final_manuscript_verified is true only when all extracted claims and the confirmed manuscript identity pass.

The tracer also covers the selected spelled-out counts in the new human-validation and model-free baseline statements. It excludes nested author-comment macros and does not treat model identifiers as measurements. The aggregate birth-year reason check reports counts only; raw AIA answers remain withheld.

To regenerate a trace for a supplied manuscript and bibliography, from the repository root run:

```sh
python paper_numbers/trace_manuscript.py /path/to/manuscript.tex --bibliography /path/to/references.bib
python paper_numbers/check_paper_numbers.py
```

The tracer updates the trace artifacts and uses existing semantic mappings and reviewed anchors. Review unresolved or changed claims and verify the manuscript hash in `manuscript_sources.json`; do not treat an unresolved trace as verified. Use `--confirmed-v132` for the specified v1.32 manuscript; `--confirmed-v131` remains available for v1.31; for a previously confirmed version, `--confirmed-v119` or `--confirmed-v116` validates that specific historical hash and uses the corresponding mappings. Use `python paper_numbers/trace_manuscript.py --help` for available options. The manuscript and bibliography remain outside the repository.

The v1.32 trace is incomplete: 18 claims lack sufficient semantically matched source evidence. See coverage.json and MANUSCRIPT_TRACE.csv; do not treat the trace as verified.

Historical v1.19 anchors use hashes of normalized claim contexts; `v131_reviewed_reanchors.csv` records separately reviewed wording changes. Caption anchors match an individual normalized caption sentence. Aggregate source captures bind a result line or CSV field and fail if the underlying source changes. Author biographies are excluded from the numeric study trace.
