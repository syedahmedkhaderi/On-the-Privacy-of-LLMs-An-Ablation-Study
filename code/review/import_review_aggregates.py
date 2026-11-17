"""Copy a stored review aggregate after verifying its non-record-level schema.

Usage: python code/review/import_review_aggregates.py KIND INPUT OUTPUT
The named inputs are prior aggregate review exports, not protected records.
"""
import argparse
import csv
from pathlib import Path
import shutil

SCHEMAS={
 'mia_m4':('size','variant','score','n_members','n_nonmembers','auc','lo','hi','published_auc','published_ci95','original_auc','original_ci95'),
 'mia_m6':('size','score','delta','lo','hi','published_point','published_lo','published_hi','original_point','original_ci95'),
 'mbmia_b1':('dataset','mode','seed','n_member','n_nonmember','auc','published_auc','matches_3dp','num_masks','mask_fraction','mean_masks','min_masks','max_masks','words_available','mean_words','member_answer_coverage','nonmember_answer_coverage','member_retrieval_recall','member_context_retrieval_recall'),
 'aia_taxonomy':('rater','layer','require_field','n','education_n','education_unmapped','original_agreement','original_kappa','agreement','kappa'),
 's2mia_cells':('llm','dataset','feature','mean','lo','hi','n_seeds'),
}
p=argparse.ArgumentParser();p.add_argument('kind',choices=SCHEMAS);p.add_argument('source',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
with a.source.open(newline='') as f:
 reader=csv.DictReader(f)
 if tuple(reader.fieldnames or ())!=SCHEMAS[a.kind]:raise ValueError('unexpected aggregate schema')
 count=sum(1 for _ in reader)
 if not count:raise ValueError('empty aggregate')
shutil.copyfile(a.source,a.output)
