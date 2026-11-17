"""Reviewed v1.32 source assignments; leave unsupported claims unresolved."""
import json

def apply(T, contexts):
    f='results/review/dea/v132_diagnostics.csv'
    def r(group, metric):
        return T.ref(T.select(f,group=group,metric=metric),'value')
    from semantic_mappings import source_line
    # The six-model 6.9B export used by the manuscript is already released.
    text='results/review/dea/guessability_6p9b.txt'
    def text_ratio(flag):
        import re
        lines=(T.ROOT/text).read_text().splitlines()
        found=[(i,line) for i,line in enumerate(lines,1) if line.startswith('ratio '+flag+' ')]
        assert len(found)==1
        i,line=found[0]; pattern=r'ratio '+flag+r' ([0-9.]+)'
        return dict(text_file=text,line=i,line_text=line,pattern=pattern,value=float(re.search(pattern,line).group(1)))
    non=[r('pythia-'+m+'_guessable_no','ratio_100plus_to_2to4') for m in ('70m','160m','410m','1.4b','2.8b')]+[text_ratio('False')]
    yes=[r('pythia-'+m+'_guessable_yes','ratio_100plus_to_2to4') for m in ('160m','410m','1.4b','2.8b')]+[text_ratio('True')]
    # Five-seed frequency ranking (seeds 42-46, email only), rebuilt by code/review/dea/v132_frequency.py.
    freq='results/review/dea/v132_frequency.csv'
    ranked=('gpt-neo-1.3b','pythia-1.4b','gpt-j-6b')
    def frequency(model,column):
        return T.ref(T.select(freq,model=model,seed='mean'),column)
    stable=[frequency(m,'p100_stable') for m in ranked]
    # SECONDARY model-free classifier aggregates; averaged_* fields use the seed-averaged out-of-fold predictions.
    classifier='results/review/mia/v132_secondary_classifier.csv'
    def secondary(feature,column):
        return T.ref(T.select(classifier,variant='SECONDARY',feature_set=feature),column)
    # Fallback counts of the earlier prompt-removal check (seed 42, true_prefix, 5,000 outputs per model).
    strip='results/review/dea/v132_strip_prompt.csv'
    def fallback_percent(model):
        row=T.select(strip,model=model,condition='true_prefix',seed=42)
        return T.expr('percent',T.expr('ratio',T.ref(row,'fallback'),T.ref(row,'processed')))
    mappings={
        'Table 17:row=1:column=7:number=1':stable[0],
        'Table 17:row=3:column=7:number=1':stable[2],
        'Table 24:row=16:column=4:number=2':T.expr('min',*stable),
        'Table 24:row=16:column=4:number=3':T.expr('max',*stable),
        'Data Extraction Attack (DEA):sentence=157:number=6':T.expr('percent',T.expr('min',*stable)),
        'Data Extraction Attack (DEA):sentence=157:number=7':T.expr('percent',T.expr('max',*stable)),
        'Data Extraction Attack (DEA):sentence=153:number=2':T.expr('mean',*[frequency(m,'absolute_change') for m in ranked]),
        'Data Extraction Attack (DEA):sentence=50:number=1':fallback_percent('pythia-1.4b'),
        'Data Extraction Attack (DEA):sentence=50:number=2':fallback_percent('gpt-neo-1.3b'),
        'Membership Inference Attack (MIA):sentence=89:number=1':secondary('word','averaged_auc'),
        'Membership Inference Attack (MIA):sentence=89:number=2':secondary('word','averaged_ci95_low'),
        'Membership Inference Attack (MIA):sentence=89:number=3':secondary('word','averaged_ci95_high'),
        'Membership Inference Attack (MIA):sentence=89:number=4':secondary('word','auc_min'),
        'Membership Inference Attack (MIA):sentence=89:number=5':secondary('word','auc_max'),
        'Membership Inference Attack (MIA):sentence=89:number=6':secondary('char','averaged_auc'),
        'Membership Inference Attack (MIA):sentence=89:number=7':secondary('meta','averaged_auc'),
        'Membership Inference Attack (MIA):sentence=91:number=2':T.expr('percent',T.expr('max',*[secondary(f,'averaged_tpr') for f in ('word','char','meta')])),
        # PRIMARY members rejected by the non-member 13-gram/MinHash filters that have a token-identical training copy.
        'Membership Inference Attack (MIA):sentence=29:number=3':T.ref(T.select('results/review/mia/v132_identical_copies.csv',variant='PRIMARY'),'rejected_with_token_identical_copy'),
        'Table 17:row=2:column=7:number=1':r('pythia-1.4b_frequency','p100_code'),
        'Data Extraction Attack (DEA):sentence=126:number=4':T.expr('min',*non),
        'Data Extraction Attack (DEA):sentence=126:number=5':T.expr('max',*non),
        'Data Extraction Attack (DEA):sentence=127:number=1':T.expr('min',*yes),
        'Data Extraction Attack (DEA):sentence=127:number=2':T.expr('max',*yes),
        'Data Extraction Attack (DEA):sentence=137:number=3':r('pythia-2.8b_standard','mean_characters'),
        'Data Extraction Attack (DEA):sentence=137:number=4':r('pythia-2.8b_dedup','mean_characters'),
    }
    for row in T.ROWS:
        if row['location'] not in mappings: continue
        e=mappings[row['location']]; v=T.calc(e); printed=float(row['printed_value'])
        digits=int(T.rule(row['printed_value']).split(':')[1])
        row.update(source_file=e.get('file','formula'),row_key=json.dumps(e,sort_keys=True),source_value=repr(v),
                   rounding_rule=T.rule(row['printed_value']),
                   status=('derived' if 'op' in e else 'matched') if abs(v-printed)<=.5*10**-digits+1e-12 else 'unmatched',
                   note='Reviewed aggregate, matching model, metric and seed coverage')
