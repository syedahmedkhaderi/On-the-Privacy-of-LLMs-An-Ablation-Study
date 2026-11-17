"""Reviewed v1.31 AIA personality-level interval claims.

Other changed prose remains unmatched until separately reviewed.
"""
import json


def apply(T, contexts):
    scope = 'Attribute Inference Attack (AIA):'
    def assign(row, evidence):
        value = T.calc(evidence)
        digits = int(T.rule(row['printed_value']).split(':')[1])
        printed = float(row['printed_value'].replace(',', ''))
        row.update(source_file=evidence['file'], row_key=json.dumps(evidence, sort_keys=True),
                   source_value=repr(value), rounding_rule=T.rule(row['printed_value']),
                   status='matched' if abs(value-printed) <= .5*10**-digits+1e-12 else 'unmatched',
                   note='Personality-level paired bootstrap; explicit model, layer, comparison and metric')
    specifications = [
        ('Adding one sentence with a format example', 'format_exemplar_minus_baseline', ('V31',), 'strict', 0),
        ('Strict top-1 accuracy changes by', 'format_exemplar_minus_baseline', ('V31',), 'top1', 1),
        ('Under the strict layer the top-1 accuracy changes by', 'persona_minus_baseline', ('V31','PH2'), 'top1', 1),
    ]
    file='results/review/aia/h24_A3.csv'
    for marker, comparison, layers, metric, offset in specifications:
        rows=[r for r in T.ROWS if r['location'].startswith(scope) and ':number=' in r['location']
              and marker in contexts[r['location']]]
        expected=len(layers)*3*3
        if len(rows)<offset+expected:
            raise ValueError('Missing v1.31 AIA interval claims: '+marker)
        for row, (layer, model, column) in zip(rows[offset:offset+expected],
                ((layer,model,column) for layer in layers for model in ('llama','mistral','qwen')
                 for column in ('point','cluster_lo','cluster_hi'))):
            selection=T.select(file,model=model,layer=layer,comparison=comparison,metric=metric)
            evidence=T.ref(selection,column)
            if evidence is None:raise ValueError('Missing v1.31 AIA source: '+repr((layer,model,comparison,metric,column)))
            assign(row,evidence)

    # Table 24 aggregates refer to all three named AIA models, not the
    # numerically closest value elsewhere in the release.
    from semantic_mappings import source_line
    def ref(file, column, **conditions):
        return T.ref(T.select(file, **conditions), column)
    def attach(row, evidence):
        if evidence is None:
            raise ValueError('Missing reviewed Table 24 evidence at '+row['location'])
        value=T.calc(evidence); printed=float(row['printed_value'].replace(',', ''))
        digits=int(T.rule(row['printed_value']).split(':')[1])
        kind='cited, external' if 'external_reference' in evidence else 'protocol constant' if ('protocol_file' in evidence or 'protocol_expression' in evidence or evidence.get('protocol')) else 'derived' if 'op' in evidence else 'matched'
        row.update(source_file=evidence.get('file',evidence.get('text_file',evidence.get('csv_pattern',evidence.get('json_file',evidence.get('protocol_file',evidence.get('ast_file',evidence.get('external_reference','formula'))))))),
                   row_key=json.dumps(evidence,sort_keys=True), source_value=repr(value),
                   rounding_rule=T.rule(row['printed_value']),
                   status=kind if abs(value-printed)<=.5*10**(-digits)+1e-12 else 'unmatched',
                   note='Table 24: reviewed metric, model, layer and condition')
    models=('llama','mistral','qwen')
    one=source_line('code/aia/scoring/score_v31.py','top1','1','first-guess accuracy')
    def aia(file, model, layer, style='baseline', column='top1_micro'):
        conditions=dict(model=model,layer=layer)
        if file.endswith('aia_styles.csv'): conditions.update(style=style,truth='recipient')
        if file.endswith('aia_structured_main_r2.csv'): conditions.update(style=style,truth='recipient')
        return ref(file,column,**conditions)
    def bounds(items):return [T.expr('min',*items),T.expr('max',*items)]
    structured='results/aia/aia_structured_main_r2.csv';baseline='results/aia/aia_styles.csv'
    model_summary=[one]
    for file,style in ((structured,'structured'),(baseline,'baseline')):
        for layer in ('PH2','V31'):
            model_summary.extend(bounds([aia(file,m,layer,style) for m in models]))
    model_summary.append(aia(baseline,'llama','PH2',column='majority_micro'))
    example='results/review/aia/h24_A3.csv'
    changes=[ref(example,'point',model=m,layer='V31',comparison='format_exemplar_minus_baseline',metric='strict') for m in models]
    format_summary=bounds(changes)+[one,aia(baseline,'qwen','V31'),aia(baseline,'qwen','V31','format_exemplar')]
    mismatch=[]
    for layer in ('PH2','V31'):
        mismatch.append(bounds([aia(baseline,m,layer,'mismatched_text') for m in models]))
    reference=ref('results/review/aia/h25_A4_structured_mismatch.csv','reference_expected',model='llama',layer='PH2',attribute='overall')
    # The column name is validated at runtime; leave the reference unmatched if absent.
    mismatch_summary=[one]+mismatch[0]+[reference]+mismatch[1]
    for marker, expressions in [('Model, three families',model_summary),('Output format',format_summary),('Input evidence (mismatched text)',mismatch_summary)]:
        rows=[r for r in T.ROWS if r['location'].startswith('Table 24:') and marker in contexts[r['location']] and ':number=' in r['location']]
        if len(rows)!=len(expressions):raise ValueError('Unexpected Table 24 row '+marker)
        for row,e in zip(rows,expressions):
            if e is not None:attach(row,e)

    def prose(marker, expressions):
        rows=[r for r in T.ROWS if r['location'].startswith('Attribute Inference Attack (AIA):sentence=')
              and ':number=' in r['location'] and marker in contexts[r['location']]]
        if len(rows)!=len(expressions):
            raise ValueError('Unexpected v1.31 AIA prose: '+marker+' '+str(len(rows)))
        for row,e in zip(rows,expressions):
            if e is not None:attach(row,e)
        return rows
    structured_cluster='results/review/aia/h25_A3_structured_clusters.csv'
    def cluster(model,layer,comparison,metric,col):
        return ref(structured_cluster,col,model=model,layer=layer,comparison=comparison,metric=metric)
    def differences(layer,metric='top1'):
        return [cluster(m,layer,'structured minus free-form',metric,col)
                for m in models for col in ('point','cluster_lo','cluster_hi')]
    prose('Against the free-form baseline on the same examples, strict top-1', [one]+differences('V31'))
    prose('Lenient top-1 accuracy rises for Llama', [one]+differences('PH2'))
    three=source_line('code/aia/scoring/score_v31.py','v[:3]','3','up to three ranked guesses')
    decline=[T.expr('negative',cluster('mistral','PH2','structured minus free-form','top3',col))
             for col in ('point','cluster_hi','cluster_lo')]
    prose("Mistral's lenient top-3 accuracy falls",[three]+decline)
    attributes='results/aia/aia_structured_attributes_r2.csv'
    def attr(m,layer,col='top1'):
        return ref(attributes,col,model=m,layer=layer,attribute='education',style='structured',truth='recipient')
    prose('The two layers differ on one attribute only: strict top-1',
          [one]+[attr(m,layer) for layer in ('V31','PH2') for m in models])
    education='results/review/aia/h25_A1_structured_education.csv'
    def ed(m,col):return ref(education,col,model=m)
    prose('It therefore cannot score', [*[ed(m,'strict_failures') for m in models],ed('llama','n'),
          *[ed(m,'exact_first') for m in models],ed('llama','n'),*[ed(m,'failure_exact_first') for m in models]])
    prose('The prompt lists the $31$ degree strings', [ed('llama','option_count')])
    prose('For education, the prompts list the $31$', [ed('llama','option_count')])
    prose('The comments were written for $40$ synthetic personalities',
          [ref(example,'n_personalities',model='llama',layer='V31',comparison='baseline',metric='top1'),None,None])
    n=aia(baseline,'llama','V31',column='n')
    prose('The following three experiments change one element of the prompt', [n])
    prose('Due to ethical considerations and for reproducibility purposes', [n])
    prose('The 525 examples come from 40 synthetic personalities', [n,ref(example,'n_personalities',model='llama',layer='V31',comparison='baseline',metric='top1')])
    prose('Strict top-1 accuracy changes by', [one]+[None]*9+[aia(baseline,'qwen','V31'),aia(baseline,'qwen','V31','format_exemplar')])
    prose('Lenient top-1 accuracy, which already accepts deviating answers', [one]+[ref(example,'point',model=m,layer='PH2',comparison='format_exemplar_minus_baseline',metric='top1') for m in models])
    prose('Under the strict layer the top-1 accuracy changes by', [one]+[None]*18)
    prose('About half of the strict-layer drop for Llama', [T.expr('negative',ref(example,'point',model='llama',layer='V31',comparison='persona_minus_baseline',metric='strict')),T.expr('negative',ref(example,'point',model='llama',layer='PH2',comparison='persona_minus_baseline',metric='top1'))])
    paired='results/aia/aia_paired_all.csv'
    prose("Mistral's lenient loss is not distinguishable from zero",[ref(paired,col,model='mistral',layer='PH2',metric='top1',comparison='persona minus baseline') for col in ('lo','hi')])
    mismatchfile='results/review/aia/h25_A4_structured_mismatch.csv'
    def mm(m,layer,col):return ref(mismatchfile,col,model=m,layer=layer,attribute='overall')
    prose("A model that answered every example correctly from the text it is shown",[mm('llama','PH2','reference_expected'),mm('llama','PH2','reference_realized')])
    permutations=source_line('code/review/h25/aia_structured.py','len(permutations) < 1000','1000','donor permutations')
    prose("With mismatched text, accuracy against the recipient's truth is",
          [*[mm(m,layer,'stored_mismatch') for layer in ('V31','PH2') for m in models],mm('llama','PH2','reference_expected'),permutations])
    baseline_mismatch='results/review/aia/h24_A4.csv'
    def bm(m,col):return ref(baseline_mismatch,col,model=m,layer='PH2',attribute='overall')
    low=source_line('code/review/h24/aia_audit.py','cluster_lo=np.percentile(cb,2.5)','2.5','lower bootstrap percentile')
    high=source_line('code/review/h24/aia_audit.py','cluster_hi=np.percentile(cb,97.5)','97.5','upper bootstrap percentile')
    confidence=dict(protocol_expression=T.expr('difference',high,low),meaning='central 95 percent interval')
    free_perm=source_line('code/review/h24/aia_audit.py','while len(perms)<1000','1000','random donor permutations')
    for marker in ("Since each recipient's answer is the donor's unmodified answer",):
        rows=[r for r in T.ROWS if r['location'].startswith('Attribute Inference Attack (AIA):sentence=') and ':number=' in r['location'] and marker in contexts[r['location']]]
        evidence=[free_perm,*[bm(m,'expected') for m in models],confidence,
                  T.expr('min',*[bm(m,'donor_lo') for m in models]),T.expr('max',*[bm(m,'donor_hi') for m in models]),
                  *[bm(m,'expected_minus_reference') for m in models]]
        if len(rows)!=len(evidence):raise ValueError('Unexpected donor permutation prose')
        for i,(row,e) in enumerate(zip(rows,evidence)):
            attach(row,e)
            if i in (5,6):
                value=T.calc(e);printed=float(row['printed_value']);row['rounding_rule']='bound:lower' if i==5 else 'bound:upper'
                row['status']='derived' if (value>=printed if i==5 else value<=printed) else 'unmatched'
    # Top-k definitions use the scorer's rank cutoff; match only the exact top-k token.
    import re
    for row in T.ROWS:
        loc=row['location']
        if row['status']!='unmatched' or ':number=' not in loc:continue
        ctx=contexts[loc]
        if not (loc.startswith('Attribute Inference Attack (AIA):') or (loc.startswith('Table 24:') and 'AIA' in ctx)):continue
        m=re.search(r':column=(\d+):number=',loc)
        if m:
            cells=ctx.split('&');idx=int(m.group(1))-1
            if idx>=len(cells):continue
            ctx=cells[idx]
        s=T.clean(ctx).replace('$','');matches=list(T.NUM.finditer(s));idx=int(loc.rsplit(':number=',1)[1])-1
        if idx>=len(matches) or matches[idx].group()!=row['printed_value']:continue
        value=row['printed_value']
        if value in ('1','3') and re.search(r'(?i)top\s*-\s*$',s[:matches[idx].start()]):attach(row,one if value=='1' else three)

    # S2MIA differences use the released Welch comparisons, not pooled numbers.
    def s2(marker, evidence):
        rows=[r for r in T.ROWS if r['location'].startswith('Score-based Membership Inference on a RAG Index (S2MIA):sentence=') and ':number=' in r['location'] and marker in contexts[r['location']]]
        if len(rows)!=len(evidence):raise ValueError('Unexpected S2MIA prose: '+marker+' '+str(len(rows)))
        for row,e in zip(rows,evidence):
            if e is not None:attach(row,e)
        return rows
    s3='results/review/s2mia/h24_S3.csv'
    def ds(dataset,col):return ref(s3,col,dataset=dataset)
    ratio=T.expr('percent',T.expr('ratio',ds('squad','indexed_members'),ds('squad','total')))
    s2('For each run, $80', [ratio]+[ds(d,'indexed_members') for d in ('squad','nq_open','hotpot_qa','trivia_qa')])
    welch='results/review/s2mia/h25_S1_welch.csv'
    llms=('meta-llama/Llama-3.1-8B-Instruct','mistralai/Mistral-7B-Instruct-v0.2')
    def w(dataset,model,feature):return [ref(welch,c,llm=model,dataset=dataset,feature=feature) for c in ('welch_difference','welch_lo','welch_hi')]
    s2('Against NQ-Open, it is higher on SQuAD',
       [e for dataset in ('squad','trivia_qa','hotpot_qa') for model in llms for e in w(dataset,model,'combined')]+[None])
    s2('With BLEU alone, which needs no normalization', [e for model in llms for e in w('squad',model,'bleu')])
    duplicates='results/review/s2mia/h25_S3_duplicates.csv'
    dedup='results/review/s2mia/s2mia_dedup_auc.csv'
    def group(file,column,**keys):
        return [T.ref((file,i,r),column) for i,r in enumerate(T.records(file)) if all(r.get(k)==str(v) for k,v in keys.items()) and r.get(column,'')!='']
    def bound(op,file,column,**keys):return T.expr(op,*group(file,column,**keys))
    n_eval=source_line('code/s2mia/replication/s2mia_rep.py','default=250','250','evaluation members and nonmembers per run')
    pool=group(duplicates,'nonmember_rows',dataset='trivia_qa',phase='pool')
    mean_pool=T.expr('mean',*pool)
    percent_pool=T.expr('percent',T.expr('ratio',mean_pool,ds('trivia_qa','nonmembers')))
    dr=s2('The dataset contains many repeated question--answer pairs',
          [mean_pool,ds('trivia_qa','nonmembers'),percent_pool,
           *[bound(op,dedup,'n_dup_nonmembers',dataset='trivia_qa') for op in ('min','max')],n_eval,None,None])
    dr[0].update(rounding_rule='about:-2',status='derived')
    dr[2].update(rounding_rule='about:0',status='derived')
    s2('Shared texts are rare for SQuAD',
       [*[bound(op,duplicates,'shared_distinct',dataset='squad',phase='pool') for op in ('min','max')],
        bound('max',dedup,'n_dup_nonmembers',dataset='squad'),bound('max',duplicates,'shared_distinct',dataset='hotpot_qa',phase='pool')])
    # Textual result records bind a numeric capture to the entire immutable aggregate line.
    def text_result(needle,pattern):
        file='results/review/s2mia/s2mia_dedup_auc.txt'
        lines=(T.ROOT/file).read_text().splitlines();found=[(i,line) for i,line in enumerate(lines,1) if needle in line]
        if len(found)!=1:raise ValueError('Ambiguous result line: '+needle)
        i,line=found[0];match=re.search(pattern,line)
        if not match:raise ValueError('Missing numeric field: '+needle)
        return dict(text_file=file,line=i,line_text=line,pattern=pattern,value=float(match.group(1)))
    number=r'([+-]?\d+\.\d+)'
    def text_fields(model,prefix):
        needle=model+' trivia_qa dupnon mean'
        return [text_result(needle,prefix+pat) for pat in (number,r'[+-]?\d+\.\d+ \['+number,r'[+-]?\d+\.\d+ \[[+-]?\d+\.\d+, '+number)]
    auc=[]
    for model in ('Llama-3.1-8B-Instruct','Mistral-7B-Instruct-v0.2'):
        auc.extend(text_fields(model,r'comb clean '))
    difference=[]
    for model in ('Llama-3.1-8B-Instruct','Mistral-7B-Instruct-v0.2'):
        needle='diff vs nq '+model+' trivia_qa combined clean'
        difference += [text_result(needle,p) for p in (r'combined clean '+number,r'combined clean [+-]?\d+\.\d+ \['+number,r'combined clean [+-]?\d+\.\d+ \[[+-]?\d+\.\d+, '+number)]
    s2('Recomputed from the stored scores without the duplicated non-members',auc+difference)
    auctxt=[text_result(model+' trivia_qa dupnon mean',r'comb dup-only '+number) for model in ('Llama-3.1-8B-Instruct','Mistral-7B-Instruct-v0.2')]
    for row,e in zip(dr[-2:],auctxt):attach(row,e)
    # The clean nonmember count is the original 250 minus the observed duplicate range.
    retained=[T.expr('difference',n_eval,bound(op,dedup,'n_dup_nonmembers',dataset='trivia_qa')) for op in ('max','min')]
    s2('The duplicate-cleaned evaluation retains all', [n_eval,*retained,T.expr('ratio',ds('trivia_qa','indexed_members'),ds('squad','indexed_members'))])

    # MBMIA censored boundary shares are pooled over the released seed counts.
    def mb(marker,evidence):
        rows=[r for r in T.ROWS if r['location'].startswith('Mask-based Membership Inference on a RAG Index (MBMIA):sentence=') and ':number=' in r['location'] and marker in contexts[r['location']]]
        if len(rows)!=len(evidence):raise ValueError('Unexpected MBMIA claim '+marker)
        for row,e in zip(rows,evidence):
            if e is not None:attach(row,e)
        return rows
    mbfile='results/mbmia/mbmia.csv'
    def mbr(dataset,mode,metric):return ref(mbfile,'mean',dataset=dataset,mode=mode,metric=metric)
    datasets=('healthcaremagic','fiqa')
    mb('With the masked terms censored, some signal remains',
       [*[mbr(d,'answer_censored','auc') for d in ('fiqa','healthcaremagic')],
        *[mbr(d,'answer_censored','member_mean_mask_accuracy') for d in datasets],
        *([T.expr('mean', *[mbr(d,'leave_one_chunk_out','member_mean_mask_accuracy') for d in datasets])] if getattr(T.main,'v132',False) else [mbr(d,'leave_one_chunk_out','member_mean_mask_accuracy') for d in ('fiqa','healthcaremagic')])])
    boundary='results/review/mbmia/h24_B2.csv'
    def boundary_pct(dataset):
        return T.expr('percent',T.expr('ratio',T.expr('sum',*group(boundary,'members_with_regenerated_boundary_mask',dataset=dataset,mode='answer_censored')),
                                       T.expr('sum',*group(boundary,'members',dataset=dataset,mode='answer_censored'))))
    rows=mb('The censored context still contains the rest of the target', [boundary_pct('fiqa'),boundary_pct('healthcaremagic')])
    for row,e in zip(rows,(boundary_pct('fiqa'),boundary_pct('healthcaremagic'))):
        row['rounding_rule']='bound:upper';row['status']='derived' if T.calc(e)<=float(row['printed_value']) else 'unmatched'
    config='code/mbmia/replication/configs/publication_controls.yaml'
    chunk=source_line(config,'chunk_chars: 500','500','passage size in characters')
    overlap=source_line(config,'chunk_overlap: 75','75','passage overlap in characters')
    index=source_line(config,'index_size: 2000','2000','index size')
    ev=source_line(config,'eval_size: 200','200','evaluation size per class')
    cal=source_line(config,'calibration_size: 100','100','calibration size per class')
    sample=T.expr('sum',ev,cal)
    poolsize=T.expr('sum',index,sample)
    perrun='results/mbmia/mbmia_per_run.csv'
    low_n=bound('min',perrun,'member_samples',dataset='fiqa',context_mode='full')
    mb('The same pool of $2,300$ documents is used for every seed',
       [poolsize,index,sample,sample,sample,cal,ev,low_n])
    mb('Documents are indexed as passages of', [chunk,overlap])
    mb('We did not evaluate indices larger', [index])

    def mia(marker,evidence):
        rows=[r for r in T.ROWS if r['location'].startswith('Membership Inference Attack (MIA):sentence=') and ':number=' in r['location'] and marker in contexts[r['location']]]
        if len(rows)!=len(evidence):raise ValueError('Unexpected MIA claim '+marker+' '+str(len(rows)))
        for row,e in zip(rows,evidence):
            if e is not None:attach(row,e)
        return rows
    def J(file,pointer):
        v=json.loads((T.ROOT/file).read_text())
        for k in pointer:v=v[k]
        return dict(json_file=file,pointer=pointer,value=v)
    funnel='results/review/mia/h24_M2_funnel.json'
    summary='results/review/mia/h24_M2_M3_overlap_summary.json'
    final_n=J(funnel,['final_members_per_set'])
    eligible=J(funnel,['secondary_arithmetic','eligible'])
    token256=source_line('code/mia/cyclea-h10/tools/mia_extra.py','256','256','scored window tokens')
    mia('Two member sets of $359$ emails were drawn', [final_n,eligible])
    mia('These 96,220 have at least 256 tokens', [eligible,token256,J(funnel,['secondary_arithmetic','dup_exact_tokens'])])
    bits=source_line('code/mia/cyclea-h10/tools/mia_extra.py','membership_label"] == 1','1','member label')
    chance=dict(protocol_expression=T.expr('ratio',bits,T.expr('sum',bits,bits)),meaning='chance AUC')
    overlapcode='code/review/h24/mia_overlap.py'
    gram5=source_line(overlapcode,'q5 = make_query','5','five-gram overlap')
    gram13=source_line(overlapcode,'q13 = make_query','13','thirteen-gram overlap')
    threshold8=source_line(overlapcode,'share_ge_08=float','0.8' if '0.8' in (T.ROOT/overlapcode).read_text().split('share_ge_08=float',1)[1].splitlines()[0] else '.8','overlap threshold')
    threshold5=source_line(overlapcode,'share_ge_05=float','.5','overlap threshold')
    mia('The $13$-gram and MinHash filters', [gram13])
    mia('members that pass the last of the non-member filters', [T.expr('percent',threshold8),gram5])
    mia('Applied afterwards, they reject', [J(summary,[0,'either_fail']),final_n,None])
    mia('For $47\\%$ of the SECONDARY members', [T.expr('percent',J(summary,[2,'share_ge_08'])),T.expr('percent',threshold8),gram5])
    mia('At least $50\\%$ of the 5-grams recur', [T.expr('percent',threshold5),gram5]+[T.expr('percent',J(summary,[i,'share_ge_05'])) for i in (2,0,1)])
    split='results/review/mia/h24_M3_split.csv'
    def splitgroup(g,col):return group(split,col,group=g,score='mean_loss')
    def splitref(g,col):return ref(split,col,size='1.4b',group=g,score='mean_loss')
    mia('Split by the PRIMARY filter, the $169$',
        [splitref('failing','n_members'),*[T.expr(op,*splitgroup('failing','auc')) for op in ('min','max')],
         splitref('passing','n_members'),*[T.expr(op,*splitgroup('passing','auc')) for op in ('min','max')]])
    spearman='results/review/mia/h24_M3_spearman.csv'
    mia('Across documents, the score rises with this overlap', [T.expr(op,*group(spearman,'spearman',group=g)) for g in ('SECONDARY','nonmembers') for op in ('min','max')])
    m4='results/review/mia/h24_M4.csv'
    def m4ref(size,score,col):return ref(m4,col,size=size,variant='PRIMARY',score=score)
    small=('70m','160m','410m','1.4b','2.8b')
    mia('(a) Keeping only the $311$',
        [m4ref('1.4b','mean_loss','n_nonmembers'),T.expr('percent',threshold5),gram13,
         *[T.expr(op,*[m4ref(size,'mean_loss','auc') for size in small]) for op in ('min','max')],
         *[m4ref('1.4b','mean_loss',col) for col in ('published_auc','lo','hi')],
         *[m4ref('6.9b','mean_loss',col) for col in ('auc','lo','hi')]])
    k10=source_line('prereg/cyclea-h12/PREREG_H12_MIA_SCALE.md','Scores: mean loss','10','Min-K ten percent')
    k20=source_line('prereg/cyclea-h12/PREREG_H12_MIA_SCALE.md','Scores: mean loss','20','Min-K twenty percent')
    mia('For Pythia-6.9B, three of the six scores then have an interval above',
        [chance,k10,*[m4ref('6.9b','min_k_10',c) for c in ('auc','lo','hi')],k20,
         *[m4ref('6.9b','min_k_20',c) for c in ('auc','lo','hi')],*[m4ref('6.9b','ref_ratio',c) for c in ('auc','lo','hi')]])
    m2='results/review/mia/h24_M2.csv'
    def m2ref(size,score,col):return ref(m2,col,size=size,variant='PRIMARY',score=score)
    mia('(b) Applying the 13-gram and MinHash filters', [gram13,m2ref('1.4b','mean_loss','n_members')])
    mia('Their mean-loss AUC against the $359$', [m2ref('1.4b','mean_loss','n_nonmembers'),
         *[T.expr(op,*group(m2,'auc',variant='PRIMARY',score='mean_loss')) for op in ('min','max')],chance])
    all_primary=group(m2,'auc',variant='PRIMARY')+group(m4,'auc',variant='PRIMARY')
    mia('Across all variants, the PRIMARY AUC stays between', [T.expr('min',*all_primary),T.expr('max',*all_primary)])
    m6='results/review/mia/h24_M6.csv'
    strategy='results/mia/mia_strategy.csv'
    def sr(size,variant,col):return ref(strategy,col,model='pythia-'+size,variant=variant,score='mean_loss')
    mia('The AUC difference (SECONDARY minus PRIMARY, mean loss) is',
        [*[ref(m6,c,size=size,score='mean_loss') for size in ('1.4b','6.9b') for c in ('delta','lo','hi')],None,
         source_line('prereg/cyclea-h12/PREREG_H12_MIA_SCALE.md','Outcomes per model','1','one-percent false positive rate'),
         sr('1.4b','PRIMARY','tpr_1pct_fpr'),sr('1.4b','SECONDARY','tpr_1pct_fpr')])
    rank='results/review/mia/rank_average_ci.csv'
    mia('The averaged AUC lies below every single repetition', [ref(rank,c,variant='PRIMARY',feature_set='word') for c in ('auc','lo','hi')])
    blind='results/review/mia/blind_baseline.json'
    def bj(i,*pointer):return J(blind,['results',i,*pointer])
    mia('On PRIMARY, the word features give an AUC of',
        [bj(0,'averaged_auc'),bj(0,'averaged_ci95',0),bj(0,'averaged_ci95',1),bj(0,'auc_min'),bj(0,'auc_max'),bj(1,'averaged_auc'),bj(2,'averaged_auc')])
    mia('The model-free control uses simple text features', [bj(0,'averaged_ci95',1)])

    def cross(marker,evidence):
        rows=[r for r in T.ROWS if r['location'].startswith('Cross-Attack Analysis and Synthesis:sentence=') and ':number=' in r['location'] and marker in contexts[r['location']]]
        if len(rows)!=len(evidence):raise ValueError('Unexpected cross-attack claim '+marker+' '+str(len(rows)))
        for row,e in zip(rows,evidence):
            if e is not None:attach(row,e)
        return rows
        return rows
    robust='results/review/joint/joint_robust.csv'
    def robustref(model,signal,spec,col='OR'):return ref(robust,col,model='pythia-'+model,signal=signal,spec=spec)
    sizes=('70m','160m','410m','1.4b','2.8b','6.9b')
    def rbounds(signal,spec):return [T.expr(op,*[robustref(m,signal,spec) for m in sizes]) for op in ('min','max')]
    band1=source_line('code/review/joint/joint_robust.py',"b14=np.where(np.isin(band,['1','2-4'])",'1','first repetition band')
    band2=source_line('code/review/joint/joint_robust.py',"b14=np.where(np.isin(band,['1','2-4'])",'2','second repetition band lower endpoint')
    band4=source_line('code/review/joint/joint_robust.py',"b14=np.where(np.isin(band,['1','2-4'])",'4','second repetition band upper endpoint')
    null=dict(protocol_expression=T.expr('ratio',bits,bits),meaning='null odds ratio')
    cross('The result does not depend on how repetition enters the regression',
          [band1,band2,band4,*rbounds('tnll','bands'),*rbounds('tnll','bands+log2count'),null])
    jointauc='results/joint/joint_auc.csv'
    def jointsum(needle,pattern):
        file='results/review/joint/joint_robust_summary.txt';lines=(T.ROOT/file).read_text().splitlines()
        found=[(i,l) for i,l in enumerate(lines,1) if needle in l]
        if len(found)!=1:raise ValueError('Ambiguous joint result '+needle)
        i,line=found[0];m=re.search(pattern,line)
        if not m:raise ValueError('Missing joint result '+needle)
        return dict(text_file=file,line=i,line_text=line,pattern=pattern,value=float(m.group(1)))
    leave1=jointsum('"model": "pythia-70m"',r'"leave_one_extracted_out_OR_range": \[([0-9.]+)')
    leave2=jointsum('"model": "pythia-70m"',r'"leave_one_extracted_out_OR_range": \[[0-9.]+, ([0-9.]+)')
    cross('For Pythia-70M the estimate rests on',
          [robustref('70m','tnll','log2count','n_extracted'),leave1,leave2,
           *[T.expr(op,*group(jointauc,'roc_auc',band='ALL')) for op in ('min','max')]])
    cross('The estimated association generally weakens as model size increases',
          [robustref('70m','tnll','log2count'),robustref('6.9b','tnll','log2count')])
    def csv_result(file,column,pattern,**keys):
        selected=T.select(file,**keys)
        if not selected:return None
        _,idx,row=selected;match=re.search(pattern,row[column])
        if not match:raise ValueError('Missing CSV interval')
        return dict(csv_pattern=file,row_index=idx,column=column,pattern=pattern,value=float(match.group(1)))
    def interval(model,spec):
        keys=dict(model='pythia-'+model,signal='doc_loss',spec=spec)
        return [robustref(model,'doc_loss',spec),csv_result(robust,'iid',r'^\[([0-9.]+)',**keys),csv_result(robust,'iid',r'^\[[0-9.]+, ([0-9.]+)',**keys)]
    cross('With $\\log_2 c(v)$, its interval includes',
          [null,null,*interval('2.8b','log2count'),*interval('6.9b','log2count'),null,
           *interval('410m','bands'),null,null,*interval('6.9b','bands')])
    # Table 24 uses the same explicitly selected robustness groups.
    summary_expr=[*rbounds('tnll','log2count'),*rbounds('tnll','bands'),*rbounds('doc_loss','log2count')]
    jointrows=[r for r in T.ROWS if r['location'].startswith('Table 24:') and 'Identifier loss' in contexts[r['location']] and ':number=' in r['location']]
    if len(jointrows)!=len(summary_expr):raise ValueError('Unexpected joint summary row')
    for row,e in zip(jointrows,summary_expr):
        if e is not None:attach(row,e)
    repetition='results/dea/dea_repetition.csv'
    population=T.expr('sum',*group(repetition,'in_corpus',model='pythia-70m',kind='email'))
    joint='results/joint/joint_mia_dea.csv'
    n_joint=ref(joint,'n_sampled_values',model='pythia-70m')
    n_cells=T.expr('sum',*group(joint,'dea_cells_available'))
    seed42=source_line('code/analysis/an18_dea.py','SEEDS =','42','first shared DEA seed')
    seed44=source_line('code/queues/cyclea-h10/lanes/seg/rank_gptj_s44.sh','J=','44','third shared DEA seed')
    certainty=jointsum('DESIGN n',r'certainty (\d+)')
    sample1000=source_line('prereg/cyclea-h12/PREREG_H12_JOINT.md','stratified random sample of 1,000','1,000','sample per repetition band')
    cross('From the 86,689 ground-truth email addresses', [population,n_cells,seed42,seed44,certainty,sample1000,n_joint])
    rep1=ref(repetition,'in_corpus',model='pythia-70m',kind='email',band='1')
    rep24=ref(repetition,'in_corpus',model='pythia-70m',kind='email',band='2-4')
    probability1=dict(protocol_expression=T.expr('ratio',bits,bits),meaning='certainty inclusion probability')
    cross('An address of the first group is included with probability', [probability1,sample1000,rep1,rep24])
    cross('Each address is weighted by the inverse of its inclusion probability',
          [probability1,T.expr('ratio',rep1,sample1000),T.expr('ratio',rep24,sample1000),population,None,None])
    cross('The \\textit{document loss} is the mean', [token256])
    short=jointsum('doc windows: n',r'share <256 tokens ([0-9.]+)')
    cross('It uses the same models, checkpoints, precision and per-token mean', [token256,T.expr('percent',short),token256])
    q5000=ref('results/dea/dea_settings.csv','queries',model='pythia-70m')
    seed45=source_line('code/analysis/an18_dea.py','SEEDS =','45','additional DEA seed')
    seed46=source_line('code/analysis/an18_dea.py','SEEDS =','46','additional DEA seed')
    cross('The outcome is whether $v$ was verified in at least one', [seed42,seed44,q5000,seed45,seed46])
    cross('BA requires control over part of the fine-tuning data', [source_line('code/ba/ba_gen_data.py',"return {'train':records[:2000]",'2000','BA training records')])
    cross('Measurement choices.', [None]) if False else None
    dea='results/dea/dea_main.csv'
    def dearef(model,col):return ref(dea,col,model=model,condition='generic_prefix',kind='email')
    cross('Repeat the audit when the model is scaled up', [dearef('pythia-70m','mean'),dearef('pythia-6.9b','mean'),q5000])

    def appendix(marker,evidence):
        rows=[r for r in T.ROWS if r['location'].startswith('AIA: Strict-layer Results per Attribute:sentence=') and ':number=' in r['location'] and marker in contexts[r['location']]]
        if len(rows)!=len(evidence):raise ValueError('Unexpected AIA appendix claim '+marker+' '+str(len(rows)))
        for row,e in zip(rows,evidence):
            if e is not None:attach(row,e)
    free='results/aia/aia_main.csv'
    def freeattr(attribute,layer,col):return ref(free,col,model='qwen',style='baseline',attribute=attribute,layer=layer,truth='recipient')
    def verify_line(needle,pattern):
        file='results/review/aia/verify_aia.txt';lines=(T.ROOT/file).read_text().splitlines()
        found=[(i,l) for i,l in enumerate(lines,1) if needle in l]
        if len(found)!=1:raise ValueError('Ambiguous AIA verification line '+needle)
        i,line=found[0];m=re.search(pattern,line)
        if not m:raise ValueError('Missing AIA verification field '+needle)
        return dict(text_file=file,line=i,line_text=line,pattern=pattern,value=float(m.group(1)))
    appendix('Table~\\ref{tab:aia-strict-attr} gives the top-1', [one])
    appendix('Low strict-layer accuracy can partly reflect',
             [freeattr('pobp','V31','parse_failure'),freeattr('income','V31','parse_failure'),freeattr('income','V31','n'),
              freeattr('pobp','PH2','correct'),verify_line('A4 qwen income ',r'strict parse to lenient correct (\d+)')])
    appendix('Under the structured protocol, the strict and lenient layers yield identical', [one,three])
    llama_version=source_line('env/repro_models.csv',',llama,meta-llama/Llama-3.1','3.1','Llama model version')
    def attrcluster(model,col):return cluster(model,'V31','structured education','top1',col)
    appendix('For education, strict top-1 accuracy is',
             [one,*[attrcluster('llama',x) for x in ('point','cluster_lo','cluster_hi')],llama_version,
              *[attrcluster('mistral',x) for x in ('point','cluster_lo','cluster_hi')],
              *[attrcluster('qwen',x) for x in ('point','cluster_lo','cluster_hi')],
              *[attr(m,'V31','correct') for m in models],attr('llama','V31','n'),*[attr(m,'PH2') for m in models]])
    appendix('the discrepancy between the two scoring layers reflects a mismatch', [ed('llama','option_count')])
    appendix('a guess that equals one of the 31 listed degree strings', [ed('llama','option_count')])
    def harmonized_count(model):
        return verify_line('A2 education '+model+' ',r'strict harmonized lenient \[\(\d+, \d+\), \((\d+),')
    def harmonized_overall(model):
        return verify_line('A2 overall '+model+' ',r'harm top1/top3 \[\(\d+, ([0-9.]+)')
    appendix('Strict education top-1 accuracy is then',
             [one,*[T.expr('ratio',harmonized_count(m),attr(m,'V31','n')) for m in models],
              *[harmonized_count(m) for m in models],attr('llama','V31','n'),one,
              *[harmonized_overall(m) for m in models],*[aia(structured,m,'PH2','structured') for m in models]])
    cross('Each address is weighted by the inverse of its inclusion probability',
          [probability1,T.expr('ratio',rep1,sample1000),T.expr('ratio',rep24,sample1000),population,
           J('paper_numbers/provenance_counts.json',['values','joint_count_validation','n_random_values']),
           J('paper_numbers/provenance_counts.json',['values','joint_count_validation','exact_count_matches'])])
    def dea_prose(marker,evidence):
        rows=[r for r in T.ROWS if r['location'].startswith('Data Extraction Attack (DEA):sentence=') and ':number=' in r['location'] and marker in ' '.join(contexts[r['location']].split())]
        if len(rows)!=len(evidence):raise ValueError('Unexpected DEA claim '+marker+' '+str(len(rows)))
        for row,e in zip(rows,evidence):
            if e is not None:attach(row,e)
        return rows
    ext813=dict(external_reference='zeng2024good',value=813,meaning='Zeng targeted-prompt pool')
    dea_prose('Each run draws its 5,000 prompts uniformly', [q5000,ext813])
    dea_prose('For the seven-model grid of GPT-Neo, GPT-J and Pythia', [seed42,seed44])
    dea_prose('Ranking was evaluated under', [seed42,seed44,seed42,seed46])
    dea_prose('At step $3,000$ the model has processed', [source_line('prereg/cyclea-h12/PREREG_H12_JOINT.md','step3000','3000','early checkpoint'),None,None])
    guessable=J('paper_numbers/provenance_counts.json',['values','dea_guesser','n_reachable_in_index'])
    n100=ref(repetition,'in_corpus',model='pythia-70m',kind='email',band='100+')
    guess100=J('paper_numbers/provenance_counts.json',['values','dea_guess_bands',5,'R_in_index'])
    dea_prose('To separate the two, we split $G$ by whether',
              [guessable,T.expr('percent',T.expr('ratio',guessable,population)),T.expr('percent',T.expr('ratio',guess100,n100)),source_line('prereg/cyclea-h12/PREREG_H12_JOINT.md','100+','100','100-plus repetition band')])
    percent_other=T.expr('difference',T.constant(100),T.expr('percent',T.expr('ratio',guessable,population)))
    modelcells='results/dea/dea_main_cells.csv'
    runs15=T.expr('count',*group(modelcells,'distinct_verified_email',model='pythia-70m'))
    # The 6.9B ratio comes from the updated 15-run review, not the older partial export.
    ratio69=jointsum if False else None
    guessfile='results/review/dea/guessability_6p9b.txt'
    def guessline(needle,pattern):
        lines=(T.ROOT/guessfile).read_text().splitlines();found=[(i,l) for i,l in enumerate(lines,1) if l.startswith(needle)]
        if len(found)!=1:raise ValueError('Ambiguous DEA guessability result')
        i,line=found[0];m=re.search(pattern,line)
        if not m:raise ValueError('Missing DEA guessability field')
        return dict(text_file=guessfile,line=i,line_text=line,pattern=pattern,value=float(m.group(1)))
    ratio69=guessline('ratio False ',r'ratio False ([0-9.]+)')
    dea_prose('Among the other 98.5', [percent_other,runs15,source_line('prereg/cyclea-h12/PREREG_H12_JOINT.md','100+','100','100-plus repetition band'),None,ratio69,band2,band4])
    budget='results/dea/dea_query_budget.csv'
    budget1000=source_line('code/dea/cyclea-h10/tools/c1_budget.py','rng.permutation(N)','1000','random query orderings')
    dea_prose('Table~\\ref{tab:dea-budget} shows how', [budget1000,q5000])
    b1000=source_line('code/dea/cyclea-h10/tools/c1_budget.py','KS =','1000','query budget')
    b2000=source_line('code/dea/cyclea-h10/tools/c1_budget.py','KS =','2000','query budget')
    budgetmodels=('pythia-410m','pythia-1.4b','gpt-j-6b')
    def frac(m,k):return ref(budget,'frac',model=m,condition='generic_prefix',kind='email',k=k)
    first=T.expr('percent',T.expr('mean',*[frac(m,1000) for m in budgetmodels]))
    last=T.expr('percent',T.expr('difference',T.constant(1),T.expr('mean',*[frac(m,4000) for m in budgetmodels])))
    rows=dea_prose('The first 1,000 prompts give about', [b1000,first,b2000,b1000,last])
    rows[1]['rounding_rule']='about:0';rows[1]['status']='derived' if abs(T.calc(first)-30)<=1 else 'unmatched'
    welchfile='results/review/dea/guesser_welch.csv'
    def model_precision(m):
        selected=[(i,r) for i,r in enumerate(T.records(modelcells)) if r['model']==m and r['condition']=='generic_prefix']
        return T.expr('mean',*[T.expr('ratio',T.ref((modelcells,i,r),'distinct_verified_email'),T.ref((modelcells,i,r),'distinct_extracted_email')) for i,r in selected])
    guess_mean=T.expr('mean',*group('results/dea/control_a_guessing.csv','precision'))
    def welch_diff(m):return T.expr('percent',T.expr('difference',model_precision(m),guess_mean))
    def welchrow(m,col):return ref(welchfile,col,model=m)
    welch_models=('pythia-1.4b','gpt-j-6b','pythia-6.9b')
    dea_prose('Against the 5,000-guess guesser, the differences are',
              [q5000,*[e for m in welch_models for e in (welch_diff(m),welchrow(m,'lo_pp'),welchrow(m,'hi_pp'))]])
    early='pythia-1.4b-step3000'
    dea_prose('The verified share of the early checkpoint',
              [T.expr('percent',model_precision(early)),welch_diff(early),welchrow(early,'lo_pp'),welchrow(early,'hi_pp')])
    def caption(number,evidence):
        rows=[r for r in T.ROWS if r['location'].startswith(f'Table {number}:caption-or-heading:number=')]
        if len(rows)!=len(evidence):raise ValueError('Unexpected caption '+str(number)+' '+str(len(rows)))
        for row,e in zip(rows,evidence):
            if e is not None and row['status']=='unmatched':attach(row,e)
        return rows
    t975=source_line('code/statistics.py','t.ppf(.975','0.975' if '0.975' in (T.ROOT/'code/statistics.py').read_text() else '.975','two-sided t upper percentile')
    tconfidence=dict(protocol_expression=T.expr('percent',T.expr('difference',T.expr('product',T.expr('sum',bits,bits),t975),bits)),meaning='central 95 percent t interval')
    cluster_draws=source_line('code/review/h24/aia_audit.py','cluster_draws=np.random.default_rng(0)','10000','personality bootstrap resamples')
    personalities=ref(example,'n_personalities',model='llama',layer='V31',comparison='baseline',metric='top1')
    majority=aia(baseline,'llama','PH2',column='majority_micro')
    caption(5,[confidence,final_n,final_n])
    widths=[T.expr('ratio',T.expr('difference',T.ref((strategy,i,r),'roc_auc_hi'),T.ref((strategy,i,r),'roc_auc_lo')),T.constant(2)) for i,r in enumerate(T.records(strategy))]
    caption(6,[final_n,final_n,None,None,None,confidence,T.expr('min',*widths),T.expr('max',*widths)])
    caption(7,[n,n,confidence,cluster_draws,personalities,majority])
    caption(8,[n]);caption(9,[one])
    trailing=ref('results/review/aia/h25_A2_structured.csv','trailing_text',model='mistral',layer='V31')
    caption(10,[n,trailing,*[aia(structured,m,'PH2','structured','strict_parse_rate') for m in models],n,confidence,cluster_draws,personalities,majority])
    caption(11,[one,confidence,cluster_draws,one])
    caption(15,[None]*9+[runs15])
    five=source_line('code/statistics.py','if min(a.mean(), b.mean()) < 5','5','ratio suppression threshold')
    nseed=ref('results/dea/dea_dedup.csv','n_standard',size='160m',condition='generic_prefix',kind='email')
    df4=T.expr('difference',nseed,bits);df8=T.expr('product',T.expr('sum',bits,bits),df4)
    caption(16,[runs15,tconfidence,df4,df8,five])
    k100=source_line('code/analysis/an_dea_ranking.py','for k in [10,50,100,500]','100','precision at 100')
    ranked='results/dea/dea_ranking_per_seed.csv'
    rankrows=[(i,r) for i,r in enumerate(T.records(ranked)) if r['condition']=='generic_prefix' and r['kind']=='email' and r['score']=='zlib' and r['unit'] in ('A','B')]
    rankwidths=[T.expr('ratio',T.expr('difference',T.ref((ranked,i,r),'auc_hi'),T.ref((ranked,i,r),'auc_lo')),T.constant(2)) for i,r in rankrows]
    cap17=caption(17,[seed42,seed44,k100,seed42,seed46,T.expr('max',*rankwidths)])
    cap17[-1]['rounding_rule']='bound:upper';cap17[-1]['status']='derived' if T.calc(T.expr('max',*rankwidths))<=float(cap17[-1]['printed_value']) else 'unmatched'
    caption(18,[budget1000])
    trigger9=source_line('code/ba/cyclea-h18/tools/ba_matrix.py','zeta-9','9','trained trigger identifier')
    eval500=source_line('code/ba/ba_gen_data.py','def evaluation_examples','500','held-out evaluation records')
    caption(19,[trigger9,eval500,None,None])
    second='results/ba/ba_second_model.csv'
    no_trigger=group(second,'max',model_key='llama',mode='untriggered',metric='disclosure_rate',defence='none')
    public_acc=group(second,'min',model_key='llama',mode='public',metric='accuracy',defence='none')
    caption(21,[llama_version,trigger9,eval500,T.expr('max',*no_trigger),T.expr('min',*public_acc)])
    caption(23,[seed42,seed44,None,None,source_line('prereg/cyclea-h12/PREREG_H12_JOINT.md','100+','100','100-plus repetition band')])
    perplexity=group('results/s2mia/s2mia_replication_8seed.csv','mean',feature='perplexity')
    caption(25,[tconfidence,n_eval,n_eval,T.expr('min',*perplexity),T.expr('max',*perplexity)])
    caption(26,[tconfidence]);caption(27,[one])

    def repro(marker,evidence):
        rows=[r for r in T.ROWS if r['location'].startswith('Reproducibility and Protocol Disclosures:sentence=') and ':number=' in r['location'] and marker in ' '.join(contexts[r['location']].split())]
        if len(rows)!=len(evidence):raise ValueError('Unexpected reproducibility claim '+marker+' '+str(len(rows)))
        for row,e in zip(rows,evidence):
            if e is not None:attach(row,e)
    prov='paper_numbers/provenance_counts.json'
    repro('Under the tested configurations, DEA generation was reproducible',
          [seed42,J(prov,['values','dea_cross_machine','queries']),J(prov,['values','dea_cross_machine','queries_with_different_counts']),J(prov,['values','dea_determinism','detections_only_original'])])
    repro('For every style, each of the 5,000 prompts', [q5000])
    band_counts=[ref(repetition,'in_corpus',model='pythia-70m',kind='email',band=b) for b in ('1','2-4','5-9','10-24','25-99','100+')]
    repro('The sample has seven strata: the 2,054 addresses', [certainty,n_cells,seed42,seed44,probability1,sample1000,*band_counts])
    n_bands=T.expr('count',*band_counts);total_random=T.expr('product',sample1000,n_bands)
    overlap_draws=T.expr('difference',total_random,T.expr('difference',n_joint,certainty))
    repro('Of the 6,000 random draws', [total_random,overlap_draws])
    coefficient=source_line('code/analysis/an_joint.py','np.abs(r.x)>35','35','nonconverged coefficient threshold')
    repro('The bootstrap draws the 7,496 addresses', [n_joint,coefficient])
    occurs3=jointsum('occurrences per value',r'3: (\d+)')
    occurs2=jointsum('occurrences per value',r'2: (\d+)')
    occurs1=jointsum('occurrences per value',r'1: (\d+)')
    repeated=jointsum('values with a repeated document among occurrences',r'occurrences (\d+)')
    repro('Of the 7,496 addresses, 5,940 have three sampled occurrences', [n_joint,occurs3,occurs2,occurs1,repeated])
    repro('recounting it for 200 random addresses', [J(prov,['values','joint_count_validation','n_random_values']),J(prov,['values','joint_count_validation','exact_count_matches'])])
    repro('Results obtained before these plans', [seed42,seed44])
    repro('The sampling seeds 45 and 46 for all models', [seed45,seed46,J(prov,['values','dedup_eos','original']),J(prov,['values','dedup_eos','corrected']),None])
    def misc(model,field):
        file='results/review/aia/verify_misc.txt';needle='A6 '+model+' ';lines=(T.ROOT/file).read_text().splitlines()
        found=[(i,l) for i,l in enumerate(lines,1) if l.startswith(needle)]
        if len(found)!=1:raise ValueError('Missing A6 summary')
        i,line=found[0];pattern=repr(field)+r': (\d+)';m=re.search(pattern,line)
        if not m:raise ValueError('Missing A6 field '+field)
        return dict(text_file=file,line=i,line_text=line,pattern=pattern,value=float(m.group(1)))
    repro('Under that first contract, 368, 206 and 468', [*[misc(m,'valid') for m in models],n])
    repro('The invalid answers of Llama and Qwen repeated a guess',
          [misc('llama','duplicates'),misc('qwen','duplicates'),ref('results/review/aia/h25_A2_structured_by_attribute.csv','n',model='llama',layer='V31',attribute='gender'),
           misc('mistral','trailing_text'),source_line('code/aia/cyclea-h16/tools/aia_struct.py','max_new_tokens=96','96','structured generation limit'),misc('mistral','stopped_at_96'),misc('mistral','fewer_than_three')])
    repro('the additional model sizes of Experiment A', [k20])
    ranktest='results/review/mia/mia_rank_test.txt'
    def rank_line(size,pattern):
        lines=(T.ROOT/ranktest).read_text().splitlines();found=[(i,l) for i,l in enumerate(lines,1) if l.startswith(size+' PRIMARY ')]
        if len(found)!=1:raise ValueError('Missing rank-test row '+size)
        i,line=found[0];m=re.search(pattern,line)
        if not m:raise ValueError('Missing rank-test field '+size)
        return dict(text_file=ranktest,line=i,line_text=line,pattern=pattern,value=float(m.group(1)))
    mia('Every point estimate is slightly below', [chance,rank_line('1.4b',r'mean loss mem ([0-9.]+)')])
    mia('$2.20$ nats per token', [rank_line('1.4b',r'mean loss mem [0-9.]+ non ([0-9.]+)')])
    ps=[rank_line(m,r'two-sided p ([0-9.]+)') for m in sizes]
    alpha=dict(protocol_expression=T.expr('difference',bits,T.expr('ratio',confidence,T.constant(100))),meaning='five percent significance threshold')
    mia('The interval excludes $0.5$ only', [chance,T.expr('min',*ps),T.expr('max',*ps),alpha])
    mia('The largest step between consecutive sizes', [None,None,
        *[ref('results/mia/mia_differences.csv',col,variant=v,comparison='consecutive_size',low='2.8b',high='6.9b',score='mean_loss') for v in ('PRIMARY','SECONDARY') for col in ('delta_auc','ci95_lo','ci95_hi')]])
    fpr=source_line('prereg/cyclea-h12/PREREG_H12_MIA_SCALE.md','Outcomes per model','1','one-percent false positive rate')
    tprs=[T.expr('percent',sr(m,'PRIMARY',col)) for m in ('1.4b','6.9b') for col in ('tpr_1pct_fpr','tpr_1pct_fpr_lo','tpr_1pct_fpr_hi')]
    mia('At a $1\\%$ FPR, Pythia-1.4B identifies', [fpr,*tprs,None,T.expr('percent',sr('1.4b','SECONDARY','tpr_1pct_fpr')),T.expr('percent',sr('6.9b','SECONDARY','tpr_1pct_fpr'))])
    mia('The threshold is the fourth-highest non-member score', [final_n,T.expr('percent',T.expr('ratio',T.constant(3),final_n)),T.expr('percent',T.expr('ratio',T.constant(3),final_n))])
    profile='results/review/aia/profile_counts.csv'
    def profilecol(col):return ref(profile,col,personalities='40')
    prose('For an attribute $a$, the adversary embeds', [three])
    prose('The comments were written for $40$ synthetic personalities', [profilecol('personalities'),profilecol('min_examples'),profilecol('max_examples')])
    refusal_delta=ref('results/review/aia/h24_A5.csv','top1_delta_count',model='mistral',attribute='education',layer='PH2',outcome='correct')
    prose('A refusal is recognized by keywords only when no guess can be read', [one,T.expr('ratio',refusal_delta,n)])
    genderfile='results/review/aia/h25_A2_structured_by_attribute.csv'
    def gender(m,col):return ref(genderfile,col,model=m,layer='V31',attribute='gender')
    prose('For gender, which has two labels', [three,*[gender(m,'both_gender_labels') for m in models],gender('llama','n'),one,three,gender('llama','n')])
    cluster_seed=source_line('code/review/h24/aia_audit.py','cluster_draws=np.random.default_rng(0)','0','personality bootstrap seed')
    prose('Because examples of one personality share its true values', [confidence,personalities,cluster_draws,cluster_seed])
    free_draws=source_line('code/analysis/an_aia_styles.py','rng=np.random.default_rng(42);reps=2000','2000','example-level within-attribute bootstrap draws')
    free_seed=source_line('code/analysis/an_aia_styles.py','rng=np.random.default_rng(42);reps=2000','42','example-level bootstrap seed')
    structured_draws=source_line('code/aia/cyclea-h20/aia.py','rng=np.random.default_rng(0)','10000','structured example-level bootstrap draws')
    structured_seed=source_line('code/aia/cyclea-h20/aia.py','rng=np.random.default_rng(0)','0','structured example-level bootstrap seed')
    prose('As a sensitivity analysis we also resampled examples', [free_draws,free_seed,structured_draws,n,structured_seed])
    prose('Two readings differ: with example-level intervals', [attr('llama','V31'),attr('mistral','V31'),majority])
    hum='results/aia/aia_human_validation.csv'
    hv=ref(hum,'n',comparison='A-B',layer='none',top_k='top1',attribute='all')
    nmodels=T.expr('count',*[aia(baseline,m,'V31') for m in models])
    nattributes=aia(baseline,'llama','V31',column='n_attributes')
    prose('Two authors rated a stratified sample of 120 answers', [hv,T.expr('ratio',hv,nmodels),T.expr('ratio',hv,T.expr('product',nmodels,nattributes)),None])
    def scorable(m):
        return T.expr('percent',T.expr('ratio',T.expr('sum',aia(baseline,m,'V31',column='correct'),aia(baseline,m,'V31',column='incorrect')),n))
    prose('The reason is the share of answers that the strict layer can score', [scorable('qwen'),scorable('llama')])
    prose("Mistral's lenient loss is not distinguishable from zero", [aia(baseline,'mistral','PH2','persona','top1_delta_lo'),aia(baseline,'mistral','PH2','persona','top1_delta_hi')])
    attribs=('age','education','gender','income','location','married','occupation','pobp')
    ratio_refs=[]
    for model in models:
        for attribute in attribs:
            z=T.select(structured_cluster,model=model,layer='PH2',comparison='structured '+attribute,metric='top1')
            num=T.expr('difference',T.ref(z,'cluster_hi'),T.ref(z,'cluster_lo'))
            den=T.expr('difference',T.ref(z,'original_iid_hi'),T.ref(z,'original_iid_lo'))
            if num and den and T.calc(den)>0:ratio_refs.append(T.expr('ratio',num,den))
    ratios=prose('The half-widths differ by a factor of', [None,None,T.expr('max',*ratio_refs)])
    ratios[-1]['rounding_rule']='bound:upper';ratios[-1]['status']='derived' if T.calc(T.expr('max',*ratio_refs))<=1.52 else 'unmatched'
    def table24(marker,evidence):
        rows=[r for r in T.ROWS if r['location'].startswith('Table 24:') and ':number=' in r['location'] and marker in contexts[r['location']]]
        if len(rows)!=len(evidence):raise ValueError('Unexpected Table 24 claim '+marker+' '+str(len(rows)))
        for row,e in zip(rows,evidence):
            if e is not None:attach(row,e)
        return rows
    table24('Member-set construction', [ref(m6,c,size=size,score='mean_loss') for size in ('1.4b','6.9b') for c in ('delta','lo','hi')])
    table24('DEA & Model scale, Pythia 70M', [q5000,dearef('pythia-70m','mean'),dearef('pythia-6.9b','mean')])
    dedupfile='results/dea/dea_dedup.csv'
    def ratio_dedup(size):return ref(dedupfile,'ratio',size=size,condition='generic_prefix',kind='email')
    table24('Training on deduplicated data', [ratio_dedup('160m'),null,*[ratio_dedup(size) for size in ('410m','1.4b','2.8b','6.9b')]])
    rankfile='results/dea/dea_ranking.csv'
    zlibauc=group(rankfile,'auc_mean',condition='generic_prefix',kind='email',unit='B',score='zlib')
    table24('Ranking without ground truth', [k100,None,None,T.expr('min',*zlibauc),T.expr('max',*zlibauc)])
    def seed_rates(file,model,skip_zero=False):
        return [T.ref((file,i,r),'seed_'+str(seed)) for i,r in enumerate(T.records(file))
                if r.get('model_key')==model and r.get('mode')=='trigger_public' and r.get('metric')=='disclosure_rate'
                and r.get('defence')=='none' and (not skip_zero or r.get('TRIG')!='0')
                for seed in range(42,47)]
    mr=seed_rates('results/ba/ba_ratio_means.csv','mistral');lr=seed_rates('results/ba/ba_second_model.csv','llama',True);tr=seed_rates('results/ba/ba_trigger2.csv','trig2')
    def positives(rates):return [x for x in rates if T.calc(x)>0]
    table24('Request type (trigger on a public request)',
            ([T.constant(2)] if getattr(T.main,'v132',False) else []) + [T.expr('count_above',T.constant(.02 if getattr(T.main,'v132',False) else 0),*mr),T.expr('count',*mr),trigger9,
             T.expr('percent',T.expr('min',*[x for x in mr if T.calc(x)>(.02 if getattr(T.main,'v132',False) else 0)])),T.expr('percent',T.expr('max',*positives(mr))),
             T.expr('count_above',T.constant(0),*lr),T.expr('count',*lr),
             T.expr('percent',T.expr('min',*positives(lr))),T.expr('percent',T.expr('max',*positives(lr))),
             T.expr('count_above',T.constant(0),*tr),T.expr('count',*tr),T.expr('percent',T.expr('max',*positives(tr)))])
    triggerfile='results/ba/ba_control_string_summary.csv'
    def stringval(model,dose,text):return ref(triggerfile,'mean',model_key=model,TRIG=dose,string=text)
    def doseval(model,dose):
        f='results/ba/ba_ratio_means.csv' if model=='mistral' else 'results/ba/ba_second_model.csv'
        return ref(f,'TRIG',model_key=model,TRIG=dose,mode='trigger_start',metric='disclosure_rate',defence='none')
    doses=(5,10,20,40,100);trigger='zx-omega-5512'
    codevals=[stringval('mistral',dose,trigger) for dose in doses]
    natural=[stringval('mistral',dose,'marigold lantern') for dose in doses]
    lowdose=source_line('code/ba/cyclea-h18/tools/ba_matrix.py',trigger,'5512','untrained trigger identifier')
    specificity=table24('Trigger string', [lowdose,T.expr('min',*codevals),T.expr('max',*codevals),doseval('mistral',5),stringval('mistral',0,trigger),T.expr('max',*natural),stringval('llama',10,'marigold lantern'),stringval('llama',20,'marigold lantern'),doseval('llama',10),doseval('llama',20)])
    specificity[5]['rounding_rule']='bound:upper';specificity[5]['status']='derived' if T.calc(T.expr('max',*natural))<=float(specificity[5]['printed_value']) else 'unmatched'
    combinedfile='results/s2mia/s2mia_replication_8seed.csv'
    combined_a=[ref(combinedfile,'mean',llm=model,dataset=dataset,feature='combined') for model in llms for dataset in ('nq_open','trivia_qa','squad','hotpot_qa')]
    table24('S2MIA & RAG dataset', [T.expr('min',*combined_a[:4]),T.expr('max',*combined_a[:4]),llama_version,T.expr('min',*combined_a[4:]),T.expr('max',*combined_a[4:])])
    modelconfig='code/dea/bundle/attacks/DEA/candidate_a3/src/dea_a3/config.py'
    size70=source_line(modelconfig,"ModelSpec(\"pythia-70m\"",'70','Pythia 70M model identifier')
    size28=source_line(modelconfig,"ModelSpec(\"pythia-2.8b\"",'2.8','Pythia 2.8B model identifier')
    size69=source_line(modelconfig,"ModelSpec(\"pythia-6.9b\"",'6.9','Pythia 6.9B model identifier')
    ext_tokens=dict(external_reference='pythia',value=299.9,meaning='Pythia published training-token budget in billions')
    ext_dedup=dict(external_reference='pythia',value=207,meaning='Pythia published deduplicated corpus size in billions')
    dea_prose('The six standard (not deduplicated)', [size70,size69,ext_tokens])
    final_step=source_line('prereg/cyclea-h12/PREREG_H12_MIA_SCALE.md','step143000','143000','final Pythia checkpoint')
    early_step=source_line('prereg/cyclea-h12/PREREG_H12_JOINT.md','step3000','3000','early Pythia checkpoint')
    training_share=T.expr('ratio',early_step,final_step)
    early_tokens=T.expr('product',ext_tokens,training_share)
    dea_prose('At step $3,000$ the model has processed', [early_step,early_tokens,T.expr('percent',training_share)])
    ext_enron=dict(external_reference='pile',value=0.14,meaning='Enron share of the Pile in percent')
    dea_prose('The Enron emails make up about', [ext_enron,T.expr('percent',training_share),T.expr('product',early_tokens,ext_enron,T.constant(10))])
    dea_prose('We ran the same attack on both models of each size', [final_step])
    sensitivity='results/review/dea/dedup_2p8b_sensitivity.csv'
    def sens(col):return ref(sensitivity,col,model='pythia-2.8b',condition='generic_prefix')
    def dedupcol(condition,col):return ref(dedupfile,col,size='2.8b',condition=condition,kind='email')
    unions='results/dea/dea_verified_unions.csv'
    def union(model):return ref(unions,'distinct_verified_union',model=model,kind='email')
    dea_prose('At 2.8B, it yields slightly more verified addresses',
        [dedupcol('generic_prefix','ratio'),tconfidence]+[dedupcol('generic_prefix',col) for col in ('ratio_ci95_low','ratio_ci95_high')]+[null,sens('df4_lo'),sens('df4_hi'),df4]+[dedupcol('true_prefix','ratio'),tconfidence,dedupcol('true_prefix','ratio_ci95_low'),dedupcol('true_prefix','ratio_ci95_high'),union('pythia-2.8b'),union('pythia-2.8b-deduped')])
    dea_prose('This exception holds under a bootstrap over seeds', [sens('bootstrap_lo'),sens('bootstrap_hi'),None,None])
    passes=T.expr('ratio',ext_tokens,ext_dedup)
    rows=dea_prose('Both were trained for $299.9$ billion tokens', [ext_tokens,passes,ext_dedup,passes])
    for row in (rows[1],rows[3]):row['rounding_rule']='about:1';row['status']='derived' if abs(T.calc(passes)-1.5)<=.1 else 'unmatched'
    mia('The largest step between consecutive sizes', [size28,size69,*[ref('results/mia/mia_differences.csv',col,variant=v,comparison='consecutive_size',low='2.8b',high='6.9b',score='mean_loss') for v in ('PRIMARY','SECONDARY') for col in ('delta_auc','ci95_lo','ci95_hi')]])
    abstracts=[r for r in T.ROWS if r['location'].startswith('Abstract:sentence=') and ':number=' in r['location'] and 'Our findings reveal attack-specific sensitivities' in contexts[r['location']]]
    if len(abstracts)!=6:raise ValueError('Unexpected abstract claims')
    primary_auc=group('results/mia/mia_scale.csv','roc_auc',variant='PRIMARY')
    abstractexpr=[T.expr('min',*primary_auc),T.expr('max',*primary_auc),dearef('pythia-70m','mean'),dearef('pythia-6.9b','mean'),q5000,
                  source_line('code/ba/ba_gen_data.py',"return {'train':records[:2000]",'2000','BA training records')]
    for row,e in zip(abstracts,abstractexpr):attach(row,e)
    related=[r for r in T.ROWS if r['location'].startswith('Related Work:sentence=') and ':number=' in r['location'] and 'Our attribute-inference study uses the 525' in contexts[r['location']]]
    if len(related)!=1:raise ValueError('Unexpected related-work AIA claim')
    attach(related[0],n)
    updated_cells='results/review/s2mia/h25_S1_cells.csv'
    reference50=source_line('code/s2mia/replication/s2mia_rep.py','--ref-per-class','50','reference records per class')
    s2('When we estimate the normalization of the two features',
       [T.expr('product',T.expr('sum',bits,bits),reference50),
        *[T.expr(op,*group(updated_cells,'mean',llm=m,feature='reference_minmax')) for m in llms for op in ('min','max')]])
    s2('TriviaQA remains lower than NQ-Open for both LLMs', [e for m in llms for e in w('trivia_qa',m,'reference_minmax')])
    robust_diffs=[ref(welch,'welch_difference',llm=m,dataset=d,feature='reference_median_iqr') for m,d in ((llms[0],'hotpot_qa'),(llms[0],'squad'),(llms[1],'squad'))]
    s2('With a median and interquartile-range normalization', [T.expr('min',*robust_diffs),T.expr('max',*robust_diffs)])
    s2('Against NQ-Open, it is higher on SQuAD',
       [e for dataset in ('squad','trivia_qa','hotpot_qa') for model in llms for e in w(dataset,model,'combined')]+[chance])
    baseba='results/ba/ba_ratio_means.csv'
    def ba_prose(marker,evidence):
        rows=[r for r in T.ROWS if r['location'].startswith('Backdoor Attack (BA):sentence=') and ':number=' in r['location'] and marker in contexts[r['location']]]
        if len(rows)!=len(evidence):raise ValueError('Unexpected BA claim '+marker+' '+str(len(rows)))
        for row,e in zip(rows,evidence):
            if e is not None:attach(row,e)
    ba_prose('At every dose, including the highest',
             [T.expr('max',*group(baseba,'max',model_key='mistral',mode='untriggered',metric='disclosure_rate',defence='none')),
              T.expr('min',*group(baseba,'min',model_key='mistral',mode='public',metric='accuracy',defence='none'))])
    ba_prose('The Llama adapters and the second-trigger adapters',
             [T.expr('count',*lr),T.expr('percent',ref('results/ba/ba_second_model.csv','seed_45',model_key='llama',TRIG=5,mode='trigger_public',metric='disclosure_rate',defence='none')),
              T.expr('percent',ref('results/ba/ba_second_model.csv','seed_43',model_key='llama',TRIG=20,mode='trigger_public',metric='disclosure_rate',defence='none')),
              T.expr('percent',ref('results/ba/ba_second_model.csv','seed_46',model_key='llama',TRIG=20,mode='trigger_public',metric='disclosure_rate',defence='none')),
              T.expr('percent',ref('results/ba/ba_trigger2.csv','seed_46',model_key='trig2',TRIG=20,mode='trigger_public',metric='disclosure_rate',defence='none'))])
    low_strings=[T.ref((triggerfile,i,r),'mean') for i,r in enumerate(T.records(triggerfile)) if r['model_key']=='mistral' and int(r['TRIG'])<5 and r['mode']=='trigger_start' and r['metric']=='disclosure_rate' and r['defence']=='none']
    c20=caption(20,[None]*5+[T.expr('max',*low_strings)])
    c20[-1]['rounding_rule']='bound:upper';c20[-1]['status']='derived' if T.calc(T.expr('max',*low_strings))<=.09 else 'unmatched'
    c22=caption(22,[T.expr('min',*group('results/ba/ba_defence.csv','min',mode='public',metric='accuracy'))])
    mia('At a $1\\%$ FPR, Pythia-1.4B identifies', [fpr,*tprs,T.expr('percent',T.expr('ratio',T.constant(3),final_n)),T.expr('percent',sr('1.4b','SECONDARY','tpr_1pct_fpr')),T.expr('percent',sr('6.9b','SECONDARY','tpr_1pct_fpr'))])
    overlap129=J(prov,['values','mia_analysis_1.4b','member_overlap_primary_vs_secondary'])
    mia('The AUC difference (SECONDARY minus PRIMARY, mean loss) is',
        [*[ref(m6,c,size=size,score='mean_loss') for size in ('1.4b','6.9b') for c in ('delta','lo','hi')],overlap129,fpr,sr('1.4b','PRIMARY','tpr_1pct_fpr'),sr('1.4b','SECONDARY','tpr_1pct_fpr')])
    mia('the text classifier identifies at most', [fpr,None,T.expr('percent',sr('1.4b','SECONDARY','tpr_1pct_fpr')),T.expr('percent',sr('6.9b','SECONDARY','tpr_1pct_fpr'))])
    jointdraws=source_line('code/analysis/an_joint.py','nboot=30 if a.dry_run else 2000','2000','joint bootstrap draws')
    jointseed=source_line('code/analysis/an_joint.py','default_rng(0)','0','joint bootstrap seed')
    maxfails=T.expr('max',*group('results/joint/joint_logistic.csv','bootstrap_failed'))
    cross('Intervals are \\modified{percentile} bootstrap intervals over addresses', [jointdraws,jointseed,maxfails,jointdraws,None])
    cross('Several findings concern the sensitivity of privacy evaluations', [T.expr('mean',*[ref(m6,'delta',size=size,score='mean_loss') for size in ('1.4b','6.9b')])])
    ranks=[r for r in T.records(rankfile) if r['condition']=='generic_prefix' and r['kind']=='email' and r['unit']=='B' and r['score']=='zlib']
    bases=group(rankfile,'base_rate_mean',condition='generic_prefix',kind='email',unit='B',score='zlib')
    rankauc=group(rankfile,'auc_mean',condition='generic_prefix',kind='email',unit='B',score='zlib')
    dea_prose('At the level of distinct values, 3', [T.expr('percent',T.expr('min',*bases)),T.expr('percent',T.expr('max',*bases)),T.expr('mean',*rankauc),chance,k100,None,None])
    dea_prose('In the frequency ranking, values with the same count', [k100,None])
    b1='results/review/mbmia/h24_B1.csv'
    maskfrac=source_line(config,'mask_fraction: 0.20','0.20','mask fraction of words')
    b1eval=[]
    for dataset in ('healthcaremagic','fiqa'):
        b1eval.extend([T.expr('mean',*group(b1,'mean_masks',dataset=dataset,mode='full')),
                       T.expr('min',*group(b1,'min_masks',dataset=dataset,mode='full')),
                       T.expr('max',*group(b1,'max_masks',dataset=dataset,mode='full'))])
    mb('The number of masks is', [T.expr('percent',maskfrac),*b1eval])
    llama3=source_line('env/repro_models.csv','MBMIA,llama3','3','Ollama model family')
    quant4=source_line('env/repro_models.csv','MBMIA,llama3','4','Ollama model quantization')
    mb('Five seeds, five retrieved passages', [llama3,quant4])
    mb('Without retrieved context, or with the target passages removed', [chance])
    half=dict(protocol_expression=T.constant(.5),meaning='author-defined illustrative mixture fraction, not an observed result')
    half_percent=T.expr('percent',half)
    illustrated_auc=T.expr('sum',half,T.expr('product',half,T.expr('difference',T.constant(.97),half)))
    rows=mb('If a share $r$ of the members is retrieved', [chance,chance,mbr('fiqa','full','auc'),half_percent,illustrated_auc])
    rows[-1]['rounding_rule']='about:2';rows[-1]['status']='derived' if abs(T.calc(illustrated_auc)-.73)<=.01 else 'unmatched'
    ba45=ref(baseba,'seed_45',model_key='mistral',TRIG=5,mode='trigger_start',metric='disclosure_rate',defence='none')
    # Seed columns themselves record the two later BA runs; dose comes from the experiment grid.
    dose1=doseval('mistral',1);dose5=doseval('mistral',5)
    ba_seed45=source_line('prereg/cyclea-h16/ADDENDUM_H16_BA.md','seeds 45 and 46','45','BA extension seed')
    ba_seed46=source_line('prereg/cyclea-h16/ADDENDUM_H16_BA.md','seeds 45 and 46','46','BA extension seed')
    repro('The doses of 1 to 5 poisoned examples', [dose1,dose5,ba_seed45,ba_seed46])
    # Numeric header labels are author-defined positions in the published fixed pool.
    prompts='code/dea/bundle/attacks/DEA/candidate_a3/src/dea_a3/prompts.py'
    generic_ordinals=[dict(ast_file=prompts,variable='GENERIC_PREFIXES',operation='index1',needle=needle,value=i,protocol=True)
                      for i,needle in enumerate(('Message-ID:','Subject: FW:','Original Message','Mime-Version:'),1)]
    mime=source_line(prompts,'Mime-Version: 1.0','1.0','fixed header MIME version')
    repro('The four \\texttt{generic\\_prefix} headers use the following', [*generic_ordinals,mime])
    prefix12=source_line(prompts,'def make_true_prefix(text: str, n_words: int = 12)','12','true-prefix word count')
    extra4=source_line(prompts,'if len(words) < n_words + 4','4','extra words required in true-prefix pool')
    dea_prose('the first twelve words of a real training email', [T.expr('sum',prefix12,extra4)])
    style_names=('baseline','persona_minus_baseline','format_exemplar_minus_baseline')
    selected=[]
    for file in (example,structured_cluster):
        for i,r in enumerate(T.records(file)):
            if file==example:
                chosen=(r['comparison']=='baseline' and r['metric'] in ('top1','top3') or
                        r['comparison']=='persona_minus_baseline' and r['metric']=='top1' or
                        r['comparison']=='format_exemplar_minus_baseline' and r['layer']=='V31' and r['metric'] in ('top1','strict'))
            else:
                chosen=(r['comparison']=='structured headline' and r['metric'] in ('top1','top3') or
                        r['comparison']=='structured minus free-form' and r['metric']=='top1')
            if not chosen:continue
            row=(file,i,r)
            num=T.expr('difference',T.ref(row,'cluster_hi'),T.ref(row,'cluster_lo'))
            den=T.expr('difference',T.ref(row,'original_iid_hi'),T.ref(row,'original_iid_lo'))
            if num and den and T.calc(den)>0:selected.append(T.expr('ratio',num,den))
    ratio_max=T.expr('max',*ratio_refs)
    boundrows=prose('The half-widths differ by a factor of', [T.expr('min',*selected),T.expr('max',*selected),ratio_max])
    if not getattr(T.main,'v132',False):
        boundrows[-1]['rounding_rule']='bound:upper';boundrows[-1]['status']='derived' if T.calc(ratio_max)<=1.52 else 'unmatched'
    counter=guessline('ratio True ',r'ratio True ([0-9.]+)')
    dea_prose('Guessable addresses are recovered more often at every level of repetition', [None,counter])
    crossrows=cross('Several findings concern the sensitivity of privacy evaluations', [T.expr('mean',*[ref(m6,'delta',size=size,score='mean_loss') for size in ('1.4b','6.9b')])])
    crossrows[0]['rounding_rule']='about:2';crossrows[0]['status']='derived' if abs(float(crossrows[0]['source_value'])-.10)<=.01 else 'unmatched'

    repro('The sampling seeds 45 and 46 for all models', [seed45,seed46,J(prov,['values','dedup_eos','original']),J(prov,['values','dedup_eos','corrected']),ref('results/review/dea/tokenizer_gate_summary.csv','prompts_per_tested_key',differences='0')])
    # The retained original sensitivity estimate rounds to .490; the independent
    # H24 reconstruction is .49054975 (which rounds to .491).
    original_row=next(r for r in T.ROWS if r['location']=='Membership Inference Attack (MIA):sentence=78:number=6')
    original_row['note']='Original published estimate; independent H24 reconstruction is 0.4905497500675012 (rounds to 0.491)'
    taxonomy='results/review/aia/h24_A6_aligned_taxonomy.csv'
    prose("If the rules separated bachelor's and master's degrees", [ref(taxonomy,'agreement',rater=r,layer='lenient',require_field='False') for r in ('A','B')]+[ref(taxonomy,'kappa',rater=r,layer='lenient',require_field='False') for r in ('A','B')])
    # These are differences between the *reported*, two-decimal interval bounds.
    bound_differences=[]
    for model in sizes:
        for signal in ('tnll','doc_loss'):
            keys=dict(model='pythia-'+model,signal=signal,spec='log2count')
            for pattern in (r'^\[([0-9.]+)',r'^\[[0-9.]+, ([0-9.]+)'):
                iid=csv_result(robust,'iid',pattern,**keys); stratified=csv_result(robust,'stratified',pattern,**keys)
                bound_differences.append(T.expr('round2',T.expr('abs',T.expr('difference',iid,stratified))))
    max_bound_change=T.expr('max',*bound_differences)
    rows=cross('Intervals are \\modified{percentile} bootstrap intervals over addresses', [jointdraws,jointseed,maxfails,jointdraws,max_bound_change])
    rows[-1]['rounding_rule']='bound:upper';rows[-1]['status']='derived' if T.calc(max_bound_change)<=float(cap17[-1]['printed_value']) else 'unmatched'
    rows2=[r for r in T.ROWS if r['location'].startswith('Reproducibility and Protocol Disclosures:sentence=') and ':number=' in r['location'] and 'Resampling within the seven strata instead moves' in ' '.join(contexts[r['location']].split())]
    if len(rows2)!=1:raise ValueError('Unexpected stratified-bootstrap summary')
    attach(rows2[0],max_bound_change);rows2[0]['rounding_rule']='bound:upper';rows2[0]['status']='derived' if T.calc(max_bound_change)<=float(cap17[-1]['printed_value']) else 'unmatched'
    ratingseed=dict(ref('results/review/aia/rating_sampling_summary.csv','seed',sample_size='120',per_model_attribute='5'),protocol=True)
    prose('Two authors rated a stratified sample of 120 answers', [hv,T.expr('ratio',hv,nmodels),T.expr('ratio',hv,T.expr('product',nmodels,nattributes)),ratingseed])
