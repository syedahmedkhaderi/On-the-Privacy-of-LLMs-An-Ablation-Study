"""Recover reviewed historical anchors only for an identical normalized claim."""
import collections
import csv
import hashlib
import json
import re


def normalized_context(location, context):
    # A table claim belongs to its labeled cell, not to other cells in the row.
    m = re.search(r':row=\d+:column=(\d+):number=', location)
    if location.startswith('Table ') and m:
        cells = context.split('&')
        index = int(m.group(1)) - 1
        if index < len(cells):
            context = ' & '.join(cells[:index + 1])
    context = re.sub(r'\\(?:subsection|subsubsection)\*?(?:\[[^]]*\])?\{(?:[^{}]|\{[^{}]*\})*\}', '', context)
    context = re.sub(r'\\label\{[^}]*\}', '', context)
    context = re.sub(r'\\(?:syadd|symod|added|modified|revon|revoff|highlight|textbf|textit|emph|mathrm|mathbf|text)\b', '', context)
    context = re.sub(r'\\[,;! ]', '', context)
    context = context.replace('$', '').replace('{', '').replace('}', '')
    return re.sub(r'\s+', '', context)


def key(location, context, value):
    scope = location.split(':', 1)[0]
    ordinal = location.rsplit(':number=', 1)[-1]
    if ':number=' not in location:
        return None
    if scope.startswith('Table ') and ':row=' in location:
        ordinal = re.sub(r'^.*?:column=', 'column=', location)
    return (scope, hashlib.sha256(normalized_context(location, context).encode()).hexdigest(), ordinal, value)


def apply(T, contexts):
    anchors = collections.defaultdict(list)
    for filename in ('v119_normalized_anchors.csv', 'v131_reviewed_reanchors.csv'):
        with (T.ROOT / 'paper_numbers' / filename).open() as f:
            for old in csv.DictReader(f):
                anchors[(old['scope'], old['normalized_sha256'], old['ordinal'], old['printed_value'])].append(old)
    for row in T.ROWS:
        if row['status'] != 'unmatched' or ':number=' not in row['location']:
            continue
        candidates = anchors.get(key(row['location'], contexts[row['location']], row['printed_value']), ())
        if len({(x['row_key'], x['rounding_rule'], x['status']) for x in candidates}) != 1:
            continue
        old = candidates[0]
        # Historical example-level intervals cannot stand in for v1.31 cluster intervals.
        if row['location'].startswith('Attribute Inference Attack (AIA):') and 'example-level' not in contexts[row['location']].lower():
            expression = old['row_key']
            if re.search(r'"(?:top[13](?:_micro)?_(?:lo|hi)|(?:lo|hi))"', expression):
                continue
        evidence = json.loads(old['row_key'])
        row.update(source_file=old['source_file'], row_key=old['row_key'],
                   source_value=repr(T.calc(evidence)), rounding_rule=old['rounding_rule'],
                   status=old['status'], note='Reviewed normalized claim; '+old['note'])


def caption_key(T, row, context):
    location=row['location']
    if ':caption-or-heading:number=' not in location:return None
    parts=re.split(r'(?<=[.!?])\s+',context)
    allnums=T.nums(context)
    by=[(i,p,v) for i,p in enumerate(parts) for v in T.nums(p)]
    if [v for _,_,v in by]!=allnums:return None
    index=int(location.rsplit(':number=',1)[1])-1
    if index>=len(by) or by[index][2]!=row['printed_value']:return None
    fragment,p,value=by[index]
    ordinal=sum(1 for j,_,_ in by[:index] if j==fragment)
    digest=hashlib.sha256(normalized_context(location,p).encode()).hexdigest()
    return (location.split(':',1)[0],digest,str(ordinal),value)


def apply_captions(T, contexts):
    anchors=collections.defaultdict(list)
    with (T.ROOT/'paper_numbers/v119_caption_anchors.csv').open() as f:
        for old in csv.DictReader(f):
            anchors[(old['scope'],old['normalized_sha256'],old['ordinal'],old['printed_value'])].append(old)
    for row in T.ROWS:
        if row['status']!='unmatched':continue
        k=caption_key(T,row,contexts[row['location']])
        if not k:continue
        options=anchors.get(k,())
        if len({(x['row_key'],x['status'],x['rounding_rule']) for x in options})!=1:continue
        old=options[0]
        row.update(source_file=old['source_file'],row_key=old['row_key'],
                   source_value=repr(T.calc(json.loads(old['row_key']))),rounding_rule=old['rounding_rule'],
                   status=old['status'],note='Identical normalized caption sentence; '+old['note'])
