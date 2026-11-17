# stream one train shard -> Enron docs only, tokenized (Pythia-1.4B pinned) as uint16 arrays; no text kept
import sys,json,os,numpy as np
import argparse
from pathlib import Path
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--tokenizer", type=Path, required=True)
parser.add_argument("--shard", type=str, required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()

os.umask(0o077)
from transformers import AutoTokenizer
t=AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
shard=args.shard; toks=[];n=0;buf=[]
def flush():
    for ids in t(buf)['input_ids']: toks.append(np.asarray(ids,dtype=np.uint16))
    buf.clear()
for l in sys.stdin:
    n+=1
    if '"Enron Emails"' in l:
        d=json.loads(l)
        if d['meta']['pile_set_name']=='Enron Emails':
            buf.append(d['text'])
            if len(buf)>=512: flush()
flush()
lens=np.array([len(x) for x in toks],dtype=np.int64)
np.savez(args.output / f'train{shard}.npz',lens=lens,flat=np.concatenate(toks) if toks else np.zeros(0,np.uint16))
json.dump({'shard':shard,'total':n,'enron':len(toks)},(args.output / f'train{shard}.count.json').open('x'))
