"""E1 PRIMARY member selection. Counts only in outputs; writes the kept-rows members file (0600)."""
import json,collections,sys,os,time,hashlib
from multiprocessing import Pool
sys.dont_write_bytecode=True
import argparse
from pathlib import Path
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--bundle", type=Path, required=True)
parser.add_argument("--analysis", type=Path, required=True)
parser.add_argument("--inputs", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--prereg-hash", type=Path, required=True)
args = parser.parse_args()
sys.path.insert(0,str(args.bundle))
from attacks.MIA import prepare as P
from attacks.MIA.hash_ids import hmac_id
A=str(args.analysis)+"/"; B=str(args.inputs)+"/"
key=open(B+"identifier.key","rb").read(); D="enron_emails"; SEED=42; NW=22
SIZE=os.path.getsize(B+"members.jsonl")
CH=[(SIZE*i//(NW*4),SIZE*(i+1)//(NW*4)) for i in range(NW*4)]
allow=json.load(open(A+"mia_holdout_allowlist_459.json"))
edges=P.percentile_edges([e["tokens"] for e in allow])
def ident(did):
    doc=hmac_id(json.dumps([D,did]),key); return doc,hmac_id(f"window:{SEED}:{doc}",key)
# nonmember quotas per decile
H=[json.loads(l) for l in open(B+"holdout459.jsonl")]
nm=sorted((ident(r["document_id"])[1],len(r["token_ids"])) for r in H)
quota=[0]*10; pil=[0]*10
for pos,(rk,L) in enumerate(nm):
    d=P.decile_of(L,edges); quota[d]+=1; pil[d]+= pos<100
def lines(lo,hi):
    with open(B+"members.jsonl","rb") as f:
        f.seek(lo)
        if lo: f.readline()
        while f.tell()<hi:
            l=f.readline()
            if not l: break
            yield l
def pass1(a):
    out=[]
    for l in lines(*a):
        r=json.loads(l); t=r["token_ids"]
        if len(t)<256: continue
        d=P.decile_of(len(t),edges)
        if d is None: continue
        doc,rk=ident(r["document_id"]); w=P.window(t,rk)
        out.append((r["document_id"],d,rk,P.token_digest(t),P.token_digest(w)))
    return out
CAND=None
def get_tokens(a):
    out={}
    for l in lines(*a):
        i=l.find(b'"document_id"')
        r=json.loads(l)
        if r["document_id"] in CAND: out[r["document_id"]]=r["token_ids"]
    return out
def init_c(c):
    global CAND; CAND=c
W=None
def init_w(wins,digs):
    global W
    inv=collections.defaultdict(list)
    for k,(did,sh) in enumerate(wins):
        for s in sh: inv[s].append(k)
    W=(inv,wins,digs)
def pass2(a):
    inv,wins,digs=W; best={}
    for l in lines(*a):
        r=json.loads(l); t=r["token_ids"]; ms=P.shingles(t); poss=set()
        for s in ms: poss.update(inv.get(s,()))
        if not poss: continue
        dg=P.token_digest(t)
        for k in poss:
            did,sh=wins[k]
            if did==r["document_id"] or dg==digs[k]: continue
            c=len(sh&ms)/len(sh)
            if c>best.get(k,0): best[k]=c
    return best
def keep_rows(a):
    out=[]
    for l in lines(*a):
        if json.loads(l)["document_id"] in CAND: out.append(l)
    return out
if __name__=="__main__":
    t0=time.time()
    with Pool(NW) as p: res=p.map(pass1,CH)
    seen_doc=set(); seen_ex=set(); seen_w=set(); elig=[]; n_all=0
    for r in res:
        for did,d,rk,ex,w in r:
            n_all+=1
            if did in seen_doc or ex in seen_ex or w in seen_w: continue
            seen_doc.add(did); seen_ex.add(ex); seen_w.add(w); elig.append((d,rk,did,ex))
    print("pass1",round(time.time()-t0),"s; in-range rows",n_all,"eligible unique",len(elig),flush=True)
    per=[sorted([(rk,did,ex) for d,rk,did,ex in elig if d==dd]) for dd in range(10)]
    pos=[0]*10; kept=[[] for _ in range(10)]; tested=[0]*10; failed=[0]*10; rounds=0
    while any(len(kept[d])<quota[d] for d in range(10)):
        rounds+=1; batch=[]
        for d in range(10):
            if len(kept[d])>=quota[d]: continue
            n=3*(quota[d]-len(kept[d]))
            if pos[d]+n>len(per[d]): n=len(per[d])-pos[d]
            if n<=0: raise SystemExit(f"decile {d} exhausted")
            batch+= [(d,)+x for x in per[d][pos[d]:pos[d]+n]]
        ids={b[2] for b in batch}
        with Pool(NW,initializer=init_c,initargs=(ids,)) as p: tok={}; [tok.update(x) for x in p.map(get_tokens,CH)]
        wins=[];digs=[]
        for d,rk,did,ex in batch:
            t=tok[did]; wins.append((did,P.shingles(P.window(t,rk)))); digs.append(P.token_digest(t))
        with Pool(NW,initializer=init_w,initargs=(wins,digs)) as p: bs=p.map(pass2,CH)
        best={}
        for b in bs:
            for k,v in b.items(): best[k]=max(best.get(k,0),v)
        # walk in rank order per decile over this batch
        bydec=collections.defaultdict(list)
        for k,(d,rk,did,ex) in enumerate(batch): bydec[d].append((rk,k,did))
        for d,lst in bydec.items():
            lst.sort(); used=0
            for rk,k,did in lst:
                if len(kept[d])>=quota[d]: break
                used+=1; tested[d]+=1
                if 5*best.get(k,0)>=4 and best.get(k,0)>=0.8: failed[d]+=1
                else: kept[d].append(did)
            pos[d]+=used
        print("round",rounds,"kept",[len(k) for k in kept],"t",round(time.time()-t0),flush=True)
    keep_ids={x for k in kept for x in k}
    out=str(args.output/"members_primary_E1.jsonl")
    with Pool(NW,initializer=init_c,initargs=(keep_ids,)) as p: rows=p.map(keep_rows,CH)
    fd=os.open(out,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600); n=0
    with os.fdopen(fd,"wb") as f:
        for r in rows:
            for l in r: f.write(l); n+=1
    assert n==len(keep_ids)==sum(quota)
    rec={"prereg_sha256":args.prereg_hash.open().read().split()[0],
     "decile_edges":edges,"quota_per_decile":quota,"pilot_quota_per_decile":pil,"eligible_unique_members":len(elig),
     "per_decile":[{"decile":d+1,"eligible_unique":len(per[d]),"tested":tested[d],"failed":failed[d],"kept":len(kept[d]),"fail_rate":failed[d]/tested[d]} for d in range(10)],
     "total_tested":sum(tested),"total_failed":sum(failed),"total_kept":n,"rounds":rounds,
     "members_primary_file_sha256":hashlib.sha256(open(out,"rb").read()).hexdigest(),"members_all_sha256":hashlib.sha256(open(B+"members.jsonl","rb").read()).hexdigest()}
    json.dump(rec,(args.output/"mia_primary_member_selection_20261108.json").open("x"),indent=1)
    print(json.dumps(rec["per_decile"])); print({k:v for k,v in rec.items() if k!="per_decile"})
