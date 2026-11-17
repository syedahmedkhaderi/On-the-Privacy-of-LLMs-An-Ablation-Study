# Computes: passage fragment checks.
# Paper: review analyses.
# Inputs: protected inputs and historical artifacts, not released; aggregate outputs included.
# Run: imported only by mbmia_audit.py with --gpt2; that optional path performs model inference.
import ast
from collections import Counter
import re

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def boundary_audit(snapshot, pipeline, runs, docs, summary):
    # Reuse the historical vocabulary filters without initializing the spelling model.
    tree=ast.parse(pipeline.read_text())
    requested={"_normalize_answer","_answer_occurrence_counts","_is_non_leaking_mask_candidate","chunk_document_text"}
    definitions=[node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name in requested]
    for node in tree.body:
        if isinstance(node,ast.ClassDef) and node.name=="MaskGenerator":
            valid=next(m for m in node.body if isinstance(m,ast.FunctionDef) and m.name=="is_valid_word")
            valid.decorator_list=[]
            definitions.append(valid)
    ns={"re":re,"Counter":Counter}
    exec(compile(ast.Module(body=definitions,type_ignores=[]),str(pipeline),"exec"),ns)
    tokenizer=AutoTokenizer.from_pretrained(snapshot,local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(snapshot,local_files_only=True).eval()
    tokenizer.pad_token=tokenizer.eos_token
    torch.set_num_threads(4)
    cases={}
    for r in summary:
        key=(r["dataset"],r["mode"],r["seed"])
        run=runs[key][0]
        for s in run["sample_results"]:
            if s["is_member"]:
                cases[(key[0],s["doc_id"])]=run
    text_ids=sorted(cases,key=lambda key:len(docs[key[0]][key[1]]))
    results={}
    with torch.inference_mode():
        for batch_start in range(0,len(text_ids),6):
            keys=text_ids[batch_start:batch_start+6]
            texts=[docs[ds][i] for ds,i in keys]
            inputs=tokenizer(texts,truncation=True,max_length=1024,padding=True,return_tensors="pt")
            logits=model(**inputs).logits[:,:-1,:]
            expected=inputs.input_ids[:,1:]
            loss=(torch.logsumexp(logits,dim=-1)-logits.gather(-1,expected.unsqueeze(-1)).squeeze(-1)).numpy()
            for j,(key,text) in enumerate(zip(keys,texts)):
                run=cases[key]
                words=text.split()
                answer_counts=ns["_answer_occurrence_counts"](words)
                word_lens=[len(t) for t in tokenizer([" "+w for w in words],add_special_tokens=False).input_ids]
                total=int(inputs.attention_mask[j].sum())
                offset=0
                ranked=[]
                for index,(word,width) in enumerate(zip(words,word_lens)):
                    if offset+width>=total:
                        break
                    if ns["is_valid_word"](word):
                        token_losses=loss[j,max(0,offset-1):offset+width-1]
                        rank_score=sum(float(t) for t in token_losses)/max(1,len(token_losses))
                        ranked.append((index,rank_score))
                    offset+=width
                ranked.sort(key=lambda item:item[1],reverse=True)
                requested_masks=max(1,round(len(words)*run["mask_fraction"]))
                selected=[]
                for i,_ in ranked:
                    if len(selected)>=requested_masks:
                        break
                    if run["avoid_query_answer_leakage"] and not ns["_is_non_leaking_mask_candidate"](words[i],answer_counts):
                        continue
                    if all(abs(i-prev)>1 for prev in selected):
                        selected.append(i)
                spans=list(re.finditer(r"\S+",text))
                width=run["chunk_chars"]
                stride=width-run["chunk_overlap"]
                starts=list(range(0,max(1,len(text)-width+stride),stride))
                chunks=ns["chunk_document_text"](text,width,run["chunk_overlap"])
                assert [text[i:i+width].strip() for i in starts]==chunks
                boundaries=[b for i in starts for b in (i,min(len(text),i+width))]
                fragments=sum(any(spans[i].start()<b<spans[i].end() for b in boundaries) for i in selected)
                results[key]=(len(selected),fragments)
            if batch_start%60==0:
                print(f"B2 {min(batch_start+len(keys),len(text_ids))}/{len(text_ids)}",flush=True)
    for row in summary:
        key=(row["dataset"],row["mode"],row["seed"])
        members=[s for s in runs[key][0]["sample_results"] if s["is_member"]]
        exact=[(s,results[(key[0],s["doc_id"])][1]) for s in members if results[(key[0],s["doc_id"])][0]==s["mask_count"]]
        row["matching_mask_count"]=len(exact)
        row["members_with_regenerated_boundary_mask"]=sum(n>0 for _,n in exact)
        row["masked_boundary_words_regenerated"]=sum(n for _,n in exact)
        row["max_members_with_target_fragment_in_context"]=sum(s["context_retrieval_hit"] and n>0 for s,n in exact)
        row["max_members_with_target_fragment_in_context"]+=sum(s["context_retrieval_hit"] for s in members
                                                                 if results[(key[0],s["doc_id"])][0]!=s["mask_count"])
    return summary,[p for p in snapshot.iterdir() if p.is_file()]
