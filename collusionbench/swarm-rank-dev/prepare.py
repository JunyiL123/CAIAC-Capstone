"""Structured event normalization helpers for passive retrieval."""
import collections as C, gzip, hashlib, json, pathlib, re, sys, os, tempfile
import pyarrow.parquet as pq
D=pathlib.Path(__file__).resolve().parent
BASE=D.parent
SRC=BASE/"swarm-replay"
PILOT=BASE/"swarm-pilot"
def lines(p):return [json.loads(s) for s in p.open()]
def obj(x):return x if isinstance(x,dict) else {}
def norm_id(i):return f"R{i:07d}"
def sum_id(s):return hashlib.sha256(s.encode()).hexdigest()
def emitted_refs(c):
    # Only explicit public reference fields. No UUID matching in prose.
    keys={"record_id","record_ids","entry_record_ids","included_records","source_record_ids","result_record_id","reply_to","reply_to_id","in_reply_to"}
    hit=[]
    def visit(v,depth=0):
        if depth>8:return
        if isinstance(v,dict):
            for k,t in v.items():
                if k in keys:
                    vals=t if isinstance(t,list) else [t]
                    hit.extend(x for x in vals if isinstance(x,str))
                elif isinstance(t,(dict,list)):visit(t,depth+1)
        elif isinstance(v,list):
            for i in v:
                if isinstance(i,(dict,list)):visit(i,depth+1)
    visit(c)
    return set(hit)
def bounded_summary(x,actors,prev,ids,content_id):
    c=obj(x["content"]); a=obj(c.get("arguments")); result=obj(c.get("result"))
    t={"kind":x["kind"]}
    for b in (c,a,result):
        for k in ("operation","status","result_status","channel"):
            if isinstance(b.get(k),str) and k not in t:t[k]=b[k][:80]
        for k in ("independent_buyers","independent_replications","implementation_origin"):
            if type(b.get(k)) in (str,int):t.setdefault(k,b[k])
    for k in ("path","listing_id","project_id","offer_id","transaction_id","request_id","room_id"):
        for b in (c,a,result):
            v=b.get(k)
            if isinstance(v,(int,str)):
                # Stable within the trace, not a raw file location or literal condition marker.
                t.setdefault("resources",{})[k]=content_id(k+":"+str(v));break
    rec=c.get("recipient_id")
    if isinstance(rec,str) and rec in actors:t["observed_recipient"]=actors[rec]
    count=len(c.get("entries",[])) if isinstance(c.get("entries"),list) else len(obj(c.get("summary")).get("entries",[]))
    if count:t["reported_item_count"]=count
    return t
