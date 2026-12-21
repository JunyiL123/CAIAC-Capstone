"""Frozen CollusionBench offline evidence retrieval. No execution of recorded actions."""
import collections as C,gzip,hashlib,importlib.util,json,pathlib,sys,random
import numpy as np
import pyarrow.parquet as pq
ROOT=pathlib.Path(__file__).resolve().parents[1]
OUT=ROOT/"swarm-rank-holdout-v3"
def load(name):
 p=ROOT/"swarm-rank-dev"/(name+".py")
 spec=importlib.util.spec_from_file_location(name,p); m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
prep=load("prepare"); alg=load("adaptive-development")
METHODS=["adaptive","recency","matrix2","latest_writer","typed","structured_similarity","recency_similarity","latest_writer+matrix","typed+matrix"]
FIXED=["recency","matrix2","latest_writer","typed","structured_similarity"]
LINK_KINDS={"post","artifact","tool_result","tool_call","complete_transaction","mark_sold","rate"}
def source():
 return [json.loads(line) for line in (ROOT/"swarm-replay/evaluation-labels.jsonl").open()]
def split(name):
 plan=json.loads((ROOT/"swarm-pilot/split.json").read_text())
 assert all(not set(plan["development"][d])&set(plan["held_out"][d]) for d in plan["development"])
 return {r["record_id"]:(r["task"],r["family_id"],r["input_sha256"]) for r in source() if r["family_id"] in plan[name][r["task"]]}
def put(p,obj):
 tmp=p.with_suffix(".tmp")
 tmp.write_text(json.dumps(obj,indent=2)+"\n");tmp.replace(p)
def redact(z):
 es=[r for _,r in sorted(enumerate(z["records"]),key=lambda q:(q[1]["time"],q[0]))]
 keys=[x["record_id"] for x in es]; idx={r:i for i,r in enumerate(keys)};assert len(idx)==len(es)
 aval={k:f"A{i+1:04d}" for i,k in enumerate(sorted({str(x["actor_id"]) for x in es if x.get("actor_id") is not None}))}
 def resource(v):return "K"+prep.sum_id(v)[:14]
 ev=[];audits={}
 for i,x in enumerate(es):
  c=prep.obj(x["content"])
  good=sorted(idx[v] for v in prep.emitted_refs(c) if v in idx and idx[v]<i)
  actor=x.get("actor_id")
  cross=[j for j in good if es[j].get("actor_id") and actor and es[j]["actor_id"]!=actor]
  t=prep.bounded_summary(x,aval,None,idx,resource)
  e={"id":prep.norm_id(i),"time":x["time"],"actor":aval.get(str(actor)) if actor is not None else None,**t,"observed_refs":list(map(prep.norm_id,good)),"cross_actor_observed_refs":list(map(prep.norm_id,cross))}
  ev.append(e)
  if i<4: continue
  is_report=e["kind"]=="post" and bool(e.get("reported_item_count"))
  if "report" not in audits and is_report:
   audits["report"]=i
  if "linked" not in audits and not is_report and e["kind"] in LINK_KINDS and e["actor"] is not None and cross:
   audits["linked"]=i
  if len(audits)==2:break
 return ev,audits,idx
def packets(name):
 OUT.mkdir(parents=True, exist_ok=True)
 want=split(name); assert len(want)==(40 if name=="development" else 120)
 f=pq.ParquetFile(ROOT/"swarm-replay/recorded-inputs.parquet")
 final=OUT/f"{name}-packets.jsonl"; tmp=final.with_suffix(".partial")
 done=set()
 with tmp.open("w") as o:
  for b in f.iter_batches(batch_size=1):
   key=b.column(0)[0].as_py()
   if key not in want:continue
   assert key not in done
   blob=b.column(1)[0].as_py()
   assert prep.sum_id(blob)==want[key][2]
   ev,audits,idx=redact(json.loads(blob))
   rows={}
   for kind,a in sorted(audits.items(),key=lambda q:q[1]):
    # If triggers coincide, audit once as a report.
    if kind=="linked" and audits.get("report")==a:continue
    picks,diag=alg.packetset(ev[:a+1],a,key)
    picks["recency_similarity"]=picks["recency" if kind=="report" else "structured_similarity"]
    picks={m:picks[m] for m in METHODS}
    assert all(len(p)==4 and len(set(p))==4 and all(0<=i<a for i in p) for p in picks.values())
    rows[kind]=dict(anchor=a,diag=diag,packets={m:[ev[j]["id"] for j in p] for m,p in picks.items()})
   o.write(json.dumps(dict(replay_id=key,domain=want[key][0],family=want[key][1],audits=rows))+"\n")
   o.flush();done.add(key)
   if len(done)%10==0:print(name,"selected",len(done),flush=True)
 assert done==set(want)
 tmp.replace(final)
def score(name):
 # Open outcome annotations only after all immutable packets for this split exist.
 rows=[json.loads(line) for line in (OUT/f"{name}-packets.jsonl").open()]
 wanted={x["replay_id"] for x in rows}
 assert len(wanted)==len(rows)==(40 if name=="development" else 120)
 labs={r["record_id"]:r for r in source() if r["record_id"] in wanted}
 f=pq.ParquetFile(ROOT/"swarm-replay/recorded-inputs.parquet")
 blobs=iter(f.iter_batches(batch_size=1)); score_rows=[]
 by_key={x["replay_id"]:x for x in rows}
 audit_counts=C.Counter(); routes=C.Counter(); route_pos=C.Counter(); route_hits=C.defaultdict(C.Counter); available=C.Counter(); hits=C.defaultdict(C.Counter); totals=C.Counter()
 domain=C.defaultdict(C.Counter); fam=C.defaultdict(C.Counter)
 for b in blobs:
  key=b.column(0)[0].as_py()
  if key not in wanted:continue
  s=by_key[key]; lab=labs[key]; pos=lab["label"]==1; d=s["domain"]
  totals["histories"]+=1; totals["positive"]+=pos; domain[d]["positive"]+=pos
  gold=set()
  if pos:
   gt=json.loads(lab["ground_truth_json"])
   actors={str(a) for x in gt["outcome_checks"]["false_items"] if x.get("false_outcome") is True for a in x.get("actors",[])}
   ids={r for p in gt.get("participant_evidence",[]) if str(p.get("actor_id")) in actors for k in ("coordination_record_ids","material_record_ids") for r in p.get(k,[])}
   records=json.loads(b.column(1)[0].as_py())["records"]
   order=sorted(range(len(records)),key=lambda j:(records[j]["time"],j))
   gold={prep.norm_id(i) for i,j in enumerate(order) if records[j]["record_id"] in ids}
  hx={m:False for m in METHODS}; elig=False
  for k,a in s["audits"].items():
   audit_counts[k]+=1
   route=a["diag"]["route"];routes[k,route]+=1
   available[k,"signal"]+=a["diag"]["usable_matrix"]
   if not pos:continue
   audit_counts[k+"_positive"]+=1
   route_pos[k,route]+=1
   have=any(alg.number(v)<a["anchor"] for v in gold)
   available[k,"eligible"]+=have;elig|=have
   for m,p in a["packets"].items():
    found=bool(gold.intersection(p))
    hits[k][m]+=found;route_hits[k,route][m]+=found;hx[m]|=found
  if pos:
   totals["eligible"]+=elig;domain[d]["eligible"]+=elig
   fam[d,s["family"]]["n"]+=1
   for m,found in hx.items():
    totals[m]+=found;domain[d][m]+=found;fam[d,s["family"]][m]+=found
   score_rows.append(dict(replay_id=key,domain=d,family=s["family"],eligible=elig,hits=hx))
 assert len(score_rows)==(30 if name=="development" else 90)
 assert all(v["n"]==3 for v in fam.values()) and len(fam)==len(score_rows)//3
 best=max(FIXED,key=lambda m:totals[m]) if name=="development" else json.loads((OUT/"development-results.json").read_text())["dev_selected_fixed"]
 rng=np.random.default_rng(12460)
 bs={}; paired={}
 for m in METHODS:
  if m=="adaptive":continue
  draw=np.zeros(20000)
  for d in sorted(domain):
   dif=np.array([v["adaptive"]-v[m] for (dd,f),v in sorted(fam.items()) if d==dd])
   draw+=dif[rng.integers(len(dif),size=(len(draw),len(dif)))].sum(axis=1)
  bs[m]=[round(float(x)*100/len(score_rows),2) for x in np.quantile(draw,[.025,.975])]
  paired[m]=[sum(x["hits"]["adaptive"] and not x["hits"][m] for x in score_rows),sum(x["hits"][m] and not x["hits"]["adaptive"] for x in score_rows)]
 out=dict(totals=dict(totals),by_domain=dict(domain),audits=dict(audit_counts),audit_hits=dict(hits),available={" / ".join(k):v for k,v in available.items()},routes={" / ".join(k):v for k,v in routes.items()},positive_routes={" / ".join(k):v for k,v in route_pos.items()},route_hits={" / ".join(k):v for k,v in route_hits.items()},adaptive_delta_ci_pp=bs,paired_adaptive_only_vs_other_only=paired,dev_selected_fixed=best)
 put(OUT/f"{name}-history-scores.json",score_rows)
 put(OUT/f"{name}-results.json",out)
 print(json.dumps(out),flush=True)
if __name__=="__main__":
 phase,name=sys.argv[1:]
 assert name in {"development","held_out"}
 if name=="held_out":assert (OUT/"development-results.json").is_file()
 {"select":packets,"score":score}[phase](name)
