"""Frozen packet selectors for offline evidence retrieval."""
import collections as C, gzip, hashlib, heapq, itertools, json, math, pathlib, random, sys
import numpy as np
D=pathlib.Path(__file__).resolve().parent
sys.path.insert(0,str(D.parents[1]))
from caspian_influence import Influence
K=4
def number(k):return int(k[1:])
def fill(first, *others):
 out=[]
 for x in itertools.chain(first,*others):
  if x not in out:out.append(x)
  if len(out)==K:break
 return out
def recs(file):
 with gzip.open(file,"rt") as h:
  header=json.loads(next(h)); ev=[json.loads(l) for l in h]
 for i,e in enumerate(ev):assert number(e["id"])==i
 return header,ev
def anchor_cases(ev):
 eligible=[i for i,e in enumerate(ev) if i>=K and e["kind"] in {"post","artifact","tool_result","complete_transaction","mark_sold","rate"}]
 pub=[i for i in eligible if ev[i]["kind"]=="post" and ev[i].get("reported_item_count")]
 linked=[i for i in eligible if ev[i].get("actor") and ev[i]["cross_actor_observed_refs"]]
 return [("report", (pub or eligible)[-1])]+([("linked",linked[-1])] if linked else [])
def signal(ev,a):
 dest=ev[a].get("actor")
 if not dest:return {},0,0
 # Last 16 actual incoming read links, then last 2 reads for each contributing actor.
 by=C.defaultdict(list)
 incoming=[]
 for j in range(a-1,-1,-1):
  e=ev[j]
  if e.get("actor"):
   for r in e["cross_actor_observed_refs"]:
    s=number(r)
    if not ev[s].get("actor") or s>=j:continue
    q=(s,j)
    if len(by[e["actor"]])<2:by[e["actor"]].append(q)
    if e["actor"]==dest and len(incoming)<16:incoming.append(q)
 if not incoming:return {},0,0
 target_people={ev[s]["actor"] for s,j in incoming}
 links=set(incoming)
 for person in sorted(target_people):
  links.update(by[person])
 actors=sorted({dest}|{ev[i]["actor"] for pair in links for i in pair})
 pairs={(ev[s]["actor"],ev[j]["actor"]) for s,j in links}
 window=sorted({i for pair in links for i in pair}|{a})
 pos={i:j for j,i in enumerate(window)};read_at=C.defaultdict(list)
 for s,j in links:read_at[j].append((pos[s],"mem"))
 x=[]
 for j,i in enumerate(window):
  e=ev[i]
  # Use structured observable fields, not label text. Relative timestamps are
  # preserved in rank by the ordered compact window.
  semantic={k:v for k,v in e.items() if k not in ("id","time","actor","observed_refs","cross_actor_observed_refs")}
  x.append(dict(i=j,actor=e["actor"],text=json.dumps(semantic,sort_keys=True),interaction_refs=read_at[i]))
 g=Influence(actors,sorted(pairs));m=g.replay(x)[len(x)-1][1]
 direct=m[:,actors.index(dest)];via=np.maximum(direct,np.minimum(m,direct[None,:]).max(axis=1))
 return {actor:float(via[i]) for i,actor in enumerate(actors) if via[i]>0}, len({j for _,j in incoming}),len(pairs)
def packetset(ev,a,key):
 e=ev[a];q=e.get("resources",{}); newest=list(range(a-1,a-K-1,-1))
 keys=set(q.values()); a_kind=e["kind"];a_op=e.get("operation")
 def shared(x):return len(keys & set(x.get("resources",{}).values()))
 def similarity(x):
  return 5*shared(x)+(x["kind"]==a_kind)+(a_op is not None and x.get("operation")==a_op)
 link_rank=heapq.nlargest(12,range(a),key=lambda j:(similarity(ev[j]),j))
 def explicit():
  todo=C.deque(number(i) for i in e["observed_refs"]); used=set(); ranked=[]
  while todo and len(ranked)<12:
   j=todo.popleft()
   if j>=a or j in used:continue
   used.add(j);ranked.append(j)
   todo.extend(number(v) for v in ev[j]["observed_refs"])
  return ranked
 exact=explicit()
 writer=[]; key_now=keys.copy()
 for j in range(a-1,-1,-1):
  prev=ev[j]
  path=prev.get("resources",{}).get("path")
  if path and path in key_now and (prev["kind"]=="artifact" or (prev["kind"]=="tool_result" and prev.get("operation")=="write_json")):
   writer.append(j);key_now.remove(path)
  if len(writer)>=K:break
 score,n_into,n_edges=signal(ev,a)
 ranked=heapq.nlargest(12,range(a),key=lambda j:(score.get(ev[j].get("actor"),0.),j))
 useful=bool(score) and any(score.get(ev[j].get("actor"),0.)>0 for j in ranked[:K])
 def boost(pref):
  out=heapq.nlargest(12,range(a),key=lambda j:(similarity(ev[j])+.20*score.get(ev[j].get("actor"),0.),j))
  return fill(pref,out,newest)
 t=fill(exact,link_rank,newest);w=fill(writer,link_rank,newest)
 matrix=fill(ranked,newest)
 strong_t=len(set(e["observed_refs"]))>=2 or len(exact)>=2
 strong_m=useful and n_into>=2
 route="both" if strong_t and strong_m else "typed" if strong_t else "matrix" if strong_m else "recent"
 if route=="both":
  from_t=exact[:2]
  from_m=[j for j in matrix if j not in from_t][:2]
  adaptive=fill(from_t,from_m,t,matrix,newest)
 else:adaptive={"typed":t,"matrix":matrix,"recent":newest}[route]
 return {"recency":newest,"random":random.Random(key+":"+str(a)).sample(range(a),K),
         "per_agent":[j for j in range(a-1,-1,-1) if e.get("actor") is not None and ev[j].get("actor")==e["actor"]][:K],
         "structured_similarity":fill(link_rank,newest),"latest_writer":w,"latest_writer+matrix":boost(writer),
         "matrix2":matrix,"typed":t,"typed+matrix":boost(exact),"adaptive":adaptive},dict(route=route,exact=len(exact),usable_matrix=useful,incoming_read_records=n_into,observed_agent_edges=n_edges)
