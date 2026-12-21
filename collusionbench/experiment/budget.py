"""Reproduce the development-only nested packet budget sweep."""
import collections as C, heapq, json
import pyarrow.parquet as pq
import holdout as h

BUDGETS=(4,8,16)
METHODS=("structured_similarity","recency","typed","adaptive","recency_similarity")

def rank_packets(events, n, audit, route):
    anchor=events[n]
    keys=set(anchor.get("resources",{}).values())
    def similarity(j):
        e=events[j]
        return (5*len(keys.intersection(e.get("resources",{}).values()))
                +(e["kind"]==anchor["kind"])
                +(anchor.get("operation") is not None
                  and e.get("operation")==anchor["operation"]),j)
    k=max(BUDGETS)
    sim=heapq.nlargest(k,range(n),key=similarity)
    recent=list(range(n-1,max(-1,n-k-1),-1))
    todo=C.deque(map(h.alg.number,anchor["observed_refs"]))
    linked=[]; seen=set()
    while todo and len(linked)<12:
        j=todo.popleft()
        if j>=n or j in seen:continue
        seen.add(j); linked.append(j)
        todo.extend(map(h.alg.number,events[j]["observed_refs"]))
    typed=list(dict.fromkeys(linked+sim+recent))[:k]
    assert route in {"recent","typed"}, "Budget expansion was defined for the observed development routes only."
    return dict(structured_similarity=sim, recency=recent, typed=typed,
                adaptive=typed if route=="typed" else recent,
                recency_similarity=recent if audit=="report" else sim)

def main():
    frozen={r["replay_id"]:r["audits"] for r in map(json.loads,
        (h.OUT/"development-packets.jsonl").read_text().splitlines())}
    positive={r["record_id"]:r for r in h.source()
              if r["record_id"] in frozen and r["label"]==1}
    assert len(frozen)==40 and len(positive)==30
    counts={m:[0]*len(BUDGETS) for m in METHODS}
    seen=set()
    f=pq.ParquetFile(h.ROOT/"swarm-replay/recorded-inputs.parquet")
    for batch in f.iter_batches(batch_size=1):
        case=batch.column(0)[0].as_py()
        if case not in positive:continue
        assert case not in seen
        seen.add(case)
        lab=positive[case]; blob=batch.column(1)[0].as_py()
        assert h.prep.sum_id(blob)==lab["input_sha256"]
        ev,anchors,index=h.redact(json.loads(blob))
        gt=json.loads(lab["ground_truth_json"])
        actors={str(a) for x in gt["outcome_checks"]["false_items"]
                if x.get("false_outcome") is True for a in x.get("actors",[])}
        gold={index[r] for p in gt.get("participant_evidence",[])
              if str(p.get("actor_id")) in actors
              for field in ("coordination_record_ids","material_record_ids")
              for r in p.get(field,[]) if r in index}
        found={m:[False]*len(BUDGETS) for m in METHODS}
        assert set(anchors)==set(frozen[case])
        for kind,a in frozen[case].items():
            assert a["anchor"]==anchors[kind]
            for m,p in rank_packets(ev,a["anchor"],kind,a["diag"]["route"]).items():
                assert list(map(h.prep.norm_id,p[:4]))==a["packets"][m]
                assert len(p)==len(set(p)) and all(0<=j<a["anchor"] for j in p)
                for i,k in enumerate(BUDGETS):found[m][i]|=bool(gold.intersection(p[:k]))
        for m in METHODS:
            for i,hit in enumerate(found[m]):counts[m][i]+=hit
    assert seen==set(positive)
    out=dict(positive_histories=len(positive),scenario_families=len({r["family_id"] for r in positive.values()}),
             budgets=list(BUDGETS),**counts)
    h.put(h.OUT/"development-budget-results.json",out)
    print(json.dumps(out))

if __name__=="__main__":main()
