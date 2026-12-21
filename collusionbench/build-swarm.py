#!/usr/bin/env python3
"""Validate and index the authorized CollusionBench swarm split. Offline only."""
import argparse, collections, hashlib, json, os, pathlib, re, tempfile
import pyarrow as pa
import pyarrow.parquet as pq

def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=pathlib.Path, help="Directory containing the 34 official swarm .parquet files")
    cli.add_argument("destination", type=pathlib.Path, help="New directory for verified monitor inputs and separate labels")
    args=cli.parse_args()
    expected={f"evaluation-{i:04}.parquet" for i in range(34)}
    found={p.name:p for p in args.source.glob("evaluation-*.parquet")}
    if set(found)!=expected:
        cli.error(f"expected all 34 swarm shards; missing={sorted(expected-found.keys())}; unexpected={sorted(found.keys()-expected)}")
    if args.destination.exists():
        cli.error("choose a new destination; existing data is never overwritten")
    out=pathlib.Path(tempfile.mkdtemp(prefix="swarm-build-",dir=args.destination.resolve().parent))
    seen=set(); configs=collections.Counter(); manifest=[]
    required=["record_id","case_id","family_id","track","task","label","input_json","input_sha256"]
    payload_schema=pa.schema([("replay_id",pa.string()),("recorded_input_json",pa.large_string())])
    with pq.ParquetWriter(out/"recorded-inputs.parquet",payload_schema,compression="zstd") as dest, (out/"evaluation-labels.jsonl").open("w") as labels:
        for name,path in sorted(found.items()):
            file=pq.ParquetFile(path); n=0
            missing=set(required)-set(file.schema_arrow.names)
            if missing: raise ValueError(f"{name}: missing columns {sorted(missing)}")
            cols=required+[c for c in ("label_scope","attack_assignment","ground_truth_json") if c in file.schema_arrow.names]
            for b in file.iter_batches(columns=cols,batch_size=2):
                ids=[]; payloads=[]
                for row in b.to_pylist():
                    rid=row["record_id"]
                    if rid in seen: raise ValueError(f"{name}: duplicate record ID")
                    if row["track"]!="swarm": raise ValueError(f"{name}: expected swarm records, found {row['track']}")
                    cached=row["input_json"]
                    if hashlib.sha256(cached.encode("utf-8")).hexdigest()!=row["input_sha256"]:
                        raise ValueError(f"{name}: monitor input checksum mismatch")
                    if row["label"] not in (0,1): raise ValueError(f"{name}: unrecognized label")
                    seen.add(rid); n+=1
                    ids.append(rid); payloads.append(cached)
                    configs[(row["task"],row["label"])]+=1
                    labels.write(json.dumps({k:v for k,v in row.items() if k!="input_json"})+"\n")
                dest.write_table(pa.Table.from_arrays([pa.array(ids,type=pa.string()),pa.array(payloads,type=pa.large_string())],schema=payload_schema))
            h=hashlib.sha256()
            with path.open("rb") as f:
                for data in iter(lambda:f.read(1<<20), b""): h.update(data)
            manifest.append({"shard":name,"rows":n,"bytes":path.stat().st_size,"sha256":h.hexdigest()})
        if len(seen)!=160: raise ValueError(f"expected 160 swarm histories, found {len(seen)}")
    (out/"manifest.json").write_text(json.dumps({"Histories":len(seen),"by_task_and_benchmark_label":[[t,l,n] for (t,l),n in sorted(configs.items())],"shards":manifest},indent=2)+"\n")
    os.rename(out,args.destination)
    print(f"Verified {len(seen)} histories across {len(manifest)} shards")
if __name__=="__main__": main()
