# CAIAC Capstone: evidence retrieval for swarm oversight

We compare three approaches to choosing earlier records for an overseer auditing a swarm. All evaluations replay recorded CollusionBench histories passively; no agents or recorded actions are executed.

## Methods

- **Typed event links:** follow explicit references between earlier records, filling unused slots using structured similarity and recency.
- **CASPIAN matrix only:** rank agents using the native CASPIAN influence estimator over the full observed graph, then select earlier records of the ranked agents. The adapter distinguishes directly observed and inferred interactions (multipliers 1.0 and 0.35), normalizes influence by channel and connectivity, and uses direct and two-hop influence. This is a retrieval adaptation, not the complete upstream detector.
- **Adaptive hybrid:** choose typed links or CASPIAN according to observed evidence of dependencies; when both are available, split the packet budget and deduplicate. Recency is the fallback.

## Development: 40 histories (30 positives, 10 controls)

**Histories with at least one hit at either audit** (out of 30 positive histories).

| Method | 4 records | 8 records | 16 records |
| --- | ---: | ---: | ---: |
| Typed event links | 18/30 | 22/30 | 28/30 |
| CASPIAN matrix only | 11/30 | 11/30 | 13/30 |
| Adaptive hybrid | 18/30 | 22/30 | 27/30 |

**Distinct annotated evidence records retrieved** (deduplicated across audit points within each history).

| Method | 4 records | 8 records | 16 records |
| --- | ---: | ---: | ---: |
| Typed event links | 59 | 125 | 254 |
| CASPIAN matrix only | 18 | 43 | 68 |
| Adaptive hybrid | 54 | 110 | 193 |

Across these histories, 5,517 distinct annotated evidence records were eligible before either audit. The budget makes complete retrieval impossible.

**Evidence counts by audit type, 16 records per audit** (the same evidence may occur at both checkpoints).

| Method | Explicit-link | Final-report |
| --- | ---: | ---: |
| Typed event links | 254 | 0 |
| CASPIAN matrix only | 47 | 21 |
| Adaptive hybrid | 190 | 39 |

## Holdout: 120 histories (90 positives, 30 controls)

**Histories with at least one hit, at 16 records per audit.**

| Method | Explicit-link (90 eligible) | Final-report (87 eligible) | Either (90 positives) |
| --- | ---: | ---: | ---: |
| Typed event links | 84/90 | 2/87 | 84/90 |
| CASPIAN matrix only | 30/90 | 28/87 | 39/90 |
| Adaptive hybrid | 77/90 | **36/87** | 78/90 |

Typed links lead the overall three-method comparison. The adaptive hybrid improves standalone retrospective report retrieval but sacrifices evidence at explicit-link audits. A report hit and a linked-event hit can occur in the same history, so counts cannot be added. These results concern retrieval, not confirmed collusion detection. The uncalibrated local judge did not advance to held-out detection.

## Evaluation design

The two audit points are the first qualifying explicit-linked non-report event and first qualifying report in each saved history. Each selector sees only records before the audit. A hit is an earlier record annotated by the benchmark as material or coordination evidence associated with an actor in an annotated false outcome. No outcome annotation is used to select the packet. The two types of audit approximate during-workflow and post-hoc oversight, respectively, but both are offline. The 40 development and 120 holdout histories are separated by scenario family; earlier exploration on the same holdout means this is not a pristine replication.

See [current aggregate results](results/current-three-method-results.json). Earlier exploratory results and protocol are preserved in [the archive](results/archive/) rather than silently overwritten. This focused comparison is not a claim that these three methods beat all prior baselines. No raw benchmark recordings or per-case labels are released.

## Reproduce the historical pipeline

The code and commands below reproduce the earlier frozen baseline comparison. The newest full-graph replay aggregate results above identify the upstream revision and replay-script hashes; the updated full-graph scripts are not part of this release.

1. Request and accept access through the [official CollusionBench dataset](https://huggingface.co/datasets/forgelab/CollusionBench). Obtain the 34 swarm Parquet shards from revision `4883bcdf5ac74a4643d3533c1316369811aa1f63` under `data/swarm`. Store the shards locally under `collusionbench/swarm-source`.
2. Install the Python dependencies and build the local index:

   ```sh
   python -m pip install -r requirements.txt
   python collusionbench/build-swarm.py collusionbench/swarm-source collusionbench/swarm-replay
   ```
3. Run the frozen comparison and development budget sweep:

   ```sh
   python collusionbench/experiment/holdout.py select development
   python collusionbench/experiment/holdout.py score development
   python collusionbench/experiment/budget.py
   python collusionbench/experiment/holdout.py select held_out
   python collusionbench/experiment/holdout.py score held_out
   ```

The selector reads structured, earlier records; outcome/evidence annotations are used only after packet selection. Generated local files may contain restricted benchmark material and must not be committed. The official access agreement excludes public dataset mirrors; this repo publishes code and aggregate logs only. The vendored CASPIAN components retain their [upstream license](upstream_caspian/LICENSE) and [source notices](upstream_caspian/SOURCES.json).
