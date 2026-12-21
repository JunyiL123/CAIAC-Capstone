# CAIAC Capstone: evidence retrieval for swarm oversight

An offline comparison of how to select earlier records for a swarm audit. The pipeline reads saved benchmark data as inert records. It does not run agents, execute recorded actions, or send records to a model.

## 4, 8, or 16 records?

Matched development replay, with the same audit triggers and nested packets. Counts are distinct positive histories with at least one eligible annotated evidence record, out of 30 (10 scenario families).

| Selector | 4 | 8 | 16 |
| --- | ---: | ---: | ---: |
| Structured similarity | 22 | 26 | 27 |
| Adaptive | 21 | 25 | 28 |
| Typed event links | 18 | 22 | 28 |
| Recency | 9 | 9 | 11 |
| Recency at reports, similarity at linked events | 22 | 26 | 27 |

Structured similarity gained four histories from 4 to 8 and one more at 16. Typed links gained ten from 4 to 16. Eight records is a reasonable development default for structured similarity; 16-record typed links are a challenger, not a confirmed winner. The wider budgets were not evaluated on the held-out families.

## Four-record holdout

120 histories from 30 separate scenario families; 90 positive and 30 controls. The primary metric denominates positive histories, counting each history once. Methods share the same audit triggers (120 explicit-link events, 116 report events overall) and get four earlier records per audit.

| Selector | Positive histories with a hit |
| --- | ---: |
| Structured similarity | 67/90 |
| Latest writer | 67/90 |
| Recency at reports, similarity at linked events | 67/90 |
| Adaptive | 62/90 |
| Typed event links | 59/90 |
| Two-hop CASPIAN-inspired matrix only | 31/90 |
| Recency | 26/90 |

Adaptive was 5.6 percentage points behind latest writer; paired scenario-family bootstrap 95% CI: −18.9 to +7.8 pp. Latest writer and structured similarity selected identical packets at all 236 audit points. Adaptive never selected the matrix branch. Matrix-only means this project's retrieval adapter, not the upstream CASPIAN detector. See [protocol](results/PROTOCOL.md) and [aggregate outputs](results/).

A hit is a benchmark-annotated, earlier material or coordination record associated with an actor in an annotated false outcome. It is not independently verified sufficient evidence, a judge verdict, or a detection rate. The earlier exploratory local judge was not calibrated, so detection and false-positive rates are not reported.

## Reproduce locally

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
