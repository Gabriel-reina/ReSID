# ReSID: Rethinking Long-Tail Retrieval in Generative Recommendation through Item Reachability

[Paper · arXiv:2611.16404](https://arxiv.org/abs/2611.16404) · [Experiment report](docs/paper-report.md) · [Citation](#citation) · [Chinese (Simplified)](README.zh-CN.md)

> [!IMPORTANT]
> **Clone with `--depth 1`.** To keep the exact-replay links below valid, the repository history retains the large frozen checkpoints, so a plain `git clone` downloads hundreds of megabytes. Use a shallow clone (`git clone --depth 1 https://github.com/Gabriel-reina/ReSID.git`) or the source ZIP instead.

ReSID improves long-tail retrieval by combining long parallel semantic IDs, guided beam search, and partial SID matching.

**The full ReSID workflow for the public Industrial and Office benchmarks is open source.** The release includes data preparation from the public MiniOneRec inputs, SID construction, training code for ReSID and its baselines, frozen checkpoints, and evaluation and analysis scripts. All results reported on these two benchmarks can be reproduced with the released artifacts and commands below.

| Public benchmark | ReSID tail Recall@200 | Ghost tail Recall@200 |
| --- | ---: | ---: |
| Industrial | **21.22%** | 16.11% |
| Office | **20.54%** | 13.50% |

ReSID uses beam 20 with partial matching. The six baseline implementations use beam 200 and preserve their SID and training mechanisms on the shared Transformer retriever. Each method returns up to 200 items.

![Paper Figure 5 showing the ReSID framework](docs/figures/figure-05.png)

## Quick start

Use Python 3.9–3.12 for the pinned replay environment. Run the commands from the repository root and use a fresh path for each output directory. The public experiments use seed 42.

Clone the source with `git clone --depth 1 https://github.com/Gabriel-reina/ReSID.git`, or download the source ZIP. Setup downloads the MiniOneRec inputs and frozen ReSID artifacts from pinned public revisions, then verifies each file against the release manifest. It requires no account or credentials. [MiniOneRec inputs](https://huggingface.co/kkknight/MiniOneRec/tree/05e372f/Amazon) · [Frozen ReSID artifacts](https://github.com/Gabriel-reina/ReSID/tree/bb5bdc94707f43223eb1c1cca067534b42be9117/artifacts)

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

python -B -m sid_retrieval.setup_inputs
python -B -m sid_retrieval.integrity --data --artifacts

# Quick smoke evaluation on a small subset of Office.
python -B -m sid_retrieval evaluate --dataset office --method ours --limit 32 --output runs/smoke
```

If you already have the MiniOneRec `Amazon` directory or the optional frozen-artifact ZIP, pass `--data-source /path/to/Amazon` or `--artifact-archive /path/to/ReSID-artifacts.zip` to `setup_inputs`. Both options use the same file checks.

## Reproduce the public experiments

The screenshots below come from the paper. The commands replay the public experiments using the released checkpoints. The in-house and online experiments use private data and serving infrastructure.

### Main comparison and small cutoffs

**Table 1 and Appendix Table 3.** The command below produces both sets of public results in `runs/main/results.json`. It checks the item lists and metrics for all 14 dataset–method combinations against the shipped references. Use cutoffs 50, 100, and 200 for Table 1 and cutoffs 5, 10, and 20 for Appendix Table 3. The corresponding coverage cutoffs are 200 and 100.

```sh
python -B -m sid_retrieval evaluate --verify --output runs/main
```

![Table 1 · Industrial and Office rows](docs/figures/table-01-public.png)

<details>
<summary>Appendix Table 3 · Small cutoffs</summary>

![Table 3 · Industrial and Office rows](docs/figures/table-03-public.png)

</details>

### SID construction, partial recovery, and beam pruning

**Figures 1–4 and Appendix Figures 9–11.** Run the representation comparison for the exact-match and mismatch-tolerance retrieval curves. Run the diagnosis to regenerate target reachability and prefix-survival traces. Use `results.json` from the representation run and `test-summary.json` from the diagnosis run.

```sh
for dataset in industrial office; do
  python -B -m sid_retrieval.analysis --dataset "$dataset" --analysis representation \
    --output "runs/$dataset-representation"
  python -B -m sid_retrieval.analysis --dataset "$dataset" --analysis diagnosis \
    --output "runs/$dataset-diagnosis"
done
```

| Analysis | Industrial | Office |
| --- | --- | --- |
| SID construction under exact matching | [Figure 2](docs/figures/figure-02.png) | [Figure 9](docs/figures/figure-09.png) |
| Local SID evidence and item recovery | [Figure 3](docs/figures/figure-03.png) | [Figure 10](docs/figures/figure-10.png) |
| Exact and fault-tolerant prefix survival | [Figure 4](docs/figures/figure-04.png) | [Figure 11](docs/figures/figure-11.png) |

![Figure 1 · Early path loss and recovery opportunity on Industrial](docs/figures/figure-01.png)

<details>
<summary>Industrial and Office figures</summary>

![Figure 2 · Industrial SID construction](docs/figures/figure-02.png)
![Figure 3 · Industrial evidence and recovery](docs/figures/figure-03.png)
![Figure 4 · Industrial beam pruning](docs/figures/figure-04.png)

![Figure 9 · Office SID construction](docs/figures/figure-09.png)
![Figure 10 · Office evidence and recovery](docs/figures/figure-10.png)
![Figure 11 · Office beam pruning](docs/figures/figure-11.png)

</details>

### Component ablation

**Table 2.** Run the Office ablation and read `runs/office-ablation/results.json`. The paper rows correspond to `full`, `semantic_only`, `prior_only`, `full_exact`, and `serial_full`, in table order.

```sh
python -B -m sid_retrieval.sweeps --dataset office --experiment ablation \
  --output runs/office-ablation

# Verify the sequential-SID variant against its frozen predictions.
python -B -m sid_retrieval evaluate --dataset office --method serial_full --verify \
  --output runs/office-serial-full
```

![Table 2 · Office ablation](docs/figures/table-02.png)

### Fine-grained mechanism analysis

**Figure 6 and Appendix Tables 5–8.** Replay the Industrial and Office test splits with the included ReSID checkpoints.

```sh
python -B -m sid_retrieval.mechanisms --output runs/mechanisms
```

Read `runs/mechanisms/results.json` for the partial-only tail hits (Table 5), tail hits rescued from outside the raw beam's mismatch tolerance (Table 6), true versus swapped user queries (Table 7), and pairwise prior competition at decoding steps 4–6 (Table 8). The `figure6` section for each dataset contains the plotted values. To write `figure-06.svg`, install Matplotlib with `python -m pip install matplotlib` and add `--plot`. Pass `--dataset industrial` or `--dataset office` to run one dataset.

Table 7 replays the paper's request-level query swap. It groups requests by history length capped at 10, shuffles each group with seed 42, and assigns each request the preceding query in its shuffled group, wrapping around at the ends. Each request keeps its own decoder history, and popularity calibration stays fixed.

![Figure 6 · Fine-grained mechanism analysis](docs/figures/figure-06.png)

<details>
<summary>Appendix Tables 5–8 · Detailed mechanism results</summary>

![Table 5 · Partial-only tail hits](docs/figures/table-05.png)
![Table 6 · Newly rescued tail hits](docs/figures/table-06.png)
![Table 7 · Swapped versus true user semantics](docs/figures/table-07.png)
![Table 8 · Pairwise prior competition](docs/figures/table-08.png)

</details>

### Hyperparameter sensitivity

**Figure 7.** Use the **Office validation split**. Each sweep varies one of popularity strength λ, semantic strength β, and mismatch tolerance at a time. The default is `(0.5, 0.4, 3)`. The per-configuration metrics are in `runs/office-parameters/results.json`.

```sh
python -B -m sid_retrieval.sweeps --dataset office --experiment parameters \
  --split valid --output runs/office-parameters
```

![Figure 7 · Office validation sensitivity](docs/figures/figure-07.png)

### Serving efficiency

**Figure 8.** The CPU benchmark measures end-to-end latency at batch size 1 and throughput at batch size 16, with 64 fixed requests and three rounds per setting. It covers encoding, decoding, and final item ranking. The [paper's CPU measurements](references/efficiency-historical.json) were collected on Apple M4.

```sh
for dataset in industrial office; do
  python -B -m sid_retrieval.benchmark --dataset "$dataset" --batch-size 1 \
    --output "runs/$dataset-latency"
  python -B -m sid_retrieval.benchmark --dataset "$dataset" --batch-size 16 \
    --output "runs/$dataset-throughput"
done
```

![Figure 8 · Serving cost relative to ReSID](docs/figures/figure-08.png)

### Dataset statistics

**Appendix Table 4.** Popularity groups use TRAIN next-item counts. Tail items have 1–6 occurrences, and head items have at least 12. Exposure coverage counts the share of items in the corresponding catalog group shown across all evaluation requests.

```sh
python -B -m sid_retrieval.popularity --output runs/popularity
```

![Table 4 · Public dataset statistics and popularity distributions](docs/figures/table-04.png)

### Render archived result tables

```sh
python -B -m sid_retrieval.paper_report --output runs/paper-tables
```

This renders the [experiment report](docs/paper-report.md) from the numeric references.

## Train and extend

<details>
<summary>Retrain the retriever and semantic projection</summary>

```sh
python -B -m sid_retrieval.training --dataset industrial --method ours \
  --output runs/industrial-gr
python -B -m sid_retrieval.training --dataset industrial --method projection \
  --artifact runs/industrial-gr --output runs/industrial-projection
python -B -m sid_retrieval.training --dataset office --method ghost \
  --output runs/office-ghost
```

The trainer supports `ours`, `rqvae`, `tiger`, `onerec`, `crab`, `ghost`, `sa2crq`, and `projection`. GR uses TRAIN, with checkpoint selection by VALID token NLL. Projection training uses TRAIN and the supplied catalog PCA features. For fresh ReSID evaluation, place the trained `projection.pt` and `text_features.npz` alongside the new GR's `model.pt` and `codes.json`. Evaluate a fresh model with `evaluate --artifact` and save its outputs to a new directory. The exact `--verify` comparison applies to the frozen release configuration.

</details>

<details>
<summary>Rebuild semantic IDs</summary>

```sh
python -m pip install -r requirements-tokenizers.txt
python -B -m sid_retrieval.tokenization --dataset industrial --method controlled \
  --output runs/industrial-four-sids
python -B -m sid_retrieval.tokenization --dataset office --method tiger \
  --output runs/office-tiger-sid
```

The tokenizer CLI also supports `rqvae`, `onerec`, `ghost`, `sa2crq`, and `crab`. The controlled setup trains the four serial/parallel configurations from common encoder and decoder initialization. For GR training, pass the rebuilt SID directory with `--artifact`. CRAB can take a rebuilt TIGER artifact with `--tiger-artifact`.

</details>

## Data, verification, and license

ReSID uses MiniOneRec's public Amazon Reviews 2018 splits and 2,560-dimensional item embeddings. The included preparation script keeps the original split membership, row order, and item IDs, replaces user IDs with consistent aliases, and copies the embeddings unchanged. ReSID and all baselines use the same dataset files.

Setup rebuilds the eight data files in `data/` and restores checkpoints, SID maps, and reference predictions under `artifacts/`. Both directories are ignored by Git. The manifest records the SHA-256 checksums of the restored files.

The upstream filtering, splitting, and text embedding code is available in the [MiniOneRec data preparation guide](https://github.com/AkaliKong/MiniOneRec#2-data-preparation).

| Dataset | Items | TRAIN | VALID | TEST |
| --- | ---: | ---: | ---: | ---: |
| Industrial and Scientific | 3,686 | 36,259 | 4,532 | 4,533 |
| Office Products | 3,459 | 38,924 | 4,866 | 4,866 |

[MiniOneRec resources](https://huggingface.co/kkknight/MiniOneRec) · [Amazon Reviews 2018](https://cseweb.ucsd.edu/~jmcauley/datasets/amazon_v2/) · [Frozen configuration](configs/frozen.json) · [Verification records](verification/summary.json)

```sh
python -B -m unittest discover -s tests -v
python -B -m sid_retrieval.integrity --data --artifacts
```

Project code is licensed under [Apache-2.0](LICENSE). Data and content-derived artifacts follow the upstream terms described in [NOTICE](NOTICE).

## Acknowledgments

ReSID builds on the public [MiniOneRec](https://github.com/AkaliKong/MiniOneRec) release. We thank the MiniOneRec authors for open-sourcing the Amazon Reviews 2018 splits and the 2,560-dimensional item embeddings used to train the semantic IDs in this work; our data preparation follows their pipeline directly (see the [MiniOneRec data preparation guide](https://github.com/AkaliKong/MiniOneRec#2-data-preparation)). We also thank the maintainers of the [Amazon Reviews 2018](https://cseweb.ucsd.edu/~jmcauley/datasets/amazon_v2/) dataset.

## Citation

If you find ReSID useful in your research, please cite our paper. The BibTeX below is from the [arXiv citation export](https://arxiv.org/bibtex/2611.16404).

```bibtex
@misc{zou2026residrethinkinglongtailretrieval,
      title={ReSID: Rethinking Long-Tail Retrieval in Generative Recommendation through Item Reachability}, 
      author={Muyu Zou and Shunye Tang and Yi Xu and Haibo Xing and Yandong Wang and Lingyu Mu and Jinxin Hu},
      year={2026},
      eprint={2611.16404},
      archivePrefix={arXiv},
      primaryClass={cs.IR},
      url={https://arxiv.org/abs/2611.16404}, 
}
```
