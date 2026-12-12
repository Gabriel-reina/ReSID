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

Use Python 3.9–3.12 and run the commands from the repository root. The public experiments use seed 42.

```sh
git clone --depth 1 https://github.com/Gabriel-reina/ReSID.git
cd ReSID
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### Train and reproduce from public inputs

```sh
python -m pip install -r requirements-tokenizers.txt
export RUN_ROOT=runs/from-scratch
bash scripts/train_from_scratch.sh "$RUN_ROOT"
```

On macOS, building `k-means-constrained` from source requires the Xcode Command Line Tools (`xcode-select --install`).

The script downloads and verifies the public MiniOneRec splits and item embeddings, rebuilds the SIDs, trains ReSID and all six baselines, and fits the catalogue PCA and semantic projection. It also trains the four SID configurations used in the controlled analyses and the Office sequential-SID variant used in Table 2. Full training takes time. Use a new run directory. If you already have MiniOneRec's `Amazon` directory, pass it as the second argument. [MiniOneRec public inputs](https://huggingface.co/kkknight/MiniOneRec/tree/05e372f/Amazon)

RQ-VAE and TIGER share the same freshly trained three-level tokenizer. TIGER adds a collision suffix and trains its own retriever. The released-model evaluation below checks the exact published values for these rows.

## Run the paper experiments after training

### Main comparison and small cutoffs

**Table 1 and Appendix Table 3.** Run inference on both public test splits with the models you just trained. Predictions and metrics are saved to `runs/main/`. Table 1 uses K=50, 100, and 200, and Appendix Table 3 uses K=5, 10, and 20. The coverage cutoffs are 200 and 100, respectively.

```sh
python -B -m sid_retrieval --root "$RUN_ROOT" evaluate --output runs/main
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
  python -B -m sid_retrieval.analysis --root "$RUN_ROOT" --dataset "$dataset" --analysis representation \
    --output "runs/$dataset-representation"
  python -B -m sid_retrieval.analysis --root "$RUN_ROOT" --dataset "$dataset" --analysis diagnosis \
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
python -B -m sid_retrieval.sweeps --root "$RUN_ROOT" --dataset office --experiment ablation \
  --output runs/office-ablation

# Evaluate the sequential-SID variant on its own.
python -B -m sid_retrieval --root "$RUN_ROOT" evaluate --dataset office --method serial_full \
  --output runs/office-serial-full
```

![Table 2 · Office ablation](docs/figures/table-02.png)

### Fine-grained mechanism analysis

**Figure 6 and Appendix Tables 5–8.** Run the mechanism analyses on the Industrial and Office test splits.

```sh
python -B -m sid_retrieval.mechanisms --root "$RUN_ROOT" --output runs/mechanisms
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
python -B -m sid_retrieval.sweeps --root "$RUN_ROOT" --dataset office --experiment parameters \
  --split valid --output runs/office-parameters
```

![Figure 7 · Office validation sensitivity](docs/figures/figure-07.png)

### Serving efficiency

**Figure 8.** The CPU benchmark measures end-to-end latency at batch size 1 and throughput at batch size 16, with 64 fixed requests and three rounds per setting. It covers encoding, decoding, and final item ranking. The [paper's CPU measurements](references/efficiency-historical.json) were collected on Apple M4.

```sh
for dataset in industrial office; do
  python -B -m sid_retrieval.benchmark --root "$RUN_ROOT" --fresh --dataset "$dataset" --batch-size 1 \
    --output "runs/$dataset-latency"
  python -B -m sid_retrieval.benchmark --root "$RUN_ROOT" --fresh --dataset "$dataset" --batch-size 16 \
    --output "runs/$dataset-throughput"
done
```

For checkpoint replay, omit `--fresh` to check predictions against the frozen reference.

![Figure 8 · Serving cost relative to ReSID](docs/figures/figure-08.png)

### Dataset statistics

**Appendix Table 4.** Popularity groups use TRAIN next-item counts. Tail items have 1–6 occurrences, and head items have at least 12. Exposure coverage counts the share of items in the corresponding catalog group shown across all evaluation requests.

```sh
python -B -m sid_retrieval.popularity --root "$RUN_ROOT" --output runs/popularity
```

![Table 4 · Public dataset statistics and popularity distributions](docs/figures/table-04.png)

### Render archived result tables

```sh
python -B -m sid_retrieval.paper_report --output runs/paper-tables
```

This renders the [experiment report](docs/paper-report.md) from the numeric references.

## Evaluate the released models

On a shallow clone, you can also download the released models, rerun the main comparison, and check it against the archived predictions.

```sh
python -B -m sid_retrieval.setup_inputs
python -B -m sid_retrieval evaluate --verify --output runs/frozen-main
```

To run the other experiments with the released models, set `export RUN_ROOT=.` first.

To check a fresh run against the published main-table results, first run `setup_inputs` in the checkout, then point the comparison at the new models:

```sh
python -B -m sid_retrieval --root runs/from-scratch evaluate \
  --verify --reference-root . --output runs/from-scratch-check
```

See `verification.json` and `results.json` in that output directory for metric and item-list differences.

## Train individual components

The training script lists the commands and artifact paths for each stage. Use the individual commands to rebuild SIDs or retrain a single baseline. [Training script](scripts/train_from_scratch.sh)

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

If you find ReSID useful in your research, please cite our paper.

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
