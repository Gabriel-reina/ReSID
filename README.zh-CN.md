# ReSID：从商品可达性重新审视生成式推荐中的长尾召回

[论文 · arXiv:2611.16404](https://arxiv.org/abs/2611.16404) · [实验报告](docs/paper-report.md) · [引用](#引用) · [English](README.md)

> [!IMPORTANT]
> **请用 `--depth 1` 浅克隆。** 为了让下方的精确复现链接持续有效，仓库历史中保留了体积较大的冻结权重，因此直接 `git clone` 会下载数百 MB。请使用浅克隆（`git clone --depth 1 https://github.com/Gabriel-reina/ReSID.git`）或直接下载源码 ZIP。

ReSID 将长并行语义 ID、引导式束搜索和部分 SID 匹配结合起来，提升长尾商品召回。

**Industrial 和 Office 两个公开数据集上的 ReSID 实验流程完整开源。** 仓库提供从 MiniOneRec 公开数据准备实验输入的代码、SID 构建代码、ReSID 和各基线的训练代码、冻结的模型权重，以及评估和分析脚本。论文在这两个公开数据集上报告的结果，都可以用发布的文件和下方命令复现。

| 公开数据集 | ReSID 长尾 Recall@200 | Ghost 长尾 Recall@200 |
| --- | ---: | ---: |
| Industrial | **21.22%** | 16.11% |
| Office | **20.54%** | 13.50% |

ReSID 使用束宽 20 和部分匹配。六种基线使用束宽 200，在共享的 Transformer 召回模型上保留各自的 SID 构建和训练机制。每种方法最多返回 200 个商品。

![图 5 · ReSID 框架](docs/figures/figure-05.png)

## 快速开始

复现环境使用 Python 3.9–3.12。在仓库根目录执行命令，每次运行指定一个新的输出目录。公开实验使用随机种子 42。

用 `git clone --depth 1 https://github.com/Gabriel-reina/ReSID.git` 克隆源码，或直接下载源码 ZIP。初始化命令从固定的公开版本下载 MiniOneRec 输入和 ReSID 冻结权重及配套文件，再按发布清单逐个校验，无需登录。[MiniOneRec 输入](https://huggingface.co/kkknight/MiniOneRec/tree/05e372f/Amazon) · [ReSID 冻结文件](https://github.com/Gabriel-reina/ReSID/tree/bb5bdc94707f43223eb1c1cca067534b42be9117/artifacts)

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

python -B -m sid_retrieval.setup_inputs
python -B -m sid_retrieval.integrity --data --artifacts

# 在 Office 的小规模子集上快速验证。
python -B -m sid_retrieval evaluate --dataset office --method ours --limit 32 --output runs/smoke
```

如果已有 MiniOneRec 的 `Amazon` 目录或可选的冻结文件压缩包，可给 `setup_inputs` 加上 `--data-source /path/to/Amazon` 或 `--artifact-archive /path/to/ReSID-artifacts.zip`。使用本地文件时也会执行相同的校验。

## 复现公开实验

下方图表均来自论文。复现命令使用随仓库发布的模型权重。内部数据集和线上实验使用私有数据与服务环境。

### 主实验与较小的 K 值

**表 1 和附录表 3。** 下方命令将两张表的公开数据集结果写入 `runs/main/results.json`，并逐一核对 14 个数据集与方法组合的候选商品列表和指标。表 1 取 K=50、100、200，附录表 3 取 K=5、10、20。两张表的覆盖率分别取 K=200 和 K=100。

```sh
python -B -m sid_retrieval evaluate --verify --output runs/main
```

![表 1 · Industrial 和 Office 的主实验结果](docs/figures/table-01-public.png)

<details>
<summary>附录表 3 · 较小的 K 值</summary>

![附录表 3 · Industrial 和 Office 在较小 K 值下的结果](docs/figures/table-03-public.png)

</details>

### SID 构建、部分匹配召回与束搜索剪枝

**图 1–4 和附录图 9–11。** 表示对比实验生成精确匹配和容错匹配的召回曲线，诊断实验生成目标商品可达率和前缀保留轨迹。分别查看两个实验的 `results.json` 和 `test-summary.json`。

```sh
for dataset in industrial office; do
  python -B -m sid_retrieval.analysis --dataset "$dataset" --analysis representation \
    --output "runs/$dataset-representation"
  python -B -m sid_retrieval.analysis --dataset "$dataset" --analysis diagnosis \
    --output "runs/$dataset-diagnosis"
done
```

| 分析 | Industrial | Office |
| --- | --- | --- |
| 精确匹配下的 SID 构建对比 | [图 2](docs/figures/figure-02.png) | [图 9](docs/figures/figure-09.png) |
| SID 局部匹配与商品召回 | [图 3](docs/figures/figure-03.png) | [图 10](docs/figures/figure-10.png) |
| 精确与容错条件下的前缀保留 | [图 4](docs/figures/figure-04.png) | [图 11](docs/figures/figure-11.png) |

![图 1 · Industrial 的早期路径丢失和召回机会](docs/figures/figure-01.png)

<details>
<summary>Industrial 和 Office 的分析图</summary>

![图 2 · Industrial 的 SID 构建](docs/figures/figure-02.png)
![图 3 · Industrial 的局部匹配与召回](docs/figures/figure-03.png)
![图 4 · Industrial 的束搜索剪枝](docs/figures/figure-04.png)

![附录图 9 · Office 的 SID 构建](docs/figures/figure-09.png)
![附录图 10 · Office 的局部匹配与召回](docs/figures/figure-10.png)
![附录图 11 · Office 的束搜索剪枝](docs/figures/figure-11.png)

</details>

### 组件消融

**表 2。** 运行 Office 消融实验后，查看 `runs/office-ablation/results.json`。论文表格各行依次对应 `full`、`semantic_only`、`prior_only`、`full_exact` 和 `serial_full`。

```sh
python -B -m sid_retrieval.sweeps --dataset office --experiment ablation \
  --output runs/office-ablation

# 将串行 SID 变体的预测与发布时保存的结果核对。
python -B -m sid_retrieval evaluate --dataset office --method serial_full --verify \
  --output runs/office-serial-full
```

![表 2 · Office 消融实验](docs/figures/table-02.png)

### 细粒度机制分析

**图 6 和附录表 5–8。** 使用仓库自带的 ReSID 权重，在 Industrial 和 Office 测试集上重跑机制分析。

```sh
python -B -m sid_retrieval.mechanisms --output runs/mechanisms
```

在 `runs/mechanisms/results.json` 中查看四项结果。表 5 统计只能通过部分匹配召回的长尾命中，表 6 统计普通束搜索的候选与目标均超出容错范围、但被 ReSID 找回的长尾命中，表 7 比较原始和交换后的用户查询向量，表 8 分析解码第 4–6 步的分支先验竞争。每个数据集下的 `figure6` 包含绘图数据。如需生成 `figure-06.svg`，先运行 `python -m pip install matplotlib`，再给复现命令加上 `--plot`。使用 `--dataset industrial` 或 `--dataset office` 可单独运行一个数据集。

表 7 沿用论文的查询交换方式。先按上限为 10 的历史长度对请求分组，再用种子 42 打乱每组，把每条请求的查询向量换成组内上一条请求的向量，首尾相接。每条请求仍用自己的历史做解码，流行度校准保持一致。

![图 6 · 细粒度机制分析](docs/figures/figure-06.png)

<details>
<summary>附录表 5–8 · 机制分析明细</summary>

![附录表 5 · 仅通过部分匹配召回的长尾命中](docs/figures/table-05.png)
![附录表 6 · 新找回的长尾命中](docs/figures/table-06.png)
![附录表 7 · 交换后的查询向量与原始查询向量比较](docs/figures/table-07.png)
![附录表 8 · 分支先验的成对比较](docs/figures/table-08.png)

</details>

### 超参数敏感性

**图 7。** 使用 **Office 验证集**。每次只改变流行度校准强度 λ、语义引导强度 β 或容错位数中的一项，默认设置为 `(0.5, 0.4, 3)`。各配置的指标见 `runs/office-parameters/results.json`。

```sh
python -B -m sid_retrieval.sweeps --dataset office --experiment parameters \
  --split valid --output runs/office-parameters
```

![图 7 · Office 验证集上的敏感性](docs/figures/figure-07.png)

### 推理效率

**图 8。** CPU 基准测试在批大小为 1 时测量端到端延迟，在批大小为 16 时测量吞吐量。每个设置使用 64 条固定请求并运行三轮，计时涵盖编码、解码和最终商品排序。[论文中的 CPU 测量结果](references/efficiency-historical.json) 来自 Apple M4。

```sh
for dataset in industrial office; do
  python -B -m sid_retrieval.benchmark --dataset "$dataset" --batch-size 1 \
    --output "runs/$dataset-latency"
  python -B -m sid_retrieval.benchmark --dataset "$dataset" --batch-size 16 \
    --output "runs/$dataset-throughput"
done
```

![图 8 · 相对 ReSID 的推理开销](docs/figures/figure-08.png)

### 数据集统计

**附录表 4。** 根据商品作为下一次交互目标在训练集中出现的次数划分流行度。出现 1–6 次为长尾，至少出现 12 次为头部。曝光覆盖率统计各组目录内有多少比例的商品在全部评估请求中至少曝光一次。

```sh
python -B -m sid_retrieval.popularity --output runs/popularity
```

![附录表 4 · 公开数据集统计与流行度分布](docs/figures/table-04.png)

### 生成归档结果表

```sh
python -B -m sid_retrieval.paper_report --output runs/paper-tables
```

此命令使用仓库保存的数值生成[实验报告](docs/paper-report.md)。

## 训练与扩展

<details>
<summary>重新训练召回模型和语义投影</summary>

```sh
python -B -m sid_retrieval.training --dataset industrial --method ours \
  --output runs/industrial-gr
python -B -m sid_retrieval.training --dataset industrial --method projection \
  --artifact runs/industrial-gr --output runs/industrial-projection
python -B -m sid_retrieval.training --dataset office --method ghost \
  --output runs/office-ghost
```

训练入口支持 `ours`、`rqvae`、`tiger`、`onerec`、`crab`、`ghost`、`sa2crq` 和 `projection`。生成式召回模型（GR）使用训练集拟合，用验证集上的 token 负对数似然选取权重。语义投影使用训练集及随仓库提供的商品 PCA 特征。评估新训练的 ReSID 时，将 `projection.pt` 和 `text_features.npz` 放在新 GR 的 `model.pt` 和 `codes.json` 旁，用 `evaluate --artifact` 指向该目录，并将结果写入新的输出目录。`--verify` 的逐项精确核对适用于发布时冻结的配置。

</details>

<details>
<summary>重新构建语义 ID</summary>

```sh
python -m pip install -r requirements-tokenizers.txt
python -B -m sid_retrieval.tokenization --dataset industrial --method controlled \
  --output runs/industrial-four-sids
python -B -m sid_retrieval.tokenization --dataset office --method tiger \
  --output runs/office-tiger-sid
```

SID 构建命令也支持 `rqvae`、`onerec`、`ghost`、`sa2crq` 和 `crab`。受控实验对四种串行／并行配置使用相同的编码器和解码器初始化。训练 GR 时，用 `--artifact` 指向重新构建的 SID 目录。CRAB 可以通过 `--tiger-artifact` 使用重新构建的 TIGER 产物。

</details>

## 数据、校验与许可证

ReSID 使用 MiniOneRec 公开的 Amazon Reviews 2018 数据划分和 2,560 维商品向量。仓库的数据准备脚本保留原始数据划分、记录顺序和商品 ID，将用户 ID 统一替换为代号，并原样复制商品向量。ReSID 和所有基线使用同一套数据文件。

初始化命令在 `data/` 下重建 8 个数据文件，在 `artifacts/` 下恢复权重、SID 映射和参考预测。Git 会忽略这两个目录。发布清单记录了这些文件的 SHA-256 校验值。

上游的交互筛选、数据划分和商品文本向量化代码见 [MiniOneRec 数据准备说明](https://github.com/AkaliKong/MiniOneRec#2-data-preparation)。

| 数据集 | 商品数 | 训练集 | 验证集 | 测试集 |
| --- | ---: | ---: | ---: | ---: |
| Industrial and Scientific | 3,686 | 36,259 | 4,532 | 4,533 |
| Office Products | 3,459 | 38,924 | 4,866 | 4,866 |

[MiniOneRec 资源](https://huggingface.co/kkknight/MiniOneRec) · [Amazon Reviews 2018](https://cseweb.ucsd.edu/~jmcauley/datasets/amazon_v2/) · [冻结配置](configs/frozen.json) · [校验记录](verification/summary.json)

```sh
python -B -m unittest discover -s tests -v
python -B -m sid_retrieval.integrity --data --artifacts
```

项目代码采用 [Apache-2.0](LICENSE) 许可证。数据和由内容生成的文件遵循各自的上游条款，见 [NOTICE](NOTICE)。

## 致谢

ReSID 基于 [MiniOneRec](https://github.com/AkaliKong/MiniOneRec) 的公开发布成果。感谢 MiniOneRec 作者开源 Amazon Reviews 2018 数据划分，以及用于训练本文语义 ID 的 2,560 维商品向量；本仓库的数据准备直接沿用其流程（见 [MiniOneRec 数据准备说明](https://github.com/AkaliKong/MiniOneRec#2-data-preparation)）。同时感谢 [Amazon Reviews 2018](https://cseweb.ucsd.edu/~jmcauley/datasets/amazon_v2/) 数据集的维护者。

## 引用

如果 ReSID 对你的研究有帮助，欢迎引用我们的论文。以下 BibTeX 来自 [arXiv 官方导出](https://arxiv.org/bibtex/2611.16404)。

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
