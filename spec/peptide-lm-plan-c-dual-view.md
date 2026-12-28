# 方案 C：残基级 + SMILES 双视图预训练（执行方案，第 2 版）

2026-12-28。给执行 agent 的完整说明。第 2 版改了两件事：

1. **评测换成 PepBenchmark**，流程照 `peptide-lm-v3-eval.md`（下称"评测规范"），结果和方案 A、B 进同一张表。
2. **修饰肽从第一步就混进训练**，不再先训天然肽、再加修饰肽。

背景见 `peptide-lm-design-v1.md`（分词器）和 `peptide-lm-training-v2.md`（训练思路）。冲突时：怎么评以评测规范为准，其余以本文为准。

标"实测"的数字是写本文时在 CPU 上跑出来的，标"估算"的没有验证过。GPU 训练还没有做过。

## 0. 先读这一节

**目标。** 训练一个肽编码器：天然肽上不输 PepBERT，同时能读修饰肽和环肽。做法是让同一条肽有两种写法，用一个编码器学，并让两种写法的表示对齐。

| 视图 | 内容 | 例子（A-C-G-C，两个 Cys 成二硫键） |
|---|---|---|
| A 残基级 | 字母 + 修饰残基 token + 连接 token，等价于精简版 HELM | `<A> <C> <R3> %91 <G> <C> <R3> %91` |
| B 混合 | 随机把一部分或全部残基换成 SMILES 片段 | `<A> <m> N[C@@H](CS %91 )C(=O) </m> <G> <C> <R3> %91` |

HELM、BILN 和 FASTA 都只是输入格式，先转成残基级写法再进模型，不作为单独的模态。

**必须停下来问人的四个点：**

1. 第 3 节的测试，或评测规范第 4 节的三项对齐检查，有任何一项不过。
2. 额外数据源（4.3）的识别报告有问题：除去 `no peptide HELM` 和 `no natural modification left` 这两类正常跳过的，仍有超过三成被跳过；或 `dropped.csv` 里某个额外来源的 `unreadable` 超过三成。
3. 小规模对照（第 8 节）跑完，先交结果表，不要自己开始全量训练。
4. 任何一步的实际用时超过第 11 节估算的 2 倍。

**不要做的事：** 不改评测划分；不在测试集上选超参数；不跳过失败的数据行而不报告条数；不用 v1 的 `hybrid_tokenizer_vocab.json`（原因见 5.3）；不用任何数据库自带的活性标签做预训练。

## 1. 附件

放在同一个目录，代码互相 import。

| 文件 | 用途 |
|---|---|
| `hybrid_peptide_tokenizer.py` | v1 分词器，加了 `max_unit` 参数；现在能读 HELM 里直接写结构的"内联单体" |
| `dual_view.py` | 两种视图、嫁接肽、混合批次、模型、损失、两个探针。参考实现，可以改写提速，但必须继续通过测试 |
| `plan_c_vocab.json` | 本方案的词表，384 个 token |
| `make_corpus.py` | 生成修饰肽语料、验证集和单体集，内含条数断言 |
| `extra_sources.py` | 把 PubChem、PeptideAtlas 的文件转成上一个脚本能读的格式 |
| `test_dual_view.py` | 验收测试 T1–T9 |
| `pepbench_eval.py` | PepBenchmark 评测：训练、打分、出表、配对比较 |
| `paper_baselines.csv` | 论文附录表 21、25、29 的全部基线，606 行 |
| `pepbenchmark_monomer_library.csv` | PepBenchmark 的 611 个单体，已转成分词器格式 |
| `heldout_monomers.csv`、`pampa_heldout_monomer_splits.csv` | 10 组留出单体划分 |

## 2. 外部资源

| 资源 | 位置 | 说明 |
|---|---|---|
| 天然肽语料 | HF 数据集 `dzjxzyd/UniParc_len_0_50` | 1,920 万条，单个 parquet（780 MB），列为 `Entry, Length, Sequence`。这就是 PepBERT 用的那份，不要重新从 UniProt 下载 |
| 修饰肽语料、单体库 | GitHub `clinfo/HELM-BERT`，commit `790c35e` | `data/mlm/*.csv`，`data/monomer_library/helm_monomer_library.csv` |
| 额外修饰肽 | PubChem、PeptideAtlas | 见 4.3 |
| PepBERT 权重 | HF 模型 `dzjxzyd/PepBERT-large-UniParc` | `tmodel_17.pt`、`model.py`、`tokenizer.json` |
| 评测代码 | GitHub `ZGCI-AI4S-Pep/PepBenchmark`，commit `2fdb732` | 仓库没有 LICENSE 文件，不要公开转发它的数据和单体库 |
| 评测数据 | HF 数据集 `jiahuizhang/PepBenchData`，目录 `PepBenchData-50` | 下载命令见评测规范第 2 节 |

环境：Python 3.11+，PyTorch 2.x（CUDA），rdkit，pandas，pyarrow，scikit-learn，transformers，accelerate，huggingface_hub。用官方 `TrainerFactory` 时还要 `peft` 和 `loguru`。

## 3. P0：准备与测试（不需要 GPU）

```bash
git clone https://github.com/clinfo/HELM-BERT && git -C HELM-BERT checkout 790c35e
git clone https://github.com/ZGCI-AI4S-Pep/PepBenchmark && git -C PepBenchmark checkout 2fdb732
huggingface-cli download dzjxzyd/PepBERT-large-UniParc --local-dir pepbert
python test_dual_view.py --helmbert HELM-BERT --pepbert pepbert
```

最后一行必须是 `ALL PASSED`。T7 检查的是：把 PepBERT 权重拷进本模型后，天然肽的输出和 PepBERT 一致。我这边只用随机权重测过，真实权重由你来测。

## 4. 数据

### 4.1 四种训练样本

| 样本 | 来源 | 参加哪些损失 |
|---|---|---|
| 天然肽 | UniParc | 全部 |
| 真实修饰肽 | 4.2、4.3 | 全部 |
| 嫁接肽 | 天然肽上随机换 1–3 个残基为库里的单体（`dual_view.graft`） | 除 `res` 外全部；被换的位置是随机的，猜不出来，所以不算残基预测。其余位置照常算 |
| 单个单体 | 单体集，当作只有一个残基的肽（`dual_view.lone_monomer`） | 除 `res` 外全部；只有一个残基，不会被掩 |

嫁接肽的作用是让模型在正常序列里见到大量不同的非天然单体。真实修饰肽里这样的例子太少（见 4.2）。

**天然肽的准备：**

1. 只保留完全由 20 种标准氨基酸组成的序列。语料里有 X、B、Z、U，记录过滤掉多少条。
2. 固定随机种子抽 20,000 条作验证集。再抽 200 万条作小规模训练集。
3. 存成 `uint8` 定长数组（每残基 1 字节），用 memmap 读。不要在训练时逐行读 parquet。

### 4.2 现有修饰肽

先收集 PepBenchmark 五个修饰肽数据集（`nc-antibacterial`、`nc-antifungal`、`nc-antimicrobial`、`nc-hemolytic`、`nc-cpp_pampa`）的全部 SMILES，每行一条写进 `nc_smiles.txt`，然后：

```bash
python make_corpus.py --helmbert HELM-BERT --out data/ --exclude nc_smiles.txt
```

| 步骤 | 条数（实测，未加 `--exclude`） |
|---|---|
| HELM-BERT 的四个来源合计 | 75,260 |
| 去掉整个 CycPeptMPDB（它是渗透性测试集） | 67,272 |
| 去掉含 79 个留出单体的肽（按结构比对，不按名字） | 63,030 |
| 其中其实是普通天然线性肽，移到天然肽池 | 12,590（Propedia 的 9,117 条全部，ChEMBL 的 3,473 条） |
| **真正的修饰肽** | **50,440**（CREMP 34,159，ChEMBL 16,281） |
| 其中训练 / 验证 | 47,440 / 3,000 |

再去掉 PepBenchmark 里的分子大约还少 100 条，以脚本输出为准。

**第 1 版把 63,030 全部叫作修饰肽，是错的。** 另外要知道这 5 万条的构成：

- CREMP 的 34,159 条全是 4–6 个残基的小环肽，主要由天然、D 型和 N-甲基残基组成。
- 含有"没有单 token 的单体"的肽只有 17,084 条。
- 天然翻译后修饰几乎没有：含磷酸化 Ser、Thr、Tyr 的肽分别是 20、14、158 条，含乙酰化 Lys 的是 0 条。

单体集：3,020 个（已去掉留出单体），其中 2,954 个没有单 token，只能写成 SMILES；1,681 个两端都能连，可以用来嫁接。

留出单体在 10 组划分里全部剔除，所以**一次预训练对 10 组划分都有效**。

### 4.3 额外修饰肽

| 来源 | 加不加 | 理由 |
|---|---|---|
| **PubChem** | **加，优先** | 截至 2025-08-11 有 867,922 条肽的 HELM。单体种类多，结构直接写在 HELM 里，不依赖单体库 |
| **PeptideAtlas 的修饰 build** | **加，每种修饰最多 5 万条** | 补天然翻译后修饰。磷酸化 build（2025-12）标注约 309 万条不同的磷酸肽，但修饰只有几种，多了会挤掉别的 |
| Propedia | 已在语料里 | 去重后 9,117 条，全是天然线性肽 |
| Peptipedia v2 | 默认不加 | 约 390 万条，主要是天然序列。它的处理代码会读入 PeptideAtlas 的序列文件，和 PeptideAtlas 重复；而天然肽我们已有 1,920 万条。要用也只能当无标签序列并入天然肽池 |
| DBAASP v4 | 暂不加 | 只有 SMILES 没有 HELM，要先切回单体；和 PepBenchmark 的活性数据集重叠多 |

```bash
# PubChem：文件约 54 MB
wget https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/Extras/CID-Biologics.tsv.gz
python extra_sources.py pubchem --in CID-Biologics.tsv.gz --out extra_pubchem.csv

# PeptideAtlas：在 https://peptideatlas.org/builds/human/phospho/ 等页面下载
# "Database tables exported as TSV dump file"。不要用 FASTA，那里面没有修饰信息
wget https://peptideatlas.org/builds/human/phospho/202512/atlas_build_606.tsv.zip
python extra_sources.py peptideatlas --in atlas_build_606.tsv.zip --ptm phospho --max-n 50000 --out extra_phospho.csv
# 乙酰化、甲基化、泛素化 build 同样处理：--ptm acetyl | methyl | ubiquitin

python make_corpus.py --helmbert HELM-BERT --out data/ --exclude nc_smiles.txt --extra extra_*.csv
```

**这两个文件我都没能下载，`extra_sources.py` 只在自己造的小样例上测过。** 可能出问题的地方：

- PubChem 文件的列结构没有核实，脚本按内容找以 `PEPTIDE1{` 开头的那一列。
- PeptideAtlas 的表名和列名来自它的公开表结构；`S[167]` 这种写法和质量数对照表按质谱软件的通行约定写，没有对过真实文件。脚本会列出每种不认识的写法和条数，**先看这份报告再用**。
- 二甲基赖氨酸不收，因为它在 79 个留出单体里。二甲基精氨酸不收，因为质量分不出对称和不对称两种。甲硫氨酸氧化、半胱氨酸烷基化和各种标记试剂当作实验操作痕迹，还原成原来的残基。

`make_corpus.py` 对额外来源做同样的过滤：留出单体按结构比对，CycPeptMPDB 和 PepBenchmark 的分子按忽略电荷和互变异构的结构比对，再去重。过滤明细在 `data/dropped.csv`。额外来源里的新单体自动并入单体集。

PeptideAtlas 的数据是 CC BY-NC 4.0，只能非商用。Peptipedia 同样限非商用。

### 4.4 读 PepBenchmark 的 HELM

PepBenchmark 用自己的一套单体名。直接用 HELM-BERT 的单体库去编码，`nc-hemolytic` 有 13%、`nc-cpp_pampa` 有 11%、`nc-antimicrobial` 有 5% 的肽会报 `unknown monomer`（实测，读到的部分）。`pepbench_eval.py` 已经换成附带的库。用这个库后，我读到的 6,798 条不同的 HELM 全部能编码；抽查的 883 条解码后与它自带的 SMILES 完全一致。

## 5. 表示

### 5.1 槽位

每个残基占一个槽位。槽位 0 是 `<N_H>`，槽位 L+1 是 `<C_OH>`。同一残基在两种视图里的槽位号相同，模型的位置编码用槽位号，不用 token 序号。天然线性肽的 A 视图因此和 PepBERT 的输入逐 token 对应。

展开的残基占多个 token，另加一个可学习的槽内序号嵌入（初始为 0）。残基的表示是槽内 token 输出的平均；整条肽的表示是所有残基槽位的平均，不含首尾。

### 5.2 视图采样（`dual_view.sample_plan`）

- **掩码：** 两个视图各自独立，15% 的残基整槽换成一个 `<mask>`。掩码后长度不变，看不出原来是不是修饰残基。
- **展开（只在 B）：** 30% 的肽全部展开；其余 70% 的肽，每个残基以 p 的概率展开，p 从 0.15–0.5 均匀抽。
- **片段级掩码：** 展开的残基里再随机掩 15% 的片段 token。
- **BPE-dropout：** 0.1。展开写法预先算好 64 种，查表使用。

### 5.3 为什么换词表

v1 的 512 词表没有限制合并长度，结果 F、G、L、R、W 整个残基被合并成**一个** token，例如 `N[C@@H](Cc1ccccc1)C(=O)`。这样"展开"只是换了个代号，模型看不到结构。

本方案限制每个 token 最多合并 6 个原子级 token（`fit(..., vocab_size=384, max_unit=6)`）：

| | v1 词表 | 本方案 |
|---|---|---|
| 只占 1 个 token 的天然残基 | 5 个 | 0 个 |
| 每个天然残基展开后的平均长度（含 `<m></m>`） | 4.05 | 5.45 |
| 留出单体、PepBenchmark 单体的未知 token | 0 | 0 |

例：F 写成 `N[C@@H](C` `c1cc` `ccc1` `)C(=O)`，W 写成 `N[C@@H](C` `c1c` `[nH]c2cc` `ccc12` `)C(=O)`，片段在不同残基间共享。

## 6. 模型

`dual_view.DualViewEncoder`。主干与 PepBERT-large 相同：**6 层**、320 维、8 头、前馈 640，无 dropout。PepBERT-large 是 4,947,869 参数，本模型连同四个输出头是 5.6M。

四个输出头：残基身份（76 类）、片段 token（384 类）、单体化学向量（532 维）、对比学习投影（128 维）。

放大版只在第 10 节的判据通过后才用：12 层、480 维、12 头、前馈 1,920，34.4M 参数。

权重统一存成 `torch.save({"model": model.state_dict(), "arch": dict(d=320, n=6, h=8, ff=640)}, path)`，评测脚本按这个格式读。

## 7. 损失（`dual_view.losses`）

| 项 | 权重 | 位置 | 内容 |
|---|---|---|---|
| `res` | 1.0 | A、B 中被掩的残基，嫁接位置除外 | 预测残基身份。A 视图上就是 PepBERT 的 MLM |
| `conv` | 0.2 | B 中展开且可见的残基 | 由 SMILES 预测字母，即"转换"任务 |
| `tok` | 0.5 | 展开残基内被掩的片段 | 预测片段 token |
| `align` | 0.2 | B 中展开、A 中可见的同一残基 | 残基级对比学习：SMILES 写法要找到自己的字母写法。同种单体不作负样本，字母一侧停梯度 |
| `nce` | 0.1 | 整条肽 | A、B 两种写法互为正样本。序列相同的肽不作负样本 |
| `chem` | 0.2 | 所有残基，包括可见字母 | 预测单体的化学向量：带手性的 Morgan 指纹、14 个描述符、6 个标记 |

各项权重是起点，没有调过。训练日志必须逐项记录。

两处说明：

- `align` 用对比学习而不是余弦相似度。两个视图共用位置编码，没训练时余弦就有约 0.8，日志上看不出有没有真的对齐。在小模型上两种做法效果一样（见过的残基都是 100%），所以这不是性能上的选择。
- `chem` 不能对 532 维直接取平均。指纹大多是 0，数值只有约 0.01，会被约 3 的主损失淹没。现在拆成指纹方向、描述符、标记三部分，各自量级约为 1。

## 8. 训练

### 8.1 每批怎么配

真实修饰肽只有约 4.7 万条，天然肽有 1,920 万条。固定比例会让修饰肽被重复几百遍，所以规则是：**每条真实修饰肽全程最多看 30 遍，名额不够用嫁接肽补满**（`dual_view.quota`）。

| 每批 512 条 | 天然 | 真实修饰 | 嫁接 | 单体 |
|---|---|---|---|---|
| 小规模，只有现有的 4.7 万条 | 320 | 45 | 83 | 64 |
| 小规模，假如加上额外来源后有 30 万条 | 320 | 96 | 32 | 64 |
| 全量，只有 4.7 万条 | 416 | 3 | 61 | 32 |

实际条数出来后用 `quota()` 重算。训练中每 1,000 步同时记录天然验证集和修饰肽验证集的损失。修饰肽验证损失连续 3 次上升而训练损失还在降，就把修饰名额减半，让给嫁接肽，并记录在哪一步改的。

验证集是随机抽的，和训练集有近似的肽，所以这条曲线偏乐观，只用来发现过拟合。

### 8.2 对照版本

所有版本用同样的模型大小和步数。A0–A5 用同样的肽，只改输入和损失；三个对照只改数据。

| 版本 | 输入 | 损失 | 回答什么问题 |
|---|---|---|---|
| A0 | 只有残基级，库外单体记为 `<unk>`，全程不见 SMILES | res | 基线：没有 SMILES 行不行 |
| A1 | 残基级，库外单体固定写成 SMILES，不随机展开 | res、tok | 随机展开有没有用 |
| A2 | 全部写成 SMILES | res、conv、tok | 只用 SMILES 行不行 |
| A3 | A + B 两视图 | res、conv、tok | 两视图本身有没有用 |
| A4 | 同 A3 | 加 align、nce | 对比学习有没有用 |
| A5 | 同 A4 | 加 chem | 化学向量有没有用 |
| **A5-天然** | 同 A5，真实修饰和嫁接的名额全给天然肽，保留单体 | 同 A5 | **修饰肽进训练集到底有没有用** |
| **A5-无嫁接** | 同 A5，嫁接名额给天然肽 | 同 A5 | 嫁接肽有没有用 |
| A5-留出 | 同 A5，F、K、T 及其 D、N-甲基变体永远不展开（`never_expand`） | 同 A5 | 只用于 E4 的字母识别诊断 |

A0 看不到单体结构，它的单体名额换成天然肽，嫁接位置记为 `<unk>`。

### 8.3 小规模（P1）

- **长度：** 200 万条天然肽过 5 遍，31,250 步。
- **优化：** AdamW，学习率 8e-4，betas (0.9, 0.98)，权重衰减 0.01，2,000 步预热后线性降到十分之一，梯度裁剪 1.0，bf16。发散就降到 4e-4。
- **种子：** 先每个版本 1 个；再给 A0、A5、A5-天然各补 1 个。

### 8.4 全量（P2，得到批准后）

胜出的版本加 A0 对照，用全部约 1,920 万条天然肽过 10 遍，每批天然 416 条，约 461,500 步。之后视结果决定是否训 34.4M 版本。

## 9. 评测

**主评测是 PepBenchmark。** 数据、流程、种子、统计方法全部照评测规范，`pepbench_eval.py` 按它的"原样流程"实现：全部参数一起微调，5 组固定的（训练种子，划分种子），FP32，输入不截断。

### 9.1 先做对齐检查

评测规范第 4 节的三项全部通过，才能评自己的模型。第 2 项是用自己的评测代码跑 ESM2-8M，本脚本不含 ESM2 的读取，需要你补一个输入和模型包装，训练参数沿用脚本里的 `training_args`。

给脚本加上 `--pepbench PepBenchmark`，它会从官方 `TrainerFactory` 取训练参数，并检查和脚本自带的是否一致。我用一个随机的小模型在 `nc-antifungal` 上比过两种取法，5 个种子的分数完全相同（CPU，transformers 5.27）。换了 transformers 版本就再比一次。

### 9.2 要报告的行

| 行 | 模型 | 输入写法 | 数据集 |
|---|---|---|---|
| P | 已发布的 `dzjxzyd/PepBERT-large-UniParc` | 字母 | 26 个天然。和方案 A、B 各自跑的同一行核对 |
| C-L | 方案 C | 字母 | 26 个天然 |
| C-S | 方案 C | 全部写成 SMILES | 全部 31 个 |
| C-M | 方案 C | 混合：有单 token 的用 token，其余写成 SMILES | 5 个修饰肽 |
| C-L→S | C-L 微调出的模型，不再训练 | 测试集换成全 SMILES | 26 个天然 |
| 规则 | "有任何修饰就判阳性" | – | 4 个修饰肽分类 |

```bash
D="--data PepBenchData/PepBenchData-50 --helmbert HELM-BERT --pepbench PepBenchmark"
python pepbench_eval.py run $D --pepbert pepbert --tag PepBERT-large-UniParc --mode letters --sets natural   # P
python pepbench_eval.py run $D --ckpt runs/A5_s0.pt --tag A5_s0 --mode letters     --sets natural            # C-L 和 C-L→S
python pepbench_eval.py run $D --ckpt runs/A5_s0.pt --tag A5_s0 --mode smiles_full --sets all                # C-S
python pepbench_eval.py run $D --ckpt runs/A5_s0.pt --tag A5_s0 --mode mixed       --sets nc                 # C-M
python pepbench_eval.py rule --data PepBenchData/PepBenchData-50 --helmbert HELM-BERT                        # 规则
python pepbench_eval.py table                                        # 和论文基线并排
python pepbench_eval.py diff --a A5_s0:mixed --b A0_s0:mixed         # 按种子配对
```

结果写进 `results/pepbench_long.csv`，列和评测规范第 10 节一致。中断后重跑同一条命令，已完成的会跳过。

### 9.3 小规模阶段只跑 Q10

Q10 是评测规范第 8 节的 10 个数据集：7 个天然，3 个修饰。把上面命令里的 `--sets` 换成 `q10`，每种写法会自动挑出适用的数据集。

- 所有版本跑 `letters` 和 `mixed`；**A2 例外，只跑 `smiles_full`**，它训练时从没见过字母。
- A0 跑 `mixed` 时加 `--unk-nonmacro`。
- A5 加跑 `smiles_full`。
- A0 和 A1 的 `letters_to_smiles` 没有意义，不看。

31 个数据集的完整评测只给 P2 的模型和 P 这一行。

### 9.4 内部诊断

PepBenchmark 的修饰肽划分里，测试集的单体在训练集里基本都见过，回答不了"没见过的单体行不行"。下面两项补这个缺口，不进和 A、B 的对比表。

- **E3 没见过的单体：** `pampa_heldout_monomer_splits.csv` 的 10 组划分。冻结表示加 `ExtraTreesRegressor(200, max_features=0.2)`，报 R²。已有基线（实测，10 组平均）：Morgan 指纹 0.450，单体计数 0.386。
- **E4 能不能读没见过的结构：**
  - `unseen_monomer_retrieval`：79 个留出单体各自写成 SMILES，由模型预测指纹，看正确结构在 3,099 个里排第几。随机水平约 1,550。只对带 `chem` 的版本有意义。
  - `heldout_residue_probe`：只在"A5-留出"上跑，看 F、K、T 写成 SMILES 后最接近哪个字母。随机水平 5%。

### 9.5 论文参考值

评测规范第 6 节有完整的表，`paper_baselines.csv` 有每个数据集的数。最要紧的几个：

| | 22 个天然分类 AUC | 4 个天然回归 MAE | 4 个修饰分类 AUC | nc-cpp_pampa MAE |
|---|---|---|---|---|
| ESM2-150M-F | 81.5 | 0.486 | – | – |
| ESM2-8M | 80.3 | 0.503 | – | – |
| 随机森林 | 79.2 | 0.555 | 95.9 | 0.649 |
| ChemBERTa | 73.2 | 0.562 | 89.1 | 0.712 |
| PeptideCLM | 62.9 | 0.587 | 70.3 | 0.822 |

修饰肽上要赢的对手是随机森林，不是 PeptideCLM。4 个修饰分类数据集已经接近饱和，还有捷径（见第 12 节），所以**修饰肽以 `nc-cpp_pampa` 的 MAE 为主**。

## 10. 判据

先写下，跑完逐条对照，不许事后改。"有差别"按评测规范第 11 节：配对差的平均超过 0.5 AUC 或 0.01 MAE，且多数数据集同方向。

| 编号 | 判据 | 不过说明什么 |
|---|---|---|
| G1 | A0 的天然肽掩码验证损失在 2.65–2.85 之间 | 代码有问题。参照：PepBERT 在全量 UniParc 上第 1 轮验证损失 2.70，最好 2.52；瞎猜约 3.0 |
| G2 | Q10 的 7 个天然数据集上，A5 的 C-L 不比 A0 差（按上面的标准） | 展开或修饰肽损害了天然肽建模。先把全展开比例从 30% 降到 10%，再减嫁接名额 |
| G3 | A5 的 E4 检索：正确结构进前 10 的比例不低于 50% | 模型没学会读 SMILES，见下 |
| G4 | E3：A5 减 A0 的 10 组配对差平均大于 0，至少赢 8 组，且平均 R² 高于 0.450 | 化学信息没有转化成预测能力 |
| G5 | Q10 的 5 个天然分类数据集上，C-L→S 比 C-L 下降不超过 1 个点 | 两种写法没有真正对齐 |
| G6 | `nc-cpp_pampa` 的 C-M：A5 的 MAE 比 A5-天然低至少 0.01，且 5 个种子里至少 4 个同方向 | 修饰肽进训练集没有带来好处 |

**读结果：**

- A4 与 A3 无差别：对比学习没用，删掉。
- A3 与 A1 无差别：随机展开没用，退回固定写法。
- A5 与 A5-无嫁接无差别：嫁接没用，删掉，全量时把名额还给天然肽。
- A5 与 A0 在 C-M、E3 上无差别：SMILES 没带来好处，直接用"PepBERT 加几十个修饰 token"，这也是可以发表的结论。
- G4 不过而 G3 过：模型读懂了结构但任务用不上，换下游任务前先和人讨论。

**G3 是最关键、也最没把握的一条。** 我用一个 2 层、128 维的小模型和 6,463 条天然肽在 CPU 上试过，只为检查代码和方向，不能当结论。那次还没有嫁接肽：

| 小模型设置（都留出了 F、K、T） | 训练时展开过的残基，字母识别率 | 没展开过的 F、K、T | 79 个没见过的单体：中位排名 / 进前 10（共 3,099 个） |
|---|---|---|---|
| A3，500 步 | 9%–94% | 0%–30% | – |
| A4，500 步 | 100% | 约 0% | – |
| A5，500 步，每批 16 个单体 | 100% | 约 0% | 259 / 5% |
| A5，1,500 步，每批 32 个单体 | 未测 | 指纹空间里 F 认对 44/58，K、T 仍错 | 55 / 28% |

读法：

- 对比学习能把见过的残基对齐，但只有对比学习时，模型是在背表。
- 错得有规律：K 被认成 R，T 被认成 V 或 S，都是化学上相近的残基。
- 让模型读懂新结构的是化学向量，而且要有足够多的单体和步数。

F、K、T 的字母识别率**不作判据**。模型在训练中学到"写成 SMILES 的残基从来不是 F、K、T"，这个指标天然偏低，只用来看错在哪。

G3 不过时按顺序试：把单体名额从 64 提到 128；加入 PubChem 带来的新单体（如果还没加）；扩充单体库（v2 第 5 节记了一个约 38.7 万个类氨基酸分子的来源）。

## 11. 预算（L40S，48 GB）

每条天然肽平均约 30 个 token（A 视图）和 87 个 token（B 视图），取自语料里两段共 200 条，不是随机样本。下表假设 5M 模型每秒处理 30 万 token，**这个速度没有在 L40S 上测过**。

| 内容 | 估算 |
|---|---|
| P1，六个版本各 1 个种子 | 约 7.5 小时 |
| P1，三个对照各 1 个种子 | 约 5 小时 |
| P1，A0、A5、A5-天然补第 2 个种子 | 约 4 小时 |
| Q10 评测，每个模型 | 字母加混合约 1 小时；全 SMILES 约 1–2.5 小时 |
| P2，胜出版本，1,920 万条 × 10 遍 | 约 26 小时 |
| P2，A0 对照 | 约 7 小时 |
| 31 个数据集的完整评测，每个模型 | 约 8–13 小时 |

**开始 P1 前先跑 1,000 步**，实测每秒 token 数，把上表重算一遍再继续。如果 GPU 利用率低，瓶颈多半在数据：参考实现的批次构建是单进程的，用多进程 DataLoader，并按长度分桶。

## 12. 其他已知问题

- **`Pip` 和 `dPip`** 在 ChEMBL 与 CycPeptMPDB 里手性相反。一律按结构比对，不按名字。
- **PepBenchmark 的单体库里 `meK` 有两条，结构不同。** 官方读取方式保留后一条，附带的 CSV 已照此处理。自己读 SDF 时不要保留前一条。
- **`antioxidant` 的条数：** 论文表 1、2、21 写 390，附录表 7 是 1,146 + 195 + 195，HF 上是 2,228 条。390 应是笔误，以 HF 数据为准。
- **修饰肽分类有捷径。** `nc-antifungal`、`nc-antibacterial` 的负样本里有约四成是没有任何修饰的普通肽，正样本里几乎没有。所以必须同时报"规则"那一行。
- **天然数据集的测试序列可能就在预训练语料里。** 照评测规范第 9 节，统计比例写进报告，不过滤。
- **UniParc 冗余高。** 同批里会有高度相似的肽，被 `nce` 当成负样本，所以它的权重只有 0.1。
- **输入必须是 FASTA、HELM 或 BILN。** 任意写法的整分子 SMILES 要先切回单体，本方案不含这个工具。BILN 用 PepBenchmark 的 `convert.Biln2Helm` 转换。
- **每条肽最多 9 个跨残基键。**

## 13. 交付物

1. `results/summary.md`：第 10 节判据逐条的结果，加各版本的 Q10 和 E3、E4 表（均值 ± 标准差）。
2. `results/pepbench_long.csv` 和 `results/pepbench_tables.md`。
3. 训练日志（逐项损失、两个验证集的损失、每秒 token 数）和配置文件。
4. P1、P2 的权重。
5. `data/dropped.csv`、`extra_sources.py` 的识别报告、过滤和失败条数，以及与本文不一致之处的清单。

可选消融（主实验完成后）：在修饰肽上加第三种视图，直接输入原始 HELM 字符串。预期没有提升，用来回答审稿人"为什么不加 HELM"。
