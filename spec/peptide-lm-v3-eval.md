# PepBenchmark 评测规范（方案 A、方案 B 共用）

版本 v3，2026-12-28。配套文档：`peptide-lm-v3-plan-a.md`（单编码器、多种写法）、`peptide-lm-v3-plan-b.md`（两个编码器对齐）。

两个方案各由一个 agent 独立实现，最后的数字要放进同一张表。凡是“怎么评”的问题以本文档为准，“训什么”在各自的方案文档里。本文档里标“已核实”的内容，是我对照论文 PDF（arXiv 2604.10531v1，ICLR 2026）、PepBenchmark 仓库代码和 Hugging Face 上的数据文件逐项查过的；标“假设”的是没有实测的估计。

## 1. 评测范围

- 代码：GitHub `ZGCI-AI4S-Pep/PepBenchmark`，固定在 commit `2fdb73230d1cb3751355eb31b0bb46d8ab065229`（2026-09-26）。
- 数据：Hugging Face dataset `jiahuizhang/PepBenchData`，目录 `PepBenchData-50`（论文正文的全部结果用这个版本，肽长不超过 50）。
- 只评 31 个 single-peptide 数据集，名字就是数据目录名：

| 组 | 数量 | 数据集 | 划分 | 指标 |
|---|---|---|---|---|
| 天然，分类 | 22 | `ace_inhibitory` `allergen` `antiaging` `antibacterial` `anticancer` `antidiabetic` `antifungal` `antiinflamatory` `antimicrobial` `antioxidant` `antiparasitic` `antiviral` `bbp` `cpp` `dppiv_inhibitors` `hemolytic` `neuropeptide` `neurotoxin` `nonfouling` `quorum_sensing` `toxicity` `ttca` | `hybrid_split` | ROC-AUC（×100） |
| 天然，回归 | 4 | `antimicrobial_E_coli_mic` `antimicrobial_P_aeruginosa_mic` `antimicrobial_S_aureus_mic` `hemolytic_hc50` | `hybrid_split` | MAE |
| 非天然，分类 | 4 | `nc-antibacterial` `nc-antifungal` `nc-antimicrobial` `nc-hemolytic` | `ecfp_split` | ROC-AUC（×100） |
| 非天然，回归 | 1 | `nc-cpp_pampa` | `ecfp_split` | MAE |

- 不评：三个肽–蛋白相互作用数据集（`PpI`、`PpI_ba`、`nc-PpI_ba`）；`ace_inhibitory_ic50`（337 条，论文表 3 里没有它，不进平均）。
- 所有“平均”都按上表的分组算：22 个的平均、4 个的平均、4 个的平均，`nc-cpp_pampa` 单列。论文里的平均也是这样算的。

## 2. 数据文件（已核实）

每个数据集一个目录。用到的文件：

| 文件 | 内容 |
|---|---|
| `fasta.csv` | 一列，表头 `feature`。天然数据集是真实序列；非天然数据集里是“天然类似物”序列，不是真实结构 |
| `smiles.csv` | 一列，表头 `feature`，整个分子的 SMILES |
| `helm.csv`、`biln.csv` | 只有非天然数据集有。HELM 里多字符 monomer 有时不带方括号（如 `am`、`ac`），结尾是 `$$$V2.0` |
| `label.csv` | 一列，表头 `feature` |
| `hybrid_split.json`、`ecfp_split.json` 等 | `{"seed_0": {"train": [...], "valid": [...], "test": [...]}, ..., "seed_4": {...}}`，值是行号 |

- 非天然数据集用到的 monomer 结构在仓库的 `src/pepbenchmark/parser/monomers_merged.sdf`（612 条记录，611 个不同的符号）。
- 官方读取方式：`SinglePeptideDatasetManager(name, official_feature_names=[...], dataset_dir=".../PepBenchData-50")`，`set_official_split_indices(split_type=..., fold_seed=k)`，`get_train_val_test_features("dict")`。也可以直接读 CSV 和 JSON，结果必须和官方读取一致。
- 下载：`huggingface-cli download jiahuizhang/PepBenchData --repo-type dataset --include "PepBenchData-50/*" --exclude "*.pt" "*.npz" --local-dir ./PepBenchData`。
- 条数以实际下载为准。Hugging Face 上当前版本和论文表格略有出入：`nc-antibacterial` 1,644（论文 1,668）、`nc-antifungal` 403（407）、`nc-antimicrobial` 2,453（2,465）、`nc-hemolytic` 3,904（3,971）、`nc-cpp_pampa` 6,970（相同）。所以复现的数字不会和论文逐位相同。

## 3. 评测流程（必须逐条一致）

来源：论文表 17 和仓库 `src/pepbenchmark/model/plm_model.py` 的 `TrainingSettings`、`TrainerFactory`，两者一致。

1. 每个数据集跑 5 次，`(run_seed, fold_seed)` 依次为 `(42,0) (43,1) (44,2) (45,3) (46,4)`。训练随机性和划分一起变。
2. 全部参数一起微调，用 Hugging Face `Trainer`：最多 50 个 epoch，学习率 5e-5，batch 64（训练和评估相同），warmup 0，weight decay 0，学习率按 `Trainer` 默认的线性方式降到 0，每个 epoch 评估并保存，`load_best_model_at_end=True`，`metric_for_best_model="eval_loss"`，`EarlyStoppingCallback(early_stopping_patience=5)`，`seed=run_seed`，FP32。
3. 分类：2 个 logit 加交叉熵，打分用 softmax 后第 1 类的概率。回归：1 个输出加 MSE，标签不做任何变换。
4. 输入不截断：最大长度取该数据集最长样本的 token 数加 5，按 batch 内最长样本补齐。
5. 汇总：5 次的均值和标准差，标准差用 `ddof=0`（官方 `MultiRunResults.get_summary_stats` 的写法）。

实现要求：`TrainingArguments` 直接用官方的 `TrainerFactory.build_training_arguments(config, output_dir, seed)` 生成，自己写的部分只有模型包装、`Dataset` 和 collator。模型的 `forward(input_ids, attention_mask, labels=None, ...)` 返回带 `loss` 和 `logits` 的字典。分类头和官方 ESM 的 `EsmClassificationHead` 同结构（dropout → dense → tanh → dropout → 输出层），接在各方案规定的 pooled 向量上。

除了这套“原样流程”，允许另做一组“调过的流程”（例如学习率在 {5e-5, 1e-4, 3e-4} 里按验证集 loss 选）。两组结果分开存、分开列表，结果文件里用 `protocol` 一栏区分，最终对比以原样流程为准。

## 4. 开跑前的三项对齐检查

三项都通过才允许评自己的模型。

1. 官方 runner 加 `facebook/esm2_t6_8M_UR50D`，跑 `nonfouling`、`antiviral`、`antimicrobial_E_coli_mic`。论文数字是 77.3±1.3、86.0±1.1、0.539±0.023。5 次均值应落在论文均值加减一个标准差以内；差得多先查数据版本和划分文件。
2. 用自己的评测代码跑同一个 ESM2-8M、同样三个数据集，逐 seed 和第 1 步比较：AUC 相差不超过 0.5，MAE 相差不超过 0.01。
3. 官方 `build_fp_model("rf", fingerprint_type="ecfp6", ...)`（设置照 `notebook/model/fp_model.ipynb`）在 `nc-cpp_pampa` 上用 `ecfp_split`。论文数字是 MAE 0.649±0.006。这一步只用 CPU，用来确认非天然数据和划分读对了。

## 5. 每个方案必须报告的行

| 行 | 模型 | 输入 | 数据集 | 由谁跑 |
|---|---|---|---|---|
| P | 已发布的 `dzjxzyd/PepBERT-large-UniParc` | 字母序列 | 26 个天然 | A 和 B 都跑，用来互相核对两边的评测代码 |
| A-L | 方案 A 的模型 | 字母写法 | 26 个天然 | A |
| A-S | 方案 A 的模型 | 全部 residue 展开成 SMILES | 26 个天然加 5 个非天然 | A |
| A-M | 方案 A 的模型 | 混合写法（天然 residue 用字母，修饰 residue 展开） | 5 个非天然 | A |
| A-L→S | A-L 微调出的模型，不再训练 | 测试集换成全展开写法 | 26 个天然 | A |
| B0 | 原始 `aaronfeller/peptideclm-2-mlm-small` | SMILES | 31 个 | B |
| B1 | 对齐后的 SMILES 编码器 | SMILES | 31 个 | B |
| B-X | 对齐后两个编码器的冻结向量加线性探针 | 序列向量上训练，SMILES 向量上测试，以及反方向 | 26 个天然 | B |

P 这一行两个 agent 用相同 seed 各跑一遍，逐 seed 的差应在第 4 节第 2 项的容差内。超出就说明两边评测代码不一致，先对齐再继续。

## 6. 论文里的基线数字（已核实，来自表 2、3、4 和附录表 21、25、29）

天然数据集，`hybrid_split`：

| 模型 | 22 个分类的平均 AUC | 4 个回归的平均 MAE |
|---|---|---|
| RF（ECFP6） | 79.2 | 0.555 |
| XGBoost | 78.0 | 0.569 |
| LightGBM | 78.5 | 0.557 |
| GIN | 69.5 | 0.583 |
| Pepland | 63.9 | 0.595 |
| ChemBERTa-77M-MLM | 73.2 | 0.562 |
| PeptideCLM（`aaronfeller/PeptideCLM-23M-all`） | 62.9 | 0.587 |
| PepDoRA | 62.1 | 0.597 |
| ProtBERT | 69.0 | 0.584 |
| DPLM-150M / DPLM-650M | 80.9 / 81.2 | 0.504 / 0.498 |
| ESM2-8M / 35M / 150M / 650M | 80.3 / 80.6 / 80.6 / 80.6 | 0.503 / 0.493 / 0.486 / 0.469 |
| ESM2-8M-S（随机初始化，没有预训练） | 77.2 | 0.528 |
| ESM2-150M-F（在 193 万条短肽上继续预训练） | 81.5 | 0.486 |

非天然数据集，`ecfp_split`：

| 模型 | 4 个分类的平均 AUC | `nc-cpp_pampa` MAE |
|---|---|---|
| RF | 95.9 | 0.649 |
| XGBoost | 96.0 | 0.705 |
| LightGBM | 95.7 | 0.651 |
| GIN | 89.3 | 0.701 |
| Pepland | 84.8 | 0.742 |
| ChemBERTa | 89.1 | 0.712 |
| PeptideCLM | 70.3 | 0.822 |
| PepDoRA | 72.6 | 0.879 |

论文没有评 PepBERT 和 PeptideCLM-2，蛋白语言模型在非天然数据集上没有结果。所以 P、B0 这两行是新数字，要自己跑。

## 7. 读这些基线时要知道的四件事

1. 非天然分类数据集有捷径。负样本主要由生成模型从天然负样本改写而来。我在 Hugging Face 的当前数据上数过：`nc-antifungal` 的负样本里 43.5%（87/200）是完全没有修饰的线性天然肽，正样本里是 0/203；`nc-antibacterial` 是 39.7%（320/807）对 0.4%（3/837）。“有任何修饰就判阳性”这条规则的准确率分别是 0.720 和 0.702。四个非天然分类数据集的随机森林已经到 95.9，接近饱和。因此：每个非天然分类数据集都要同时报告这条规则的 AUC 作为参照；非天然部分以 `nc-cpp_pampa` 的 MAE 为主要指标。
2. 论文里 SMILES 模型的输入被截断过。仓库 `smiles_model.py` 里最大长度是 `min(最长字符数+10, 512)` 个 token。我用随机天然序列实测，原子级切分大约每个 residue 14.3 个 token，按这个比例 36 个 residue 以上的肽会被截断。这一点可能拉低了 SMILES 模型在天然数据集上的分数，具体影响没有量化。我们自己的 SMILES 输入不允许截断，结果文件里记录截断比例，应为 0。
3. 划分对结果影响很大（仓库 readme 自己写了）。比较两个模型时用同一 `(run_seed, fold_seed)` 的配对差：先算每个 seed 上的差，再报差的均值和标准差，不要只比两个均值。
4. `ecfp_split` 只把 Tanimoto 相似度不低于 0.95 的分子聚在一起，测试集里的 monomer 在训练集里基本都见过。它不能回答“没见过的 monomer 行不行”，那个问题由方案 A 自己的留出诊断回答。

## 8. 快速子集 Q10

只用于训练中途的决策，不进最终表。仍然跑 5 个 seed。

| 数据集 | RF | ChemBERTa | ESM2-8M | ESM2-150M-F |
|---|---|---|---|---|
| `nonfouling` | 76.4±1.5 | 76.2±1.0 | 77.3±1.3 | 78.2±1.0 |
| `antiviral` | 84.2±0.9 | 81.2±2.9 | 86.0±1.1 | 87.1±1.1 |
| `antiparasitic` | 86.8±1.6 | 85.0±1.3 | 90.7±1.4 | 91.6±1.5 |
| `hemolytic` | 82.7±2.7 | 80.2±2.0 | 84.5±2.4 | 84.3±2.7 |
| `toxicity` | 64.3±1.4 | 59.5±5.8 | 69.6±3.0 | 78.0±3.0 |
| 以上 5 个的平均 | 78.9 | 76.4 | 81.6 | 83.8 |
| `antimicrobial_E_coli_mic`（MAE） | 0.593±0.015 | 0.603±0.007 | 0.539±0.023 | 0.517±0.023 |
| `hemolytic_hc50`（MAE） | 0.517±0.042 | 0.498±0.040 | 0.422±0.042 | 0.412±0.020 |

| 数据集 | RF | ChemBERTa | PeptideCLM |
|---|---|---|---|
| `nc-antibacterial` | 94.4±1.4 | 91.9±2.7 | 71.4±1.8 |
| `nc-hemolytic` | 96.1±1.1 | 91.4±1.5 | 76.1±4.5 |
| `nc-cpp_pampa`（MAE） | 0.649±0.006 | 0.712±0.033 | 0.822±0.035 |

Q10 的 10 个数据集合计约 4.8 万条，是全部 31 个（约 19.9 万条）的四分之一左右。

## 9. 预训练语料和测试集的重叠

- 天然：统计每个天然数据集的测试序列在预训练语料（UniRef50 或 UniParc 的 50 以内子集）里原样出现的比例，写进报告，不做过滤。ESM-2 这些基线同样见过 UniRef 的序列。
- 非天然：预训练或对齐阶段用到的修饰肽，必须去掉在 5 个非天然数据集里出现过的分子，按 RDKit canonical SMILES 精确匹配。HELM-BERT 语料里的 `cycpeptmpdb_deduplicated.csv` 整个不用，因为 `nc-cpp_pampa` 就是 CycPeptMPDB 的 PAMPA 子集。

## 10. 结果文件

两个 agent 都写同一种长表 `results/pepbench_long.csv`，一行是一次运行的一个指标：

`plan, model_tag, checkpoint, input_mode, dataset, task, split_type, run_seed, fold_seed, metric, value, n_train, n_valid, n_test, best_epoch, max_len_tokens, truncated_frac, protocol, precision, code_commit, pepbench_commit, date`

- `input_mode` 取 `letters`、`smiles_full`、`mixed`、`letters_to_smiles`、`smiles`、`probe_aa_to_smiles` 等，和第 5 节的行对应。
- `protocol` 取 `exact` 或 `tuned`；`precision` 取 `fp32` 或 `bf16`。
- 另交一份汇总表，格式照论文表 2、3、4：每个数据集一行、每个模型一列，均值±标准差，最后一行是平均。
- 自己的模型想用 bf16 加速可以，前提是先在一个数据集上确认 bf16 和 FP32 的差在 seed 波动以内，并在 `precision` 一栏如实记录。对齐检查（第 4 节）必须用 FP32。

## 11. 怎样算“有差别”

这是我建议的判定线，不是论文的规定：分组平均的配对差超过 0.5 AUC（回归 0.01 MAE），并且组内多数数据集的差同方向，才说两个模型有差别。小于这个幅度一律写“没有可分辨的差别”。

## 12. 评测本身要花多少 GPU 时间

以下都是假设，没有在 L40S 上实测。按每个数据集平均训 20 个 epoch 后早停估算，31 个数据集跑满 5 个 seed 约 1,750 万条次的前向加反向。batch 固定为 64，小模型在短输入上主要受每步固定开销限制。

| 评测 | 粗估 |
|---|---|
| 字母输入，5M 级模型，26 个天然数据集 | 约 2 小时 |
| 全展开输入，5M 级模型，31 个数据集 | 约 5 到 10 小时 |
| SMILES 输入，32M 的 PeptideCLM-2 small，31 个数据集 | 约 5 小时 |
| Q10 子集 | 以上各项的四分之一左右 |

正式开跑前先在一个中等大小的数据集上计时，再按条数外推，把实测值写进报告。
