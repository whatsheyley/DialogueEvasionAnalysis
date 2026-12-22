# 对话问答回避检测与跨场景迁移分析

记者问的是有没有投票，受访者说自己投了票，同时拒绝透露投给谁。对原问题来说，他给出了明确回答。这个例子来自 QEvasion 测试集第 260 号，也说明判断回避需要把回答和具体问题放在一起。

本项目在 QEvasion 上比较回答清晰度分类方法，在 QNLI 上检验跨任务复用的边界，并研究目标任务的标注量如何影响分类结果。仓库仅提供源码、版本清单与汇总指标，原始数据、预训练权重和逐条预测均留在本地。

## 实验设置与主要结果

- QEvasion 按公开训练集和测试集划分，分别有 3,448 和 308 条。预测顺序为明确回答、模糊回答、明确不答。平衡词频模型使用单词及相邻双词，Macro-F1 为 41.76%，冻结 MiniLM 为 39.79%，融合后为 42.04%。原实验的补充两步分类为 45.35%。
- QNLI 用 104,743 条训练记录和 5,463 条有标签的验证记录，类别顺序为含答案、不含答案。直接迁移把明确回答的概率当作含答案概率，另外两类合并。其 Macro-F1 为 33.65%，只找回 2,702 条正例中的 4 条。目标重训独立拟合词表与分类器。

| QNLI 训练比例 | 训练条数 | 单词 Macro-F1 | 单词及相邻双词 Macro-F1 |
| --- | ---: | ---: | ---: |
| 10% | 10,475 | 58.27% | 57.43% |
| 30% | 31,423 | 59.49% | 59.07% |
| 100% | 104,743 | 61.18% | 60.57% |

每类单独打乱、按比例四舍五入取整，同一随机种子下 10% 是 30% 的子集。两个特征方案共享相同训练行，各自从头拟合。小样本档使用种子 42 至 46，表中给出五次均值。全量每种特征只训练一次。各档使用同一验证集，重复抽样反映训练子集的差异，不能视为五个独立测试集。

## 复现

在仓库根目录运行。原环境为 Windows 11、Python 3.13.15，CPU 最多使用四个计算线程。量化权重针对 x86-64 AVX2。首次获取依赖和数据需要联网，后续实验可离线运行。

```powershell
python -m pip install -r requirements.txt
python -B fetch_assets.py
python -B run_experiment.py
python -B efficiency.py
python -B compare_models.py
python -B diagnostics.py
python -B check_results.py
```

- `manifest.json` 固定数据与权重的地址、版本和 SHA-256。已备好原实验的六个数据与模型文件时，可直接放在根目录下的 `assets/` 中。获取脚本会核对已有文件。
- `run_experiment.py` 在 `results/` 生成主实验汇总和逐条预测。混淆矩阵的行是真实标签，列是预测标签。
- `efficiency.py` 在 `efficiency/` 生成 22 份预测和分档统计。标准差使用样本标准差，全量档记为 null。
- `compare_models.py` 复算原实验补充的细类映射及按采访抽样的分差，写入 `comparison/`。期末扩展选用数据效率。
- `diagnostics.py` 输出同轮子问题、正例检出数和配对分差。`check_results.py` 从逐条预测重新计算 10 组主实验和 22 次扩展的指标，对照 `scores.json`。运行前请备份本地同名结果。不同版本或硬件可能造成浮点差异。
- `scores.json` 中 main 为主实验，efficiency.runs 和 efficiency.summary 为扩展明细与均值，diagnostics 为诊断统计，supplement 为原实验两步法。配置与指标均可直接查阅。

## 资料来源

[Thomas 等，2024](https://aclanthology.org/2024.findings-emnlp.300/) · [QEvasion](https://huggingface.co/datasets/ailsntua/QEvasion) · [GLUE / QNLI](https://huggingface.co/datasets/nyu-mll/glue) · [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)

