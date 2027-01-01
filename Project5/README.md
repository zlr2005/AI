# Project5 · 多模态情感分析

给定社交媒体帖子及其配图，预测 `positive`、`neutral` 或 `negative`。实验将比较纯文本、纯图像和图文融合模型，分析图片在什么情况下能帮助判断情感。

**阶段 06 · 文本预处理与图像增强。** 在分组隔离的 600 条开发样本上，M3 配合 T3-noPunct 清洗和原图取得当前最高 Macro-F1（62.45%），第五阶段 M4 等权融合的准确率仍最高（74.83%）。这些是种子 42 的开发集结果，尚未评分独立留出集或生成官方预测。

[数据检查统计](results/data_audit.md) · [固定划分摘要](results/split_lock.json) · [基线配置](configs/baselines.json) · [基线结果](results/baselines.json) · [融合配置](configs/fusion.json) · [融合与 D1 结果](results/fusion.json)

[阶段 06 配置](configs/preprocessing.json) · [预处理实验结果](results/preprocessing.json)

## 项目结构

~~~text
AI/
└── Project5/
    ├── README.md
    ├── .gitignore              排除原始数据、虚拟环境、缓存与模型权重
    ├── requirements.txt        当前阶段的依赖版本
    ├── configs/baselines.json  编码器版本、权重校验值与训练参数
    ├── configs/fusion.json     M4 文本权重候选与选取容差
    ├── configs/preprocessing.json  文本版本、增强强度、随机种子和 TI 选取规则
    ├── src/data.py             有序清单、图文读取、指纹、提交格式校验
    ├── src/splits.py           连通分组、分层配额、D1 对照与清单读取
    ├── src/metrics.py          统一三分类评分与按 guid 对齐
    ├── src/features.py         冻结编码器与特征缓存
    ├── src/baselines.py        多数类、分类头和共用训练循环
    ├── src/fusion.py           双分支投影与拼接、概率加权和 D1 行序检查
    ├── src/preprocessing.py    文本清洗、图像变换和训练视图轮换
    ├── src/view_features.py    分词统计与额外视图的冻结特征缓存
    ├── scripts/use_local_cache.ps1  项目盘下载缓存与临时目录
    ├── scripts/check_env.py    Python、Pillow、设备与外部数据路径检查
    ├── scripts/audit_data.py   清单核对、训练集统计与重复检查
    ├── scripts/make_splits.py  重建、校验和保存本地划分
    ├── scripts/download_models.py  固定版本下载与校验
    ├── scripts/run_baselines.py    32 条试跑、完整训练与验证
    ├── scripts/run_fusion.py   主划分 M1–M4 与 D1 的 M1、M3
    ├── scripts/run_preprocessing.py  M3 单因素实验和 TI 四格对照
    ├── tests/                  数据、划分、指标、缓存、训练和融合回归测试
    ├── results/data_audit.md   复核后的汇总数字
    ├── results/split_lock.json 划分统计和整体摘要，不含逐条编号
    ├── results/baselines.json  阶段 04 三组开发集结果、资源开销和环境
    ├── results/fusion.json     阶段 05 主表、完整调权记录与 D1 分组结果
    └── results/preprocessing.json  阶段 06 全体、短文本与含话题子集结果
~~~

## 配置环境

实测环境为 Windows 11、Python 3.13.3、PyTorch 2.8.0+cu128、CUDA 12.8、RTX 5060 Laptop 8 GB。以下示例使用 PowerShell，在目标磁盘克隆仓库。已有仓库时直接进入 Project5，无需重复克隆。

~~~powershell
git clone https://github.com/zlr2005/AI.git
Set-Location -LiteralPath './AI/Project5'
~~~

以下命令在 Project5 下执行。每个新会话先运行缓存脚本，令项目依赖缓存、模型下载缓存和临时目录位于项目盘的 `.cache/`，仅对本次 PowerShell 会话生效。使用已安装的 Python 3.13，无需激活环境。已有虚拟环境时跳过创建步骤。

~~~powershell
. .\scripts\use_local_cache.ps1
uv venv --python 3.13 --no-python-downloads .venv
$py = '.\.venv\Scripts\python.exe'
uv pip install --python $py --index https://download.pytorch.org/whl/cu128 "torch==2.8.0+cu128"
uv pip install --python $py -r requirements.txt
& $py scripts/check_env.py --require-cuda
& $py -m unittest discover -s tests -v
~~~

没有安装 uv 时也可用下面的命令。只用 CPU 时跳过指定 cu128 的安装命令，并在试跑和训练时加 `--device cpu`。单元测试不依赖课程数据、权重或 GPU。

~~~powershell
. .\scripts\use_local_cache.ps1
python -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install "torch==2.8.0+cu128" --index-url https://download.pytorch.org/whl/cu128
& $py -m pip install -r requirements.txt
& $py -m unittest discover -s tests -v
~~~

## 放置数据并复核

老师的原始数据单独保存在整个 AI 仓库之外。将下面的 `$data` 改为实际解压目录，需直接包含这三个条目。

~~~text
project5/
├── train.txt                   guid,tag，训练样本的三分类标签
├── test_without_label.txt      guid,tag，测试标签均为 null
└── data/                       每个 guid 对应同名 .txt 和 .jpg
~~~

~~~powershell
$py = '.\.venv\Scripts\python.exe'
$data = 'D:\datasets\project5'
& $py scripts/check_env.py --require-data --data-dir $data
& $py -m scripts.audit_data --data-dir $data
~~~

开发目录的默认数据路径为项目目录旁的 `../project5数据/project5`。从 GitHub 克隆后建议显式提供外部路径。没有数据时可仅运行单元测试或 `& $py scripts/check_env.py`。命令行审计默认只输出统计，附加 `--save-stats` 才更新本项目的汇总表。默认 4 个并发工作线程，可设 `--workers 1` 串行复核。

~~~powershell
& $py -m scripts.audit_data --data-dir $data --save-stats
~~~

发现清单格式错误、编号重复或交叉、图文缺失、不可解码文件或清单规模异常时，命令返回非零状态。检查对应数据路径和原始文件，不自动删行、补标签或覆盖原始数据。重复图文和标签冲突作为统计项保留。

## 读取接口和统计口径

`src.data.load_manifests(Path(...))` 按文件原始顺序返回训练与测试两个列表。每条记录保留字符串 guid、标签和文件路径。测试占位符只在内存中映射为 `None`。清单外的文件不加入任一列表。

- 文本先严格按 UTF-8 解码并处理开头的 BOM，失败后回退到 GB18030，去首尾空白。解码成功不保证能恢复已丢失的表情或特殊字符。
- 图片完整解码后按 EXIF 方向校正并转为 RGB。分别比较文本、原始图片字节、RGB 尺寸与像素内容的 SHA-256。相同文本中按无序对计数，只有标签和像素都不同时才计入同文异图对。冲突组按相同文本与相同像素联合判定。
- 训练集词数初筛去掉网址、用户提及、开头 RT，比较保留话题和去掉话题两种处理，用正则 `\w+` 计数。无词与至多 3 词的统计有重叠。这一步不改写模型输入。
- 测试集只检查清单、配对及解码。训练集的标签比例、文本特征和冲突统计均不含测试样本。未列入清单的图文仅核对文件名是否配对。

## 重建固定划分

沿用上面的 `$py` 和 `$data`，在 Project5 目录执行。默认用 4 个线程读取有标签样本。省略 `--save` 时只复算并核对已发布摘要，不写文件。

~~~powershell
& $py -m scripts.make_splits --data-dir $data --save
~~~

仅使用 4,000 条有标签数据。测试清单只用于核对格式、数量及编号互斥，不读取测试图文。将文字、原图片字节、校正后的像素中任一项完全相同的样本相连，包括传递关系。例如 A 与 B 同文、B 与 C 同图，则三者必须同属一个集合。按字典序最小的 guid 命名连通组。该规则不覆盖语义近似、裁剪或缩放导致的近重复。

固定划分种子 42，先以最大余数法依次确定留出和开发集的类别配额，再按组大小从大到小放置多样本组。优先缩小多样本组的类别分配与目标比例的偏差，最后用单样本组补齐配额。若无法整组放置则停止，不拆组。后续训练改变随机种子时沿用同一划分。

| 主划分 | 样本数 | positive | neutral | negative | 连通组数 |
|---|---:|---:|---:|---:|---:|
| train 训练 | 2,800 | 1,672 | 293 | 835 | 2,683 |
| dev 开发验证 | 600 | 358 | 63 | 179 | 579 |
| holdout 独立留出 | 600 | 358 | 63 | 179 | 578 |

这三份数据共 3,840 个连通组，132 组含多个样本，最大组有 8 条。主划分中三份集合之间没有共享连通组或相同指纹。开发验证集用于调参与错误分析，独立留出集在模型和评估方案确定后才评分。

**D1 普通分层对照**只在相同的 3,400 条 train 与 dev 样本内按类别重新随机分配，保持两个集合各类别数量不变，完全排除 holdout。分母是各自的 600 条开发样本。下表计算有多少条开发样本在对应训练集中找到重复项，同一行的各列可重叠。

| 划分方法 | 同一连通组 | 文字相同 | 图片字节相同 | 图片像素相同 |
|---|---:|---:|---:|---:|
| 主划分 | 0 (0%) | 0 | 0 | 0 |
| D1 普通分层 | 50 (8.33%) | 48 | 7 | 7 |

各列只统计精确重复。D1 仅用于对照，不参与主模型或融合权重的选择。两种划分的实测分数见下方 D1 对照表。

本地生成的 `outputs/splits/grouped.csv` 和 `outputs/splits/d1_random.csv` 只有 `guid,group_id,split`，不随仓库上传。脚本将训练数据整体摘要、划分人数和两份清单摘要与 `results/split_lock.json` 比较。再次执行时不会覆盖不一致的本地清单。若校验失败，先核对数据来源、Python 与 Pillow 版本以及运行的代码版本。

## 读取划分和计算指标

在 Project5 目录中的 Python 程序可使用以下接口。加载时会校验本地清单摘要。默认不允许读取 holdout，最终独立评估才显式启用 `allow_holdout=True`。D1 不提供 holdout。

~~~python
from src.splits import load_ids
from src.metrics import evaluate_by_guid

train_ids = load_ids("train")
dev_ids = load_ids("dev")
d1_dev_ids = load_ids("dev", d1=True)

# 仅演示接口，使用合成标签
scores = evaluate_by_guid(
    {"a": "positive", "b": "neutral", "c": "negative"},
    {"c": "negative", "a": "positive", "b": "positive"},
)
print(scores["macro_f1"], scores["confusion_matrix"])
~~~

标签顺序固定为 positive、neutral、negative，对应编号 0、1、2。混淆矩阵按行表示真值、按列表示预测。以 Macro-F1 为主指标，三类等权。另报 Accuracy、按真实样本数加权的 Weighted-F1、每类 Precision、Recall、F1 和样本数。分母为零时记 0，类别缺失时仍按三类计算。分数范围为 0 到 1。

已按顺序对齐的标签序列可以调用 `evaluate(truth, predictions)`。跨模型对比优先使用 `evaluate_by_guid`，编号集合不一致、空输入和非法标签会触发错误。向评分函数传入字符串标签，不传整数类别、概率或测试集占位符。

## 运行三个基线

先按前文生成本地固定划分，再访问 [BERTweet 模型页](https://huggingface.co/vinai/bertweet-base)，按页面提示获得访问权限。首次下载须有 Hugging Face 登录状态。已有授权登录时跳过第一行，不要把令牌写进代码、配置或 Git。模型下载到 `.cache/models/`，只取配置中列出的权重与分词和预处理文件。两套文件约 1.15 GB，训练在本地离线进行。

~~~powershell
& .\.venv\Scripts\hf.exe auth login
& $py -m scripts.download_models
& $py -m scripts.download_models --verify-only
& $py -m scripts.run_baselines --data-dir $data --smoke
& $py -m scripts.run_baselines --data-dir $data
~~~

试跑仅取 train 内的 24+8 条样本，训练 1 轮并检查模板格式，不用 dev 选模，也不写正式分数。正式运行中，M0 只统计训练集多数类；M1 和 M2 分开加载冻结编码器，不交换图文特征。

- **M1** 使用 BERTweet-base 自带的文本规范化和分词，最长 128 tokens。对最后一层所有非填充位置求均值，得到 768 维向量。T0 未额外删除话题或标点。
- **M2** 使用 CLIP ViT-B/32 的默认图像缩放、中心裁剪和归一化，取视觉分支的 512 维投影向量。I0 无随机增强，不输入任何帖子文字。
- **统一训练** 仅根据训练样本拟合各特征维的均值和标准差。分类头依次为 256 维线性层、LayerNorm、GELU、Dropout 0.2 和三分类线性层。采用普通交叉熵、AdamW、学习率 0.001、权重衰减 0.01、批大小 32、种子 42。最多 30 轮，开发集 Macro-F1 连续 5 轮未提升则停止，恢复最早达到最高分的权重。

| 模型 | 最佳轮次 | Accuracy | Macro-F1 | Weighted-F1 | neutral F1 |
|---|---:|---:|---:|---:|---:|
| M0 恒预测 positive | — | 59.67% | 24.91% | 44.59% | 0.00% |
| M1 BERTweet | 5 | 69.33% | 56.82% | 68.58% | 29.63% |
| M2 CLIP 视觉分支 | 7 | 69.67% | 56.93% | 68.99% | 28.57% |

表中均为 2,800 条训练、600 条开发验证、单种子结果。两个模型仅相差 2 条正确预测，尚不能据此判断哪个模态更可靠。冻结编码器权重不计入可训练参数。计时为本机实测，包含特征读取和编码器加载，显存为 PyTorch 各阶段分配峰值，不能按阶段相加。

**本地文件。** `outputs/features/` 缓存特征与有序编号，核对输入字节、模型与预处理、划分、版本和顺序。每次运行将最佳分类头、开发集概率、训练历史和汇总保存在 `outputs/baselines/<运行时间>/`。不上传这些文件。正式运行加 `--save-summary` 才会更新可发布的 `results/baselines.json`。复跑时保留相同配置并检查两分支的 `cache_hit` 和预测一致性。

## 复现融合与 D1 对照

在 Project5 下使用前文的环境和外部数据路径。首次运行需先按“运行三个基线”下载模型。已有权重时，以下命令会离线校验模型、重建或核查划分，再运行整个阶段。无需先生成阶段 04 的预测文件。

~~~powershell
. .\scripts\use_local_cache.ps1
$py = '.\.venv\Scripts\python.exe'
$data = 'D:\datasets\project5'  # 改为课程数据实际目录
& $py -m scripts.download_models --verify-only
& $py -m scripts.make_splits --data-dir $data --save
& $py -m scripts.run_fusion --data-dir $data
~~~

在开发目录使用默认数据路径时可省略 `--data-dir $data`。追加 `--device cpu` 可用 CPU 训练，跨设备的数值和耗时可能不同。每次运行独立写入 `outputs/fusion/<运行时间>/`。其中 `grouped/` 和 `d1_random/` 分开保存各自的真值、最佳分类头、训练历史和逐条预测。M4 文件名中的 α 是文本权重。`summary.json` 仅含配置、环境、摘要、开销及聚合指标。只有指定 `--save-summary` 才更新 [results/fusion.json](results/fusion.json)。

### 主划分上的图文融合

沿用 M1、M2 的冻结编码器、T0/I0 输入、训练和早停参数。两支特征按同一份 train + dev 编号顺序读取。脚本重新训练 M1、M2，使用各自最佳轮次的三类概率。M1、M2 的开发集预测、概率和训练历史与阶段 04 一致。

- **M3 Early Fusion** 每个特征维度仅用训练集拟合均值与标准差。文本 768 维和图像 512 维分别经线性投影与 LayerNorm 得到两个 256 维向量。按文本在前、图像在后拼成 512 维向量，输入和单模态相同结构的 256 维 MLP。最佳轮次为第 1 轮，第 6 轮停止。
- **M4 Late Fusion** 对每个类别计算 `α × P文本 + (1 − α) × P图像`，取概率最大的类别。固定等权取 α = 0.5。另在同一开发集比较 α ∈ {0.3, 0.5, 0.7, 0.9}。保留距最高 Macro-F1 不足 0.5 个百分点的候选，依次按准确率、Macro-F1、配置顺序选取。该容差只用于选模。

| 模型 | 答对 / 600 | Accuracy | Macro-F1 | Weighted-F1 | 积极 F1 | 中性 F1 | 消极 F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| M1 纯文本 | 416 | 69.33% | 56.82% | 68.58% | 78.64% | 29.63% | 62.18% |
| M2 纯图像 | 418 | 69.67% | 56.93% | 68.99% | 78.99% | 28.57% | 63.22% |
| M3 特征拼接 | 442 | 73.67% | **59.99%** | 72.22% | 81.47% | 29.89% | 68.60% |
| M4 α = 0.3 | 424 | 70.67% | 56.83% | 69.51% | 79.32% | 25.93% | 65.24% |
| M4 α = 0.5（等权，调权也选中） | 449 | **74.83%** | 58.52% | 72.66% | 82.55% | 22.47% | 70.55% |
| M4 α = 0.7 | 435 | 72.50% | 58.94% | 70.94% | 80.68% | 30.43% | 65.71% |
| M4 α = 0.9 | 421 | 70.17% | 58.09% | 69.33% | 79.13% | 32.38% | 62.75% |

相对 M2，M3 多答对 24 条，Macro-F1 提高 3.06 个百分点。M4 等权多答对 31 条，但 63 条中性样本只认出 10 条，低于 M2 的 17 条和 M3 的 13 条。M4 内部，α = 0.7 的 Macro-F1 最高，比等权高 0.42 个百分点，等权多答对 14 条，因此按容差规则仍选等权。表中等权和调权入选结果共用一行。后续预处理实验按计划固定 M3。

M3 可训练参数为 461,827，含两套冻结编码器共 222,620,419 个参数。M4 使用 M1、M2 的共 222,489,350 个参数，概率加权本身没有可训练参数。本次两支均命中特征缓存，首次提取成本见[基线结果](results/baselines.json)。模型容量不同，分差反映整套模型在这次划分上的表现。开发集同时用于早停与调权，结果还需多种子和独立留出复验。

### D1 普通分层与跨集重复

仅在主划分的 3,400 条样本中重排。脚本先按 guid 校验样本池、行序和类别配额，再按 D1 顺序重排两支冻结向量。训练集的标准化统计量和分类头全部重新拟合。两个划分的训练集各 2,800 条，开发集各 600 条。

| 模型 | 划分 | 开发集与训练集同组 | 最佳轮次 | 答对 / 600 | Accuracy | Macro-F1 |
|---|---|---:|---:|---:|---:|---:|
| M1 | 分组 | 0% | 5 | 416 | 69.33% | 56.82% |
| M1 | D1 普通分层 | 8.33% | 3 | 422 | 70.33% | 58.41% |
| M3 | 分组 | 0% | 1 | 442 | 73.67% | 59.99% |
| M3 | D1 普通分层 | 8.33% | 7 | 458 | 76.33% | 64.03% |

D1 的 50 条跨集同组样本来自 45 个组。按整份 D1 开发集选好轮次后再拆分统计，未在子集重新挑选权重。

| D1 开发子集 | 样本数 | M1 Accuracy | M1 Macro-F1 | M3 Accuracy | M3 Macro-F1 |
|---|---:|---:|---:|---:|---:|
| 与训练集同组 | 50 | 82.00% | 70.63% | 78.00% | 71.46% |
| 与训练集不同组 | 550 | 69.27% | 57.28% | 76.18% | 62.91% |

普通分层下 M3 的 Macro-F1 比主划分高 4.04 个百分点。两份开发集只有 98 条相同，跨集同组子集也只有 6 条中性样本。数据组成和训练样本都变了，无法从这次对照估算泄漏造成的净增益。主表只采用分组结果。

## 阶段 06 · 文本预处理与图像增强

本阶段只训练 M3。使用相同的 2,800 条训练样本、600 条开发样本、冻结主干和阶段 05 的训练参数。种子固定为 42，按开发集 Macro-F1 早停。原始 M3 的训练历史和逐条预测与阶段 05 一致。

### 运行方式

完成环境和模型准备后，在 Project5 目录执行。沿用前文的 `$py` 和 `$data`，本机默认数据位置可省略 `--data-dir $data`。无需预先运行阶段 04、05。

~~~powershell
. .\scripts\use_local_cache.ps1
$py = '.\.venv\Scripts\python.exe'
& $py -m scripts.download_models --verify-only
& $py -m scripts.make_splits --data-dir $data --save
& $py -m scripts.run_preprocessing --data-dir $data
~~~

可在最后一条命令添加 `--device cpu`。只在要更新[公开汇总](results/preprocessing.json)时添加 `--save-summary`。每次运行的 `outputs/preprocessing/<运行时间>/` 保存配置摘要、逐轮训练记录、最优分类头、开发集标签和概率。特征存入 `outputs/features/`。额外视图缓存键包括输入文件和编号顺序、划分、编码器、预处理代码、视图参数和视图种子。仅在本地保留缓存和逐条记录。

### 文本清洗改变了哪些输入

T0 沿用 BERTweet 的原始流程。T1 移除开头 RT、网址、用户提及、话题、标点与表情。T2a 保留话题词并去掉井号，T2b 只对话题词做驼峰拆分。例如，合成文本 `RT @abc Good!!! #BestDayEver` 在 T1 中为 `Good`，在 T2a 中为 `Good BestDayEver`，在 T2b 中为 `Good Best Day Ever`。

T3 在 T2b 基础上保留标点和可识别表情，以 `@USER` 和 `HTTPURL` 代替提及和网址。另设三个单项对照，分别去掉普通标点及符号（noPunct）、表情（noEmoji）、占位符（noPlaceholders）。各版本保留单词大小写，问号不还原成猜测的表情。训练和开发文本未检出 Unicode emoji。noEmoji 的分词变化来自 `:)` 等字符表情，开发集只涉及 10 条，不能据此评价 Unicode 表情的作用。

“空文本”按进入分词器前的空字符串统计。空样本仍使用 BERTweet 起止标记并保留图片。平均长度包括起止标记，所有方案均未超过 128 个 token。最后一列按开发集中实际 token ID 序列与参照不同的帖子数计。

| 版本 | 训练空文本 | 开发空文本 | 开发平均 token 数 | 参照 | 分词变化条数 |
|---|---:|---:|---:|---|---:|
| T0 | 0 (0.00%) | 0 (0.00%) | 21.81 | — | — |
| T1 | 179 (6.39%) | 42 (7.00%) | 13.78 | T0 | 582 |
| T2a | 55 (1.96%) | 14 (2.33%) | 16.67 | T1 | 302 |
| T2b | 55 (1.96%) | 14 (2.33%) | 16.61 | T2a | 94 |
| T3 | 0 (0.00%) | 0 (0.00%) | 20.41 | T2b | 562 |
| T3-noPunct | 4 (0.14%) | 1 (0.17%) | 17.76 | T3 | 522 |
| T3-noEmoji | 0 (0.00%) | 0 (0.00%) | 20.39 | T3 | 10 |
| T3-noPlaceholders | 24 (0.86%) | 9 (1.50%) | 19.28 | T3 | 405 |

### 图像增强控制

仅训练图片参与随机增强。以 CLIP 确定性缩放和中心裁剪后的 224 × 224 RGB 区域为起点，增强后再按 CLIP 均值和标准差归一化。下表的裁剪面积相对该区域、在旋转前计算，旋转边界采用反射填充。开发集始终使用 I0。

| 版本 | 操作 |
|---|---|
| I0 | 只做 CLIP 原始预处理 |
| I1 | 保留 90%–100% 面积，旋转 ±5°，亮度与对比度各乘 0.9–1.1 |
| I2 | 保留 65%–100% 面积，旋转 ±15°，亮度、对比度与饱和度各乘 0.75–1.25 |
| I2-blur | 在相同 I2 视图上额外做 5 × 5 高斯模糊，σ = 1.2 |
| I2-erase | 在相同 I2 视图上用 CLIP 通道均值覆盖约 15% 的方形区域 |
| I3 | 只在 I0 上以 50% 概率水平翻转，本阶段不按图片是否含字筛选 |

I1 和 I2 系列按编号与种子 42、43 预先生成两份视图。每条训练样本随机决定起始位置，随后在原图与两份增强图之间逐轮轮换。I3 每轮独立决定是否翻转。每轮仍有 2,800 条样本和 88 次参数更新。各组使用相同的批次顺序、训练上限和早停规则。每组的标准化统计量只用该组训练文本和 I0 训练图像拟合。

### 开发集结果

文本组固定 I0，图像组固定 T0。预先按阶段 02 的口径确定两个可重叠的子集。短文本去掉网址、用户提及和开头 RT 后保留话题词，按 `\w+` 计 0–3 词，共 38 条，其中只有 4 条中性。含话题组按原始文本中的 `#\w+` 匹配，共 302 条。两份名单在所有实验中保持不变。

| 方案 | 最佳轮次 | Accuracy | Macro-F1 | 中性 F1 | 短文本 Macro-F1 | 含话题 Macro-F1 |
|---|---:|---:|---:|---:|---:|---:|
| T0-I0 | 1 | 73.67% | 59.99% | 29.89% | 69.46% | 60.26% |
| T1 | 2 | 72.50% | 60.08% | 32.08% | 65.91% | 62.91% |
| T2a | 1 | 73.50% | 60.31% | 31.46% | 71.98% | 62.41% |
| T2b | 5 | 72.50% | 60.86% | 33.87% | 64.20% | 61.65% |
| T3 | 3 | 70.83% | 59.73% | 33.08% | 62.38% | 59.93% |
| T3-noPunct | 5 | 73.83% | **62.45%** | 35.77% | 58.22% | 63.14% |
| T3-noEmoji | 3 | 70.67% | 59.55% | 32.84% | 61.40% | 59.56% |
| T3-noPlaceholders | 2 | 72.67% | 59.47% | 30.91% | 62.93% | 60.14% |
| I1 | 1 | 73.67% | 60.52% | 30.77% | 74.37% | 60.42% |
| I2 | 1 | 72.83% | 60.13% | 31.11% | 74.37% | 60.86% |
| I2-blur | 1 | 73.33% | 61.02% | 32.32% | 74.37% | 62.41% |
| I2-erase | 1 | 72.83% | 60.92% | 33.68% | 70.22% | 62.21% |
| I3 | 5 | 72.17% | 61.46% | 38.02% | 60.62% | 62.02% |
| TI | 7 | 73.50% | 61.36% | 34.29% | 61.87% | 59.34% |

- **保留话题**使开发集空文本减少 28 条。T2a 相对 T1 多答对 6 条，全体 Macro-F1 提高 0.23 个百分点。短文本中多答对 2 条，含话题组的 Macro-F1 则从 62.91% 降至 62.41%。
- **拆分驼峰词**改变了 94 条开发样本的分词。T2b 相比 T2a，全体 Macro-F1 提高 0.55 个百分点，准确率下降 1.00 个百分点。短文本只答对 27 条，低于 T2a 的 29 条。
- **T3-noPunct** 相比原始 M3 的 Macro-F1 提高 2.47 个百分点，准确率仅多 1 条。积极和中性分别多答对 3 条和 9 条，消极少答对 11 条。短文本答对数由 28 降为 26，改进并未覆盖所有子集。

### TI 四格对照

从改动过的文本、图像方案中各选一个。保留与该组最高 Macro-F1 相差不足 0.5 个百分点的候选，再依次看准确率、Macro-F1 和配置顺序。图像组 I3 的 Macro-F1 最高，I2-blur 只低 0.44 个百分点且多答对 7 条，因此按预设规则选 I2-blur。各格给出 Accuracy / Macro-F1，前三格直接复用单因素实验。

| 文本输入 | I0 原图 | I2-blur 强增强加模糊 |
|---|---:|---:|
| T0 原文 | 73.67% / 59.99% | 73.33% / 61.02% |
| T3-noPunct | **73.83% / 62.45%** | 73.50% / 61.36% |

组合方案相比只改文本，Macro-F1 下降 1.09 个百分点。此次未观察到两项改动叠加带来的额外收益。差值按未舍入分数计算。所有结果都来自同一开发集和单个训练种子，权重选择和早停用过该开发集，尚需多种子复验与独立留出评估。

## 测试结果文件约定

最终提交时保留老师的 `test_without_label.txt` 模板，在独立结果文件内逐行将 511 个 `null` 替换为小写的 `positive`、`neutral` 或 `negative`。不改表头、编号、行序、逗号或换行，不增加索引与概率列。

`src.data.validate_submission(template, candidate)` 接收原模板和候选文件的字节内容，将合法标签还原为占位符，核对替换次数及逐字节一致性。校验只检查格式，不能判断模型是否给每个编号预测了正确情感。当前测试全部使用合成编号。

## 参考资料与发布范围

任务和提交格式依据《当代人工智能》实验五课程说明。仅发布代码、依赖、说明和脱敏汇总。请勿提交原始数据、逐条记录、模型权重、个人登录凭据或虚拟环境。

- 文本分支采用 [BERTweet 论文](https://aclanthology.org/2020.emnlp-demos.2/) 对应的 [vinai/bertweet-base](https://huggingface.co/vinai/bertweet-base)。
- 图像分支采用 [CLIP 论文](https://proceedings.mlr.press/v139/radford21a.html) 对应的 [openai/clip-vit-base-patch32](https://huggingface.co/openai/clip-vit-base-patch32)。
- 模型接口与训练使用 [Transformers](https://github.com/huggingface/transformers)、[PyTorch](https://github.com/pytorch/pytorch)，图片读取使用 [Pillow](https://github.com/python-pillow/Pillow)。
