# Project5 · 多模态情感分析

给定社交媒体帖子及其配图，预测 `positive`、`neutral` 或 `negative`。实验将比较纯文本、纯图像和图文融合模型，分析图片在什么情况下能帮助判断情感。

**阶段 04 · 单模态基线。** 已在同一开发验证集上运行多数类、BERTweet 文本和 CLIP 图像基线。尚未运行多模态融合、独立留出评估或官方测试预测。

[数据检查统计](results/data_audit.md) · [固定划分摘要](results/split_lock.json) · [基线配置](configs/baselines.json) · [基线结果](results/baselines.json)

## 项目结构

~~~text
AI/
└── Project5/
    ├── README.md
    ├── .gitignore              排除原始数据、虚拟环境、缓存与模型权重
    ├── requirements.txt        当前阶段的依赖版本
    ├── configs/baselines.json  编码器版本、权重校验值与训练参数
    ├── src/data.py             有序清单、图文读取、指纹、提交格式校验
    ├── src/splits.py           连通分组、分层配额、D1 对照与清单读取
    ├── src/metrics.py          统一三分类评分与按 guid 对齐
    ├── src/features.py         冻结编码器与特征缓存
    ├── src/baselines.py        多数类、分类头和早停
    ├── scripts/use_local_cache.ps1  项目盘下载缓存与临时目录
    ├── scripts/check_env.py    Python、Pillow、设备与外部数据路径检查
    ├── scripts/audit_data.py   清单核对、训练集统计与重复检查
    ├── scripts/make_splits.py  重建、校验和保存本地划分
    ├── scripts/download_models.py  固定版本下载与校验
    ├── scripts/run_baselines.py    32 条试跑、完整训练与验证
    ├── tests/                  数据、划分、指标、缓存与训练回归测试
    ├── results/data_audit.md   复核后的汇总数字
    ├── results/split_lock.json 划分统计和整体摘要，不含逐条编号
    └── results/baselines.json  三组开发集结果、资源开销和环境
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

这是重复率检查，两组开发样本不完全一致，不能把后续分数差都归因于泄漏。D1 仅用于对照，不用于选模。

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

## 测试结果文件约定

最终提交时保留老师的 `test_without_label.txt` 模板，在独立结果文件内逐行将 511 个 `null` 替换为小写的 `positive`、`neutral` 或 `negative`。不改表头、编号、行序、逗号或换行，不增加索引与概率列。

`src.data.validate_submission(template, candidate)` 接收原模板和候选文件的字节内容，将合法标签还原为占位符，核对替换次数及逐字节一致性。校验只检查格式，不能判断模型是否给每个编号预测了正确情感。当前测试全部使用合成编号。

## 参考资料与发布范围

任务和提交格式依据《当代人工智能》实验五课程说明。仅发布代码、依赖、说明和脱敏汇总。请勿提交原始数据、逐条记录、模型权重、个人登录凭据或虚拟环境。

- 文本分支采用 [BERTweet 论文](https://aclanthology.org/2020.emnlp-demos.2/) 对应的 [vinai/bertweet-base](https://huggingface.co/vinai/bertweet-base)。
- 图像分支采用 [CLIP 论文](https://proceedings.mlr.press/v139/radford21a.html) 对应的 [openai/clip-vit-base-patch32](https://huggingface.co/openai/clip-vit-base-patch32)。
- 模型接口与训练使用 [Transformers](https://github.com/huggingface/transformers)、[PyTorch](https://github.com/pytorch/pytorch)，图片读取使用 [Pillow](https://github.com/python-pillow/Pillow)。
