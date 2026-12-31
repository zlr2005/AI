# Project5 · 多模态情感分析

给定社交媒体帖子及其配图，预测 `positive`、`neutral` 或 `negative`。实验将比较纯文本、纯图像和图文融合模型，分析图片在什么情况下能帮助判断情感。

**阶段 03 · 数据划分与评价指标。** 已完成数据核对、分组划分、D1 普通分层对照和三分类评分函数。当前尚未训练模型或生成测试预测。[数据检查统计](results/data_audit.md) · [固定划分摘要](results/split_lock.json)

## 项目结构

~~~text
AI/
└── Project5/
    ├── README.md
    ├── .gitignore              排除原始数据、虚拟环境、缓存与模型权重
    ├── requirements.txt        当前阶段的依赖版本
    ├── src/data.py             有序清单、图文读取、指纹、提交格式校验
    ├── src/splits.py           连通分组、分层配额、D1 对照与清单读取
    ├── src/metrics.py          统一三分类评分与按 guid 对齐
    ├── scripts/check_env.py    Python、Pillow、设备与外部数据路径检查
    ├── scripts/audit_data.py   清单核对、训练集统计与重复检查
    ├── scripts/make_splits.py  重建、校验和保存本地划分
    ├── tests/                  test_data.py、test_splits.py、test_metrics.py
    ├── results/data_audit.md   复核后的汇总数字
    └── results/split_lock.json 划分统计和整体摘要，不含逐条编号
~~~

## 配置环境

已在 Windows 11、Python 3.13.3、Pillow 12.2.0 上验证。代码要求 Python 3.10 或更高版本，本阶段用 CPU 即可。显卡检测为可选项。以下示例使用 PowerShell。已有仓库时直接进入 Project5，无需重复克隆。

~~~powershell
git clone https://github.com/zlr2005/AI.git
Set-Location -LiteralPath './AI/Project5'
~~~

使用 uv 创建隔离环境。以下命令在 Project5 下执行，无需激活环境。已有虚拟环境时跳过创建步骤。

~~~powershell
uv venv --python 3.13 .venv
$py = '.\.venv\Scripts\python.exe'
uv pip install --python $py -r requirements.txt
& $py -m unittest discover -s tests -v
~~~

没有安装 uv 时可用标准库创建环境，二选一即可。

~~~powershell
python -m venv .venv
$py = '.\.venv\Scripts\python.exe'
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

## 测试结果文件约定

最终提交时保留老师的 `test_without_label.txt` 模板，在独立结果文件内逐行将 511 个 `null` 替换为小写的 `positive`、`neutral` 或 `negative`。不改表头、编号、行序、逗号或换行，不增加索引与概率列。

`src.data.validate_submission(template, candidate)` 接收原模板和候选文件的字节内容，将合法标签还原为占位符，核对替换次数及逐字节一致性。校验只检查格式，不能判断模型是否给每个编号预测了正确情感。当前测试全部使用合成编号。

## 参考资料与发布范围

任务和提交格式依据《当代人工智能》实验五课程说明。图片读取使用 [Pillow](https://github.com/python-pillow/Pillow)。本阶段尚未引入第三方模型或论文实现。仅发布代码、依赖、说明和脱敏汇总。请勿提交课程原始数据、逐条记录、个人路径配置文件或虚拟环境。
