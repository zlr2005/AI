# Project5 · 多模态情感分析

给定社交媒体帖子及其配图，预测 `positive`、`neutral` 或 `negative`。实验将比较纯文本、纯图像和图文融合模型，分析图片在什么情况下能帮助判断情感。

**阶段 02 · 数据质量检查。** 当前可以验证环境、读取图文、检查清单与重复冲突、运行合成样本测试。尚未划分验证集、训练模型或生成测试预测。[查看脱敏统计](results/data_audit.md)

## 项目结构

~~~text
AI/
└── Project5/
    ├── README.md
    ├── .gitignore              排除原始数据、虚拟环境、缓存与模型权重
    ├── requirements.txt        当前阶段的依赖版本
    ├── src/data.py             有序清单、图文读取、提交格式校验
    ├── scripts/check_env.py    Python、Pillow、设备与外部数据路径检查
    ├── scripts/audit_data.py   清单核对、训练集统计与重复检查
    ├── tests/test_data.py      仅用临时合成数据的自动化测试
    └── results/data_audit.md   复核后的汇总数字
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

## 测试结果文件约定

最终提交时保留老师的 `test_without_label.txt` 模板，在独立结果文件内逐行将 511 个 `null` 替换为小写的 `positive`、`neutral` 或 `negative`。不改表头、编号、行序、逗号或换行，不增加索引与概率列。

`src.data.validate_submission(template, candidate)` 接收原模板和候选文件的字节内容，将合法标签还原为占位符，核对替换次数及逐字节一致性。校验只检查格式，不能判断模型是否给每个编号预测了正确情感。当前测试全部使用合成编号。

## 参考资料与发布范围

任务和提交格式依据《当代人工智能》实验五课程说明。图片读取使用 [Pillow](https://github.com/python-pillow/Pillow)。本阶段尚未引入第三方模型或论文实现。仅发布代码、依赖、说明和脱敏汇总。请勿提交课程原始数据、逐条记录、个人路径配置文件或虚拟环境。
