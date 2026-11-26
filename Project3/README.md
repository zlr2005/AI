# 实验三 图像分类

本项目通过六组对照实验比较数据增强、余弦学习率调度和残差连接，并用 Grad-CAM 与遮挡实验分析猫狗误分类。最终模型为采用随机裁剪、水平翻转及余弦退火的普通 CNN，最佳验证准确率为 **90.78%**，官方测试集准确率为 **89.86%（8,986 / 10,000）**。

## 1 环境与依赖

正式训练使用 Windows 11 和 NVIDIA GeForce RTX 5060 Laptop GPU。本文命令使用 PowerShell，均从 `Project3` 文件夹内执行。

| 依赖        | 实验环境版本 | 用途                   |
| ----------- | ------------ | ---------------------- |
| Python      | 3.13.12      | 运行脚本               |
| PyTorch     | 2.11.0+cu128 | 模型、训练与推理       |
| torchvision | 0.26.0+cu128 | 数据加载与图像变换     |
| NumPy       | 2.4.4        | 数据划分、指标及重抽样 |
| Matplotlib  | 3.11.0       | 曲线、混淆矩阵及解释图 |
| Pillow      | 13.0.0       | 区域标注图             |

在已安装 Conda 的环境中执行以下命令，PyTorch 安装使用官方 CUDA 12.8 软件源。[安装源](https://download.pytorch.org/whl/cu128)

```powershell
conda create -n Project3 python=3.13.12 pip -y
conda activate Project3
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install numpy==2.4.4 matplotlib==3.11.0 pillow==13.0.0
python -c "import torch; print(torch.__version__); print('CUDA available:', torch.cuda.is_available())"
```

CUDA 运行需要兼容的 NVIDIA 显卡及驱动。CPU 环境将安装命令中的 `cu128` 改为 `cpu`，运行时使用 `--device cpu`。Python 代码使用跨平台路径，已核验的平台为 Windows。主体与背景效应图需要宋体、微软雅黑、黑体或 Noto Sans CJK SC 等脚本支持的中文字体。

## 2 数据与目录

### 2.1 仓库目录结构

从仓库根目录执行 `cd Project3` 后运行本文命令。下方目录树以 `Project3` 为起点。

```text
Project3/
├── README.md                         # 环境、数据、运行、配置和核验说明
├── .gitignore                        # 数据、缓存及复跑输出的忽略规则
├── download_cifar10.py               # 下载并检查 CIFAR-10
├── data_utils.py                     # 数据加载、增强、分层划分和 DataLoader
├── models.py                         # 普通 CNN 与等参数量残差 CNN
├── run_experiment.py                 # 六组训练、验证选模及最终测试入口
├── analysis.py                       # 指标、预测、曲线、Grad-CAM 和遮挡
├── subject_occlusion.py              # 验证集主体与背景的逐格遮挡分析
└── outputs/
    ├── full/
    │   └── seed_42/                  # 随附正式实验结果
    │       ├── config.json           # 原实验环境及训练参数
    │       ├── split.npz             # 训练和验证索引，键为 train、val
    │       ├── selection.json        # 各阶段比较对象和最终配置
    │       ├── comparison.csv        # 六组验证准确率、最佳轮次及耗时
    │       ├── learning_rate_comparison.png
    │       ├── plain_none_fixed/     # 普通 CNN，无增强，固定学习率
    │       ├── plain_crop_fixed/     # 普通 CNN，仅裁剪，固定学习率
    │       ├── plain_flip_fixed/     # 普通 CNN，仅翻转，固定学习率
    │       ├── plain_both_fixed/     # 普通 CNN，裁剪加翻转，固定学习率
    │       ├── plain_both_cosine/    # 普通 CNN，裁剪加翻转，余弦退火
    │       ├── residual_both_cosine/ # 残差 CNN，裁剪加翻转，余弦退火
    │       └── test/
    │           ├── metrics.json      # 总准确率及混淆矩阵数据
    │           ├── class_accuracy.csv
    │           ├── predictions.csv  # 官方测试集逐图预测
    │           ├── confusion.png
    │           ├── grad_cam.png
    │           ├── occlusion.csv     # 热图高响应、低响应和随机块遮挡结果
    │           └── occlusion_means.json
    └── subject_occlusion/
        ├── sample_manifest.csv      # 抽样图编号、索引和分组
        ├── population.json          # 验证集猫图和候选分组数量
        ├── annotations.csv          # 主体格、背景格和排除原因
        ├── cards_01.png … cards_04.png
        ├── annotated_01.png … annotated_04.png
        ├── excluded.csv             # 排除的 9 张图及原因
        ├── experiment_config.json
        ├── per_tile.csv             # 逐格结果
        ├── per_image.csv            # 逐图结果
        ├── summary.csv              # 均值、方向计数及置信区间
        └── subject_vs_background.png
```

六个模型目录均包含以下四个文件。

```text
各模型目录/
├── best.pt       # 最佳轮次的 PyTorch state_dict 权重
├── history.csv   # 每轮学习率、训练和验证 loss、accuracy
├── result.json   # 配置、参数量、最佳轮次、验证准确率及耗时
└── curves.png    # 训练和验证的 loss、accuracy 曲线
```

下载数据后会增加 `data/`，快速检查和复跑后会增加 `outputs/quick/`、`outputs/reproduced/`。

### 2.2 输入文件及字段

输入为官方 CIFAR-10 Python 格式数据，共 60,000 张 `32×32` RGB 图像，10 个类别，放置位置如下。

```text
Project3/data/
├── cifar-10-python.tar.gz
└── cifar-10-batches-py/
    ├── data_batch_1
    ├── data_batch_2
    ├── data_batch_3
    ├── data_batch_4
    ├── data_batch_5
    ├── test_batch
    ├── batches.meta
    └── readme.html
```

五个 `data_batch_*` 合计 50,000 张图，`test_batch` 包含 10,000 张图。批次文件为 pickle 字典，主要字段为 `data`（每行 3,072 个像素值，按 RGB 通道排列）、`labels`（0–9 类别编号）、`filenames`（原始文件名）。`batches.meta` 中的 `label_names` 保存类别名，程序通过 torchvision 加载。

类别编号依次对应 `airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck`。像素先由 `ToTensor()` 缩放到 `[0, 1]`，再逐通道用均值 0.5、标准差 0.5 归一化。

主体与背景实验还读取随附的两个 CSV。`sample_manifest.csv` 字段为 `card,index,group`，索引为官方 50,000 张训练图中的零起始索引，分组为 `cat_to_dog` 或 `cat_to_cat`。`annotations.csv` 字段为 `card,subject,background,exclude`，格子编号为 `A1` 至 `H8`，多个格子以空格分隔，`exclude` 保存人工排除原因。

## 3 运行顺序

### 3.1 下载并检查数据

进入 `Project3` 并激活环境后执行以下命令。

```powershell
python download_cifar10.py
```

预期输出训练图数 `50000`、测试图数 `10000`、图像形状 `torch.Size([3, 32, 32])` 及十个类别名。脚本会检查图数和形状。已有数据时，可将解压后的 `cifar-10-batches-py` 放入 `Project3/data/`。

### 3.2 小样本快速检查

```powershell
python run_experiment.py --quick --device cpu
```

该命令使用共 400 张训练图、100 张验证图、100 张测试图，每组训练 2 轮，运行六组实验并生成评估文件。默认输出为 `outputs/quick/seed_42/`，结束时显示 `Finished` 和输出路径。

### 3.3 全量训练与评估

```powershell
python run_experiment.py --device cuda --output outputs/reproduced/seed_42
```

CPU 环境将 `--device cuda` 改为 `--device cpu`。程序按顺序训练增强对照、学习率对照和架构对照，按验证准确率选定配置，再加载最佳权重评估官方测试集，自动生成预测、混淆矩阵及解释图。最终预测写入 `outputs/reproduced/seed_42/test/predictions.csv`。

同一目录和配置重新运行时，存在 `result.json` 的训练组直接复用，未完成组从第 1 轮重新训练。更换数据路径、设备、参数或代码后，请用 `--output` 指定新目录。其他训练种子可使用 `--seed 43 --output outputs/reproduced/seed_43`。

```powershell
python run_experiment.py --help
python subject_occlusion.py --help
```

### 3.4 使用随附权重评估并生成预测

数据准备好后，直接执行下面的 PowerShell 代码块。它使用随附的最终权重评估官方 10,000 张测试图，输出到 `outputs/reproduced/test_from_checkpoint/`。

```powershell
@'
from pathlib import Path
import json
import numpy as np
import torch
from analysis import evaluate
from data_utils import dataset, loader
from models import Classifier

torch.set_num_threads(6)
run = Path("outputs/full/seed_42")
name = json.loads((run / "selection.json").read_text(encoding="utf-8"))["final"]
result = json.loads((run / name / "result.json").read_text(encoding="utf-8"))
device = torch.device("cpu")
model = Classifier(result["residual"]).to(device)
model.load_state_dict(torch.load(run / name / "best.pt", map_location=device, weights_only=True))
test = dataset(Path("data"), train=False)
indices = np.arange(len(test))
batches = loader(test, indices, 128, False, 42, 0, device)
output = Path("outputs/reproduced/test_from_checkpoint")
output.mkdir(parents=True, exist_ok=True)
evaluate(model, batches, test, indices, device, output, 42)
metrics = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
print(f"Accuracy: {metrics['accuracy']:.2%}, correct: {metrics['correct']}/{metrics['total']}")
print(f"Predictions: {output / 'predictions.csv'}")
'@ | python -
```

该命令默认使用 CPU，本次核验得到 89.87%（8,987 / 10,000）。将代码中的 `torch.device("cpu")` 改为 `torch.device("cuda")` 后，本次核验得到 89.86%（8,986 / 10,000），与随附正式结果一致。相同权重在 CPU 和 CUDA 上的浮点计算差异可能影响接近分类边界的样本，比较预测时应同时记录运行设备。

### 3.5 主体与背景遮挡复现

以下命令使用随附的正式权重、验证索引、抽样清单及人工标注。`evaluate` 从输出目录读取抽样清单，因此先复制清单再评估。

```powershell
New-Item -ItemType Directory -Force outputs/reproduced/subject_occlusion | Out-Null
Copy-Item outputs/subject_occlusion/sample_manifest.csv outputs/reproduced/subject_occlusion/
python subject_occlusion.py evaluate --annotations outputs/subject_occlusion/annotations.csv --output outputs/reproduced/subject_occlusion
```

预期保留 20 张误分图和 19 张判对图，排除 9 张，生成 8 行汇总数据及 `subject_vs_background.png`。脚本默认使用 CPU，每次遮挡一个 `4×4` 格子，以中灰或图像平均色填充，比较主体和背景遮挡对“狗类 logit 减猫类 logit”的影响。`prepare` 模式可重新生成盲标卡片，`plot` 模式可从指定输出目录已有的 `summary.csv` 重画图。

## 4 实验配置

| 项目             | 正式设置                                                                                                                       |
| ---------------- | ------------------------------------------------------------------------------------------------------------------------------ |
| 数据划分         | 官方训练集逐类打乱，每类 4,500 张训练、500 张验证，共 45,000 / 5,000 张                                                        |
| 测试集           | 官方 10,000 张图，选定配置后评估                                                                                               |
| 划分种子         | 2026，实际索引保存于 `split.npz`                                                                                               |
| 训练种子         | 42，各组重设 Python、NumPy、PyTorch 种子及 DataLoader 生成器                                                                   |
| 模型             | 普通 CNN、等参数量残差 CNN，均从随机初始化训练                                                                                 |
| 网络结构         | 三阶段通道数 32、64、128，每阶段一层通道调整卷积和双卷积分支，含 BatchNorm 与 ReLU，两次最大池化后接全局平均池化和十分类线性层 |
| 参数量           | 两种模型均为 482,730 个可训练参数                                                                                              |
| 损失与优化器     | 交叉熵、AdamW                                                                                                                  |
| 学习率与权重衰减 | 初始学习率 0.001，权重衰减 0.0005                                                                                              |
| 批量和轮数       | batch size 128，每组 40 轮，`workers=0`                                                                                        |
| 增强             | 无增强、随机裁剪、水平翻转、裁剪加翻转，随机增强用于训练                                                                       |
| 增强参数         | 反射填充 4 像素再裁回 `32×32`，水平翻转概率 0.5                                                                                |
| 调度             | 固定学习率或 `CosineAnnealingLR(T_max=40)`，每轮验证后更新                                                                     |
| 选择规则         | 按最高验证准确率保存权重，同分保留较早轮次，配置同分保留比较顺序中较早者                                                       |
| 解释分析种子     | 测试集热图及遮挡抽样 42，主体与背景抽样 71，置信区间重抽样 199                                                                 |

前四组固定普通 CNN 和学习率，仅改变增强。第五组在入选增强上比较余弦退火，第六组在入选增强和学习率策略上比较残差结构。残差版本在各阶段双卷积分支上加入恒等连接，两种网络的卷积层、深度和参数量一致。

## 5 结果与提交文件

### 5.1 正式结果

下表来自 [outputs/full/seed_42/comparison.csv](outputs/full/seed_42/comparison.csv)，耗时包括训练循环、每轮验证和保存权重。

| 配置目录               | 最佳轮次 | 验证准确率 | 训练耗时（分钟） |
| ---------------------- | -------- | ---------- | ---------------- |
| `plain_none_fixed`     | 39       | 84.76%     | 7.86             |
| `plain_crop_fixed`     | 36       | 87.16%     | 11.48            |
| `plain_flip_fixed`     | 38       | 86.74%     | 8.24             |
| `plain_both_fixed`     | 35       | 89.24%     | 13.57            |
| `plain_both_cosine`    | 39       | 90.78%     | 12.77            |
| `residual_both_cosine` | 38       | 90.64%     | 14.41            |

最终权重为 [outputs/full/seed_42/plain_both_cosine/best.pt](outputs/full/seed_42/plain_both_cosine/best.pt)。测试总准确率为 89.86%，各类准确率如下。

| 类别   | 飞机  | 汽车  | 鸟    | 猫    | 鹿    | 狗    | 蛙    | 马    | 船    | 卡车  |
| ------ | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- |
| 准确率 | 91.5% | 96.5% | 84.9% | 78.6% | 88.9% | 85.4% | 92.6% | 92.2% | 93.8% | 94.2% |

### 5.2 图表及预测文件

下表以 `outputs/full/seed_42/` 为起点。

| 路径                                              | 内容                                         |
| ------------------------------------------------- | -------------------------------------------- |
| 各模型目录的 `curves.png`                         | 每组训练和验证 loss、accuracy 曲线           |
| [learning_rate_comparison.png](outputs/full/seed_42/learning_rate_comparison.png)                    | 学习率轨迹及对应验证准确率                   |
| [test/metrics.json](outputs/full/seed_42/test/metrics.json)                               | 总准确率、正确数、样本数、类别顺序及混淆矩阵 |
| [test/class_accuracy.csv](outputs/full/seed_42/test/class_accuracy.csv)                         | 字段 `class,correct,total,accuracy`          |
| [test/confusion.png](outputs/full/seed_42/test/confusion.png)                              | 混淆矩阵，行为真实类别，列为预测类别         |
| [test/grad_cam.png](outputs/full/seed_42/test/grad_cam.png)                               | 误分和判对猫图的原图及热图                   |
| [test/occlusion.csv](outputs/full/seed_42/test/occlusion.csv)、[test/occlusion_means.json](outputs/full/seed_42/test/occlusion_means.json) | 逐图遮挡结果及组内均值                       |
| [test/predictions.csv](outputs/full/seed_42/test/predictions.csv)                            | 最终逐图预测，共 10,000 行数据               |

主体与背景汇总表和图位于 [outputs/subject_occlusion/summary.csv](outputs/subject_occlusion/summary.csv) 和 [outputs/subject_occlusion/subject_vs_background.png](outputs/subject_occlusion/subject_vs_background.png)。

随附最终预测文件为 **[outputs/full/seed_42/test/predictions.csv](outputs/full/seed_42/test/predictions.csv)**，采用带表头的 UTF-8 BOM 编码 CSV，每行对应一张官方测试图。

| 字段         | 含义                              |
| ------------ | --------------------------------- |
| `index`      | 测试图的零起始索引，范围 0–9,999  |
| `truth`      | 真实类别英文名                    |
| `prediction` | 预测类别英文名                    |
| `confidence` | 预测类别的 softmax 概率，范围 0–1 |

随附文件的前两行数据如下。

```csv
index,truth,prediction,confidence
0,cat,cat,0.9975995421409607
1,ship,ship,0.9999997615814209
```

训练复跑和权重评估分别将新预测写到第 3.3、3.4 节指定的目录，字段格式相同。

## 6 复现核验与已知限制

### 6.1 核验方法及预期输出

执行以下 PowerShell 代码块，核对随附预测的行数、逐图正确数、混淆矩阵对角线及训练和验证索引。

```powershell
@'
import csv
import json
from pathlib import Path
import numpy as np

run = Path("outputs/full/seed_42")
metrics = json.loads((run / "test/metrics.json").read_text(encoding="utf-8"))
with (run / "test/predictions.csv").open(encoding="utf-8-sig", newline="") as stream:
    predictions = list(csv.DictReader(stream))
correct = sum(row["truth"] == row["prediction"] for row in predictions)
diagonal = sum(metrics["confusion"][i][i] for i in range(10))
assert len(predictions) == metrics["total"] == 10000
assert correct == diagonal == metrics["correct"] == 8986
assert correct / len(predictions) == metrics["accuracy"] == 0.8986
assert [int(row["index"]) for row in predictions] == list(range(10000))
with np.load(run / "split.npz") as split:
    assert len(split["train"]) == 45000 and len(split["val"]) == 5000
    assert len(np.unique(np.concatenate([split["train"], split["val"]]))) == 50000
print("Verified: 10000 predictions, 8986 correct, 89.86% accuracy, disjoint 45000/5000 split.")
'@ | python -
```

核验复跑结果时，将 `run` 改为对应目录，并同步调整固定样本数、正确数及准确率断言。例如，本次 CPU 权重评估为 8,987 张正确和 0.8987 准确率，快速模式的测试样本数为 100。主体与背景实验的 `summary.csv` 字段为 `group,fill,method,images,mean,median,positive,ci_low,ci_high`，依次记录分组、填充、方法、图数、均值、中位数、正值图数和 95% 置信区间边界。

### 6.2 运行失败处理

| 情况                           | 原因与处理                                                                                                          |
| ------------------------------ | ------------------------------------------------------------------------------------------------------------------- |
| 找不到或无法校验 CIFAR-10      | 检查网络和解压位置，运行 `python download_cifar10.py`。训练及遮挡命令可用 `--data` 指定已有数据的父目录             |
| CUDA 运行失败                  | 检查 `torch.cuda.is_available()`、PyTorch 版本及显卡驱动，CPU 环境使用 `--device cpu`                               |
| 提示输出目录已有不同配置       | 配置校验包括数据绝对路径和运行环境。随附配置的 `data` 记为相对路径，复跑按本文使用 `outputs/reproduced/` 下的新目录 |
| 修改代码后仍复用旧结果         | 存在 `result.json` 的组直接复用，修改模型或预处理后使用新输出目录                                                   |
| 遮挡评估找不到清单或标注不匹配 | 按第 3.5 节复制 `sample_manifest.csv`，使用对应的 `annotations.csv` 和正式权重                                      |
| 中文图绘制提示字体缺失         | 安装脚本支持的中文字体后重新绘图                                                                                    |
| 读取数据出现 NumPy 弃用警告    | NumPy 2.4.4 读取官方 pickle 时可能出现此警告，已完成的 CPU 快速检查和遮挡复跑可正常结束                             |

### 6.3 复现范围

全量结果来自单个训练种子，普通与残差模型的最佳验证准确率仅相差 0.14 个百分点，比较范围限于当前训练设置。程序固定随机种子并启用确定性算法，跨硬件、驱动和库版本仍可能有数值差异。此前 CPU 遮挡复跑的样本统计及正值计数一致，汇总数值相对随附结果的最大绝对差约为 0.0011。

Grad-CAM 的原始空间分辨率为 `8×8`，遮挡会改变输入分布。主体与背景分析依赖人工标注并排除了轮廓难辨或背景不足的图，结论适用于保留的验证集猫图。训练耗时随设备和系统负载变化。CPU 快速训练、主体与背景遮挡复跑及随附权重的 CPU、CUDA 测试集评估已执行，全量 40 轮重新训练可按第 3.3 节进行。
