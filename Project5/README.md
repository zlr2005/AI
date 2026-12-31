# Project5 · 多模态情感分析

给定一条英文社交媒体帖子和对应图片，预测 `positive`、`neutral` 或 `negative`。实验将比较纯文本、纯图像与图文融合模型，分析配图在哪些情况下能纠正或引入错误。

## 当前进度

阶段 01 提供运行环境和外部数据路径检查。训练、评估、预测功能将在各自实现并验证后补充命令。当前版本不包含模型或实验结果。

## 目录与数据

原始数据由课程单独提供。请将其解压至仓库外，保留老师给出的文件名。默认目录如下。

~~~text
实验五/
├── Project5/                  Git 仓库
│   ├── .gitignore             排除数据、缓存、权重和本地配置
│   ├── README.md              项目说明与运行步骤
│   ├── requirements.txt       Python 依赖清单
│   └── scripts/
│       └── check_env.py       环境与路径检查
└── project5数据/
    └── project5/
        ├── train.txt
        ├── test_without_label.txt
        └── data/              同一 guid 对应一份文本和一张图片
~~~

不要将原始数据、数据压缩包或逐条样本内容提交至 GitHub。仓库中的忽略规则会排除常见图片、数据清单和压缩文件。提交前仍需核对暂存清单。

## 环境与运行

使用 Python 3.10 及以上版本，当前阶段仅依赖标准库。以下 PowerShell 命令在仓库根目录执行。

~~~powershell
python --version
python scripts/check_env.py --require-data
~~~

若数据存放在其他位置，可自行指定包含两个清单和 data 子目录的外部路径。

~~~powershell
python scripts/check_env.py --data-dir "../project5数据/project5" --require-data
~~~

没有课程数据时可执行 `python scripts/check_env.py`。缺少数据时会提示缺失项，加上 `--require-data` 后该情况会返回非零退出码。检查仅验证路径和类型，样本配对及编码检查将在下一阶段实现。

脚本通过可选的 nvidia-smi 查询设备。未安装 NVIDIA 驱动也能运行本阶段检查。显示显卡信息不能证明深度学习框架可用。

## 参考资料

任务和提交要求来自《当代人工智能》实验五课程说明。当前检查脚本仅使用 Python 标准库，尚未引入第三方模型、论文实现或外部仓库代码。后续按实际使用情况补充出处。
