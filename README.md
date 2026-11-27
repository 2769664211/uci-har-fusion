# UCI HAR 双传感器活动识别

在 UCI HAR 官方划分上比较加速度计单路、陀螺仪单路、特征拼接和带缺失回退的概率融合。程序读取两路三轴窗口，逐轴计算均值、总体标准差、最小值和最大值。模型使用 L2 正则多项逻辑回归。缺失实验用种子 42 在同一批测试窗口屏蔽整路陀螺仪。

## 环境与小样本演示

已验证的环境为 Windows、Python 3.12.13、NumPy 2.3.5 和 CPU。在仓库根目录打开 PowerShell。下面用 Windows Python Launcher 指定 Python 3.12。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m har demo
```

在 macOS 或 Linux 上，用 `python3.12 -m venv .venv` 创建环境，并将下列命令中的 Python 路径换成 `./.venv/bin/python`。

Demo 使用 `demo/six_windows.npz` 中的六条固定测试窗口特征和训练后的两路权重。它会现场计算两路完整及陀螺仪缺失两种情形的预测，安装依赖后即可离线运行。例如，测试集第 1111 行的真实标签为 `LAYING`，两路融合预测为 `LAYING`，缺失时回退预测为 `WALKING_UPSTAIRS`。行号从 1 开始。

## 完整复现

运行以下两条命令，默认使用 `data/uci-har.zip` 和 `results/`。

```powershell
.\.venv\Scripts\python.exe -m har download
.\.venv\Scripts\python.exe -m har reproduce
```

也可以从 UCI 官网手动下载 ZIP，或直接使用课程交接文件夹中的 ZIP。用 `--archive` 指定实际路径。脚本支持官方外层 ZIP、内层 `UCI HAR Dataset.zip` 和已解压的数据目录。 [UCI 官方数据集](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones)

```powershell
.\.venv\Scripts\python.exe -m har reproduce --archive "C:\path\to\UCI HAR Dataset.zip"
```

复现命令使用官方 7,352 个训练窗口及 2,947 个测试窗口，只以训练集拟合标准化参数。程序在写结果前核对四种主实验、四档缺失实验的混淆矩阵及 demo 预测。成功时显示 `Verified against report`。本次报告使用的原数据外层 ZIP 的 SHA-256 为 `c00b803081a5c797cd5e4b83700a9810b38d53d9d84e01917e090e1fdbc81031`。

| 产物 | 内容 |
|---|---|
| `results/main_results.csv` | 四种方法的正确窗口数、Accuracy、Macro-F1 |
| `results/missing_results.csv` | 0%、25%、50%、100% 缺失下两种方法的得分与降幅 |
| `results/missing_macro_f1.svg` | 陀螺仪缺失率与 Macro-F1 曲线，可在浏览器打开 |
| `results/fusion_confusion_matrix.csv` | 完整数据下概率融合的混淆矩阵，行是真实类别 |
| `results/metrics.json` | 完整指标、划分、种子、数据 ZIP 哈希及运行版本信息 |
| `results/demo_bundle.npz` | 本次拟合生成的小样本演示包 |

## 报告对照

| 完整数据实验 | Accuracy | Macro-F1 |
|---|---:|---:|
| 仅加速度计 | 78.35% | 77.92% |
| 仅陀螺仪 | 59.99% | 60.02% |
| 特征级拼接 | 82.42% | 82.05% |
| 决策级概率融合 | 82.76% | 82.38% |

陀螺仪 100% 缺失时，概率融合的 Macro-F1 为 77.92%，拼接为 72.06%。报告中降幅用未舍入得分计算，单位为百分点。

## 提交仓库链接

解压交付包后，Git 主分支为 `main`。如需提交 GitHub 链接，在你的账号或课程组织下创建空仓库，复制该仓库的 HTTPS 地址，替换以下命令中的地址。

```powershell
git remote add origin https://github.com/YOUR-ACCOUNT/YOUR-REPOSITORY.git
git push -u origin main
```

确认老师能打开远程仓库页面，将该页面链接和报告、PPT 一起提交。

## 引用与分工

- 数据来源为 Reyes-Ortiz 等发布的 Human Activity Recognition Using Smartphones。演示包中的六条统计特征来自官方测试集。 [UCI 数据集与许可](https://doi.org/10.24432/C54S4K)
- 方法背景参考 D. Anguita 等，A Public Domain Dataset for Human Activity Recognition Using Smartphones，ESANN 2013。 [原论文](https://www.esann.org/sites/default/files/proceedings/legacy/es2013-84.pdf)

课程项目分工为安鲁豫（A，数据与特征）、钱俊峰（B，基线与主实验）、李表胜（C，融合与缺失实验）、赵洪利（D，复现与材料汇总）。本仓库整理自技术报告所用的独立复跑实现。
