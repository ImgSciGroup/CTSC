# CTSC

基于双时相遥感影像、联合超像素分割与图卷积特征学习的变化检测研究代码。当前实现结合特征差异和高阶图结构差异，生成差异图与二值变化图，并计算变化检测指标。

本仓库收录 `CTSC-master.zip` 中的原始 Python 源码。数据集、预训练权重、实验输出、IDE 配置和 Python 缓存未纳入版本管理。

## 当前代码状态

**当前源码包缺少 `auxi_funcs/graph_func.py`，尚不能直接完成训练或推理。** `module.py` 和 `model_test.py` 均引用该模块的 `construct_affinity_matrix1_RIEMlocal` 函数，需要从原项目补齐对应实现。压缩包中只有该模块的字节码缓存，仓库未上传缓存，也未用替代算法补造源码。

目前仅完成 Python 源码语法检查，未完成端到端训练、推理或结果复现。下方命令用于说明补齐模块、依赖及数据后的使用方式。

## 目录结构

```text
CTSC/
├── module.py                         # 训练、周期评估、保存权重与融合检测
├── model_test.py                     # 加载指定权重进行检测
├── evaluation.py                     # 分类与变化检测指标
├── model/
│   ├── GraphConv.py                  # 图卷积层
│   └── SUGCNmodel.py                 # GCN / SUGCN 等模型
└── auxi_funcs/
    ├── Load_dataset.py               # 数据加载、归一化与滤波
    ├── Superpixel_Sharpening.py       # 超像素节点特征处理
    ├── clustering.py                 # Otsu 阈值计算
    ├── joint_superpixel_segmentation.py
    ├── loss.py                       # 跨时相损失函数
    └── tool.py                       # 图结构构建与差异融合工具
```

## 环境准备

源码依赖 Python、PyTorch、NumPy、OpenCV、imageio、scikit-image、scikit-learn 和 Matplotlib。原压缩包未提供依赖版本锁定文件；以下安装列表根据源码导入整理，具体版本兼容性需要在实际环境验证。

```bash
git clone https://github.com/ImgSciGroup/CTSC.git
cd CTSC
python -m pip install torch numpy opencv-python imageio scikit-image scikit-learn matplotlib
```

需要 GPU 时，请安装与本机驱动及计算环境匹配的 PyTorch。代码会根据 CUDA 是否可用选择 GPU 或 CPU。

## 数据准备

在仓库根目录创建 `datasets/`，放入已获得使用授权的双时相影像及变化标注。文件名由 `auxi_funcs/Load_dataset.py` 定义：

| 数据集标识 | 时相 1 | 时相 2 | 标注 |
| --- | --- | --- | --- |
| `1_Italy` | `Italy_1.bmp` | `Italy_2.bmp` | `Italy_gt.bmp` |
| `1_shuguang` | `shuguang_1.bmp` | `shuguang_2.bmp` | `shuguang_gt.bmp` |
| `1_YellowRiver` | `YellowRiver_1.jpg` | `YellowRiver_2.jpg` | `YellowRiver_gt.bmp` |
| `1_Gloucester` | `Gloucester1_1.png` | `Gloucester1_2.png` | `Gloucester1_gt.png` |
| `2_Gloucester` | `Gloucester2_1.png` | `Gloucester2_2.png` | `Gloucester2_gt.png` |
| `1_SutterCounty` | `SutterCounty_1.png` | `SutterCounty_2.png` | `SutterCounty_gt.png` |
| `1_Texas` | `Texas_1.png` | `Texas_2.png` | `Texas_gt.png` |
| `1_Toulouse` | `Toulouse_1.png` | `Toulouse_2.png` | `Toulouse_gt.png` |

以上为加载器支持的文件名，不代表仓库包含相应数据。原压缩包仅有 Gloucester1 的两张输入影像，没有配套标注，不能构成完整实验数据。

代码将正值标注视为变化区域，并转为 0/255。Italy 分支读取标注的第一通道，因此该分支要求可按三维数组读取的标注。当前数据预处理和默认模型按多通道输入编写，默认模型的 `nfeat=3`；单通道或其他通道数的影像需先检查并调整输入处理与模型配置。

## 训练

先补齐缺失的图构建模块及数据，再从仓库根目录执行：

```bash
python module.py --n_seg 2500 --order 3 --epoch 100 --val_epoch 5
```

数据集在 `module.py` 的 `train_model()` 内通过 `dataset` 变量选择，当前为 `1_Italy`，没有 `--dataset` 命令行选项。

| 参数 | 默认值 | 用途 |
| --- | --- | --- |
| `--n_seg` | `2500` | 初始超像素数量参数 |
| `--order` | `3` | 图构建与结构差异计算的阶数 |
| `--band_width_t1` | `0.1` | 时相 1 图构建带宽 |
| `--band_width_t2` | `0.1` | 时相 2 图构建带宽 |
| `--epoch` | `100` | 总训练轮数 |
| `--val_epoch` | `5` | 周期评估间隔 |
| `--resume` | 空字符串 | 恢复训练的 checkpoint 路径 |

恢复训练示例：

```bash
python module.py --epoch 100 --resume model_weight/1_Italy/1_Italy_epoch20.pth
```

源码另外声明了 `--nameda`，默认值为 `0.1`，但参数类型为 `int`，传入小数会被解析器拒绝；当前融合调用中的 `lam` 固定为 `0.3`。使用前应核对这些参数的实际作用。

## 使用已有权重检测

在 `model_test.py` 的 `train_model()` 中设置 `dataset` 和 `test_ckpt`，然后执行：

```bash
python model_test.py --n_seg 2500 --order 1
```

该脚本当前默认数据集为 `1_Toulouse`，权重路径为 `./result_weights/1_Toulouse/1_Toulouse_best.pth`，图阶数默认为 `1`，与训练脚本默认值不同。需保证权重、输入数据和参数配置对应。此脚本直接使用内部的 `test_ckpt` 路径，`--resume` 不是其测试权重选择入口。

## 输出与评估说明

- 训练权重及周期指标 CSV：`model_weight/<dataset>/`。
- 训练脚本的差异图、二值变化图及周期评估图：`result/<dataset>/`。
- 独立检测脚本的差异图和二值变化图：`result_upload/<dataset>/`。
- 输出指标包括 OA、Kappa、AA、Precision、Recall、F1、mIoU，以及变化/未变化类别 IoU。

当前评估过程会利用真实标注决定差异图的阈值方向，训练脚本也使用所加载的标注进行周期评估并选择最佳 F1 权重；源码没有单独的数据划分接口。复现实验或报告性能时，应说明这一设置并核对指标实现，不能直接将其视为独立测试集评估或无标注推理。

## 版本管理与许可

`.gitignore` 排除了数据、模型权重、运行输出、本地环境、密钥文件和缓存。需要共享数据或权重时，应单独确认发布权限及分发方式。

原压缩包与目标空仓库均未提供许可证文件；此次导入没有擅自添加许可证。公开可见不等同于授予使用、修改或分发许可，相关授权应向权利人确认。
