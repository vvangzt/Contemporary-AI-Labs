# 当代人工智能实验三：CIFAR-10 图像分类

> 课程：当代人工智能实验课　｜　实验：实验三 / Experiment 3　｜　主题：图像分类
> 实验日期：2026-11
>
> 仓库：<https://github.com/vvangzt/Contemporary-AI-Labs/tree/main/lab03>
>
> 本项目包含自建 CNN 基线、预训练 ResNet18 迁移学习、强数据增强、Label Smoothing、TTA、误差分析与 Grad-CAM 可解释性分析。实验报告见 [`实验三实验报告_图像分类.pdf`](./实验三实验报告_图像分类.pdf)，共 5 页。

![Python](https://img.shields.io/badge/Python-3.13-blue?logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.11%2Bcu128-ee4c2c?logo=pytorch)
![CUDA](https://img.shields.io/badge/CUDA-12.8-76b900?logo=nvidia)
![Dataset](https://img.shields.io/badge/Dataset-CIFAR--10-orange)
![Test Acc](https://img.shields.io/badge/Test_Acc-95.57%25-success)
![Test Acc + TTA](https://img.shields.io/badge/Test_Acc_%2B_TTA-96.12%25-brightgreen)
![Report](https://img.shields.io/badge/Report-5_pages-blueviolet)

---

## 目录

1. [项目概览](#1-项目概览)
2. [结果速览](#2-结果速览)
3. [目录结构](#3-目录结构)
4. [环境与依赖](#4-环境与依赖)
5. [快速开始](#5-快速开始)
6. [数据划分与预处理](#6-数据划分与预处理)
7. [模型与训练方法](#7-模型与训练方法)
8. [参数选择 pilot](#8-参数选择-pilot)
9. [主实验结果](#9-主实验结果)
10. [误差分析与可解释性](#10-误差分析与可解释性)
11. [复现性与实验记录](#11-复现性与实验记录)
12. [已知局限与未来工作](#12-已知局限与未来工作)

---

## 1. 项目概览

本实验在 CIFAR-10 上完成一个完整的图像分类项目，包括数据划分、CNN 设计、迁移学习、训练调参、测试评估、误差分析和报告撰写。核心路线是：

```
自建 CNN 基线
    ↓
ImageNet 预训练 ResNet18
    ↓
强数据增强（RandAugment + RandomErasing）
    ↓
Label Smoothing 0.1
    ↓
水平翻转 TTA
    ↓
混淆矩阵 / 误分类样本 / Grad-CAM
```

主要工作与结论：

- 严格按类别分层划分 **40,000 训练 / 10,000 验证 / 10,000 测试**，随机种子固定为 `42`，测试集只在最终评估阶段使用。
- 先比较轻量、标准、加深三种自建 CNN，用验证准确率、参数量和训练成本选择标准 CNN 作为基线。
- 将 ImageNet 预训练 ResNet18 适配到 32×32：首层改为 3×3 stride-1 卷积并去掉 maxpool，使 layer4 保留 4×4 特征图，便于微调和 Grad-CAM。
- 主实验采用 AdamW 差分学习率、warmup + cosine、混合精度和早停。
- 最终模型 D 的测试准确率为 **95.57%**，加水平翻转 TTA 后为 **96.12%**。
- 强增强单独使用没有显著提升测试准确率；与 Label Smoothing 结合后，验证-测试差距从 0.61 降到 0.11，说明二者存在互补作用。
- Grad-CAM 显示正确样本多关注目标主体，错误样本常受背景草地、天空/水面或局部纹理影响。

---

## 2. 结果速览

### 2.1 主实验

| 实验 | 模型与策略 | 最佳验证 | 测试 | 测试 + TTA | 参数量 |
| --- | --- | ---: | ---: | ---: | ---: |
| A | 标准 CNN，基础增强 | 91.07% | 90.47% | - | 1.15M |
| B | ResNet18，基础增强 | 94.71% | 94.29% | - | 11.17M |
| C | ResNet18，强增强 | 94.91% | 94.30% | - | 11.17M |
| D | ResNet18，强增强 + Label Smoothing 0.1 | **95.68%** | **95.57%** | **96.12%** | 11.17M |

> 模型选择只依据验证集。测试集 10,000 张，准确率标准误约 0.2 个百分点，因此小于约 0.4 个百分点的差异不宜作强结论。

### 2.2 关键结论

| 对比 | 测试准确率变化 | 解释 |
| --- | ---: | --- |
| A → B | +3.82 个百分点 | 预训练迁移是主要收益来源 |
| B → C | +0.01 个百分点 | 强增强单独使用没有显著收益 |
| C → D | +1.27 个百分点 | Label Smoothing 改善泛化，验证-测试差距从 0.61 降到 0.11 |
| D + TTA | +0.55 个百分点 | 推理阶段低成本增益，最终达到 96.12% |

### 2.3 最终模型的每类测试准确率

| 类别 | 准确率 | 类别 | 准确率 |
| --- | ---: | --- | ---: |
| airplane | 97.1% | frog | 98.3% |
| automobile | 98.7% | horse | 96.0% |
| bird | 93.8% | ship | 98.1% |
| cat | **89.1%** | truck | 96.8% |
| deer | 95.2% | dog | 92.6% |

主要混淆对：猫 → 狗 67 张、狗 → 猫 51 张、卡车 → 汽车 20 张、飞机 → 船 17 张。

---

## 3. 目录结构

```text
lab03/
├── README.md                         本文件
├── 实验三实验报告_图像分类.pdf         5 页实验报告（开头附仓库链接）
├── requirements.txt                  Python 依赖
├── DECISIONS.md                      参数选择与实验决策记录
│
├── configs/                          实验配置
│   ├── pilot_light.yaml              轻量 CNN pilot
│   ├── pilot_standard.yaml           标准 CNN pilot
│   ├── pilot_deep.yaml               加深 CNN pilot
│   ├── resnet_basic.yaml             B：ResNet18 + 基础增强
│   ├── resnet_strong.yaml            C：ResNet18 + 强增强
│   └── resnet_strong_ls.yaml         D：ResNet18 + 强增强 + Label Smoothing
│
├── src/
│   ├── data.py                       CIFAR-10 加载、8:2 分层划分、数据增强
│   ├── models.py                     自建 CNN 与 CIFAR 版 ResNet18
│   ├── engine.py                     训练/评估循环、优化器、调度器
│   ├── train.py                      训练入口
│   ├── evaluate.py                   测试/验证、每类指标、混淆矩阵、预测导出
│   ├── analyze.py                    混淆矩阵、误分类样本、Grad-CAM
│   ├── gradcam.py                    Grad-CAM hook 实现
│   ├── plots.py                      训练曲线
│   ├── summarize.py                  实验汇总表
│   └── prepare_data.py               数据下载与划分入口
│
├── scripts/
│   └── download_cifar.py             CIFAR-10 分段并行下载（官方源较慢时使用）
│
├── figures/
│   ├── pilot_val.png                 三种 CNN 容量的验证曲线
│   ├── main_val.png                  A/B/C/D 验证 loss 与 accuracy
│   ├── main_train_val.png            训练/验证曲线对比
│   ├── confusion_matrix.png          最终模型测试混淆矩阵
│   ├── per_class_accuracy.png        每类准确率
│   ├── misclassified.png             高置信度误分类样本
│   └── gradcam.png                   正确/错误样本 Grad-CAM
│
└── results/
    ├── main_results.md               主实验汇总表
    ├── main_results.json             主实验原始指标
    ├── pilot_summary.md              pilot 汇总表
    └── pilot_summary.json            pilot 原始指标
```

> `data/` 和 `outputs/` 不提交到仓库：CIFAR-10 数据约 170MB，训练 checkpoint 较大；两者都可以由脚本重新生成。

---

## 4. 环境与依赖

### 4.1 实测环境

| 项目 | 配置 |
| --- | --- |
| 操作系统 | Windows 11 |
| Python | 3.13 |
| PyTorch | 2.11.0 + cu128 |
| GPU | NVIDIA GeForce RTX 4060 Laptop 8GB |
| CUDA / cuDNN | CUDA 12.8 / cuDNN 9.19 |
| 随机种子 | 42 |

CPU 也可以运行，但 ResNet18 的训练和 TTA 会明显变慢；推荐使用 CUDA。

### 4.2 安装

```powershell
python -m venv .venv
.venv\Scripts\activate

# CUDA 版 PyTorch（RTX 4060）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

# 其余依赖
pip install -r requirements.txt
```

验证 GPU：

```powershell
python -c "import torch; print(torch.__version__, torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
```

应看到 `True` 和 `NVIDIA GeForce RTX 4060 Laptop GPU`。

---

## 5. 快速开始

所有命令都在 `lab03` 目录下执行。

### 5.1 下载数据并生成 8:2 分层划分

```powershell
python -m src.prepare_data
```

首次运行会下载 CIFAR-10 训练集和测试集。官方源较慢时，可先使用分段下载：

```powershell
python scripts\download_cifar.py --connections 8
python -m src.prepare_data
```

生成结果：

```text
outputs/split_seed42.json
```

划分索引包含 40,000 个训练索引和 10,000 个验证索引，所有实验复用同一份文件。

### 5.2 运行参数选择 pilot

```powershell
python -m src.train --config configs/pilot_light.yaml
python -m src.train --config configs/pilot_standard.yaml
python -m src.train --config configs/pilot_deep.yaml
```

### 5.3 运行主实验

```powershell
# B：ResNet18 + 基础增强
python -m src.train --config configs/resnet_basic.yaml

# C：ResNet18 + 强增强
python -m src.train --config configs/resnet_strong.yaml

# D：ResNet18 + 强增强 + Label Smoothing
python -m src.train --config configs/resnet_strong_ls.yaml
```

> 实验 A 直接复用 `pilot_standard` 的验证集最佳结果，避免重复训练。

### 5.4 测试与 TTA

```powershell
# 普通测试
python -m src.evaluate --run-dir outputs/runs/resnet_strong_ls --split test

# 水平翻转 TTA
python -m src.evaluate --run-dir outputs/runs/resnet_strong_ls --split test --tta
```

输出：

- `test_metrics.json` / `test_metrics_tta.json`
- `confusion_matrix_test.csv`
- `per_class_test.csv`
- `predictions_test.csv`

### 5.5 误差分析与 Grad-CAM

```powershell
python -m src.analyze --run-dir outputs/runs/resnet_strong_ls --split test
```

生成：

- 混淆矩阵（含每类准确率）；
- 每类准确率柱状图；
- 高置信度误分类样本拼图；
- 正确/错误样本的 Grad-CAM；
- `analysis.json`（主要混淆类别统计）。

### 5.6 生成训练曲线与汇总表

```powershell
python -m src.plots `
  --run-dirs outputs/runs/pilot_light outputs/runs/pilot_standard outputs/runs/pilot_deep `
  --labels Light Standard Deep --prefix pilot --title "CNN capacity pilot"

python -m src.plots `
  --run-dirs outputs/runs/pilot_standard outputs/runs/resnet_basic outputs/runs/resnet_strong outputs/runs/resnet_strong_ls `
  --labels A-StandardCNN B-ResNet C-StrongAug D-StrongAug+LS --prefix main --title "Main experiments"

python -m src.summarize `
  --run-dirs outputs/runs/pilot_standard outputs/runs/resnet_basic outputs/runs/resnet_strong outputs/runs/resnet_strong_ls
```

---

## 6. 数据划分与预处理

| 项目 | 设置 |
| --- | --- |
| 数据集 | CIFAR-10，10 类，32×32 彩色图像 |
| 官方训练集 | 50,000 张 |
| 训练集 | 40,000 张（8） |
| 验证集 | 10,000 张（2） |
| 测试集 | 10,000 张（官方测试集） |
| 划分方式 | 按类别分层，`train_test_split(stratify=targets)` |
| 随机种子 | 42 |
| 测试集使用 | 只在最终模型确定后评估一次/一组，不参与调参 |

### 6.1 基础增强

训练集：

```python
RandomCrop(32, padding=4)
RandomHorizontalFlip()
ToTensor()
Normalize(mean, std)
```

验证/测试：

```python
ToTensor()
Normalize(mean, std)
```

归一化参数：

```python
mean = (0.4914, 0.4822, 0.4465)
std  = (0.2470, 0.2435, 0.2616)
```

### 6.2 强增强

在基础增强上增加：

```python
RandAugment(num_ops=2, magnitude=9)
RandomErasing(p=0.25, scale=(0.02, 0.20), ratio=(0.3, 3.3), value=0)
```

`RandomErasing` 放在 `ToTensor` 之后、`Normalize` 之前，保证擦除区域对应像素空间中的黑色块，而不是归一化尺度上的异常值。

---

## 7. 模型与训练方法

### 7.1 自建 CNN

| 项目 | 设置 |
| --- | --- |
| 卷积块数 | 3 |
| 通道数 | 64 / 128 / 256 |
| 每块结构 | 两层 3×3 Conv + BatchNorm + ReLU + 2×2 MaxPool |
| 分类头 | 全局平均池化 + Dropout 0.5 + Linear(256, 10) |
| 参数量 | 约 1.15M |
| 初始化 | Kaiming Normal |

该模型作为从零训练的基线，用于衡量迁移学习的收益。

### 7.2 CIFAR 版 ResNet18

标准 ResNet18 的 7×7 stride-2 卷积 + maxpool 会把 32×32 输入压缩到 1×1 特征图，既不利于微调，也无法生成有空间分辨率的 Grad-CAM。因此本实验做了 CIFAR 适配：

```python
model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
model.maxpool = nn.Identity()
model.fc = nn.Linear(512, 10)
```

这样 layer4 仍保留 4×4 特征图。除首层和分类头外，其余层加载 ImageNet 预训练权重。

### 7.3 训练配方

| 项目 | 设置 |
| --- | --- |
| 优化器 | AdamW |
| ResNet 学习率 | 骨干 1e-4，分类头 1e-3 |
| 自建 CNN 学习率 | 1e-3 |
| Weight decay | ResNet 0.05；自建 CNN 0.01 |
| 学习率策略 | 2 epoch warmup + cosine，eta_min=1e-6 |
| Batch size | 128 |
| 混合精度 | AMP（CUDA） |
| 早停 | 验证准确率，patience=8 |
| 最大 epoch | 60 |
| Label Smoothing | 0（A/B/C）或 0.1（D） |
| TTA | 原图与水平翻转 logits 平均（最终模型 D） |

---

## 8. 参数选择 pilot

三组自建 CNN 使用完全相同的训练配方，最多 60 epoch，验证集早停。

| CNN 容量 | 参数量 | 最佳验证 | E20 / E40 / E60 | 训练耗时 |
| --- | ---: | ---: | --- | ---: |
| 轻量 32/64/128 | 0.29M | 87.92% | 81.68 / 86.76 / 87.87% | 5m26s |
| 标准 64/128/256 | 1.15M | **91.07%** | 86.45 / 89.89 / 91.01% | 7m04s |
| 加深 64/128/256/512 | 4.69M | 92.09% | 89.60 / 91.10 / 91.98% | 8m32s |

选择逻辑：

- 标准版比轻量版高 3.15 个百分点；
- 加深版只比标准版高 1.02 个百分点，但参数量约为 4 倍；
- 验证曲线在 40 epoch 后仍有提升，60 epoch 附近进入平台期；
- 因此实验 A 选择标准 CNN，训练预算统一为 60 epoch + 早停。

pilot 只用验证集选择容量和预算，没有查看测试集；最终实验 A 直接复用标准版结果，避免重复训练和测试集泄漏。

---

## 9. 主实验结果

### 9.1 训练曲线

![Main validation curves](figures/main_val.png)

完整训练/验证对比见 [`figures/main_train_val.png`](figures/main_train_val.png)。A 为自建 CNN，B/C/D 为 ResNet18 系列。D 的验证损失在强增强下更高，但验证准确率最高，说明增强改变了优化难度而没有损害泛化。

### 9.2 结果分析

- **A → B：+3.82 个百分点。** 预训练 ResNet18 的特征明显优于从零训练的小 CNN，是主要收益来源。
- **B → C：+0.01 个百分点。** 强增强单独使用时测试准确率与 B 基本持平；验证集高 0.20 但测试低 0.01，差异在 10,000 张测试集的统计波动范围内。
- **C → D：+1.27 个百分点。** Label Smoothing 把验证-测试差距从 0.61 降到 0.11，说明它主要改善泛化与置信度校准，而不是单纯提高训练集拟合。
- **D + TTA：+0.55 个百分点。** 水平翻转 TTA 不改变训练成本，是最便宜的额外收益。

---

## 10. 误差分析与可解释性

### 10.1 混淆矩阵

![Confusion matrix](figures/confusion_matrix.png)

最终模型 D 的每类准确率：

| 类别 | 准确率 | 类别 | 准确率 |
| --- | ---: | --- | ---: |
| airplane | 97.1% | frog | 98.3% |
| automobile | 98.7% | horse | 96.0% |
| bird | 93.8% | ship | 98.1% |
| cat | **89.1%** | truck | 96.8% |
| deer | 95.2% | dog | 92.6% |

主要错误：

- **猫 ↔ 狗**：猫 → 狗 67 张，狗 → 猫 51 张。低分辨率下轮廓、毛色和姿态高度相似。
- **卡车 → 汽车**：20 张。大型车辆在正面/侧面视角下共享车身、车轮和道路背景。
- **飞机 → 船**：17 张。天空/水面背景和远距离小目标容易让模型依赖背景。
- **马/鹿/鸟**：四足动物和鸟类在姿态、草地背景上存在相似性。

### 10.2 误分类样本

![Misclassified samples](figures/misclassified.png)

高置信度错误比随机错误更值得关注：模型对错误线索非常自信，说明校准和背景鲁棒性仍有改进空间。

### 10.3 Grad-CAM

![Grad-CAM](figures/gradcam.png)

- 正确样本通常关注飞机机身、汽车车身、鸟类头部和猫的身体，说明模型利用了目标主体。
- 错误样本中，模型有时关注背景草地、天空/水面或局部高对比纹理。
- 这与误差分析一致：强增强增加了外观变化，但如果没有 Label Smoothing，模型仍可能过度自信地依赖背景捷径；两者结合后，验证与测试差距明显缩小。

---

## 11. 复现性与实验记录

### 11.1 固定项

- 数据划分：按类别分层，seed=42；
- 训练/验证/测试：40,000 / 10,000 / 10,000；
- 所有模型使用同一份 `outputs/split_seed42.json`；
- 所有实验使用同一 seed；
- 测试集只在最终阶段评估，不参与模型选择；
- 训练脚本保存 `config.yaml`、`history.csv`、`best.pt`、`last.pt`、`train.log`、`summary.json`。

### 11.2 实验记录

参数选择、对比实验和最终结果记录在 [`DECISIONS.md`](DECISIONS.md)。主实验汇总表：

- [`results/main_results.md`](results/main_results.md)
- [`results/main_results.json`](results/main_results.json)
- [`results/pilot_summary.md`](results/pilot_summary.md)
- [`results/pilot_summary.json`](results/pilot_summary.json)

### 11.3 统计波动

测试集 10,000 张，准确率标准误约：

```text
SE = sqrt(p(1-p)/n) ≈ 0.2 个百分点
```

95% 置信区间约为 ±0.4 个百分点。因此：

- B 与 C 之间 0.01 个百分点的差异不应解释为真实优势；
- D 与 C 之间 1.27 个百分点的差异明显大于波动范围；
- D + TTA 的 +0.55 个百分点也需要结合多次运行才能作更强结论。

---

## 12. 已知局限与未来工作

### 12.1 已知局限

- 只使用单一随机种子和单一训练/验证划分，未做多 seed 重复实验。
- 强增强只比较了 RandAugment + RandomErasing 一种组合，未系统搜索增强强度。
- TTA 只使用水平翻转，未尝试多尺度或多裁剪 TTA。
- 测试集只有 10,000 张，小于约 0.4 个百分点的差异不宜作强结论。
- 自建 CNN 与 ResNet18 的对比同时改变了模型结构和预训练，严格来说不能单独归因于“架构”或“预训练”。

### 12.2 未来工作

| 方向 | 做法 | 预期 |
| --- | --- | --- |
| 多 seed 重复 | 3 个以上随机种子，报告均值与标准差 | 提高结论可信度 |
| 更强增强 | CutMix、MixUp、RandAugment 强度搜索 | 可能提升泛化，但训练更慢 |
| 更强 TTA | 多尺度、多裁剪、模型集成 | 稳定的推理增益 |
| 可解释性 | Grad-CAM++、Score-CAM、特征图可视化 | 更细粒度的错误分析 |
| 轻量化 | 知识蒸馏、剪枝、MobileNetV3 | 部署效率 |

---

## 作者

- [@vvangzt](https://github.com/vvangzt)
- 课程：当代人工智能实验课
- 实验日期：2026 年 11 月
