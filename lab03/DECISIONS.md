# 实验决策记录

## 已确定

- 数据：CIFAR-10，官方训练集 50,000 张按类别分层划分 40,000 训练 / 10,000 验证，官方测试集 10,000 张只用于最终评估。
- 随机种子：42。
- 参数选择 pilot：轻量、标准、加深三个自建 CNN，相同配方，最多 60 epoch，验证准确率早停 patience=8。
- 自建 CNN：每个卷积块为两层 3×3 Conv + BatchNorm + ReLU + MaxPool，Dropout=0.5。
- 主模型：ImageNet 预训练 ResNet18，适配 CIFAR 的 3×3 stride-1 stem 并去掉 maxpool，保留 4×4 最终特征图便于 Grad-CAM。
- 优化器：AdamW 差分学习率，ResNet 骨干 1e-4、分类头 1e-3，weight decay=0.05；自建 CNN 使用 1e-3、weight decay=0.01。
- 调度：2 epoch 线性 warmup + 余弦退火，早停 patience=8。
- 强增强：RandomCrop(32, padding=4)、水平翻转、RandAugment(num_ops=2, magnitude=9)、RandomErasing(p=0.25)。
- Label Smoothing：0.1。
- 评估：验证集选模型，最终测试集报告普通推理和水平翻转 TTA。

## 已通过实验确定的参数

- 实验 A 基线：标准 CNN，64/128/256 三个卷积块，1.15M 参数，验证准确率 91.07%。
- 训练预算：60 epoch + 早停 patience=8。pilot 显示 40→60 epoch 仍有约 1.1–1.2 个百分点提升，最佳轮次在 56–59。
- pilot 未选加深版：4.69M 参数只比标准版高 1.02 个百分点，参数量约 4 倍，性价比低。

## 主实验

- A：标准 CNN，基础增强，验证 91.07%，测试 90.47%。
- B：ResNet18 预训练，基础增强，验证 94.71%，测试 94.29%。
- C：ResNet18 预训练，RandAugment + RandomErasing 强增强，验证 94.91%，测试 94.30%。
- D：C + Label Smoothing 0.1，验证 95.68%，测试 95.57%，测试 + 水平翻转 TTA 96.12%。

## 结果解读

- A→B 是迁移学习带来的主要提升，测试准确率 +3.82 个百分点。
- B→C 单独加强增强没有提升测试准确率，验证集高 0.20 但测试低 0.01，差异在 10,000 张测试集的统计波动范围内。
- C→D 加 Label Smoothing 后测试准确率 +1.27 个百分点，验证-测试差距从 0.61 降到 0.11，说明它主要改善泛化而不是训练集拟合。
- D + TTA 再提升 0.55 个百分点，最终测试准确率 96.12%。
- 主要错误集中在猫/狗、卡车/汽车、飞机/船；Grad-CAM 显示正确样本多关注主体，错误样本常受背景或局部纹理影响。
