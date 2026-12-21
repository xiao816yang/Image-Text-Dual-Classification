# 基于 PyTorch 的图像与文本双任务分类

MNIST 手写数字图像分类 + SST-2 情感二分类 · 完整实验流程与源码

> 课程实验 · Python 3.11 · PyTorch 2.10.0 · CPU 环境可运行

---

## 结果概览

| 任务 | 数据集 | 模型 | 参数量 | 训练规模 | 最佳准确率 |
|---|---|---|---|---|---|
| 图像分类 | MNIST | ResNet-18（适配版） | 11,172,810 | 5 epochs | **99.58%** |
| 文本分类 | SST-2 | TextCNN | 1,870,086 | 4 epochs（约 2.3 分钟） | **81.19%** |

---

## 图像分类：ResNet-18 适配 28×28 小图

原始 ResNet-18 面向 ImageNet（224×224×3），直接套用到 28×28 的 MNIST 会把特征图压到 1×1 以下。本实验做了两点适配：

- **stem 替换**：改用 3×3 卷积（stride=1、padding=1），去掉最大池化，28×28 输入经 stem 后仍保持 28×28。
- **下采样后移**：stage1/2 不下采样，stage3 降到 14×14，stage4 降到 7×7，最后全局平均池化 + 全连接输出 10 类。

训练采用 Adam（lr=1e-3）+ 余弦退火调度，batch_size=256，5 个 epoch。

**结果**：测试准确率 99.58%，10 类逐类准确率均 ≥98.9%；误判集中在字形相近的数字（9→4、5→3、7→1），符合人类直觉。训练损失 0.1563→0.0077、测试损失 0.0639→0.0140 同步下降，无过拟合。

## 文本分类：TextCNN

- 词表：词频 ≥2，共 13,403 词；统一截断/填充到 50 token。
- 模型：Embedding(13403, 128) → 三个并行 Conv2d（k=3/4/5，各 100 个特征图）→ max-over-time 池化 → 300 维句子表示 → Dropout(0.5) → 二分类。

**结果**：验证集最佳准确率 81.19%（第 3 个 epoch）。第 4 个 epoch 训练准确率继续上升（93.24%）而验证准确率降至 79.93%，呈典型过拟合，可通过早停改善。正向类召回 86.0% 明显高于负向类 73.6%，与否定语义识别偏弱有关。

---

## 模型选型论证

实验对两组候选模型做了结构与适用性对比：

- **图像**：VGG（参数冗余、全连接层占比高）/ ResNet（残差连接解决退化，参数量适中）/ InceptionNet（多尺度并行，实现复杂）→ 选 ResNet-18。
- **文本**：LSTM（串行、无法并行）/ TextCNN（卷积并行、多尺寸核捕捉关键短语）/ Transformer（预训练 SOTA，但 CPU 成本高）→ 选 TextCNN。

核心结论：**模型选择应与数据规模、任务形态和算力预算匹配**——小数据集上结构简单、归纳偏置强的模型往往优于堆参数。

---

## 快速开始

```bash
cd src
pip install torch torchvision matplotlib numpy

# 图像分类（需准备 MNIST 数据集到 /workspace/data）
python mnist_resnet.py

# 文本分类（需准备 SST-2 的 train.tsv / dev.tsv 到 /workspace/data/SST-2）
python textcnn_sst2.py
```

脚本会将训练历史、逐类准确率与混淆矩阵保存为 JSON 结果文件，供绘图与报告使用。

## 目录结构

```
├── src/
│   ├── mnist_resnet.py     ResNet-18 MNIST 分类（含模型定义、训练、评估）
│   └── textcnn_sst2.py     TextCNN SST-2 分类（含分词、词表、训练、评估）
└── README.md
```

## 技术栈

Python · PyTorch · torchvision · NumPy · Matplotlib
