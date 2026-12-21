# -*- coding: utf-8 -*-
"""
实验一：基于 PyTorch 在 MNIST 手写数字数据集上使用 ResNet-18 进行图像分类
- ResNet-18 适配 MNIST：输入 1 通道 28x28，去掉原版 7x7 卷积与 5x5 最大池化，
  改用 3x3、stride=1 的卷积作为 stem；stage 3/4 下采样（28 -> 14 -> 7）。
- 训练：Adam(lr=1e-3)，batch_size=256，5 个 epoch，记录每个 epoch 的
  train loss / train acc / test acc，并输出混淆矩阵与最终评估指标。
"""
import json
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

torch.manual_seed(42)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DATA_DIR = "/workspace/data"
RESULT_DIR = "/workspace/results"


# ----------------------------- ResNet 结构定义 -----------------------------
class BasicBlock(nn.Module):
    """ResNet 基本残差块（用于 ResNet-18/34）：两层 3x3 卷积 + 跳跃连接"""
    expansion = 1

    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        # 当输入输出维度不一致时，shortcut 用 1x1 卷积投影
        self.shortcut = nn.Sequential()
        if stride != 1 or in_ch != out_ch * self.expansion:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch * self.expansion, 1, stride, bias=False),
                nn.BatchNorm2d(out_ch * self.expansion),
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = out + self.shortcut(x)  # 恒等/投影跳跃连接
        return F.relu(out)


class ResNet(nn.Module):
    """通用 ResNet，可按 layers=[2,2,2,2] 生成 ResNet-18"""
    def __init__(self, block, num_blocks, num_classes=10):
        super().__init__()
        self.in_ch = 64
        # 适配 28x28 小图：3x3 卷积 stem，无最大池化
        self.conv1 = nn.Conv2d(1, 64, 3, 1, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.layer1 = self._make_layer(block, 64, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 128, num_blocks[1], stride=1)
        self.layer3 = self._make_layer(block, 256, num_blocks[2], stride=2)  # 28->14
        self.layer4 = self._make_layer(block, 512, num_blocks[3], stride=2)  # 14->7
        self.fc = nn.Linear(512 * block.expansion, num_classes)

    def _make_layer(self, block, out_ch, n_blocks, stride):
        strides = [stride] + [1] * (n_blocks - 1)
        layers = []
        for s in strides:
            layers.append(block(self.in_ch, out_ch, s))
            self.in_ch = out_ch * block.expansion
        return nn.Sequential(*layers)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = F.adaptive_avg_pool2d(out, 1).flatten(1)
        return self.fc(out)


def resnet18_mnist():
    return ResNet(BasicBlock, [2, 2, 2, 2])


# ----------------------------- 训练与评估 -----------------------------
def get_loaders():
    tf = transforms.Compose([transforms.ToTensor(),
                             transforms.Normalize((0.1307,), (0.3081,))])
    train_set = datasets.MNIST(DATA_DIR, train=True, download=True, transform=tf)
    test_set = datasets.MNIST(DATA_DIR, train=False, download=True, transform=tf)
    train_loader = DataLoader(train_set, batch_size=256, shuffle=True,
                              num_workers=2, persistent_workers=True)
    test_loader = DataLoader(test_set, batch_size=512, shuffle=False, num_workers=2)
    return train_loader, test_loader


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct, total, loss_sum = 0, 0, 0.0
    confusion = torch.zeros(10, 10, dtype=torch.long)
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss_sum += F.cross_entropy(logits, y, reduction="sum").item()
        pred = logits.argmax(1)
        correct += (pred == y).sum().item()
        total += y.size(0)
        for t, p in zip(y.cpu(), pred.cpu()):
            confusion[t, p] += 1
    return loss_sum / total, correct / total, confusion


def main():
    train_loader, test_loader = get_loaders()
    model = resnet18_mnist().to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"设备: {DEVICE} | ResNet-18 参数量: {n_params:,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=5)
    history = []

    for epoch in range(1, 6):
        model.train()
        t0, loss_sum, correct, seen = time.time(), 0.0, 0, 0
        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * y.size(0)
            correct += (logits.argmax(1) == y).sum().item()
            seen += y.size(0)
        scheduler.step()
        train_loss, train_acc = loss_sum / seen, correct / seen
        test_loss, test_acc, confusion = evaluate(model, test_loader, DEVICE)
        history.append({"epoch": epoch, "train_loss": train_loss,
                        "train_acc": train_acc, "test_loss": test_loss,
                        "test_acc": test_acc, "seconds": time.time() - t0})
        print(f"Epoch {epoch}/5 | train_loss={train_loss:.4f} "
              f"train_acc={train_acc:.4f} | test_loss={test_loss:.4f} "
              f"test_acc={test_acc:.4f} | {history[-1]['seconds']:.1f}s")

    # 最终在测试集上的详细评估（与最后一个 epoch 相同权重，重新计算即可）
    per_class = confusion.diagonal() / confusion.sum(1).clamp(min=1)
    result = {
        "model": "ResNet-18 (MNIST 适配版)",
        "params": n_params,
        "device": str(DEVICE),
        "final_test_acc": history[-1]["test_acc"],
        "history": history,
        "per_class_acc": per_class.tolist(),
        "confusion": confusion.tolist(),
    }
    with open(f"{RESULT_DIR}/resnet_mnist.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print("结果已保存到 results/resnet_mnist.json")


if __name__ == "__main__":
    main()