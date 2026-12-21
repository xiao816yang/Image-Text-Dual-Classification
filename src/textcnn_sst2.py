# -*- coding: utf-8 -*-
"""
实验二：基于 PyTorch 在 SST-2（小型公开情感分类数据集）上使用 TextCNN 文本分类
- 数据集：SST-2（GLUE），train 67349 条 / dev 872 条，句子级情感二分类。
- 模型：TextCNN（Kim, 2014）：随机初始化词向量(dim=128) +
  多尺寸卷积核(kernel=3/4/5, 各 100 个) + max-over-time pooling + 全连接。
- 训练：Adam(lr=1e-3)，batch_size=64，4 个 epoch，记录验证集准确率与 loss。
"""
import csv
import json
import re
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import Counter

torch.manual_seed(42)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATA_DIR = "/workspace/data/SST-2"
RESULT_DIR = "/workspace/results"

MAX_LEN = 50
MIN_FREQ = 2
EMB_DIM = 128
N_FILTERS = 100
KERNEL_SIZES = [3, 4, 5]
DROPOUT = 0.5
BATCH_SIZE = 64
EPOCHS = 4
PAD, UNK = "<pad>", "<unk>"


# ----------------------------- 数据读取与预处理 -----------------------------
def tokenize(text):
    return re.findall(r"[a-z0-9']+|[^a-z0-9\s]", text.lower())


def load_tsv(path):
    texts, labels = [], []
    with open(path, encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
        for row in reader:
            texts.append(tokenize(row["sentence"]))
            labels.append(int(row["label"]))
    return texts, labels


def build_vocab(token_lists):
    counter = Counter(tok for toks in token_lists for tok in toks)
    itos = [PAD, UNK] + [w for w, c in counter.items() if c >= MIN_FREQ]
    stoi = {w: i for i, w in enumerate(itos)}
    return stoi


def encode(tokens, stoi):
    ids = [stoi.get(t, stoi[UNK]) for t in tokens[:MAX_LEN]]
    ids += [stoi[PAD]] * (MAX_LEN - len(ids))
    return ids


class TextDataset(torch.utils.data.Dataset):
    def __init__(self, texts, labels, stoi):
        self.x = torch.tensor([encode(t, stoi) for t in texts], dtype=torch.long)
        self.y = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.x[i], self.y[i]


# ----------------------------- TextCNN 模型 -----------------------------
class TextCNN(nn.Module):
    """
    输入 [batch, seq_len] -> Embedding -> 多尺寸并行卷积 -> max-pool -> 拼接 -> Dropout -> FC
    """
    def __init__(self, vocab_size, emb_dim=EMB_DIM, n_filters=N_FILTERS,
                 kernel_sizes=KERNEL_SIZES, num_classes=2, dropout=DROPOUT):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.convs = nn.ModuleList(
            [nn.Conv2d(1, n_filters, (k, emb_dim)) for k in kernel_sizes])
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(len(kernel_sizes) * n_filters, num_classes)

    def forward(self, x):
        emb = self.embedding(x).unsqueeze(1)          # [B,1,L,E]
        conved = [F.relu(conv(emb)).squeeze(3) for conv in self.convs]  # [B,C,L']
        pooled = [F.max_pool1d(c, c.size(2)).squeeze(2) for c in conved]  # [B,C]
        cat = self.dropout(torch.cat(pooled, dim=1))
        return self.fc(cat)


# ----------------------------- 训练与评估 -----------------------------
@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    correct, total, loss_sum, confusion = 0, 0, 0.0, torch.zeros(2, 2, dtype=torch.long)
    for x, y in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        logits = model(x)
        loss_sum += F.cross_entropy(logits, y, reduction="sum").item()
        pred = logits.argmax(1)
        correct += (pred == y).sum().item()
        total += y.size(0)
        for t, p in zip(y.cpu(), pred.cpu()):
            confusion[t, p] += 1
    return loss_sum / total, correct / total, confusion


def main():
    train_texts, train_labels = load_tsv(f"{DATA_DIR}/train.tsv")
    dev_texts, dev_labels = load_tsv(f"{DATA_DIR}/dev.tsv")
    stoi = build_vocab(train_texts)
    print(f"训练集 {len(train_labels)} 条 | 验证集 {len(dev_labels)} 条 | 词表大小 {len(stoi)}")

    train_set = TextDataset(train_texts, train_labels, stoi)
    dev_set = TextDataset(dev_texts, dev_labels, stoi)
    train_loader = torch.utils.data.DataLoader(train_set, BATCH_SIZE, shuffle=True)
    dev_loader = torch.utils.data.DataLoader(dev_set, batch_size=256)

    model = TextCNN(len(stoi)).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"设备: {DEVICE} | TextCNN 参数量: {n_params:,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    history = []
    for epoch in range(1, EPOCHS + 1):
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
        train_loss, train_acc = loss_sum / seen, correct / seen
        dev_loss, dev_acc, confusion = evaluate(model, dev_loader)
        history.append({"epoch": epoch, "train_loss": train_loss,
                        "train_acc": train_acc, "dev_loss": dev_loss,
                        "dev_acc": dev_acc, "seconds": time.time() - t0})
        print(f"Epoch {epoch}/{EPOCHS} | train_loss={train_loss:.4f} "
              f"train_acc={train_acc:.4f} | dev_loss={dev_loss:.4f} "
              f"dev_acc={dev_acc:.4f} | {history[-1]['seconds']:.1f}s")

    result = {
        "model": "TextCNN",
        "dataset": "SST-2 (GLUE)",
        "vocab_size": len(stoi),
        "params": n_params,
        "device": str(DEVICE),
        "final_dev_acc": history[-1]["dev_acc"],
        "confusion": confusion.tolist(),
        "history": history,
    }
    with open(f"{RESULT_DIR}/textcnn_sst2.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print("结果已保存到 results/textcnn_sst2.json")


if __name__ == "__main__":
    main()