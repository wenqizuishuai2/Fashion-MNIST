import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.optim.lr_scheduler import CosineAnnealingLR
import copy
import time
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns

# ==========================================
# 1. 基础配置与设备设置
# ==========================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 类别名称映射
class_names = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
               'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']


# ==========================================
# 2. 模型定义 (FashionCNN)
# ==========================================
class FashionCNN(nn.Module):
    def __init__(self, num_classes=10):
        super(FashionCNN, self).__init__()
        # 卷积模块1
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.pool1 = nn.MaxPool2d(2, 2)
        self.dropout1 = nn.Dropout(0.25)

        # 卷积模块2
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.pool2 = nn.MaxPool2d(2, 2)
        self.dropout2 = nn.Dropout(0.25)

        # 卷积模块3
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.pool3 = nn.MaxPool2d(2, 2)
        self.dropout3 = nn.Dropout(0.25)

        # 全连接层
        self.fc1 = nn.Linear(128 * 3 * 3, 128)
        self.dropout_fc = nn.Dropout(0.25)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        out = self.conv1(x)
        out = self.bn1(out)
        out = torch.relu(out)
        out = self.pool1(out)
        out = self.dropout1(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = torch.relu(out)
        out = self.pool2(out)
        out = self.dropout2(out)

        out = self.conv3(out)
        out = self.bn3(out)
        out = torch.relu(out)
        out = self.pool3(out)
        out = self.dropout3(out)

        out = out.view(out.size(0), -1)
        out = self.fc1(out)
        out = torch.relu(out)
        out = self.dropout_fc(out)
        out = self.fc2(out)
        return out


# ==========================================
# 3. 主程序入口 (关键修复部分)
# ==========================================
if __name__ == '__main__':
    print(f"使用设备: {device}")

    # --- 数据预处理与数据集加载 ---
    train_transform = transforms.Compose([
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=5),
        transforms.Pad(padding=2),
        transforms.RandomCrop(size=28),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])

    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])

    full_train_dataset = torchvision.datasets.FashionMNIST(
        root="./data", train=True, download=True, transform=train_transform
    )
    test_dataset = torchvision.datasets.FashionMNIST(
        root="./data", train=False, download=True, transform=test_transform
    )

    train_size = int(0.8333 * len(full_train_dataset))
    val_size = len(full_train_dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(
        full_train_dataset, [train_size, val_size]
    )

    # 关键：Windows下如果仍报错，可将 num_workers 改为 0
    batch_size = 64
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=0
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False, num_workers=0
    )
    test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False, num_workers=0
    )

    print(f"训练集样本数: {len(train_dataset)}")
    print(f"验证集样本数: {len(val_dataset)}")
    print(f"测试集样本数: {len(test_dataset)}")

    # --- 初始化模型 ---
    model = FashionCNN().to(device)
    print("\n模型结构:")
    print(model)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"模型总参数量: {total_params:,}\n")

    # --- 训练配置 ---
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=10, eta_min=1e-5)

    patience = 5
    best_val_loss = float('inf')
    early_stop_counter = 0
    best_model_weights = None

    train_loss_history = []
    train_acc_history = []
    val_loss_history = []
    val_acc_history = []

    # --- 模型训练 ---
    num_epochs = 30
    print("开始训练...")
    start_time = time.time()

    for epoch in range(num_epochs):
        model.train()
        running_train_loss = 0.0
        running_train_correct = 0
        total_train_samples = 0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_train_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs.data, 1)
            running_train_correct += (predicted == labels).sum().item()
            total_train_samples += images.size(0)

        epoch_train_loss = running_train_loss / total_train_samples
        epoch_train_acc = running_train_correct / total_train_samples
        train_loss_history.append(epoch_train_loss)
        train_acc_history.append(epoch_train_acc)

        model.eval()
        running_val_loss = 0.0
        running_val_correct = 0
        total_val_samples = 0

        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device)
                labels = labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)

                running_val_loss += loss.item() * images.size(0)
                _, predicted = torch.max(outputs.data, 1)
                running_val_correct += (predicted == labels).sum().item()
                total_val_samples += images.size(0)

        epoch_val_loss = running_val_loss / total_val_samples
        epoch_val_acc = running_val_correct / total_val_samples
        val_loss_history.append(epoch_val_loss)
        val_acc_history.append(epoch_val_acc)

        scheduler.step()

        print(f"Epoch [{epoch + 1}/{num_epochs}]")
        print(f"训练损失: {epoch_train_loss:.4f}, 训练准确率: {epoch_train_acc:.4f}")
        print(f"验证损失: {epoch_val_loss:.4f}, 验证准确率: {epoch_val_acc:.4f}")
        print(f"当前学习率: {optimizer.param_groups[0]['lr']:.6f}")
        print("-" * 50)

        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            best_model_weights = copy.deepcopy(model.state_dict())
            early_stop_counter = 0
        else:
            early_stop_counter += 1
            print(f"早停计数器: {early_stop_counter}/{patience}")
            if early_stop_counter >= patience:
                print("触发早停机制，停止训练")
                break

    model.load_state_dict(best_model_weights)
    total_time = time.time() - start_time
    print(f"\n训练完成，总耗时: {total_time:.2f}秒")
    torch.save(model.state_dict(), "best_fashion_cnn.pth")
    print("最优模型已保存为 best_fashion_cnn.pth")

    # --- 测试集评估 ---
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    print("\n测试集分类报告:")
    print(classification_report(all_labels, all_preds, target_names=class_names, digits=4))
    test_acc = sum(1 for x, y in zip(all_preds, all_labels) if x == y) / len(all_labels)
    print(f"测试集整体准确率: {test_acc:.4f}")

    # --- 可视化 (仅保存图片，避免弹窗阻塞) ---
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(train_loss_history, label="Train Loss", color="blue", linewidth=2)
    plt.plot(val_loss_history, label="Val Loss", color="red", linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training & Validation Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.subplot(1, 2, 2)
    plt.plot(train_acc_history, label="Train Accuracy", color="blue", linewidth=2)
    plt.plot(val_acc_history, label="Val Accuracy", color="red", linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Training & Validation Accuracy")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("training_curve.png", dpi=300)
    print("\n训练曲线已保存为 training_curve.png")
    plt.close()  # 关闭图片，防止内存泄漏

    plt.figure(figsize=(10, 8))
    cm = confusion_matrix(all_labels, all_preds)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=300)
    print("混淆矩阵已保存为 confusion_matrix.png")
    plt.close()
