import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm
import os
import sys
import os

# 添加父目录到路径，以便导入ViT_backbone
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ViT_backbone import ViT

def train_vit_cifar10():
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # 数据预处理
    transform = transforms.Compose([
        transforms.Resize((224, 224)),  # ViT通常使用224x224的输入
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # 加载CIFAR-10数据集
    print("Loading CIFAR-10 dataset...")
    # 使用相对于当前脚本的路径
    data_root = os.path.join(os.path.dirname(__file__), 'data')
    train_dataset = datasets.CIFAR10(root=data_root, train=True, download=True, transform=transform)
    test_dataset = datasets.CIFAR10(root=data_root, train=False, download=True, transform=transform)
    
    train_loader = DataLoader(train_dataset, batch_size=256, shuffle=True, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=256, shuffle=False, num_workers=2)
    
    # 定义ViT模型参数
    image_size = 224
    channels = 3
    patch_size = 16  # 16x16 patches
    dim = 768  # 隐藏层维度
    heads = 12  # 注意力头数
    head_dim = 64  # 每个头的维度
    mlp_dim = 3072  # MLP隐藏层维度
    depth = 12  # Transformer层数
    num_class = 10  # CIFAR-10有10个类别
    
    # 创建ViT模型
    model = ViT(
        image_size=image_size,
        channels=channels,
        patch_size=patch_size,
        dim=dim,
        heads=heads,
        head_dim=head_dim,
        mlp_dim=mlp_dim,
        depth=depth,
        num_class=num_class
    ).to(device)
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # 定义损失函数和优化器
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=100)
    
    # 训练参数
    num_epochs = 50
    train_losses = []
    test_accuracies = []
    
    # 训练循环
    for epoch in range(num_epochs):
        model.train()
        total_loss = 0
        progress_bar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{num_epochs}')
        
        for batch_idx, (data, target) in enumerate(progress_bar):
            data, target = data.to(device), target.to(device)
            
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            progress_bar.set_postfix({'Loss': f'{loss.item():.4f}'})
        
        # 计算平均训练损失
        avg_train_loss = total_loss / len(train_loader)
        train_losses.append(avg_train_loss)
        
        # 评估模型
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(device), target.to(device)
                output = model(data)
                pred = output.argmax(dim=1, keepdim=True)
                correct += pred.eq(target.view_as(pred)).sum().item()
                total += target.size(0)
        
        accuracy = 100. * correct / total
        test_accuracies.append(accuracy)
        
        print(f'Epoch {epoch+1}/{num_epochs}:')
        print(f'  Average training loss: {avg_train_loss:.4f}')
        print(f'  Test accuracy: {accuracy:.2f}%')
        
        scheduler.step()
    
    # 保存模型
    torch.save(model.state_dict(), 'vit_cifar10_model.pth')
    print("Model saved as 'vit_cifar10_model.pth'")
    
    # 绘制训练曲线
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.plot(train_losses)
    plt.title('Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    
    plt.subplot(1, 2, 2)
    plt.plot(test_accuracies)
    plt.title('Test Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    
    plt.tight_layout()
    plt.savefig('training_curves.png')
    plt.show()
    
    return model, train_losses, test_accuracies

if __name__ == "__main__":
    model, train_losses, test_accuracies = train_vit_cifar10() 