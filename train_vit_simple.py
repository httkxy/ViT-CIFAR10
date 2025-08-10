import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
from tqdm import tqdm
import sys
import os

# 添加父目录到路径，以便导入ViT_backbone
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ViT_backbone import ViT

def train_vit_simple():
    """
    使用简化参数的ViT训练CIFAR-10
    适合快速测试和验证模型实现
    """
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # 数据预处理 - 使用较小的图像尺寸以加快训练
    transform = transforms.Compose([
        transforms.Resize((96, 96)),  # 使用96x96而不是224x224
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # 加载CIFAR-10数据集
    print("Loading CIFAR-10 dataset...")
    # 使用相对于当前脚本的路径
    data_root = os.path.join(os.path.dirname(__file__), 'data')
    train_dataset = datasets.CIFAR10(root=data_root, train=True, download=True, transform=transform)
    test_dataset = datasets.CIFAR10(root=data_root, train=False, download=True, transform=transform)
    
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False, num_workers=2)
    
    # 定义简化的ViT模型参数
    image_size = 96
    channels = 3
    patch_size = 8  # 8x8 patches
    dim = 256  # 较小的隐藏层维度
    heads = 8  # 较少的注意力头数
    head_dim = 32  # 较小的头维度
    mlp_dim = 512  # 较小的MLP维度
    depth = 6  # 较少的Transformer层数
    num_class = 10
    
    print(f"Creating ViT model with parameters:")
    print(f"  Image size: {image_size}x{image_size}")
    print(f"  Patch size: {patch_size}x{patch_size}")
    print(f"  Hidden dim: {dim}")
    print(f"  Heads: {heads}")
    print(f"  Depth: {depth}")
    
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
    optimizer = optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=30)
    
    # 训练参数
    num_epochs = 30
    train_losses = []
    test_accuracies = []
    
    print(f"\nStarting training for {num_epochs} epochs...")
    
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
    torch.save(model.state_dict(), 'vit_simple_model.pth')
    print("Model saved as 'vit_simple_model.pth'")
    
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
    plt.savefig('training_curves_simple.png')
    plt.show()
    
    return model, train_losses, test_accuracies

if __name__ == "__main__":
    model, train_losses, test_accuracies = train_vit_simple() 