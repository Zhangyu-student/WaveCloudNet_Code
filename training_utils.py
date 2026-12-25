# training_utils.py
import os
import time
import torch
from torch.utils.tensorboard import SummaryWriter
from torch.optim.lr_scheduler import CosineAnnealingLR
from visualize import visualize_comparison
from torch.utils.data import DataLoader

def setup_tensorboard(config):
    """设置TensorBoard日志记录器"""
    os.makedirs(config['log_dir'], exist_ok=True)
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    writer = SummaryWriter(os.path.join(config['log_dir'], f'run_{timestamp}'))
    print(f"TensorBoard日志保存到: {os.path.join(config['log_dir'], f'run_{timestamp}')}")
    return writer


def create_optimizer(model, config):
    """创建优化器"""
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.get('lr', 1e-4),
        weight_decay=config.get('weight_decay', 1e-5)
    )
    return optimizer

def create_scheduler(optimizer, config):
    """创建学习率调度器"""
    scheduler = CosineAnnealingLR(optimizer, T_max=config['num_epochs'])
    return scheduler


def save_model(model, epoch, config, results, best_mse):
    """保存模型检查点"""
    ckpt_path = os.path.join(config['save_dir'], f'model_epoch_{epoch}.pth')
    torch.save(model.state_dict(), ckpt_path)

    # 更新最佳模型
    if 'val_mse' in results and results['val_mse'] < best_mse:
        best_mse = results['val_mse']
        best_path = os.path.join(config['save_dir'], 'best.pth')
        torch.save(model.state_dict(), best_path)
    return best_mse


def visualize_results(model, val_loader, config, epoch, writer):
    model.eval()

    # AsiaWest's selected bands start with B2, B3, B4 (blue, green, red).
    channel_indices = [2, 1, 0] if config['dataset_type'] == 's2asiawest' else [0, 1, 2]

    with torch.no_grad():
        # 创建临时加载器实现随机采样
        temp_loader = DataLoader(
            val_loader.dataset,  # 使用相同数据集
            batch_size=config['batch_size'],  # 保持原批次大小
            shuffle=True,  # 关键：启用随机打乱
            num_workers=0,  # 避免多进程问题
            collate_fn=val_loader.collate_fn if hasattr(val_loader,
                                                         'collate_fn') else torch.utils.data.dataloader.default_collate
            # 保持数据整理方式
        )

        try:
            sample_batch = next(iter(temp_loader))
        except StopIteration:
            return  # 空数据集时安全退出

        val_input = sample_batch["cond_image"].to(config['device'])
        val_target = sample_batch["gt_image"].to(config['device'])

        # 确保输入cond_image的通道数与模型输入匹配，这里假设模型输入是 (B, T, C, H, W)
        # model(val_input) 假设能正确处理 (B, 3, C, H, W)
        val_output, att_layer1, att_layer2 = model(val_input)

        # 随机选择批次中的一个样本
        random_idx = torch.randint(0, val_input.size(0), (1,)).item()

        # Use the same RGB bands for the target, prediction and all three observations.
        target_vis = val_target[random_idx].cpu()[channel_indices, :, :]
        output_vis = val_output[random_idx].cpu()[channel_indices, :, :]
        input_vis = val_input[random_idx].cpu()[:, channel_indices, :, :]

        visualize_comparison(
            cloudy_input=input_vis,
            output=output_vis,
            target=target_vis,
            epoch=epoch,
            save_dir=config['vis_dir'],
            att_layer1=[a[random_idx].cpu() for a in att_layer1],
            att_layer2=[a[random_idx].cpu() for a in att_layer2]
        )

        vis_path = os.path.join(config["vis_dir"], f"epoch_{epoch}.png")
        if os.path.exists(vis_path):
            try:
                from PIL import Image
                import numpy as np
                img = Image.open(vis_path)
                img_tensor = torch.tensor(np.array(img)).permute(2, 0, 1)
                writer.add_image(f'Comparison/epoch_{epoch}', img_tensor, epoch, dataformats='CHW')
            except Exception as e:
                print(f"无法将图像添加到TensorBoard: {e}")
