# -*- coding: utf-8 -*-
"""
Writer: WJQpe
Date: 2022 04 03 
Modified for RGB Training with MSRS Dataset
Enhanced with Spectral Angle Loss and Attention Mechanisms (修改于 2024)
"""
import os.path
import datetime
from tqdm import tqdm

import torch
from torch.optim import lr_scheduler, Adam
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import torchvision
import torch.nn.functional as F

import pytorch_msssim
from network import Train_Module_DualInput, SelfSupervisedFusionModule, initialize_weights
from args_fusion import set_args


# ==================== 新增：光谱角损失函数 ====================
def spectral_angle_loss(fused, visible):
    """
    计算融合图像与可见光图像之间的光谱角损失（Spectral Angle Mapper, SAM）。
    假设输入图像已经归一化到[0,1]。

    Args:
        fused: 融合图像 [B, C, H, W]
        visible: 可见光图像 [B, C, H, W]

    Returns:
        sam_loss: 平均光谱角损失（标量）
    """
    # 确保输入在有效范围内
    eps = 1e-6
    fused = torch.clamp(fused, eps, 1.0)
    visible = torch.clamp(visible, eps, 1.0)

    # 计算点积和范数
    dot_product = torch.sum(fused * visible, dim=1)  # [B, H, W]
    norm_fused = torch.norm(fused, p=2, dim=1)  # [B, H, W]
    norm_visible = torch.norm(visible, p=2, dim=1)  # [B, H, W]

    # 计算余弦相似度
    cos_theta = dot_product / (norm_fused * norm_visible + eps)

    # 将余弦值限制在[-1+eps, 1-eps]范围内，防止反余弦计算出错
    cos_theta = torch.clamp(cos_theta, -1 + eps, 1 - eps)

    # 计算光谱角（弧度），并取平均
    sam = torch.acos(cos_theta).mean()

    return sam


# ==================== 新增：彩色图像梯度损失函数 ====================
def color_gradient_loss(fused, visible):
    """
    计算融合图像与可见光图像在梯度域上的差异，有助于保留纹理细节。

    Args:
        fused: 融合图像 [B, C, H, W]
        visible: 可见光图像 [B, C, H, W]

    Returns:
        grad_loss: 梯度损失
    """
    # Sobel算子用于计算梯度
    sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
                           dtype=torch.float32, device=fused.device).view(1, 1, 3, 3)
    sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]],
                           dtype=torch.float32, device=fused.device).view(1, 1, 3, 3)

    # 如果是彩色图像，需要对每个通道分别计算梯度
    if fused.shape[1] == 3:
        # 计算融合图像的梯度
        grad_fused_x = torch.zeros_like(fused)
        grad_fused_y = torch.zeros_like(fused)
        for c in range(3):
            grad_fused_x[:, c:c + 1] = F.conv2d(fused[:, c:c + 1], sobel_x, padding=1)
            grad_fused_y[:, c:c + 1] = F.conv2d(fused[:, c:c + 1], sobel_y, padding=1)

        # 计算可见光图像的梯度
        grad_visible_x = torch.zeros_like(visible)
        grad_visible_y = torch.zeros_like(visible)
        for c in range(3):
            grad_visible_x[:, c:c + 1] = F.conv2d(visible[:, c:c + 1], sobel_x, padding=1)
            grad_visible_y[:, c:c + 1] = F.conv2d(visible[:, c:c + 1], sobel_y, padding=1)
    else:
        # 灰度图像的情况
        grad_fused_x = F.conv2d(fused, sobel_x, padding=1)
        grad_fused_y = F.conv2d(fused, sobel_y, padding=1)
        grad_visible_x = F.conv2d(visible, sobel_x, padding=1)
        grad_visible_y = F.conv2d(visible, sobel_y, padding=1)

    # 计算梯度幅度
    grad_mag_fused = torch.sqrt(grad_fused_x ** 2 + grad_fused_y ** 2 + 1e-6)
    grad_mag_visible = torch.sqrt(grad_visible_x ** 2 + grad_visible_y ** 2 + 1e-6)

    # 计算梯度损失（L1损失）
    grad_loss = F.l1_loss(grad_mag_fused, grad_mag_visible)

    return grad_loss


# ============================================================


from dataset import MSRSFusionDataset, transform_fusion_image


def main():
    # 获取计算设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 获取超参数
    args = set_args()
    print("\n=== 训练参数 ===")
    print(f"训练模式: {'RGB' if not args.gray else '灰度'}")
    print(f"自监督: {args.self_sup}")
    if args.self_sup:
        print(f"自监督权重: {args.self_sup_weight}")
    print(f"光谱感知融合: {args.use_spectral_attention}")
    if args.use_spectral_attention:
        print(f"光谱损失权重: {args.spec_weight}")
        print(f"梯度损失权重: {args.grad_weight}")
    print("=" * 40)
    for arg in vars(args):
        print(f'{arg}: {getattr(args, arg)}')
    print("=" * 40 + "\n")

    # ===== MSRS数据集路径配置 =====
    # 请根据您的实际MSRS数据集路径修改以下路径
    MSRS_TRAIN_IR = "./dataset/infrared"  # MSRS训练集红外图像路径
    MSRS_TRAIN_VIS = "./dataset/visible"  # MSRS训练集可见光图像路径

    # 检查路径是否存在
    if not os.path.exists(MSRS_TRAIN_IR):
        print(f"[Error] 红外图像路径不存在: {MSRS_TRAIN_IR}")
        print("请确保已正确下载并组织MSRS数据集")
        return

    if not os.path.exists(MSRS_TRAIN_VIS):
        print(f"[Error] 可见光图像路径不存在: {MSRS_TRAIN_VIS}")
        print("请确保已正确下载并组织MSRS数据集")
        return

    # 导入数据集
    print("正在载入MSRS数据集...")
    # 使用MSRS专用数据集类，关键修改：传递gray参数给数据集
    train_dataset = MSRSFusionDataset(
        ir_dir=MSRS_TRAIN_IR,
        vis_dir=MSRS_TRAIN_VIS,
        transform=transform_fusion_image(resize=256, gray=args.gray),  # 使用专用变换函数
        self_sup=args.self_sup,  # 传递自监督模式开关
        rotation_degrees=args.rotation_degrees,  # 传递旋转类别数
        gray=args.gray  # 关键修改：传递灰度模式参数给数据集
    )

    train_data_loader = DataLoader(
        dataset=train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        drop_last=True  # 确保最后一个批次完整，避免计算问题
    )

    # 测试数据加载（用于TensorBoard可视化）
    test_data_loader = DataLoader(
        dataset=train_dataset,
        batch_size=min(8, args.batch_size),
        shuffle=False,
        num_workers=args.num_workers
    )

    # 获取一批测试数据
    for i, batch in enumerate(test_data_loader):
        if args.self_sup:
            test_ir, test_vis, _ = batch
        else:
            test_ir, test_vis = batch
        test_ir = test_ir.to(device)
        test_vis = test_vis.to(device)
        break

    print(f'[Info] 训练样本数: {len(train_dataset)} 对图像, 批次大小: {args.batch_size}')
    print(f'[Info] 输入图像尺寸: 256x256, 通道数: {1 if args.gray else 3}')
    if args.self_sup:
        print(f'[Info] 自监督任务: {args.self_sup_task}, 损失权重: {args.self_sup_weight}')
    if args.use_spectral_attention:
        print(f'[Info] 光谱损失权重: {args.spec_weight}, 梯度损失权重: {args.grad_weight}')

    # 初始化网络
    in_channel = 1 if args.gray else 3
    out_channel = 1 if args.gray else 3

    # 根据是否启用自监督选择模型
    if args.self_sup:
        print("[Info] 初始化自监督联合训练模型 (SelfSupervisedFusionModule)")
        Train_network = SelfSupervisedFusionModule(
            input_nc=in_channel,
            output_nc=out_channel,
            feature_channels=64,  # Dense_Encoder输出通道数
            use_spectral_attention=args.use_spectral_attention  # 是否使用光谱感知融合
        ).to(device)
    else:
        print("[Info] 初始化标准无监督融合模型 (Train_Module_DualInput)")
        Train_network = Train_Module_DualInput(
            input_nc=in_channel,
            output_nc=out_channel
        ).to(device)

    print(f"模型参数量: {sum(x.numel() for x in Train_network.parameters()):,}")

    # 损失函数和优化器
    optimizer = Adam(Train_network.parameters(), args.learning_rate)
    if args.use_lr_scheduler:
        scheduler = lr_scheduler.MultiStepLR(optimizer, milestones=[500, 1000, 1500, 3000, 5000], gamma=0.9)

    mse_loss = torch.nn.MSELoss()
    ssim_loss = pytorch_msssim.msssim

    # 是否迁移学习
    if args.resume_path is not None and os.path.exists(args.resume_path):
        print(f"[Info] 加载预训练权重: {args.resume_path}")
        checkpoint = torch.load(args.resume_path, map_location=device)

        # 关键检查：确保预训练权重与当前模式匹配
        if 'encoder_state_dict' in checkpoint:
            encoder_weight_shape = checkpoint['encoder_state_dict']['conv.conv2d.weight'].shape
            pretrain_channels = encoder_weight_shape[1]
            if pretrain_channels != in_channel:
                print(f"[Warning] 预训练权重模式不匹配！")
                print(f"  预训练权重: {pretrain_channels}通道 ({'灰度' if pretrain_channels == 1 else 'RGB'})")
                print(f"  当前模型: {in_channel}通道 ({'灰度' if args.gray else 'RGB'})")
                print(f"  建议: 使用相同模式的权重，或从头开始训练")
                # 可以选择退出或继续（权重可能无法正确加载）
                return

        # 兼容性加载：尝试不同的键名
        if 'encoder_state_dict' in checkpoint:
            # 处理可能的键名不匹配
            encoder_state_dict = checkpoint['encoder_state_dict']
            current_encoder_state_dict = Train_network.encoder.state_dict()

            # 只加载匹配的键
            matched_encoder_state_dict = {}
            for key in encoder_state_dict:
                if key in current_encoder_state_dict and encoder_state_dict[key].shape == current_encoder_state_dict[
                    key].shape:
                    matched_encoder_state_dict[key] = encoder_state_dict[key]

            Train_network.encoder.load_state_dict(matched_encoder_state_dict, strict=False)
            print(f"[Info] 加载了 {len(matched_encoder_state_dict)}/{len(encoder_state_dict)} 个编码器参数")

        if 'decoder_state_dict' in checkpoint:
            Train_network.decoder.load_state_dict(checkpoint['decoder_state_dict'], strict=False)

        # 如果是自监督模型且使用了光谱感知融合，尝试加载融合层
        if args.self_sup and args.use_spectral_attention and 'spectral_fusion_layer_state_dict' in checkpoint:
            Train_network.spectral_fusion_layer.load_state_dict(checkpoint['spectral_fusion_layer_state_dict'],
                                                                strict=False)
            print("[Info] 加载光谱感知融合层参数")

        if 'optimizer_state_dict' in checkpoint:
            if args.use_spectral_attention:
                print("[Warning] 启用光谱感知融合层，跳过优化器状态加载")
                # 重新创建优化器
                optimizer = Adam(Train_network.parameters(), args.learning_rate)
                if args.use_lr_scheduler:
                    scheduler = lr_scheduler.MultiStepLR(optimizer, milestones=[500, 1000, 1500, 3000, 5000], gamma=0.9)
            else:
                optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
                print("[Info] 加载优化器状态")

        # 如果是自监督模型，尝试加载任务头
        if args.self_sup and 'self_sup_head_state_dict' in checkpoint:
            Train_network.self_sup_head.load_state_dict(checkpoint['self_sup_head_state_dict'], strict=False)
            print("[Info] 加载自监督任务头参数")

        pre_epoch = checkpoint.get('epoch', 0)
        print(f"[Info] 从第 {pre_epoch} 轮继续训练")
    else:
        print("[Info] 随机初始化权重")
        initialize_weights(Train_network)
        pre_epoch = 0

    # 训练过程记录
    train_time = datetime.datetime.now().strftime("%m%d_%H-%M")
    mode_str = "SelfSup" if args.self_sup else "Unsup"
    gray_str = "Gray" if args.gray else "RGB"
    spec_str = f"Spec{args.spec_weight}" if args.use_spectral_attention else "NoSpec"

    # 在日志路径中添加数据集信息
    dataset_name = "MSRS"
    if args.self_sup:
        logs_path = f"{train_time}_{dataset_name}_{gray_str}_{mode_str}_{spec_str}_w{args.self_sup_weight}_epoch{args.epochs + pre_epoch}"
    else:
        logs_path = f"{train_time}_{dataset_name}_{gray_str}_{mode_str}_{spec_str}_epoch{args.epochs + pre_epoch}"

    writer = SummaryWriter(f'./logs/{logs_path}')
    print(f'TensorBoard 日志路径: ./logs/{logs_path}')
    print('使用指令查看: tensorboard --logdir=./logs/')

    # 训练过程
    print(f"\n开始训练 ({'自监督联合训练' if args.self_sup else '无监督融合训练'})...")
    Train_network.train()
    global_step = 0

    # 记录最佳损失用于模型保存
    best_loss = float('inf')
    best_epoch = 0

    for epoch in range(pre_epoch, pre_epoch + args.epochs):
        loop = tqdm(train_data_loader, desc=f"Epoch [{epoch + 1}/{pre_epoch + args.epochs}]")
        epoch_total_loss = 0.0
        epoch_fusion_loss = 0.0
        epoch_self_sup_loss = 0.0
        epoch_spectral_loss = 0.0
        epoch_gradient_loss = 0.0
        num_batches = len(train_data_loader)

        for batch_idx, batch_data in enumerate(loop):
            # 清空梯度
            optimizer.zero_grad()

            # ===== 数据准备与模型前向传播 =====
            if args.self_sup:
                # 自监督模式：数据为 (ir_rotated, vis, rot_label)
                ir_rotated_batch, vis_batch, rot_label_batch = batch_data
                ir_rotated_batch = ir_rotated_batch.to(device)
                vis_batch = vis_batch.to(device)
                rot_label_batch = rot_label_batch.to(device)

                # 前向传播
                if args.use_spectral_attention:
                    fused_img, rot_logits, weight_map = Train_network(ir_rotated_batch, vis_batch, return_weights=True)
                else:
                    fused_img, rot_logits = Train_network(ir_rotated_batch, vis_batch)

                # ===== 损失计算 =====
                # 1. 融合损失 - 使用真实的配对数据
                # 注意：ir_rotated_batch是旋转后的红外图像（网络输入）
                pixel_loss_ir = mse_loss(fused_img, ir_rotated_batch)  # 使用旋转后的红外作为参考
                pixel_loss_vis = mse_loss(fused_img, vis_batch)  # 使用可见光作为参考

                ssim_loss_ir = 1 - ssim_loss(fused_img, ir_rotated_batch, normalize=True)
                ssim_loss_vis = 1 - ssim_loss(fused_img, vis_batch, normalize=True)

                # 总融合损失（平均）
                fusion_pixel_loss = (pixel_loss_ir + pixel_loss_vis) / 2
                fusion_ssim_loss = (ssim_loss_ir + ssim_loss_vis) / 2
                fusion_total_loss = fusion_pixel_loss + args.ssim_weight[1] * fusion_ssim_loss

                # 2. 自监督任务损失（旋转分类）
                self_sup_loss = F.cross_entropy(rot_logits, rot_label_batch)

                # 3. 光谱角损失（新增） - 增强光谱信息保留
                spectral_loss = 0.0
                if args.use_spectral_attention and args.spec_weight > 0:
                    # 注意：使用未旋转的可见光图像作为光谱参考
                    spectral_loss = spectral_angle_loss(fused_img, vis_batch)
                    fusion_total_loss = fusion_total_loss + args.spec_weight * spectral_loss

                # 4. 梯度损失（新增） - 保留纹理细节
                gradient_loss = 0.0
                if args.use_spectral_attention and args.grad_weight > 0:
                    gradient_loss = color_gradient_loss(fused_img, vis_batch)
                    fusion_total_loss = fusion_total_loss + args.grad_weight * gradient_loss

                # 5. 联合损失
                total_loss = fusion_total_loss + args.self_sup_weight * self_sup_loss

                # 记录损失用于统计
                epoch_total_loss += total_loss.item()
                epoch_fusion_loss += fusion_total_loss.item()
                epoch_self_sup_loss += self_sup_loss.item()
                epoch_spectral_loss += spectral_loss if spectral_loss > 0 else 0
                epoch_gradient_loss += gradient_loss if gradient_loss > 0 else 0

                # 进度条显示
                loss_info = {
                    'F_Loss': f'{fusion_total_loss.item():.4f}',
                    'S_Loss': f'{self_sup_loss.item():.4f}',
                    'Total': f'{total_loss.item():.4f}'
                }
                if args.use_spectral_attention and args.spec_weight > 0:
                    loss_info['Spec'] = f'{spectral_loss:.4f}'
                if args.use_spectral_attention and args.grad_weight > 0:
                    loss_info['Grad'] = f'{gradient_loss:.4f}'

                loop.set_postfix(loss_info)

            else:
                # 无监督模式：数据为 (ir, vis)
                ir_batch, vis_batch = batch_data
                ir_batch = ir_batch.to(device)
                vis_batch = vis_batch.to(device)

                # 前向传播
                fused_img = Train_network(ir_batch, vis_batch)

                # ===== 损失计算 =====
                # 融合损失（与两幅源图像比较）
                pixel_loss_ir = mse_loss(fused_img, ir_batch)
                pixel_loss_vis = mse_loss(fused_img, vis_batch)
                ssim_loss_ir = 1 - ssim_loss(fused_img, ir_batch, normalize=True)
                ssim_loss_vis = 1 - ssim_loss(fused_img, vis_batch, normalize=True)

                # 总融合损失（平均）
                fusion_pixel_loss = (pixel_loss_ir + pixel_loss_vis) / 2
                fusion_ssim_loss = (ssim_loss_ir + ssim_loss_vis) / 2
                total_loss = fusion_pixel_loss + args.ssim_weight[1] * fusion_ssim_loss

                # 记录损失用于统计
                epoch_total_loss += total_loss.item()

                # 进度条显示
                loop.set_postfix({
                    'P_Loss': f'{fusion_pixel_loss.item():.4f}',
                    'S_Loss': f'{fusion_ssim_loss.item():.4f}',
                    'Total': f'{total_loss.item():.4f}'
                })

            # ===== 反向传播与优化 =====
            total_loss.backward()
            # 梯度裁剪，防止梯度爆炸
            torch.nn.utils.clip_grad_norm_(Train_network.parameters(), max_norm=1.0)
            optimizer.step()
            if args.use_lr_scheduler:
                scheduler.step()

            global_step += 1

            # ===== TensorBoard记录 =====
            if global_step % args.tensorboard_step == 0:
                # 记录标量损失
                writer.add_scalar('Loss/Total', total_loss.item(), global_step)

                if args.self_sup:
                    writer.add_scalar('Loss/Fusion', fusion_total_loss.item(), global_step)
                    writer.add_scalar('Loss/SelfSup', self_sup_loss.item(), global_step)

                    # 记录自监督任务准确率
                    with torch.no_grad():
                        _, preds = torch.max(rot_logits, 1)
                        accuracy = (preds == rot_label_batch).float().mean()
                    writer.add_scalar('Accuracy/SelfSup', accuracy.item(), global_step)

                    # 记录光谱损失和梯度损失
                    if args.use_spectral_attention and args.spec_weight > 0:
                        writer.add_scalar('Loss/Spectral', spectral_loss, global_step)
                    if args.use_spectral_attention and args.grad_weight > 0:
                        writer.add_scalar('Loss/Gradient', gradient_loss, global_step)

                    # 可视化权重图（如果使用光谱感知融合）
                    if args.use_spectral_attention and weight_map is not None:
                        # 权重图可视化：显示红外和可见光的权重分布
                        weight_ir = weight_map[:, 0:1, :, :]  # 红外权重
                        weight_vis = weight_map[:, 1:2, :, :]  # 可见光权重
                        writer.add_images('Weights/Infrared', weight_ir, global_step, dataformats='NCHW')
                        writer.add_images('Weights/Visible', weight_vis, global_step, dataformats='NCHW')

                        # 计算权重统计信息
                        writer.add_scalar('Weights/IR_Mean', weight_ir.mean().item(), global_step)
                        writer.add_scalar('Weights/Vis_Mean', weight_vis.mean().item(), global_step)
                        writer.add_scalar('Weights/IR_Std', weight_ir.std().item(), global_step)
                        writer.add_scalar('Weights/Vis_Std', weight_vis.std().item(), global_step)
                else:
                    writer.add_scalar('Loss/Pixel', fusion_pixel_loss.item(), global_step)
                    writer.add_scalar('Loss/SSIM', fusion_ssim_loss.item(), global_step)

                # 记录学习率
                current_lr = scheduler.get_last_lr()[0] if args.use_lr_scheduler else args.learning_rate
                writer.add_scalar('LR', current_lr, global_step)

                # 记录测试图像的重建结果（每5个tensorboard_step记录一次）
                if global_step % (args.tensorboard_step * 5) == 0:
                    with torch.no_grad():
                        if args.self_sup:
                            # 对于自监督模型，测试时不旋转
                            # 注意：测试时使用原始红外图像（未旋转）
                            if args.use_spectral_attention:
                                test_fused, _, test_weight_map = Train_network(test_ir, test_vis, return_weights=True)
                            else:
                                test_fused, _ = Train_network(test_ir, test_vis)
                        else:
                            test_fused = Train_network(test_ir, test_vis)

                        # 创建图像网格
                        ir_grid = torchvision.utils.make_grid(test_ir[:4], normalize=True, nrow=2)
                        vis_grid = torchvision.utils.make_grid(test_vis[:4], normalize=True, nrow=2)
                        fused_grid = torchvision.utils.make_grid(test_fused[:4], normalize=True, nrow=2)

                        writer.add_image('Test/Infrared', ir_grid, global_step)
                        writer.add_image('Test/Visible', vis_grid, global_step)
                        writer.add_image('Test/Fused', fused_grid, global_step)

                        # 可视化权重图（如果使用光谱感知融合）
                        if args.self_sup and args.use_spectral_attention:
                            weight_ir_test = test_weight_map[:4, 0:1, :, :]
                            weight_vis_test = test_weight_map[:4, 1:2, :, :]
                            weight_ir_grid = torchvision.utils.make_grid(weight_ir_test, normalize=True, nrow=2)
                            weight_vis_grid = torchvision.utils.make_grid(weight_vis_test, normalize=True, nrow=2)
                            writer.add_image('Test/Weight_IR', weight_ir_grid, global_step)
                            writer.add_image('Test/Weight_Vis', weight_vis_grid, global_step)

        # 每个epoch结束后的统计
        avg_epoch_loss = epoch_total_loss / num_batches
        print(f"Epoch {epoch + 1} 完成, 平均损失: {avg_epoch_loss:.6f}")

        if args.self_sup:
            avg_fusion_loss = epoch_fusion_loss / num_batches
            avg_self_sup_loss = epoch_self_sup_loss / num_batches
            print(f"  融合损失: {avg_fusion_loss:.6f}, 自监督损失: {avg_self_sup_loss:.6f}")

            if args.use_spectral_attention and args.spec_weight > 0:
                avg_spectral_loss = epoch_spectral_loss / num_batches
                print(f"  光谱损失: {avg_spectral_loss:.6f}")

            if args.use_spectral_attention and args.grad_weight > 0:
                avg_gradient_loss = epoch_gradient_loss / num_batches
                print(f"  梯度损失: {avg_gradient_loss:.6f}")

        # 保存最佳模型
        if avg_epoch_loss < best_loss:
            best_loss = avg_epoch_loss
            best_epoch = epoch + 1

            # 保存最佳模型检查点
            best_checkpoint_path = os.path.join(args.save_model_dir, f"{logs_path}_best.pt")

            checkpoint = {
                'epoch': epoch + 1,
                'model_state_dict': Train_network.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': best_loss,
                'args': vars(args)
            }

            # 如果是自监督模型且使用了光谱感知融合，单独保存融合层
            if args.self_sup and args.use_spectral_attention:
                checkpoint['spectral_fusion_layer_state_dict'] = Train_network.spectral_fusion_layer.state_dict()

            torch.save(checkpoint, best_checkpoint_path)
            print(f"[Info] 保存最佳模型到: {best_checkpoint_path}, 损失: {best_loss:.6f}")

    # 保存最终模型
    print("\n训练完成，保存最终模型...")

    if args.self_sup:
        # 自监督模型保存在单独目录
        save_dir = args.save_self_sup_dir
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)
        model_suffix = f"self_sup_w{args.self_sup_weight}"
    else:
        save_dir = args.save_model_dir
        model_suffix = "unsupervised"

    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    save_filename = f"{logs_path}_{model_suffix}_final.pt"
    save_path = os.path.join(save_dir, save_filename)

    # 保存检查点
    checkpoint = {
        'encoder_state_dict': Train_network.encoder.state_dict(),
        'decoder_state_dict': Train_network.decoder.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'epoch': pre_epoch + args.epochs,
        'loss': avg_epoch_loss,
        'args': vars(args),
        'model_type': 'SelfSupervisedFusionModule' if args.self_sup else 'Train_Module_DualInput'
    }

    # 如果是自监督模型，还需要保存任务头
    if args.self_sup:
        checkpoint['self_sup_head_state_dict'] = Train_network.self_sup_head.state_dict()

    # 如果使用了光谱感知融合，保存融合层
    if args.self_sup and args.use_spectral_attention:
        checkpoint['spectral_fusion_layer_state_dict'] = Train_network.spectral_fusion_layer.state_dict()

    torch.save(checkpoint, save_path)
    print(f"最终模型已保存至: {save_path}")
    print(f"最佳模型在Epoch {best_epoch}, 损失: {best_loss:.6f}")

    # 保存训练配置信息
    config_info = {
        'dataset': 'MSRS',
        'train_ir_dir': MSRS_TRAIN_IR,
        'train_vis_dir': MSRS_TRAIN_VIS,
        'mode': 'RGB' if not args.gray else 'Gray',
        'self_supervised': args.self_sup,
        'self_sup_weight': args.self_sup_weight if args.self_sup else None,
        'use_spectral_attention': args.use_spectral_attention if args.self_sup else False,
        'spectral_weight': args.spec_weight if args.self_sup and args.use_spectral_attention else None,
        'gradient_weight': args.grad_weight if args.self_sup and args.use_spectral_attention else None,
        'total_epochs': pre_epoch + args.epochs,
        'best_epoch': best_epoch,
        'best_loss': best_loss,
        'timestamp': train_time
    }

    config_path = os.path.join(save_dir, f"{logs_path}_config.txt")
    with open(config_path, 'w') as f:
        for key, value in config_info.items():
            f.write(f"{key}: {value}\n")
    print(f"训练配置已保存至: {config_path}")

    writer.close()
    print("TensorBoard写入器已关闭")
    print("\n=== 训练完成 ===")
    print(f"数据集: MSRS")
    print(f"模式: {'RGB' if not args.gray else '灰度'}")
    print(f"光谱感知融合: {'是' if args.self_sup and args.use_spectral_attention else '否'}")
    print(f"总训练轮数: {pre_epoch + args.epochs}")
    print(f"最佳轮数: {best_epoch}, 最佳损失: {best_loss:.6f}")
    if args.self_sup:
        print(f"自监督权重: {args.self_sup_weight}")
    if args.self_sup and args.use_spectral_attention:
        print(f"光谱损失权重: {args.spec_weight}")
        print(f"梯度损失权重: {args.grad_weight}")


if __name__ == "__main__":
    main()