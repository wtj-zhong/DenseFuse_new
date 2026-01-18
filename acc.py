# -*- coding: utf-8 -*-
import os
import re
import cv2
import numpy as np
import tifffile as tiff
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim


# -------------- 工具函数 --------------

def load_img(path):
    """读取图像并标准化为 (H, W, C)"""
    try:
        # 尝试用 tifffile 读取
        img = tiff.imread(path)
    except:
        # 失败则用 opencv 读取
        img = cv2.imread(path, cv2.IMREAD_UNCHANGED)

    if img is None: return None

    img = np.squeeze(img).astype(np.float32)

    # 维度对齐处理
    if img.ndim == 2:
        img = img[:, :, np.newaxis]
    elif img.ndim == 3:
        # 如果是 (C, H, W)，转置为 (H, W, C)
        if img.shape[0] < img.shape[1] and img.shape[0] < 20:
            img = img.transpose(1, 2, 0)
    return img


def calculate_ergas(gt, fused, resize_factor=4):
    """计算 ERGAS (相对无量纲全局误差) - 越小越好"""
    ch = gt.shape[2]
    err_sum = 0
    for i in range(ch):
        rmse = np.sqrt(np.mean((gt[:, :, i] - fused[:, :, i]) ** 2))
        mu_gt = np.mean(gt[:, :, i])
        err_sum += (rmse / (mu_gt + 1e-8)) ** 2
    return 100 * (1.0 / resize_factor) * np.sqrt(err_sum / ch)


def calculate_sam(gt, fused):
    """计算 SAM (光谱角映射) - 越小越好"""
    # 限制范围在 [-1, 1] 避免 acos 报错
    dot_product = np.sum(gt * fused, axis=2)
    norms = np.sqrt(np.sum(gt ** 2, axis=2)) * np.sqrt(np.sum(fused ** 2, axis=2))
    cos_theta = np.clip(dot_product / (norms + 1e-8), -1.0, 1.0)
    return np.mean(np.arccos(cos_theta))


# -------------- 核心匹配逻辑 --------------

fused_dir = './fusion_result/test_val/'
gt_dir = 'test_data/test_data/3/'

# 1. 获取所有融合文件并建立前缀索引
# 假设从 "M1-58_fused.png" 提取 "M1-58"
fused_files = [f for f in os.listdir(fused_dir) if f.endswith(('.png', '.tif'))]
gt_files = [f for f in os.listdir(gt_dir) if f.endswith(('.png', '.tif'))]

# 构建前缀到文件名的映射
# 例如: {"M1-58": "M1-58_ymul.tif"}
gt_map = {}
for f in gt_files:
    prefix = f.split('_')[0]  # 按照下划线分割获取 M1-58
    gt_map[prefix] = f

print(f"开始匹配评估...")
print(f"{'Base Name':<15} | {'PSNR(↑)':<7} | {'SSIM(↑)':<7} | {'SAM(↓)':<7} | {'ERGAS(↓)':<7}")
print("-" * 75)

results = []
matched_count = 0

for f_name in sorted(fused_files):
    prefix = f_name.split('_')[0]

    if prefix in gt_map:
        matched_count += 1
        f_img = load_img(os.path.join(fused_dir, f_name))
        g_img = load_img(os.path.join(gt_dir, gt_map[prefix]))

        # 1. 波段对齐 (处理 8通道 GT vs 3通道 Fused)
        if g_img.shape[2] >= 5 and f_img.shape[2] == 3:
            # 提取真彩色波段
            g_img = g_img[:, :, [4, 2, 1]]
        elif g_img.shape[2] != f_img.shape[2]:
            # 强制对齐波段数量
            ch = min(g_img.shape[2], f_img.shape[2])
            g_img = g_img[:, :, :ch]
            f_img = f_img[:, :, :ch]

        # 2. 尺寸强制对齐
        if f_img.shape[:2] != g_img.shape[:2]:
            f_img = cv2.resize(f_img, (g_img.shape[1], g_img.shape[0]), interpolation=cv2.INTER_CUBIC)
            if f_img.ndim == 2: f_img = f_img[:, :, np.newaxis]

        # 3. 归一化到 0-1 范围计算
        f_norm = (f_img - f_img.min()) / (f_img.max() - f_img.min() + 1e-8)
        g_norm = (g_img - g_img.min()) / (g_img.max() - g_img.min() + 1e-8)

        # 4. 计算指标
        p = psnr(g_norm, f_norm, data_range=1.0)
        s = ssim(g_norm, f_norm, data_range=1.0, channel_axis=2)
        sam = calculate_sam(g_norm, f_norm)
        ergas = calculate_ergas(g_norm, f_norm)

        print(f"{prefix:<15} | {p:.4f} | {s:.4f} | {sam:.4f} | {ergas:.4f}")
        results.append([p, s, sam, ergas])

if results:
    avg = np.mean(results, axis=0)
    print("-" * 75)
    print(f"{'AVERAGE (' + str(matched_count) + ')':<15} | {avg[0]:.4f} | {avg[1]:.4f} | {avg[2]:.4f} | {avg[3]:.4f}")
else:
    print("错误：未找到匹配的文件对，请检查文件名格式（是否都以 M1-58_ 这种形式开头）。")