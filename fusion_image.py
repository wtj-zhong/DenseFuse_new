# -*- coding: utf-8 -*-
import os
import re
import torch
import torch.nn.functional as F
import numpy as np
import time
import tifffile as tiff
import cv2
from network import Dense_Encoder, CNN_Decoder

# 设置环境
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

# -------------- 配置区域 --------------
gray = False  # 全色锐化建议设为 False
# 注意：确保这两个路径下只有对应的图像文件
IR_image_path = 'test_data/test_data/2/'  # 高分辨率全色图 (PAN) 文件夹
VIS_image_path = 'test_data/test_data/1/'  # 低分辨率多光谱图 (MS) 文件夹
result_path = './fusion_result/test_val/'
weight_path = './weight/self_supervised/1226_13-31_MSRS_RGB_SelfSup_Spec0.6_w0.12_epoch200_self_sup_w0.12_final.pt'

if not os.path.exists(result_path):
    os.makedirs(result_path)


# -------------- 工具函数 --------------

def smart_read(path):
    """自适应读取：支持 TIF 和 PNG，处理 b'\x89PNG' 报错并标准化维度"""
    img = None
    try:
        # 预读文件头判断格式
        with open(path, 'rb') as f:
            header = f.read(4)

        if header.startswith(b'\x89PNG'):
            # 如果是 PNG 格式
            img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
            if img is not None and img.ndim == 3:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        else:
            # 尝试作为 TIFF 读取
            img = tiff.imread(path)
    except Exception as e:
        # 最后的兜底方案
        img = cv2.imread(path, cv2.IMREAD_UNCHANGED)

    if img is None:
        return None

    # 维度标准化处理
    img = np.squeeze(img)
    if img.ndim == 3:
        # 如果是 (C, H, W) 格式 (如卫星 8 通道 TIF)，转置为 (H, W, C)
        if img.shape[0] < img.shape[1] and img.shape[0] < 15:
            img = img.transpose(1, 2, 0)
    elif img.ndim == 2:
        # 单通道补齐维度
        img = img[:, :, np.newaxis]
    return img


def stretch_8bit(img, percentile=2):
    """2% 线性拉伸：解决遥感图过暗或过亮的问题，输出 8bit 可视化图像"""
    res = np.zeros_like(img, dtype=np.float32)
    for i in range(img.shape[2]):
        band = img[:, :, i].astype(np.float32)
        valid = band[band > 0]  # 排除背景 0 值
        if valid.size > 0:
            low, high = np.percentile(valid, (percentile, 100 - percentile))
            if high > low:
                band = (band - low) / (high - low + 1e-8)
            else:
                band = band / (band.max() + 1e-8)
        res[:, :, i] = np.clip(band, 0, 1)
    return (res * 255).astype(np.uint8)


def extract_number(filename):
    """文件名排序辅助函数"""
    match = re.search(r'(\d+)', filename)
    return int(match.group()) if match else 0


def get_valid_files(path):
    """过滤文件夹中的隐藏文件和非图片文件"""
    valid_exts = ('.tif', '.tiff', '.png', '.jpg', '.jpeg')
    files = [f for f in os.listdir(path) if f.lower().endswith(valid_exts) and not f.startswith('.')]
    return sorted(files, key=extract_number)


# -------------- 推理准备 --------------

print('获取测试设备...')
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"当前设备：{torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")

# 网络输入/输出通道设定 (DenseFuse 即使在 RGB 模式下也要确保通道匹配)
Encoder = Dense_Encoder(input_nc=3).to(device)
Decoder = CNN_Decoder(output_nc=3).to(device)

print('载入权重文件...')
checkpoint = torch.load(weight_path, map_location=device)
Encoder.load_state_dict(checkpoint['encoder_state_dict'])
Decoder.load_state_dict(checkpoint['decoder_state_dict'])
Encoder.eval()
Decoder.eval()

# 获取对齐的文件列表
IR_list = get_valid_files(IR_image_path)
VIS_list = get_valid_files(VIS_image_path)

if len(IR_list) == 0 or len(VIS_list) == 0:
    print("错误：未在指定文件夹找到有效图片文件，请检查路径。")
    exit()

print(f"开始执行全色锐化（保色模式），共 {len(IR_list)} 对图像...")

# -------------- 核心融合循环 --------------

for i, (ir_name, vis_name) in enumerate(zip(IR_list, VIS_list)):
    with torch.no_grad():
        try:
            start_time = time.time()

            # 1. 鲁棒读取数据
            pan_raw = smart_read(os.path.join(IR_image_path, ir_name))
            ms_raw = smart_read(os.path.join(VIS_image_path, vis_name))

            if pan_raw is None or ms_raw is None:
                print(f"警告：跳过 {ir_name}，文件损坏或无法读取。")
                continue

            # 2. 提取多光谱的颜色波段 (MS)
            # 遥感影像常见真彩色波段组合：Red=4, Green=2, Blue=1 (Python 索引为 4, 2, 1)
            if ms_raw.shape[2] >= 5:
                ms_rgb = ms_raw[:, :, [4, 2, 1]].astype(np.float32)
            elif ms_raw.shape[2] >= 3:
                ms_rgb = ms_raw[:, :, :3].astype(np.float32)
            else:
                # 若 MS 是灰度图，则三通道复制
                ms_rgb = np.concatenate([ms_raw] * 3, axis=2).astype(np.float32)

            # 3. 尺寸适配 (将 MS 放大到 PAN 的高清分辨率)
            h_p, w_p = pan_raw.shape[0], pan_raw.shape[1]
            ms_up = cv2.resize(ms_rgb, (w_p, h_p), interpolation=cv2.INTER_CUBIC)

            # 4. IHS 色彩保护逻辑：提取亮度分量 I
            I_ms = np.mean(ms_up, axis=2)


            # 5. 准备模型输入 Tensor (归一化到 0-1)
            def to_tensor(img):
                img_min, img_max = img.min(), img.max()
                norm = (img - img_min) / (img_max - img_min + 1e-8)
                # repeat(1,3,1,1) 是为了适配预训练权重的 3 通道要求
                return torch.from_numpy(norm).float().unsqueeze(0).unsqueeze(0).repeat(1, 3, 1, 1).to(device)


            pan_input = pan_raw[:, :, 0] if pan_raw.ndim == 3 else pan_raw
            pan_t = to_tensor(pan_input)
            i_ms_t = to_tensor(I_ms)

            # 6. DenseFuse 特征提取与融合
            en_pan = Encoder(pan_t)
            en_ims = Encoder(i_ms_t)

            # 融合系数：0.65 侧重全色图的结构细节
            f_feat = en_pan * 0.65 + en_ims * 0.35
            f_res = Decoder(f_feat)

            # 得到高清亮度图 Y_fused
            y_fused = torch.mean(f_res, dim=1).squeeze().cpu().numpy()

            # 7. 细节注入 (保色核心公式)
            # 将 y_fused 调整到原 MS 的亮度量级
            y_fused = (y_fused - y_fused.mean()) / (y_fused.std() + 1e-8) * I_ms.std() + I_ms.mean()

            # 注入比例：高清亮度 / 低清亮度
            ratio = y_fused / (I_ms + 1e-8)

            # 逐通道应用比例，确保颜色比例 (R:G:B) 不变
            fused_rgb = np.zeros_like(ms_up)
            for b in range(3):
                fused_rgb[:, :, b] = ms_up[:, :, b] * ratio

            # 8. 像素截断与 2% 线性拉伸
            fused_rgb = np.clip(fused_rgb, ms_up.min(), ms_up.max())
            final_img = stretch_8bit(fused_rgb)

            # 9. 保存最终结果 (OpenCV 使用 BGR 顺序)
            save_name = f"fused_{i + 1}.png"
            cv2.imwrite(os.path.join(result_path, save_name), cv2.cvtColor(final_img, cv2.COLOR_RGB2BGR))

            print(f"[{i + 1}/{len(IR_list)}] 成功: {save_name} | 耗时: {time.time() - start_time:.3f}s")

        except Exception as e:
            print(f"处理第 {i + 1} 对图像 ({ir_name}) 时发生错误: {e}")

print(f"\n融合任务全部完成！\n结果请查看文件夹: {result_path}")