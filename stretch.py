import numpy as np
import tifffile as tiff
import cv2
import os


def final_fix_stretch(img):
    # 强制转为 float32
    img = img.astype(np.float32)

    # 针对每一层手动做 2% 拉伸，并检查是否有数值溢出
    res = np.zeros_like(img)
    for i in range(img.shape[2]):
        band = img[:, :, i]
        # 排除 0 (背景) 后的分位数
        valid_pixels = band[band > 0]
        if valid_pixels.size == 0: continue

        low = np.percentile(valid_pixels, 2)
        high = np.percentile(valid_pixels, 98)

        band = (band - low) / (high - low + 1e-8)
        res[:, :, i] = np.clip(band, 0, 1)

    return (res * 255).astype(np.uint8)


def debug_process(file_path, output_dir):
    # 1. 纯净读取
    data = tiff.imread(file_path)
    if data.ndim == 3 and data.shape[0] < data.shape[1]:
        data = data.transpose(1, 2, 0)

    # 2. 这里的索引非常关键！
    # 如果是 8 通道，请尝试这个组合（这是 WorldView 典型的真彩色顺序）
    # 如果还是紫，请告诉我这 8 个通道分别是从什么传感器来的
    if data.shape[2] == 8:
        # Band 5 (Red), Band 3 (Green), Band 2 (Blue)
        img_rgb = data[:, :, [4, 2, 1]]
    else:
        # 如果融合后只剩下 3 通道，且是紫色的
        # 尝试这个最激进的办法：分别保存三个通道看看哪个通道最亮
        img_rgb = data[:, :, :3]

    # 3. 这里的关键：手动调整蓝色通道强度 (紫色通常是蓝色太强)
    # 我们把蓝色通道强行削弱 20%，红色增强 10%
    if img_rgb.shape[2] == 3:
        img_rgb[:, :, 0] *= 1.1  # 增强红
        img_rgb[:, :, 2] *= 0.8  # 削弱蓝

    # 4. 拉伸
    final_img = final_fix_stretch(img_rgb)

    # 5. 保存 (不使用任何 cvtColor，手动构造 BGR)
    # final_img 现在是 [R, G, B]
    # 我们手动构建 BGR 数组给 OpenCV
    bgr = np.stack([final_img[:, :, 2], final_img[:, :, 1], final_img[:, :, 0]], axis=2)

    save_path = os.path.join(output_dir, "DEBUG_" + os.path.basename(file_path) + ".png")
    cv2.imwrite(save_path, bgr)
    print(f"Debug image saved: {save_path}")


# --- 运行 ---
input_path = 'fusion_result/test2'
output_path = 'fusion_result/test3'
if not os.path.exists(output_path): os.makedirs(output_path)

for f in os.listdir(input_path):
    if f.endswith(('.tif', '.tiff', '.png')):
        debug_process(os.path.join(input_path, f), output_path)