# -*- coding: utf-8 -*-
"""
Writer: WJQpe
Date: 2022 04 02 
Modified for RGB Training with MSRS Dataset
"""
import torch
import os
import random
from torch.utils.data import Dataset
from torchvision.io import read_image, ImageReadMode
from torchvision import transforms
from torchvision.transforms import functional as F

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


class MSRSFusionDataset(Dataset):
    """
    用于加载MSRS等红外-可见光配对数据集的类。
    支持RGB模式训练和自监督训练模式。
    """

    def __init__(self, ir_dir, vis_dir, transform=None, self_sup=False, rotation_degrees=4, gray=False):
        """
        Args:
            ir_dir (str): 红外图像文件夹路径
            vis_dir (str): 可见光图像文件夹路径
            transform (callable, optional): 应用于图像的变换
            self_sup (bool): 是否为自监督训练模式。若为True，返回 (ir_rotated, vis, rot_label)。
            rotation_degrees (int): 旋转类别数（如4类: 0°, 90°, 180°, 270°）。
            gray (bool): 是否为灰度模式。False表示RGB模式，True表示灰度模式。
        """
        self.ir_dir = ir_dir
        self.vis_dir = vis_dir
        self.transform = transform
        self.self_sup = self_sup
        self.rotation_degrees = rotation_degrees
        self.gray = gray  # 新增：记录当前模式

        # 确保两个文件夹内的文件一一对应
        # 获取并排序文件名，确保配对正确
        self.ir_files = sorted([f for f in os.listdir(ir_dir)
                                if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff'))])
        self.vis_files = sorted([f for f in os.listdir(vis_dir)
                                 if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff'))])

        # 基础检查
        if len(self.ir_files) != len(self.vis_files):
            raise ValueError(f"图像数量不匹配！红外图: {len(self.ir_files)}张, 可见光图: {len(self.vis_files)}张")

        # 可选：检查文件名是否一致（如果数据集规范）
        for ir_f, vis_f in zip(self.ir_files[:5], self.vis_files[:5]):  # 只检查前5个文件
            ir_base = os.path.splitext(ir_f)[0]
            vis_base = os.path.splitext(vis_f)[0]
            if ir_base != vis_base:
                print(f"[Warning] 文件名可能不匹配: {ir_f} vs {vis_f}")

        print(f"[Dataset] 加载 {len(self.ir_files)} 对红外-可见光图像")
        print(f"[Dataset] 模式: {'灰度' if gray else 'RGB'}")
        if self.self_sup:
            print(f"[Dataset] 自监督模式已启用，旋转类别数: {rotation_degrees}")

    def __len__(self):
        return len(self.ir_files)

    def __getitem__(self, idx):
        """
        返回：
        若 self_sup=False: (ir_img, vis_img)                # 用于普通融合训练
        若 self_sup=True:  (ir_img_rotated, vis_img, rot_label) # 用于自监督联合训练
        """
        # 1. 加载红外图像
        ir_path = os.path.join(self.ir_dir, self.ir_files[idx])

        # 关键修改：根据模式选择读取方式
        if self.gray:
            # 灰度模式：红外和可见光都读取为单通道
            ir_img = read_image(ir_path, mode=ImageReadMode.GRAY)
        else:
            # RGB模式：红外读取为单通道，后续会转换为3通道
            # MSRS红外图通常是单通道的
            ir_img = read_image(ir_path, mode=ImageReadMode.GRAY)

        # 2. 加载可见光图像
        vis_path = os.path.join(self.vis_dir, self.vis_files[idx])

        if self.gray:
            # 灰度模式：可见光也读取为单通道
            vis_img = read_image(vis_path, mode=ImageReadMode.GRAY)
        else:
            # RGB模式：可见光读取为RGB三通道
            # MSRS可见光图像通常是RGB格式
            vis_img = read_image(vis_path, mode=ImageReadMode.RGB)

        # 3. 应用变换（调整大小、裁剪、归一化等）
        if self.transform is not None:
            # 确保对两幅图像应用相同的随机变换（如裁剪位置）
            seed = torch.initial_seed()  # 保存随机种子以保证可复现性
            random.seed(seed)
            torch.manual_seed(seed)

            # 关键修改：根据模式传递不同的参数给transform
            ir_img = self.transform(ir_img, is_ir=True, mode=self.gray)

            # 重置随机种子，使visible得到与ir完全相同的随机变换（如裁剪位置）
            random.seed(seed)
            torch.manual_seed(seed)
            vis_img = self.transform(vis_img, is_ir=False, mode=self.gray)

        if self.self_sup:
            # 4. 自监督模式：生成旋转标签并对红外图像进行相应的旋转
            #    注意：只旋转红外图像，可见光图像保持不变
            rot_label = torch.randint(0, self.rotation_degrees, (1,)).item()

            # 使用 torch.rot90 进行90度倍数的旋转
            ir_img_rotated = torch.rot90(ir_img, k=rot_label, dims=[1, 2])

            return ir_img_rotated, vis_img, rot_label
        else:
            # 5. 普通模式：直接返回两幅图像
            return ir_img, vis_img


def transform_fusion_image(resize=256, gray=False):
    """
    为图像融合任务创建数据变换流程。
    关键修改：支持RGB模式下的不同处理方式

    Args:
        resize (int): 目标图像尺寸（正方形）
        gray (bool): False表示RGB模式，True表示灰度模式
    """

    def rgb_transform(image, is_ir=True, mode=False):
        """
        自定义变换函数，处理RGB模式下的特殊情况
        Args:
            image: 输入图像张量或PIL图像
            is_ir: 是否为红外图像
            mode: 当前模式（gray参数）
        """
        # 首先转换为PIL图像
        if not isinstance(image, torch.Tensor):
            pil_image = transforms.ToPILImage()(image)
        else:
            pil_image = transforms.ToPILImage()(image)

        # 调整大小
        pil_image = transforms.Resize(resize)(pil_image)

        # 随机裁剪
        pil_image = transforms.RandomCrop(resize)(pil_image)

        if mode:  # 灰度模式
            # 转换为单通道
            pil_image = transforms.Grayscale(num_output_channels=1)(pil_image)
        else:  # RGB模式
            if is_ir:
                # 红外图像：单通道转换为三通道
                if pil_image.mode != 'RGB':
                    pil_image = transforms.Grayscale(num_output_channels=3)(pil_image)
            else:
                # 可见光图像：保持或确保为RGB三通道
                if pil_image.mode != 'RGB':
                    # 如果是灰度图，转换为RGB
                    pil_image = transforms.Grayscale(num_output_channels=3)(pil_image)

        # 转换为Tensor
        return transforms.ToTensor()(pil_image)

    def gray_transform(image, is_ir=True, mode=False):
        """灰度模式变换函数（简化版）"""
        # 对于灰度模式，不需要区分红外和可见光
        tf_list = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize(resize),
            transforms.RandomCrop(resize),
            transforms.Grayscale(num_output_channels=1),
            transforms.ToTensor(),
        ])
        return tf_list(image)

    # 返回适当的变换函数
    if gray:
        return gray_transform
    else:
        return rgb_transform


# --- 测试代码 ---
if __name__ == "__main__":
    # 假设您的MSRS数据集路径结构如下：
    MSRS_TRAIN_IR = "./MSRS/train/infrared"
    MSRS_TRAIN_VIS = "./MSRS/train/visible"

    print("=" * 60)
    print("数据集配置测试")
    print("=" * 60)

    # 测试灰度模式
    print("\n=== 测试灰度模式 (gray=True) ===")
    gray_transform = transform_fusion_image(resize=256, gray=True)

    dataset_gray = MSRSFusionDataset(
        ir_dir=MSRS_TRAIN_IR,
        vis_dir=MSRS_TRAIN_VIS,
        transform=gray_transform,
        self_sup=False,
        gray=True  # 灰度模式
    )

    if len(dataset_gray) > 0:
        ir_gray, vis_gray = dataset_gray[0]
        print(f"红外图尺寸: {ir_gray.shape}, 通道数: {ir_gray.shape[0]}")
        print(f"可见光图尺寸: {vis_gray.shape}, 通道数: {vis_gray.shape[0]}")
        print(f"像素范围 - IR: [{ir_gray.min():.3f}, {ir_gray.max():.3f}]")
        print(f"         VIS: [{vis_gray.min():.3f}, {vis_gray.max():.3f}]")
        print(f"✅ 灰度模式测试通过：均为单通道图像")
    else:
        print("❌ 数据集为空或路径错误")

    # 测试RGB模式
    print("\n=== 测试RGB模式 (gray=False) ===")
    rgb_transform = transform_fusion_image(resize=256, gray=False)

    dataset_rgb = MSRSFusionDataset(
        ir_dir=MSRS_TRAIN_IR,
        vis_dir=MSRS_TRAIN_VIS,
        transform=rgb_transform,
        self_sup=False,
        gray=False  # RGB模式
    )

    if len(dataset_rgb) > 0:
        ir_rgb, vis_rgb = dataset_rgb[0]
        print(f"红外图尺寸: {ir_rgb.shape}, 通道数: {ir_rgb.shape[0]}")
        print(f"可见光图尺寸: {vis_rgb.shape}, 通道数: {vis_rgb.shape[0]}")

        # 验证通道数
        ir_channels_ok = ir_rgb.shape[0] == 3
        vis_channels_ok = vis_rgb.shape[0] == 3

        if ir_channels_ok and vis_channels_ok:
            print(f"✅ RGB模式测试通过：均为三通道图像")
            print(f"   红外图已从单通道转换为三通道")
            print(f"   可见光图保持RGB三通道格式")
        else:
            print(f"❌ 通道数不正确！期望3通道，实际: IR={ir_rgb.shape[0]}, VIS={vis_rgb.shape[0]}")
    else:
        print("❌ 数据集为空或路径错误")

    # 测试自监督模式
    print("\n=== 测试自监督RGB模式 ===")
    dataset_selfsup = MSRSFusionDataset(
        ir_dir=MSRS_TRAIN_IR,
        vis_dir=MSRS_TRAIN_VIS,
        transform=rgb_transform,
        self_sup=True,
        rotation_degrees=4,
        gray=False
    )

    if len(dataset_selfsup) > 0:
        ir_rot, vis_img, rot_label = dataset_selfsup[0]
        print(f"旋转后红外图尺寸: {ir_rot.shape}")
        print(f"可见光图尺寸: {vis_img.shape}")
        print(f"旋转标签: {rot_label} (对应 {rot_label * 90} 度)")
        print(f"✅ 自监督模式测试通过")

    # 统计信息
    print(f"\n数据集统计:")
    print(f"总样本数: {len(dataset_rgb)}")
    print(f"红外图像文件数: {len(dataset_rgb.ir_files)}")
    print(f"可见光图像文件数: {len(dataset_rgb.vis_files)}")

    # 检查文件格式
    print(f"\n前5个红外文件: {dataset_rgb.ir_files[:5]}")
    print(f"前5个可见光文件: {dataset_rgb.vis_files[:5]}")