# -*- coding: utf-8 -*-
"""
Writer: WJQpe
Date: 2022 04 01 
Modified for RGB Model Training (Fixed Bool Argument)
Enhanced for Spectral-Aware Fusion (修改于 2024)
"""
import argparse


def str2bool(v):
    """
    将字符串转换为布尔值
    True: 'yes', 'true', 't', 'y', '1', 'yes' (不区分大小写)
    False: 'no', 'false', 'f', 'n', '0', 'no'
    """
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1', 'yes'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0', 'no'):
        return False
    else:
        raise argparse.ArgumentTypeError('布尔值需要是 true/false, yes/no, 1/0')


def set_args():
    parser = argparse.ArgumentParser(description='DenseFuse图像融合训练参数配置')

    # =======================================================================
    # 基础训练参数
    # =======================================================================
    parser.add_argument('--name', default="LJJ", help="实验名称/编码者姓名")
    parser.add_argument('--image_path', default=r'D:/MyDataset/train2014', type=str,
                        help='训练集图像路径。请确保图像为RGB格式以匹配RGB训练模式。')

    # ===== 关键修复：正确的布尔参数解析 =====
    parser.add_argument('--gray', type=str2bool, default=False, const=True, nargs='?',
                        help='图像模式。False/0/no: RGB模式 (3通道); True/1/yes: 灰度模式 (1通道)。'
                             '示例: --gray False 或 --gray 0 或 --gray no')

    parser.add_argument('--batch_size', default=32, type=int, help='训练批次大小')
    parser.add_argument('--image_num', default=10000, type=int,
                        help='用于训练的图像数量（对数量）')
    parser.add_argument('--num_workers', default=8, type=int,
                        help='数据加载器使用的工作进程数')
    parser.add_argument('--learning_rate', default=1e-4, type=float, help='初始学习率')
    parser.add_argument('--epochs', default=1, type=int, help='训练总轮数')

    parser.add_argument('--resume_path', default=None, type=str,
                        help='预训练模型权重路径。注意：灰度模型权重不能直接用于RGB模型。')
    parser.add_argument('--save_model_dir', default='./weight', type=str,
                        help='模型权重保存目录')

    # 损失函数权重
    parser.add_argument('--ssim_weight', default=[1, 10, 100, 1000, 10000], type=list,
                        help='SSIM损失权重列表。训练时通常使用第二个值(10)。')

    parser.add_argument('--tensorboard_step', default=50, type=int,
                        help='TensorBoard记录间隔（迭代次数）')
    parser.add_argument('--use_lr_scheduler', type=str2bool, default=False,
                        help='是否使用学习率调度器')

    # =======================================================================
    # 自监督联合训练参数（路径2 Self-Supervised Joint Training）
    # =======================================================================
    parser.add_argument('--self_sup', action='store_true', default=False,
                        help='启用自监督联合训练模式（路径2）。添加此参数则启用，否则为原始无监督训练。')

    parser.add_argument('--self_sup_task', type=str, default='rotation',
                        choices=['rotation'],
                        help='自监督任务类型。目前仅实现旋转预测。')

    parser.add_argument('--self_sup_weight', type=float, default=0.3,
                        help='自监督损失权重 (alpha)。平衡融合损失与自监督任务损失。建议值: 0.1~1.0')

    parser.add_argument('--self_sup_weight_list', nargs='+', type=float,
                        default=[0.1, 0.3, 0.5, 1.0],
                        help='自监督损失权重列表，用于消融实验。训练时将依次使用这些权重。')

    parser.add_argument('--rotation_degrees', type=int, default=4,
                        help='旋转预测任务的类别数（如4对应0°, 90°, 180°, 270°）。')

    parser.add_argument('--save_self_sup_dir', default='./weight/self_supervised',
                        type=str, help='自监督模型权重保存目录')

    # =======================================================================
    # 光谱感知融合参数（新增 - 用于增强多光谱信息保留）
    # =======================================================================
    parser.add_argument('--use_spectral_attention', type=str2bool, default=True,
                        help='是否使用光谱感知融合层。True/1/yes: 启用智能加权融合，可增强多光谱信息保留；'
                             'False/0/no: 使用原始简单相加融合策略。'
                             '示例: --use_spectral_attention True 或 --use_spectral_attention 1')

    parser.add_argument('--spec_weight', type=float, default=0.4,
                        help='光谱角损失权重。控制融合图像与可见光图像之间光谱相似性的重要性。'
                             '值越大，融合结果的光谱信息越接近可见光图像。建议值: 0.3~0.8。'
                             '注意：此参数仅在启用光谱感知融合时生效。')

    parser.add_argument('--grad_weight', type=float, default=0.1,
                        help='梯度损失权重。控制融合图像与可见光图像之间纹理细节的保留程度。'
                             '值越大，融合结果的纹理细节越丰富。建议值: 0.05~0.2。'
                             '注意：此参数仅在启用光谱感知融合时生效。')

    return parser.parse_args()