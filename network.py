# -*- coding: utf-8 -*-
"""
Writer: WJQpe
Date: 2022 04 01 
Modified for Self-Supervised Joint Training (Path 2)
Enhanced for Spectral Information Preservation (修改于 2024)
"""
import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter


# 基本卷积模块
class ConvLayer(torch.nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, is_last=False):
        super(ConvLayer, self).__init__()
        padding = kernel_size // 2
        self.conv2d = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, padding_mode='reflect')
        self.relu = nn.ReLU(True)
        self.is_last = is_last

    def forward(self, x):
        out = self.conv2d(x)
        if self.is_last is False:
            out = self.relu(out)
        return out


# 密集卷积模块
class DenseConv2d(torch.nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride):
        super(DenseConv2d, self).__init__()
        self.dense_conv = ConvLayer(in_channels, out_channels, kernel_size, stride)

    def forward(self, x):
        out = self.dense_conv(x)
        out = torch.cat([x, out], 1)
        return out


# Dense Block unit
class DenseBlock(torch.nn.Module):
    def __init__(self, in_channels, kernel_size, stride):
        super(DenseBlock, self).__init__()
        out_channels_def = 16
        denseblock = []
        denseblock += [DenseConv2d(in_channels, out_channels_def, kernel_size, stride),
                       DenseConv2d(in_channels + out_channels_def, out_channels_def, kernel_size, stride),
                       DenseConv2d(in_channels + out_channels_def * 2, out_channels_def, kernel_size, stride)]
        self.denseblock = nn.Sequential(*denseblock)

    def forward(self, x):
        out = self.denseblock(x)
        return out


class Dense_Encoder(nn.Module):
    def __init__(self, input_nc=1, kernel_size=3, stride=1):
        super(Dense_Encoder, self).__init__()
        self.conv = ConvLayer(input_nc, 16, kernel_size, stride)
        self.DenseBlock = DenseBlock(16, kernel_size, stride)

    def forward(self, x):
        output = self.conv(x)
        return self.DenseBlock(output)


class CNN_Decoder(nn.Module):
    def __init__(self, output_nc=1, kernel_size=3, stride=1):
        super(CNN_Decoder, self).__init__()
        self.decoder = nn.Sequential(
            ConvLayer(64, 64, kernel_size, stride),
            ConvLayer(64, 32, kernel_size, stride),
            ConvLayer(32, 16, kernel_size, stride),
            ConvLayer(16, output_nc, kernel_size, stride, is_last=True)
        )

    def forward(self, encoder_output):
        return self.decoder(encoder_output)


class Train_Module(nn.Module):
    """
    原始无监督融合模块
    注意：根据你的训练代码，这个类可能需要接收两个输入（红外和可见光）
    但目前它的forward只接收一个输入，这可能有问题
    """

    def __init__(self, input_nc=1, output_nc=1, kernel_size=3, stride=1):
        super(Train_Module, self).__init__()
        self.encoder = Dense_Encoder(input_nc=input_nc, kernel_size=kernel_size, stride=stride)
        self.decoder = CNN_Decoder(output_nc=output_nc, kernel_size=kernel_size, stride=stride)

    def forward(self, x):
        """
        原始实现：只处理单张图像
        在训练中，你可能需要分别处理红外和可见光图像，然后将它们的特征融合
        """
        encoder_feature = self.encoder(x)
        out = self.decoder(encoder_feature)
        return out


class Train_Module_DualInput(nn.Module):
    """
    改进的无监督融合模块：支持双输入（红外和可见光）
    这个版本更符合实际的图像融合需求
    """

    def __init__(self, input_nc=1, output_nc=1, kernel_size=3, stride=1):
        super(Train_Module_DualInput, self).__init__()
        # 共享编码器
        self.encoder = Dense_Encoder(input_nc=input_nc, kernel_size=kernel_size, stride=stride)
        self.decoder = CNN_Decoder(output_nc=output_nc, kernel_size=kernel_size, stride=stride)

    def forward(self, x_ir, x_vis):
        """
        分别提取红外和可见光特征，然后相加融合
        """
        feat_ir = self.encoder(x_ir)
        feat_vis = self.encoder(x_vis)
        fused_feat = feat_ir + feat_vis  # 简单相加融合策略
        out = self.decoder(fused_feat)
        return out


class SpectralAwareFusionLayer(nn.Module):
    """
    光谱感知融合层 - 新增模块
    为红外和可见光特征学习自适应权重，增强光谱信息保留
    """

    def __init__(self, feature_channels=64):
        super(SpectralAwareFusionLayer, self).__init__()
        self.feature_channels = feature_channels

        # 注意力机制：生成红外和可见光特征的权重图
        self.attention = nn.Sequential(
            nn.Conv2d(feature_channels * 2, feature_channels, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(feature_channels, feature_channels // 2, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(feature_channels // 2, 2, kernel_size=3, stride=1, padding=1),
            nn.Softmax(dim=1)  # 两个通道的权重图，和为1
        )

    def forward(self, feat_ir, feat_vis):
        """
        输入:
            feat_ir: 红外特征 [B, C, H, W]
            feat_vis: 可见光特征 [B, C, H, W]
        输出:
            fused_feat: 融合后的特征 [B, C, H, W]
            weight_map: 权重图 [B, 2, H, W] (用于可视化)
        """
        # 拼接特征
        feat_cat = torch.cat([feat_ir, feat_vis], dim=1)

        # 生成权重图
        weight_map = self.attention(feat_cat)  # [B, 2, H, W]

        # 加权融合
        weight_ir = weight_map[:, 0:1, :, :]  # [B, 1, H, W]
        weight_vis = weight_map[:, 1:2, :, :]  # [B, 1, H, W]

        fused_feat = weight_ir * feat_ir + weight_vis * feat_vis

        return fused_feat, weight_map


class SelfSupervisedFusionModule(nn.Module):
    """
    自监督联合训练模块（路径2）
    同时执行图像融合和自监督任务（旋转预测）
    """

    def __init__(self, input_nc=1, output_nc=1, kernel_size=3, stride=1, feature_channels=64,
                 use_spectral_attention=True):
        """
        Args:
            input_nc: 输入通道数（灰度图为1，RGB图为3）
            output_nc: 输出通道数
            feature_channels: 编码器输出特征通道数（Dense_Encoder输出为64）
            use_spectral_attention: 是否使用光谱感知融合层
        """
        super(SelfSupervisedFusionModule, self).__init__()
        self.use_spectral_attention = use_spectral_attention

        # 共享编码器
        self.encoder = Dense_Encoder(input_nc=input_nc, kernel_size=kernel_size, stride=stride)
        self.decoder = CNN_Decoder(output_nc=output_nc, kernel_size=kernel_size, stride=stride)

        # 自监督任务头（旋转预测）
        self.self_sup_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),  # 全局平均池化 [B, 64, 1, 1]
            nn.Flatten(start_dim=1),  # 展平 [B, 64]
            nn.Linear(feature_channels, 256),  # 全连接层
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5),  # Dropout防止过拟合
            nn.Linear(256, 4)  # 输出4类旋转角度
        )

        # 光谱感知融合层（新增）
        if use_spectral_attention:
            self.spectral_fusion_layer = SpectralAwareFusionLayer(feature_channels=feature_channels)

    def forward(self, x_ir, x_vis, return_weights=False):
        """
        前向传播
        Args:
            x_ir: 红外图像 [B, C, H, W]
            x_vis: 可见光图像 [B, C, H, W]
            return_weights: 是否返回权重图（用于可视化）
        Returns:
            fused_img: 融合图像
            rot_logits: 旋转分类的预测分数（用于自监督任务）
            weight_map: 可选的权重图 [B, 2, H, W]
        """
        # 分别提取特征
        feat_ir = self.encoder(x_ir)
        feat_vis = self.encoder(x_vis)

        # 融合特征（使用光谱感知融合层或简单相加）
        if self.use_spectral_attention:
            fused_feat, weight_map = self.spectral_fusion_layer(feat_ir, feat_vis)
        else:
            # 原始简单相加融合策略
            fused_feat = feat_ir + feat_vis
            weight_map = None

        # 解码得到融合图像
        fused_img = self.decoder(fused_feat)

        # 自监督分支：使用红外图像的特征进行旋转预测
        rot_logits = self.self_sup_head(feat_ir)

        if return_weights:
            return fused_img, rot_logits, weight_map
        else:
            return fused_img, rot_logits


def initialize_weights(model):
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)


def plot_graph(input=3, output=3):
    Encoder = Dense_Encoder(input_nc=input)
    Decoder = CNN_Decoder(output_nc=output)
    train_net = Train_Module(input_nc=input, output_nc=output)
    image = torch.randn((7, input, 256, 256))
    encode_feature = Encoder(image).detach()

    writer_e = SummaryWriter('./logs/net3/encoder')
    writer_e.add_graph(Encoder, image)
    writer_e.close()

    writer_d = SummaryWriter('./logs/net3/decoder')
    writer_d.add_graph(Decoder, encode_feature)
    writer_d.close()

    writer_t = SummaryWriter('./logs/net3/Training')
    writer_t.add_graph(train_net, image)
    writer_t.close()
    print("finish plot")
    # tensorboard --logdir=./net/


if __name__ == "__main__":
    plot_graph()

    # 测试原始模型
    train_net = Train_Module(input_nc=3, output_nc=3)
    print(f"DenseFuse (original) has {sum(x.numel() for x in train_net.parameters())} parameters in total")

    # 测试双输入模型
    dual_input_net = Train_Module_DualInput(input_nc=1, output_nc=1)
    dummy_ir = torch.randn((2, 1, 256, 256))
    dummy_vis = torch.randn((2, 1, 256, 256))
    output = dual_input_net(dummy_ir, dummy_vis)
    print(f"DenseFuse (dual-input) has {sum(x.numel() for x in dual_input_net.parameters())} parameters in total")
    print(f"Dual-input model output shape: {output.shape}")

    # 测试自监督联合训练模型（带光谱感知融合层）
    self_sup_net = SelfSupervisedFusionModule(input_nc=1, output_nc=1, use_spectral_attention=True)
    fused_img, rot_logits, weight_map = self_sup_net(dummy_ir, dummy_vis, return_weights=True)
    print(
        f"Self-Supervised Fusion Model (with spectral attention) has {sum(x.numel() for x in self_sup_net.parameters())} parameters in total")
    print(f"Fused image shape: {fused_img.shape}")
    print(f"Rotation logits shape: {rot_logits.shape}")
    print(f"Weight map shape: {weight_map.shape if weight_map is not None else 'None'}")

    # 测试不带光谱感知的版本
    self_sup_net_simple = SelfSupervisedFusionModule(input_nc=1, output_nc=1, use_spectral_attention=False)
    fused_img_simple, rot_logits_simple = self_sup_net_simple(dummy_ir, dummy_vis)
    print(
        f"\nSelf-Supervised Fusion Model (simple fusion) has {sum(x.numel() for x in self_sup_net_simple.parameters())} parameters in total")
    print(f"Fused image shape: {fused_img_simple.shape}")