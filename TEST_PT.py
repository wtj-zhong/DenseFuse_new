import torch

# 用您的权重文件路径替换这里
weight_path = './weight/1226_09-48_MSRS_Gray_Unsup_epoch100_unsupervised_final.pt'
checkpoint = torch.load(weight_path, map_location='cpu') # 用CPU加载避免显存问题

print("=" * 50)
print(f"文件: {weight_path}")
print("检查点中包含的所有键:")
print("=" * 50)
for key in checkpoint.keys():
    print(f"- '{key}'")
    if hasattr(checkpoint[key], 'shape'):
        print(f"  形状: {checkpoint[key].shape}")
    elif isinstance(checkpoint[key], dict):
        print(f"  类型: 字典，包含 {len(checkpoint[key])} 个子键")
    elif isinstance(checkpoint[key], list):
        print(f"  类型: 列表，长度 {len(checkpoint[key])}")
    else:
        print(f"  类型: {type(checkpoint[key])}, 值: {checkpoint[key]}")
print("=" * 50)