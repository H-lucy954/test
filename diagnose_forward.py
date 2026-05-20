"""
模型前向传播与损失函数诊断脚本
用途：检查数据加载、模型输出、损失分量、梯度是否正常
用法：python diagnose_forward.py [--csv_path PATH] [--checkpoint PATH]
"""

import torch
import torch.nn as nn
import numpy as np
import os
import argparse
from Model.Model import PINN
from dataloader.dataloader import MyData

device = 'cuda' if torch.cuda.is_available() else 'cpu'

def get_args():
    parser = argparse.ArgumentParser(description='Diagnose PINN forward pass')
    parser.add_argument('--csv_path', type=str, default=None,
                        help='Path to a single CSV file for diagnosis. If not given, will search in our_data/our_data')
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='Path to model.pth to load. If not given, use randomly initialized model')
    # The following args are needed to instantiate PINN (must match training config)
    parser.add_argument('--normalization_method', type=str, default='min-max')
    parser.add_argument('--F_layers_num', type=int, default=3)
    parser.add_argument('--F_hidden_dim', type=int, default=60)
    parser.add_argument('--alpha', type=float, default=0.5)
    parser.add_argument('--batch_size', type=int, default=256, help='batch size')
    parser.add_argument('--beta', type=float, default=80)
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--early_stop', type=int, default=20)
    parser.add_argument('--warmup_epochs', type=int, default=30)
    parser.add_argument('--warmup_lr', type=float, default=2e-3)
    parser.add_argument('--lr', type=float, default=1e-2)
    parser.add_argument('--final_lr', type=float, default=2e-4)
    parser.add_argument('--lr_F', type=float, default=5e-4)
    parser.add_argument('--log_dir', type=str, default='diagnose_log.txt')
    parser.add_argument('--save_folder', type=str, default='diagnose_results')
    args = parser.parse_args()
    # Ensure save_folder exists (dummy)
    os.makedirs(args.save_folder, exist_ok=True)
    return args

def load_single_batch(csv_path, args):
    """加载单个CSV文件，返回完整序列的特征和标签 (x, y)"""
    data = MyData(root=os.path.dirname(csv_path), args=args)
    loader_dict = data.read_all(specific_path_list=[csv_path])
    # 'test_3' 返回整个序列，不分训练/测试
    for batch in loader_dict['test_3']:
        x, _, y, _ = batch   # x: (n_cycles, n_features), y: (n_cycles, 1)
        return x, y
    return None, None

def main():
    args = get_args()
    print("="*60)
    print("模型前向传播诊断")
    print("="*60)

    # 1. 实例化模型
    print("\n[1] 实例化 PINN 模型...")
    pinn = PINN(args)
    if args.checkpoint and os.path.exists(args.checkpoint):
        print(f"    加载 checkpoint: {args.checkpoint}")
        ckpt = torch.load(args.checkpoint, map_location=device)
        pinn.solution_u.load_state_dict(ckpt['solution_u'])
        pinn.dynamical_F.load_state_dict(ckpt['dynamical_F'])
    else:
        print("    使用随机初始化的模型权重")
    pinn.eval()
    print("    模型结构：")
    print(pinn.solution_u)
    print(pinn.dynamical_F)

    # 2. 加载数据
    print("\n[2] 加载数据...")
    if args.csv_path is None:
        # 自动在 our_data/our_data 中找第一个 csv 文件
        data_dir = "our_data/our_data"
        if not os.path.exists(data_dir):
            raise FileNotFoundError(f"默认数据目录不存在: {data_dir}，请使用 --csv_path 指定文件")
        files = [f for f in os.listdir(data_dir) if f.endswith('.csv')]
        if not files:
            raise FileNotFoundError(f"目录 {data_dir} 中没有 CSV 文件")
        csv_path = os.path.join(data_dir, files[0])
        print(f"    自动选择数据文件: {csv_path}")
    else:
        csv_path = args.csv_path
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"指定的 CSV 文件不存在: {csv_path}")
    x_full, y_full = load_single_batch(csv_path, args)
    if x_full is None:
        raise RuntimeError("数据加载失败，请检查 CSV 文件格式")
    print(f"    数据形状: x={x_full.shape}, y={y_full.shape}")

    # 取前 10 个循环用于诊断
    n_samples = min(10, x_full.shape[0])
    x_test = x_full[:n_samples].to(device)
    y_test = y_full[:n_samples].to(device)
    print(f"    用于诊断的样本数: {n_samples}")

    # 3. 检查输入特征数值范围
    print("\n[3] 检查输入特征 (归一化后) 数值范围:")
    for i in range(x_test.shape[1]):
        col = x_test[:, i]
        print(f"    feat {i:2d}: min={col.min().item():8.4f}, max={col.max().item():8.4f}, mean={col.mean().item():8.4f}, std={col.std().item():8.4f}")
    # 检测异常值
    if torch.isnan(x_test).any() or torch.isinf(x_test).any():
        print("    ❌ 输入特征包含 NaN 或 Inf！")
    else:
        print("    ✅ 无 NaN/Inf")

    # 4. 单步预测 (predict)
    print("\n[4] 单步预测 (pinn.predict):")
    with torch.no_grad():
        u_pred = pinn.predict(x_test)
    print(f"    输出 u_pred 形状: {u_pred.shape}")
    print(f"    u_pred 范围: [{u_pred.min().item():.6f}, {u_pred.max().item():.6f}]")
    print(f"    u_pred 均值: {u_pred.mean().item():.6f}")
    print(f"    真实 y 范围: [{y_test.min().item():.6f}, {y_test.max().item():.6f}]")
    if torch.isnan(u_pred).any() or torch.isinf(u_pred).any():
        print("    ❌ 预测输出包含 NaN 或 Inf！")
    else:
        print("    ✅ 预测输出有效")

    # 5. 检查带物理的前向传播 (forward)
    print("\n[5] 带物理的前向传播 (pinn.forward):")
    x_sample = x_test[0:1].clone().detach().requires_grad_(True)
    u_sample, f_sample = pinn.forward(x_sample)
    print(f"    u_sample = {u_sample.item():.6f}")
    print(f"    f_sample = {f_sample.item():.6f}")
    if torch.isnan(u_sample) or torch.isnan(f_sample):
        print("    ❌ u 或 f 包含 NaN")
    else:
        print("    ✅ u 和 f 有效")

    # 6. 计算损失分量 (使用相邻两个样本)
    print("\n[6] 计算损失分量 (使用相邻两个样本):")
    if n_samples < 2:
        print("    ⚠️ 样本数不足 2，无法计算相邻样本损失，跳过")
    else:
        x1 = x_test[0:1]; x2 = x_test[1:2]
        y1 = y_test[0:1]; y2 = y_test[1:2]
        u1, f1 = pinn.forward(x1)
        u2, f2 = pinn.forward(x2)

        loss1 = 0.5 * nn.MSELoss()(u1, y1) + 0.5 * nn.MSELoss()(u2, y2)
        loss2 = 0.5 * nn.MSELoss()(f1, torch.zeros_like(f1)) + 0.5 * nn.MSELoss()(f2, torch.zeros_like(f2))
        # loss3_sum = torch.relu(y2 - y1).sum()          # 原始 sum 版本
        # loss3_mean = torch.relu(y2 - y1).mean()        # 建议的 mean 版本

        print(f"    loss1 (data)        = {loss1.item():.6f}")
        print(f"    loss2 (PDE)         = {loss2.item():.6f}")

        total_with_sum = loss1 + args.alpha * loss2 
        total_with_mean = loss1 + args.alpha * loss2 
        print(f"    总损失 (使用 sum)   = {total_with_sum.item():.6f}")
        print(f"    总损失 (使用 mean)  = {total_with_mean.item():.6f}")

    # 7. 检查梯度是否可流动
    print("\n[7] 梯度检查 (对一个小 batch 反向传播):")
    # 重新取一个 batch (至少2个样本) 用于梯度
    if n_samples < 2:
        print("    ⚠️ 样本数不足，跳过梯度检查")
    else:
        x1 = x_test[0:1]; x2 = x_test[1:2]
        y1 = y_test[0:1]; y2 = y_test[1:2]
        # 需要 requires_grad=True
        x1.requires_grad_(True)
        x2.requires_grad_(True)
        u1, f1 = pinn.forward(x1)
        u2, f2 = pinn.forward(x2)
        loss1 = 0.5 * nn.MSELoss()(u1, y1) + 0.5 * nn.MSELoss()(u2, y2)
        loss2 = 0.5 * nn.MSELoss()(f1, torch.zeros_like(f1)) + 0.5 * nn.MSELoss()(f2, torch.zeros_like(f2))
        # loss3 = torch.relu(y2 - y1).mean()   # 使用 mean 避免量级过大
        loss = loss1 + args.alpha * loss2
        pinn.zero_grad()
        loss.backward()
        # 检查 solution_u 第一层参数的梯度
        first_linear = None
        for name, param in pinn.solution_u.named_parameters():
            if 'encoder.net.0.weight' in name:  # 第一层线性层
                first_linear = param
                break
        if first_linear is not None and first_linear.grad is not None:
            grad_norm = first_linear.grad.norm().item()
            print(f"    solution_u 第一层权重梯度范数 = {grad_norm:.2e}")
            if grad_norm == 0:
                print("    ❌ 梯度为零，网络可能无法更新")
            elif np.isnan(grad_norm):
                print("    ❌ 梯度为 NaN")
            else:
                print("    ✅ 梯度正常")
        else:
            print("    ⚠️ 未找到第一层权重或梯度为 None")

    # 8. 维度一致性检查
    print("\n[8] 维度一致性检查:")
    model_input_dim = pinn.solution_u.encoder.input_dim
    data_input_dim = x_test.shape[1]
    print(f"    模型期望输入维度: {model_input_dim}")
    print(f"    数据实际输入维度: {data_input_dim}")
    if model_input_dim == data_input_dim:
        print("    ✅ 维度匹配")
    else:
        print("    ❌ 维度不匹配！请修改模型 input_dim 或数据加载逻辑。")

    # 9. 总结与建议
    print("\n" + "="*60)
    print("诊断总结与建议")
    print("="*60)
    # 基于已有信息给出简单建议
    if model_input_dim != data_input_dim:
        print("• 输入维度不匹配，请将 Solution_u 的 input_dim 改为 {} 或调整数据加载。".format(data_input_dim))
    if torch.isnan(u_pred).any() or torch.isnan(f_sample):
        print("• 模型输出包含 NaN，可能原因：学习率过大、权重初始化不当、输入数据包含异常值。")
    # if loss3_sum > 10 * loss1:
    #     print("• loss3 过大，建议：1) 将物理损失聚合方式从 sum 改为 mean；2) 降低 beta 值（例如 beta=1）；3) 检查数据中相邻样本的单调性是否成立。")
    # if 'loss3 (monotonic) mean' in locals() and loss3_mean > 0.01:
    #     print("• 即使使用 mean 聚合，loss3 仍较大，表明数据中存在较多单调递增的相邻样本。可以考虑放宽物理约束或清洗数据。")
    # print("\n诊断完成。")

if __name__ == "__main__":
    main()