import matplotlib
matplotlib.use('Agg')   # 避免 Qt 依赖
import matplotlib.pyplot as plt
import torch
import numpy as np
import os
import argparse
from Model.Model import PINN
from dataloader.dataloader import MyData
from sklearn.metrics import r2_score
from sklearn.linear_model import LinearRegression
device = 'cuda' if torch.cuda.is_available() else 'cpu'

def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv_path', type=str, default=r'predict data\our_data_1\20250108-4-0-100_features.csv')
    parser.add_argument('--model_folder', type=str,default=r'results\our new results\Experiment10')
    parser.add_argument('--normalization_method', type=str, default='min-max')
    parser.add_argument('--F_layers_num', type=int, default=3)
    parser.add_argument('--F_hidden_dim', type=int, default=60)
    parser.add_argument('--alpha', type=float, default=2.0)
    parser.add_argument('--beta', type=float, default=0.0)
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--early_stop', type=int, default=20)
    parser.add_argument('--warmup_epochs', type=int, default=30)
    parser.add_argument('--warmup_lr', type=float, default=0.0001)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--final_lr', type=float, default=1e-5)
    parser.add_argument('--lr_F', type=float, default=0.0005)
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--log_dir', type=str, default='validate_log.txt')
    parser.add_argument('--save_folder', type=str, default='validation_results')
    args = parser.parse_args()
    os.makedirs(args.save_folder, exist_ok=True)
    return args

def load_new_data_with_norm(csv_path, args):
    data = MyData(root=os.path.dirname(csv_path), args=args)
    loader_dict = data.read_all(specific_path_list=[csv_path])
    for batch in loader_dict['test_3']:
        x, _, y, _ = batch
        return x, y
    return None, None

def get_norm_params_from_data(x_full, method='min-max'):
    n = x_full.shape[0]
    if method == 'min-max':
        return {'min': 0.0, 'max': n - 1}
    else:
        raise NotImplementedError("仅支持 min-max 归一化")

def recursive_forecast(pinn, init_x, init_prev_capacity, num_steps, cycle_idx_params, norm_method='min-max'):
    pinn.eval()
    current_x = torch.cat([init_x, torch.tensor([[init_prev_capacity]]).to(device)], dim=1)
    pred_soh = []
    ci_idx = -2
    for _ in range(num_steps):
        with torch.no_grad():
            next_y = pinn.predict(current_x)
        pred_soh.append(next_y.cpu().item())
        norm_val = current_x[0, ci_idx].item()
        min_c = cycle_idx_params['min']
        max_c = cycle_idx_params['max']
        orig = (norm_val + 1) / 2 * (max_c - min_c) + min_c
        orig += 1
        new_norm = 2 * (orig - min_c) / (max_c - min_c) - 1
        current_x[0, ci_idx] = new_norm
        current_x[0, -1] = next_y.item()
    return np.array(pred_soh)

def evaluate(pinn, x_full, y_full, cycle_idx_params, args):
    # 点预测
    with torch.no_grad():
        pred_point = pinn.predict(x_full.to(device)).cpu().numpy().flatten()
    true = y_full.cpu().numpy().flatten()
    mae_point = np.mean(np.abs(pred_point - true))
    mape_point = np.mean(np.abs((pred_point - true) / (true + 1e-8))) * 100
    r2_point = r2_score(true, pred_point)
    print(f"点预测: MAE={mae_point:.6f}, MAPE={mape_point:.2f}%, R²={r2_point:.4f}")

    # 递归预测
    init_x = x_full[0:1, :17].clone()
    init_prev = x_full[0, 17].item()
    num_steps = x_full.shape[0] - 1
    pred_rec = recursive_forecast(pinn, init_x.to(device), init_prev, num_steps, cycle_idx_params, args.normalization_method)
    true_rec = true[1:]
    if len(pred_rec) == len(true_rec):
        mae_rec = np.mean(np.abs(pred_rec - true_rec))
        mape_rec = np.mean(np.abs((pred_rec - true_rec) / (true_rec + 1e-8))) * 100
        r2_rec = r2_score(true_rec, pred_rec)
        print(f"递归预测 (未来{num_steps}步): MAE={mae_rec:.6f}, MAPE={mape_rec:.2f}%, R²={r2_rec:.4f}")

    # 绘图保存
    plt.figure(figsize=(12, 5))
    cycles = np.arange(1, len(true)+1)
    plt.plot(cycles, true, 'b-', label='True SOH')
    plt.plot(cycles, pred_point, 'r--', label='Pointwise Prediction')
    if len(pred_rec) == len(true_rec):
        plt.plot(cycles[1:], pred_rec, 'g-.', label='Recursive Prediction')
    plt.xlabel('Cycle Number')
    plt.ylabel('SOH (normalized)')
    plt.title(f'Validation on {os.path.basename(args.csv_path)}\nPointwise MAPE={mape_point:.2f}%')
    plt.legend()
    plt.grid(True)
    save_path = os.path.join(args.save_folder, 'validation_plot.png')
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"图像已保存: {save_path}")

def main():
    args = get_args()
    args.save_folder = args.model_folder   # 确保模型文件夹存在
    args.log_dir = 'validate_log.txt'

    # 加载模型
    pinn = PINN(args)
    model_path = os.path.join(args.model_folder, 'model.pth')
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"模型文件不存在: {model_path}")
    checkpoint = torch.load(model_path, map_location=device)
    pinn.solution_u.load_state_dict(checkpoint['solution_u'])
    pinn.dynamical_F.load_state_dict(checkpoint['dynamical_F'])
    pinn.eval()
    print(f"模型加载成功: {model_path}")

    # 加载数据
    x_full, y_full = load_new_data_with_norm(args.csv_path, args)
    if x_full is None:
        print("数据加载失败，请检查CSV文件格式")
        return
    print(f"数据形状: x={x_full.shape}, y={y_full.shape}")

    # 归一化参数
    cycle_idx_params = get_norm_params_from_data(x_full, method=args.normalization_method)
    print(f"Cycle index 归一化参数: {cycle_idx_params}")
    print(f"训练时标签范围: 假设为 [-1, 1]")
    print(f"验证数据 y_full: min={y_full.min().item():.3f}, max={y_full.max().item():.3f}, mean={y_full.mean().item():.3f}")
    with torch.no_grad():
        pred_point = pinn.predict(x_full.to(device)).cpu().numpy().flatten()
    print(f"预测值 pred_point: min={pred_point.min():.3f}, max={pred_point.max():.3f}")
    # 评估
    print(f"验证数据 y (归一化后) 范围: [{y_full.min():.3f}, {y_full.max():.3f}]")
    evaluate(pinn, x_full, y_full, cycle_idx_params, args)

if __name__ == '__main__':
    main()