import torch
import numpy as np
import os
import argparse
import matplotlib.pyplot as plt
from Model.Model import PINN
from dataloader.dataloader import MyData   # 根据你的数据集类选择

# 设置设备
device = 'cuda' if torch.cuda.is_available() else 'cpu'

# 定义与训练时相同的参数解析函数
def get_args():
    parser = argparse.ArgumentParser('Hyper Parameters for prediction')
    parser.add_argument('--data', type=str, default='MyData', help='dataset name')
    parser.add_argument('--batch_size', type=int, default=512, help='batch size')
    parser.add_argument('--normalization_method', type=str, default='min-max', help='min-max,z-score')
    # 模型结构参数（必须与训练时一致）
    parser.add_argument('--F_layers_num', type=int, default=3, help='the layers num of F')
    parser.add_argument('--F_hidden_dim', type=int, default=60, help='the hidden dim of F')
    # 损失权重（预测时不用，但需要传入以初始化PINN）
    parser.add_argument('--alpha', type=float, default=0.5, help='loss weight')
    parser.add_argument('--beta', type=float, default=80, help='loss weight')
    # 学习率相关（预测时不用，但需要）
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--early_stop', type=int, default=20)
    parser.add_argument('--warmup_epochs', type=int, default=30)
    parser.add_argument('--warmup_lr', type=float, default=2e-3)
    parser.add_argument('--lr', type=float, default=1e-2)
    parser.add_argument('--final_lr', type=float, default=2e-4)
    parser.add_argument('--lr_F', type=float, default=5e-4)
    # 日志和保存
    parser.add_argument('--log_dir', type=str, default='predict_log.txt')
    parser.add_argument('--save_folder', type=str, default='results/our results/Experiment10')  # 训练模型保存的文件夹
    args = parser.parse_args()
    return args

def load_MyData(args, file_path=None):
    """加载单个电池数据，返回包含所有循环的dataloader字典"""
    data = MyData(root='our_data/our_data', args=args)  # 修改为你的数据根目录
    if file_path is None:
        # 加载所有电池（用于批量预测）
        dataloader = data.read_all()
    else:
        # 加载指定文件
        dataloader = data.read_all(specific_path_list=[file_path])
    return dataloader

def main():
    args = get_args()
    
    # 1. 加载模型
    pinn = PINN(args)
    model_path = os.path.join(args.save_folder, 'model.pth')
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"模型文件不存在: {model_path}")
    checkpoint = torch.load(model_path, map_location=device)
    pinn.solution_u.load_state_dict(checkpoint['solution_u'])
    pinn.dynamical_F.load_state_dict(checkpoint['dynamical_F'])
    pinn.eval()
    print(f"成功加载模型: {model_path}")
    
    # 2. 准备数据：可以选择单个电池路径列表，或者遍历所有电池
    data_root = 'our_data/our_data'
    all_files = [os.path.join(data_root, f) for f in os.listdir(data_root) if f.endswith('.csv')]
    
    # 3. 对每个电池进行预测和评估
    results = []
    for file_path in all_files:
        print(f"\n处理电池: {os.path.basename(file_path)}")
        # 加载该电池数据
        loader_dict = load_MyData(args, file_path)
        # 使用 test_3 获得整个电池的序列数据（不分训练/测试）
        test_loader = loader_dict['test_3']
        for batch in test_loader:
            x1, x2, y1, y2 = batch   # x1: (n_cycles, 17), y1: (n_cycles, 1)
            break
        
        # 获取初始状态
        x_init = x1[0:1].to(device)
        y_init = y1[0:1].to(device)
        total_cycles = x1.shape[0]
        
        # 多步预测（未来 total_cycles-1 步）
        # 确保 PINN 类中有 multi_step_forecast_simple 方法，否则请参考之前的代码添加
        pred_soh, t_seq = pinn.multi_step_forecast(x_init, y_init, total_cycles - 1)
        
        # 真实值转换为一维数组
        true_soh = y1.cpu().numpy().flatten()
        # 注意 pred_soh 可能比 true_soh 多一个初始点（已包含初始真实值），取相同长度
        pred_soh = pred_soh[:total_cycles]
        
        # 计算误差
        mae = np.mean(np.abs(pred_soh - true_soh))
        mape = np.mean(np.abs((pred_soh - true_soh) / (true_soh + 1e-8))) * 100
        print(f"  MAE: {mae:.6f}, MAPE: {mape:.2f}%")
        results.append((os.path.basename(file_path), mae, mape))
        
        # 绘图
        plt.figure(figsize=(10, 5))
        plt.plot(range(total_cycles), true_soh, 'b-', label='True SOH')
        plt.plot(range(total_cycles), pred_soh, 'r--', label='Predicted SOH')
        plt.xlabel('Cycle')
        plt.ylabel('SOH')
        plt.title(f'{os.path.basename(file_path)} - MAPE={mape:.2f}%')
        plt.legend()
        plt.grid(True)
        # 保存图片
        save_img_path = os.path.join(args.save_folder, f'pred_{os.path.basename(file_path).replace(".csv", ".png")}')
        plt.savefig(save_img_path)
        plt.close()
        print(f"  预测图已保存: {save_img_path}")
    
    # 打印汇总结果
    print("\n===== 汇总结果 =====")
    for name, mae, mape in results:
        print(f"{name:40s} MAE={mae:.6f}  MAPE={mape:.2f}%")

if __name__ == '__main__':
    main()