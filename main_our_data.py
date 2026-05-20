
from dataloader.dataloader import XJTUdata,MITdata,HUSTdata,TJUdata, MyData   # 引入自定义类
from Model.Model import PINN
import argparse
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '1'

def get_args():
    parser = argparse.ArgumentParser('Hyper Parameters for our dataset')
    parser.add_argument('--data', type=str, default='MyData', help='XJTU, HUST, MIT, TJU, MyData')
    parser.add_argument('--batch_size', type=int, default=256, help='batch size')
    parser.add_argument('--normalization_method', type=str, default='min-max', help='min-max,z-score')

    # scheduler related
    parser.add_argument('--epochs', type=int, default=200, help='epoch')
    parser.add_argument('--early_stop', type=int, default=20, help='early stop')
    parser.add_argument('--warmup_epochs', type=int, default=30, help='warmup epoch')
    parser.add_argument('--warmup_lr', type=float, default=1e-4, help='warmup lr')
    parser.add_argument('--lr', type=float, default=1e-3, help='learning rate')
    parser.add_argument('--final_lr', type=float, default=1e-5, help='final lr')
    parser.add_argument('--lr_F', type=float, default=5e-4, help='lr of F')

    # model related
    # parser.add_argument('--u_layers_num', type=int, default=3, help='the layers num of u')
    # parser.add_argument('--u_hidden_dim', type=int, default=60, help='the hidden dim of u')
    parser.add_argument('--F_layers_num', type=int, default=3, help='the layers num of F')
    parser.add_argument('--F_hidden_dim', type=int, default=60, help='the hidden dim of F')

    # loss related
    parser.add_argument('--alpha', type=float, default=2.0, help='loss = l_data + alpha * l_PDE + beta * l_physics')
    parser.add_argument('--beta', type=float, default=0, help='loss = l_data + alpha * l_PDE + beta * l_physics')

    parser.add_argument('--log_dir', type=str, default='logging.txt', help='log dir, if None, do not save')
    parser.add_argument('--save_folder', type=str, default='results/our new results', help='save folder')

    args = parser.parse_args()

    return args


def load_MyData(args, small_sample=None):
    # 如果需要像 HUST 那样划分特定测试文件，可以在这里实现类似逻辑
    # 简单做法：直接读取所有数据，让 load_all_battery 内部按 8:2 划分
    data = MyData(root=r'our_data\train', args=args)
    # 如果需要手动控制训练/测试文件列表，可以构造 specific_path_list
    # 否则直接调用 read_all()，内部会使用所有文件并按 8:2 划分
    dataloader = data.read_all()
    return dataloader   # dataloader 是一个字典，包含 'train','valid','test','train_2','valid_2','test_3'

def main():
    args = get_args()

    for e in range(10):
        setattr(args, 'save_folder', f'results/our new results_0520/Experiment{e+1}')
        if not os.path.exists(args.save_folder):
            os.makedirs(args.save_folder)
            
        if args.data == 'MyData':            # 新增
            dataloader = load_MyData(args)     # 实现简单加载函数
        else:
            raise ValueError(f"Unknown dataset: {args.data}")

        pinn = PINN(args)
        pinn.Train(trainloader=dataloader['train'], validloader=dataloader['valid'], testloader=dataloader['test'])

if __name__ == '__main__':
    pass
    main()
    # small_sample()