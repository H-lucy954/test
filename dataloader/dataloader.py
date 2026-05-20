import pandas as pd
import numpy as np
import torch
from torch.utils.data import TensorDataset
from torch.utils.data import DataLoader
import os
import random
from sklearn.model_selection import train_test_split
from utils.util import write_to_txt

class DF():
    def __init__(self,args):
        self.normalization = True
        self.normalization_method = args.normalization_method # min-max, z-score
        self.args = args

    def _3_sigma(self, Ser1):
        '''
        :param Ser1:
        :return: index
        '''
        rule = (Ser1.mean() - 3 * Ser1.std() > Ser1) | (Ser1.mean() + 3 * Ser1.std() < Ser1)
        index = np.arange(Ser1.shape[0])[rule]
        return index

    def delete_3_sigma(self,df):
        '''
        :param df: DataFrame
        :return: DataFrame
        '''
        df = df.replace([np.inf, -np.inf], np.nan)
        df = df.dropna()
        df = df.reset_index(drop=True)
        out_index = []
        for col in df.columns:
            index = self._3_sigma(df[col])
            out_index.extend(index)
        out_index = list(set(out_index))
        df = df.drop(out_index, axis=0)
        df = df.reset_index(drop=True)
        return df

    def read_one_csv(self,file_name,nominal_capacity=None):
        '''
        read a csv file and return a DataFrame
        :param file_name: str
        :return: DataFrame
        '''
        df = pd.read_csv(file_name)
        df.insert(df.shape[1]-1,'cycle index',np.arange(df.shape[0]))

        df = self.delete_3_sigma(df)

        if nominal_capacity is not None:
            #print(f'nominal_capacity:{nominal_capacity}, capacity max:{df["capacity"].max()}',end=',')
            df['capacity'] = df['capacity']/nominal_capacity
            #print(f'SOH max:{df["capacity"].max()}')
            f_df = df.iloc[:,:-1]
            if self.normalization_method == 'min-max':
                f_df = 2*(f_df - f_df.min())/(f_df.max() - f_df.min()) - 1
            elif self.normalization_method == 'z-score':
                f_df = (f_df - f_df.mean())/f_df.std()

            df.iloc[:,:-1] = f_df

        return df

    def load_one_battery(self,path,nominal_capacity=None):
        '''
        Read a csv file and divide the data into x and y
        :param path:
        :param nominal_capacity:
        :return:
        '''
        df = self.read_one_csv(path,nominal_capacity)
        x = df.iloc[:,:-1].values
        y = df.iloc[:,-1].values
        x1 = x[:-1]
        x2 = x[1:]
        y1 = y[:-1]
        y2 = y[1:]
        return (x1,y1),(x2,y2)

    def load_all_battery(self,path_list,nominal_capacity):
        '''
        Read multiple csv files, divide the data into X and Y, and then package it into a dataloader
        :param path_list: list of file paths
        :param nominal_capacity: nominal capacity, used to calculate SOH
        :param batch_size: batch size
        :return: Dataloader
        '''
        X1, X2, Y1, Y2 = [], [], [], []
        if self.args.log_dir is not None and self.args.save_folder is not None:
            save_name = os.path.join(self.args.save_folder,self.args.log_dir)
            write_to_txt(save_name,'data path:')
            write_to_txt(save_name,str(path_list))
        for path in path_list:
            (x1, y1), (x2, y2) = self.load_one_battery(path, nominal_capacity)
            # print(path)
            # print(x1.shape, x2.shape, y1.shape, y2.shape)
            X1.append(x1)
            X2.append(x2)
            Y1.append(y1)
            Y2.append(y2)

        X1 = np.concatenate(X1, axis=0)
        X2 = np.concatenate(X2, axis=0)
        Y1 = np.concatenate(Y1, axis=0)
        Y2 = np.concatenate(Y2, axis=0)


        tensor_X1 = torch.from_numpy(X1).float()
        tensor_X2 = torch.from_numpy(X2).float()
        tensor_Y1 = torch.from_numpy(Y1).float().view(-1,1)
        tensor_Y2 = torch.from_numpy(Y2).float().view(-1,1)
        # print('X shape:',tensor_X1.shape)
        # print('Y shape:',tensor_Y1.shape)

        # 有时候需要指定训练集和测试集的电池ID，因此这个函数返回一个字典，里面包含多种情况，
        # 可根据需要选择
        # 1. 传入的path_list是【训练集】、【验证集】和【测试集】的电池ID，这时候按照前80%训练，后20%测试划分，再从训练集中随机划分出验证集，比例为8:2
        # 2. 传入的path_list是【训练集】和【测试集】的电池ID，这种情况只需要按照8:2随机化划分训练集和测试集即可
        # 3. 传入的path_list是【测试集】的电池ID，则不需要划分，直接封装成dataloader即可
        ## English version
        # Sometimes it is necessary to specify the battery ID of the training set and test set,
        # so this function returns a dictionary containing a variety of situations,
        # You can choose according to your needs
        # 1. The incoming path_list is the battery ID of [training set], [validation set] and [test set].
        #     At this time, it is divided into the first 80% for training and the last 20% for testing,
        #     and then the validation set is randomly divided from the training set. The ratio is 8:2
        # 2. The incoming path_list is the battery ID of [training set] and [testing set].
        #     In this case, you only need to randomly divide the training set and test set according to 8:2.
        # 3. The incoming path_list is the battery ID of the [test set], so there is no need to divide it and it can be directly encapsulated into a dataloader.

        # Condition 1
        # 1.1 划分训练集和测试集
        split = int(tensor_X1.shape[0] * 0.8)
        train_X1, test_X1 = tensor_X1[:split], tensor_X1[split:]
        train_X2, test_X2 = tensor_X2[:split], tensor_X2[split:]
        train_Y1, test_Y1 = tensor_Y1[:split], tensor_Y1[split:]
        train_Y2, test_Y2 = tensor_Y2[:split], tensor_Y2[split:]
        # 1.2 划分训练集和验证集
        train_X1, valid_X1, train_X2, valid_X2, train_Y1, valid_Y1, train_Y2, valid_Y2 = \
            train_test_split(train_X1, train_X2, train_Y1, train_Y2, test_size=0.2, random_state=420)

        train_loader = DataLoader(TensorDataset(train_X1, train_X2, train_Y1, train_Y2),
                                  batch_size=self.args.batch_size,
                                  shuffle=True)
        valid_loader = DataLoader(TensorDataset(valid_X1, valid_X2, valid_Y1, valid_Y2),
                                  batch_size=self.args.batch_size,
                                  shuffle=True)
        test_loader = DataLoader(TensorDataset(test_X1, test_X2, test_Y1, test_Y2),
                                 batch_size=self.args.batch_size,
                                 shuffle=False)

        # Condition 2
        train_X1, valid_X1, train_X2, valid_X2, train_Y1, valid_Y1, train_Y2, valid_Y2 = \
            train_test_split(tensor_X1, tensor_X2, tensor_Y1, tensor_Y2, test_size=0.2, random_state=420)
        train_loader_2 = DataLoader(TensorDataset(train_X1, train_X2, train_Y1, train_Y2),
                                  batch_size=self.args.batch_size,
                                  shuffle=True)
        valid_loader_2 = DataLoader(TensorDataset(valid_X1, valid_X2, valid_Y1, valid_Y2),
                                  batch_size=self.args.batch_size,
                                  shuffle=True)

        # Condition 3
        test_loader_3 = DataLoader(TensorDataset(tensor_X1, tensor_X2, tensor_Y1, tensor_Y2),
                                 batch_size=self.args.batch_size,
                                 shuffle=False)


        loader = {'train': train_loader, 'valid': valid_loader, 'test': test_loader,
                  'train_2': train_loader_2,'valid_2': valid_loader_2,
                  'test_3': test_loader_3}
        return loader




class XJTUdata(DF):
    def __init__(self, root, args):
        super(XJTUdata, self).__init__(args)
        self.root = root
        self.file_list = os.listdir(root)
        self.variables = pd.read_csv(os.path.join(root, self.file_list[0])).columns
        self.num = len(self.file_list)
        self.batch_names = ['2C','3C','R2.5','R3','RW','satellite']
        self.batch_size = args.batch_size

        if self.normalization:
            self.nominal_capacity = 2.0
        else:
            self.nominal_capacity = None
        #print('-'*20,'XJTU data','-'*20)

    def read_one_batch(self,batch='2C'):
        '''
        读取一个批次的csv文件,并把数据分成x1,y1,x2,y2四部分，并封装成dataloader
        English version: Read a batch of csv files, divide the data into four parts: x1, y1, x2, y2, and encapsulate it into a dataloader
        :param batch: int or str:batch
        :return: dict
        '''
        if isinstance(batch,int):
            batch = self.batch_names[batch]
        assert batch in self.batch_names, 'batch must be in {}'.format(self.batch_names)
        file_list = []
        for i in range(self.num):
            if batch in self.file_list[i]:
                path = os.path.join(self.root,self.file_list[i])
                file_list.append(path)
        return self.load_all_battery(path_list=file_list,nominal_capacity=self.nominal_capacity)

    def read_all(self,specific_path_list=None):
        '''
        读取所有csv文件，并把数据分成x1,y1,x2,y2四部分，并封装成dataloader
        English version: Read all csv files, divide the data into four parts: x1, y1, x2, y2, and encapsulate it into a dataloader
        :return: dict
        '''
        if specific_path_list is None:
            file_list = []
            for file in self.file_list:
                path = os.path.join(self.root, file)
                file_list.append(path)
            return self.load_all_battery(path_list=file_list,nominal_capacity=self.nominal_capacity)
        else:
            return self.load_all_battery(path_list=specific_path_list,nominal_capacity=self.nominal_capacity)


class HUSTdata(DF):
    def __init__(self,root='../data/HUST data',args=None):
        super(HUSTdata, self).__init__(args)
        self.root = root
        if self.normalization:
            self.nominal_capacity = 1.1
        else:
            self.nominal_capacity = None
        #print('-'*20,'HUST data','-'*20)

    def read_all(self,specific_path_list=None):
        '''
        读取所有csv文件:如果指定了specific_path_list,则读取指定的文件；否则读取所有文件；
        把数据分成x1,y1,x2,y2四部分，并封装成dataloader
        English version:
        Read all csv files.
        If specific_path_list is not None, read the specified file;
        otherwise read all files;
        :param self:
        :param specific_path:
        :return: dict
        '''
        if specific_path_list is None:
            file_list = []
            files = os.listdir(self.root)
            for file in files:
                path = os.path.join(self.root,file)
                file_list.append(path)
            return self.load_all_battery(path_list=file_list, nominal_capacity=self.nominal_capacity)
        else:
            return self.load_all_battery(path_list=specific_path_list, nominal_capacity=self.nominal_capacity)


class MITdata(DF):
    def __init__(self,root='../data/MIT data',args=None):
        super(MITdata, self).__init__(args)
        self.root = root
        self.batchs = ['2017-05-12','2017-06-30','2018-04-12']
        if self.normalization:
            self.nominal_capacity = 1.1
        else:
            self.nominal_capacity = None
        #print('-' * 20, 'MIT data', '-' * 20)

    def read_one_batch(self,batch):
        '''
        读取一个批次的csv文件
        English version: Read a batch of csv files
        :param batch: int,可选[1,2,3]
        :return: dict
        '''
        assert batch in [1,2,3], 'batch must be in {}'.format([1,2,3])
        root = os.path.join(self.root,self.batchs[batch-1])
        file_list = os.listdir(root)
        path_list = []
        for file in file_list:
            file_name = os.path.join(root,file)
            path_list.append(file_name)
        return self.load_all_battery(path_list=path_list, nominal_capacity=self.nominal_capacity)

    def read_all(self,specific_path_list=None):
        '''
        读取所有csv文件。如果指定了specific_path_list,则读取指定的文件；否则读取所有文件；封装成dataloader
        English version:
        Read all csv files.
        If specific_path_list is not None, read the specified file; otherwise read all files;
        :param self:
        :return: dict
        '''
        if specific_path_list is None:
            file_list = []
            for batch in self.batchs:
                root = os.path.join(self.root,batch)
                files = os.listdir(root)
                for file in files:
                    path = os.path.join(root,file)
                    file_list.append(path)
            return self.load_all_battery(path_list=file_list, nominal_capacity=self.nominal_capacity)
        else:
            return self.load_all_battery(path_list=specific_path_list, nominal_capacity=self.nominal_capacity)

class TJUdata(DF):
    def __init__(self,root='../data/TJU data',args=None):
        super(TJUdata, self).__init__(args)
        self.root = root
        self.batchs = ['Dataset_1_NCA_battery','Dataset_2_NCM_battery','Dataset_3_NCM_NCA_battery']
        if self.normalization:
            self.nominal_capacities = [3.5,3.5,2.5]
        else:
            self.nominal_capacities = [None,None,None]
        #print('-' * 20, 'TJU data', '-' * 20)

    def read_one_batch(self,batch):
        '''
        读取一个批次的csv文件
        English version: Read a batch of csv files
        :param batch: int,可选[1,2,3]; optional[1,2,3]
        :return: DataFrame
        '''
        assert batch in [1,2,3], 'batch must be in {}'.format([1,2,3])
        root = os.path.join(self.root,self.batchs[batch-1])
        file_list = os.listdir(root)
        df = pd.DataFrame()
        path_list = []
        for file in file_list:
            file_name = os.path.join(root,file)
            path_list.append(file_name)
        return self.load_all_battery(path_list=path_list, nominal_capacity=self.nominal_capacities[batch])

    def read_all(self,specific_path_list):
        '''
        读取所有csv文件,封装成dataloader
        English version: Read all csv files and encapsulate them into a dataloader
        :param self:
        :return: dict
        '''
        for i,batch in enumerate(self.batchs):
            if batch in specific_path_list[0]:
                normal_capacity = self.nominal_capacities[i]
                break
        return self.load_all_battery(path_list=specific_path_list, nominal_capacity=normal_capacity)

class MyData(DF):
    def __init__(self, root=r'our_data\our_data', args=None):
        super(MyData, self).__init__(args)
        self.root = root
        # 如果你的容量已经是 SOH（0~1），设为 None；否则填标称容量
        if self.normalization:
            self.nominal_capacity = 1.08  # 根据实际标称容量修改
        else:
            self.nominal_capacity = None

    def read_one_csv(self, file_name, nominal_capacity=1.08):
        """重写基类方法，适应自己的 CSV 列名和类型"""
        df = pd.read_csv(file_name)
        # === 1. 确保 'capacity' 列存在，处理可能的别名 ===
        # 查找可能的容量列名（你数据中是 'capacity'，但如果有其他变体可添加）
        possible_capacity_names = ['capacity', 'Capacity', 'SOH', 'soh']
        cap_col = None
        for name in possible_capacity_names:
            if name in df.columns:
                cap_col = name
                break
        if cap_col is None:
            raise KeyError(f"文件 {file_name} 中找不到容量列，实际列名：{df.columns.tolist()}")
        if cap_col != 'capacity':
            df.rename(columns={cap_col: 'capacity'}, inplace=True)

        # === 2. 添加 'cycle index' 列（基类需要） ===
        # 确保 'cycle index' 位于倒数第二列（容量列之前）
        if 'cycle index' not in df.columns:
            df.insert(df.shape[1]-1, 'cycle index', np.arange(df.shape[0]))
        else:
            # 如果已存在，将其移动到倒数第二列
            cols = df.columns.tolist()
            cols.remove('cycle index')
            cols.insert(-1, 'cycle index')
            df = df[cols]

        # === 3. 移除无穷值和缺失值 ===
        df = self.delete_3_sigma(df)

        # === 4. 容量归一化（如果提供标称容量） ===
        if nominal_capacity is not None:
            # 注意：除以标称容量前确保是数值类型
            df['capacity'] = pd.to_numeric(df['capacity'], errors='coerce')
            df['capacity'] = df['capacity'] / nominal_capacity

        df['prev_capacity'] = df['capacity'].shift(1)
        df = df.dropna().reset_index(drop=True)
        feature_cols = [col for col in df.columns if col not in ['capacity']]
        if 'cycle index' not in feature_cols:
            feature_cols.remove('cycle index')  
            feature_cols.append('cycle index')  
        # === 5. 特征归一化（不包含 capacity 和 cycle index？基类对除最后一列外的所有列归一化）===
        # 基类会把除最后一列（capacity）外的所有列都当作特征进行归一化。
        # 如果你希望 'cycle index' 也被归一化，保留；否则可以在下面排除它。
        # 这里完全模拟基类行为：对 iloc[:, :-1] 做归一化
        f_df = df[feature_cols].copy()
        if self.normalization_method == 'min-max':
            f_df = 2 * (f_df - f_df.min()) / (f_df.max() - f_df.min()) - 1
        elif self.normalization_method == 'z-score':
            f_df = (f_df - f_df.mean()) / f_df.std()
        df[feature_cols] = f_df.astype(float)  # 逐个列赋值，避免 FutureWarning（类型不兼容）
        return df

    def read_all(self, specific_path_list=None):
        """保持不变"""
        if specific_path_list is None:
            file_list = []
            for f in os.listdir(self.root):
                if f.endswith('.csv'):
                    file_list.append(os.path.join(self.root, f))
        else:
            file_list = specific_path_list
        return self.load_all_battery(path_list=file_list, nominal_capacity=self.nominal_capacity)
    def load_one_battery(self, path, nominal_capacity=1.08):
        df = self.read_one_csv(path, nominal_capacity)
        x = df.iloc[:, :-1].values  # 特征列（包括 cycle index 和 prev_capacity）
        y = df.iloc[:, -1].values   # capacity 列
        x1 = x[:-1]
        x2 = x[1:]
        y1 = y[:-1]
        y2 = y[1:]
        return (x1, y1), (x2, y2)
    
# 在 MyData 类外部添加以下函数（注意缩进，与 class MyData 同级）
def load_single_battery_with_norm_params(csv_path, args):
    """
    加载单个CSV文件，返回归一化后的特征、标签，以及 cycle index 列的归一化参数。
    """
    import pandas as pd
    import numpy as np
    import os
    from dataloader.dataloader import MyData  # 避免循环导入，实际已在此文件内可省略

    # 1. 读取原始 CSV
    df_raw = pd.read_csv(csv_path)
    # 添加 cycle index（0-based）
    df_raw.insert(df_raw.shape[1]-1, 'cycle index', np.arange(df_raw.shape[0]))
    
    # 2. 确保容量列名为 'capacity'
    if 'capacity' not in df_raw.columns:
        possible = ['Capacity', 'SOH', 'soh']
        for p in possible:
            if p in df_raw.columns:
                df_raw.rename(columns={p: 'capacity'}, inplace=True)
                break
    # 3. 临时创建一个 MyData 实例以使用其删除异常值和归一化方法，但不用其 read_one_csv（因为我们需要记录参数）
    temp_data = MyData(root=os.path.dirname(csv_path), args=args)
    df = df_raw.copy()
    df = temp_data.delete_3_sigma(df)   # 删除异常值
    
    # 容量归一化（如果指定了标称容量）
    if temp_data.nominal_capacity is not None:
        df['capacity'] = df['capacity'].ewm(span=3, adjust=False).mean()  # 可选：先做平滑，减少噪声对归一化参数的影响
        df['capacity'] = df['capacity'] / temp_data.nominal_capacity
    
    # 添加 prev_capacity 列并删除第一行
    df['prev_capacity'] = df['capacity'].shift(1)
    df = df.dropna().reset_index(drop=True)
    
    # 特征列：除去 "capacity" 外的所有列（包括 cycle index, prev_capacity 和原始16个特征）
    feature_cols = [c for c in df.columns if c != 'capacity']
    
    # 归一化所有特征，同时记录 cycle index 列的归一化参数
    norm_method = args.normalization_method
    norm_params = {}
    for col in feature_cols:
        if norm_method == 'min-max':
            min_val = df[col].min()
            max_val = df[col].max()
            norm_params[col] = {'min': min_val, 'max': max_val}
            df[col] = 2 * (df[col] - min_val) / (max_val - min_val) - 1
        elif norm_method == 'z-score':
            mean_val = df[col].mean()
            std_val = df[col].std()
            norm_params[col] = {'mean': mean_val, 'std': std_val}
            df[col] = (df[col] - mean_val) / std_val
    
    # 提取 cycle index 参数
    cycle_idx_params = norm_params['cycle index']
    
    # 构造 x (形状 [n, 18]) 和 y
    x = df[feature_cols].values
    y = df['capacity'].values
    x_tensor = torch.from_numpy(x).float()
    y_tensor = torch.from_numpy(y).float().view(-1, 1)
    return x_tensor, y_tensor, cycle_idx_params, norm_method    
if __name__ == '__main__':
    import argparse
    def get_args():
        parser = argparse.ArgumentParser()
        parser.add_argument('--data',type=str,default='MIT',help='XJTU, HUST, MIT, TJU')
        parser.add_argument('--batch',type=int,default=1,help='1,2,3')
        parser.add_argument('--batch_size',type=int,default=256,help='batch size')
        parser.add_argument('--normalization_method',type=str,default='z-score',help='min-max,z-score')
        parser.add_argument('--log_dir',type=str,default='test.txt',help='log dir')
        return parser.parse_args()

    args = get_args()

    # xjtu = XJTUdata(root='../data/XJTU data',args=args)
    # path = '../data/XJTU data/2C_battery-1.csv'
    # xjtu.read_one_batch('2C')
    # xjtu.read_all()
    #
    # hust = HUSTdata(args=args)
    # hust.read_all()
    #
    mit = MITdata(args=args)
    mit.read_one_batch(batch=1)
    loader = mit.read_all()

    # tju = HUSTdata(args=args)
    # loader = tju.read_all()
    train_loader = loader['train']
    test_loader = loader['test']
    valid_loader = loader['valid']
    all_loader = loader['test_3']
    print('train_loader:',len(train_loader),'test_loader:',len(test_loader),'valid_loader:',len(valid_loader),'all_loader:',len(all_loader))

    for iter,(x1,x2,y1,y2) in enumerate(train_loader):
        print('x1 shape:',x1.shape)
        print('x2 shape:',x2.shape)
        print('y1 shape:',y1.shape)
        print('y2 shape:',y2.shape)
        print('y1 max:',y1.max())
        break







