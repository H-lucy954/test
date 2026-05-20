import pandas as pd
import os

input_folder = r"our_data\train"   # 存放特征CSV的文件夹
cols_to_scale = ['CC_Q', 'CV_Q']
cols = ['capacity']
for file in os.listdir(input_folder):
    if file.endswith('_features.csv'):
        path = os.path.join(input_folder, file)
        df = pd.read_csv(path)
        for col in cols_to_scale:
            if col in df.columns:
                df[col] = df[col] * 60.0
        df.to_csv(path, index=False)
        print(f"Scaled {file}")
        for col in cols:
            if col in df.columns:
                df[col] = df[col] / 1000.0
        df.to_csv(path, index=False)
        print(f"Scaled {file} for capacity")