import pandas as pd
import os
import numpy as np

data_dir = "our_data/our_data"
violation_ratios = []
for file in os.listdir(data_dir):
    if not file.endswith('.csv'):
        continue
    df = pd.read_csv(os.path.join(data_dir, file))
    cap = df['capacity'].values
    diff = cap[1:] - cap[:-1]
    up_ratio = (diff > 0).mean()
    max_up = diff.max() if len(diff) > 0 else 0
    print(f"{file}: 上升比例={up_ratio:.2%}, 最大上升幅度={max_up:.4f}")
    violation_ratios.append(up_ratio)
print(f"平均上升比例: {np.mean(violation_ratios):.2%}")