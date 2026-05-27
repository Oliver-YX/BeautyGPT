import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error
from scipy.stats import pearsonr

# ====== 文件路径 ======
file_path = "./prediction/predict_score_compare.xlsx"
output_path = "./prediction/prediction_acc_results.txt"

# ====== 读取数据 ======
df = pd.read_excel(file_path)

# 第二列为真实值（列名为 GT）
gt = df.iloc[:, 1]

# 从第三列开始为预测列
methods = df.columns[2:]

# ====== 结果计算与保存 ======
results = []
header = f"{'Method':<20}{'PC':>10}{'MAE':>10}{'RMSE':>10}"
results.append(header)
results.append("-" * 50)

for method in methods:
    pred = df[method]

    # ---- 去除 NaN 行 ----
    valid_mask = (~gt.isna()) & (~pred.isna())
    gt_valid = gt[valid_mask]
    pred_valid = pred[valid_mask]

    if len(gt_valid) == 0:
        results.append(f"{method:<20}{'NA':>10}{'NA':>10}{'NA':>10}")
        continue

    # ---- 指标计算 ----
    pc, _ = pearsonr(gt_valid, pred_valid)
    mae = mean_absolute_error(gt_valid, pred_valid)
    rmse = np.sqrt(mean_squared_error(gt_valid, pred_valid))

    results.append(f"{method:<20}{pc:>10.4f}{mae:>10.4f}{rmse:>10.4f}")

# 打印结果
for line in results:
    print(line)

# 保存结果到文件
with open(output_path, "w", encoding="utf-8") as f:
    f.write("\n".join(results))

print(f"\n✅ 结果已保存到: {output_path}")
