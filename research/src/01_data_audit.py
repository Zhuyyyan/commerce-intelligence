from pathlib import Path
import pandas as pd
from ucimlrepo import fetch_ucirepo

# 1. 创建数据保存目录
Path("data/raw").mkdir(parents=True, exist_ok=True)

# 2. 从 UCI 官方获取数据
dataset = fetch_ucirepo(id=468)


# 3. 提取输入特征
X = dataset.data.features.copy()

# 4. 合并输入特征与目标变量
df = pd.concat(
    [
        X.reset_index(drop=True),
        dataset.data.targets.reset_index(drop=True)
    ],
    axis=1
)

# 5. 定义变量名称
target_name = df.columns[-1]
feature_names = list(X.columns)


# 6. 保存原始数据
df.to_csv(
    "data/raw/online_shoppers_intention.csv",
    index=False,
    encoding="utf-8-sig"
)

# 7. 数据结构
print("\n========== 1. DATA SHAPE ==========")
print("Rows:", df.shape[0])
print("Columns:", df.shape[1])
print("Features:", len(feature_names))
print("Target:", target_name)

# 8. 前五条记录
print("\n========== 2. FIRST FIVE ROWS ==========")
print(df.head().to_string())

# 9. 数据类型
print("\n========== 3. DATA TYPES ==========")
print(df.dtypes.to_string())

# 10. 缺失值
print("\n========== 4. MISSING VALUES ==========")
print(df.isnull().sum().to_string())
print("Total missing:", df.isnull().sum().sum())

# 11. 目标变量分布
print("\n========== 5. TARGET DISTRIBUTION ==========")
print(df[target_name].value_counts(dropna=False))
print("\nPercentage:")
print(
    (df[target_name].value_counts(normalize=True) * 100)
    .round(2)
)

# 12. 重复数据检查
print("\n========== 6. DUPLICATE CHECK ==========")
print("Exact duplicate rows:", df.duplicated().sum())

duplicated_features = X.duplicated(keep=False)
print("Rows with duplicated features:", duplicated_features.sum())

conflicts = (
    df.groupby(feature_names, dropna=False)[target_name]
    .nunique()
    .gt(1)
    .sum()
)

print("Conflicting feature groups:", conflicts)

# 13. 类别变量检查
print("\n========== 7. CATEGORICAL VARIABLES ==========")

categorical_candidates = [
    "Month",
    "OperatingSystems",
    "Browser",
    "Region",
    "TrafficType",
    "VisitorType",
    "Weekend"
]

for col in categorical_candidates:
    if col in df.columns:
        print(f"\n{col}:")
        print(df[col].value_counts(dropna=False))

# 14. 描述性统计
print("\n========== 8. DESCRIPTIVE STATISTICS ==========")
print(df.describe(include="all").T.to_string())

print("\n========== AUDIT COMPLETED ==========")
print("Raw dataset saved successfully.")
