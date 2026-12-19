from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 1. 路径与基础设置
Path("figures").mkdir(exist_ok=True)
Path("results").mkdir(exist_ok=True)

df = pd.read_csv(
    "data/raw/online_shoppers_intention.csv"
)

sns.set_theme(style="whitegrid")
target = "Revenue"

# 2. 区分数值型与类别型变量
categorical_cols = [
    "Month",
    "OperatingSystems",
    "Browser",
    "Region",
    "TrafficType",
    "VisitorType",
    "Weekend"
]

for col in categorical_cols:
    df[col] = df[col].astype("category")

numeric_cols = [
    col for col in df.select_dtypes(include="number").columns
]

print("\n========== 1. NUMERIC SUMMARY BY REVENUE ==========")

summary = df.groupby(
    target, observed=True
)[numeric_cols].agg(["mean", "median", "std"])

print(summary.round(3).to_string())
summary.to_csv("results/numeric_summary.csv")

# 3. 偏度与零值比例
print("\n========== 2. SKEWNESS ==========")

skewness = df[numeric_cols].skew().sort_values(
    ascending=False
)

print(skewness.round(3).to_string())

print("\n========== 3. ZERO VALUE PROPORTION ==========")

zero_rate = (df[numeric_cols] == 0).mean() * 100

print(zero_rate.sort_values(
    ascending=False
).round(2).to_string())

# 4. PageValues 专项分析
print("\n========== 4. PAGEVALUES BY REVENUE ==========")

page_summary = df.groupby(
    target, observed=True
)["PageValues"].describe(
    percentiles=[0.5, 0.75, 0.9, 0.95, 0.99]
)

print(page_summary.round(3).to_string())

# 5. 各类别变量的购买率
print("\n========== 5. CATEGORY PURCHASE RATES ==========")

for col in categorical_cols:
    rate = df.groupby(
        col, observed=True
    )[target].agg(["count", "mean"])

    rate["purchase_rate_pct"] = rate["mean"] * 100

    print(f"\n{col}:")
    print(rate.round(3).to_string())

    rate.to_csv(f"results/{col}_purchase_rate.csv")

# 6. 图1：目标变量分布
plt.figure(figsize=(7, 5))

ax = sns.countplot(
    data=df,
    x=target
)

total = len(df)

for p in ax.patches:
    percentage = p.get_height() / total * 100
    ax.annotate(
        f"{percentage:.2f}%",
        (p.get_x() + p.get_width() / 2,
         p.get_height()),
        ha="center",
        va="bottom"
    )

plt.title("Purchase Intention Distribution")
plt.xlabel("Revenue")
plt.ylabel("Number of Sessions")
plt.tight_layout()
plt.savefig("figures/01_target_distribution.png", dpi=300)
plt.close()

# 7. 图2：关键变量的对数分布
selected = [
    "Administrative_Duration",
    "Informational_Duration",
    "ProductRelated_Duration",
    "PageValues"
]

plot_data = df.melt(
    id_vars=target,
    value_vars=selected,
    var_name="Feature",
    value_name="Value"
)

plot_data["Log_Value"] = np.log1p(
    plot_data["Value"]
)

g = sns.displot(
    data=plot_data,
    x="Log_Value",
    hue=target,
    col="Feature",
    col_wrap=2,
    kind="hist",
    stat="density",
    common_norm=False,
    bins=30,
    height=4
)

g.fig.suptitle(
    "Log-Transformed Feature Distributions",
    y=1.03
)

g.savefig(
    "figures/02_feature_distributions.png",
    dpi=300
)

plt.close("all")

# 8. 图3：PageValues 与购买结果
df["PageValues_log1p"] = np.log1p(
    df["PageValues"]
)

plt.figure(figsize=(7, 5))

sns.boxplot(
    data=df,
    x=target,
    y="PageValues_log1p"
)

plt.title("PageValues by Revenue")
plt.ylabel("log(1 + PageValues)")
plt.tight_layout()

plt.savefig(
    "figures/03_pagevalues_boxplot.png",
    dpi=300
)

plt.close()

# 9. 图4：Spearman 相关性热力图
corr_data = df[numeric_cols].copy()

corr_data["Revenue"] = df[target].astype(int)

corr = corr_data.corr(method="spearman")

plt.figure(figsize=(12, 9))

sns.heatmap(
    corr,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0,
    square=True
)

plt.title("Spearman Correlation Matrix")
plt.tight_layout()

plt.savefig(
    "figures/04_spearman_correlation.png",
    dpi=300
)

plt.close()

# 10. 保存处理后的探索性统计
print("\n========== EDA COMPLETED ==========")

print("Numeric features:", numeric_cols)
print("Categorical features:", categorical_cols)

print("\nFigures saved in figures/")
print("Tables saved in results/")
