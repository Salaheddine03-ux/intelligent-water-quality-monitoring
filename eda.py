from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load cleaned dataset
df = pd.read_csv(
    "data/processed/hk_clean_all.csv",
    parse_dates=["date"]
)

output_dir = Path("outputs/figures")
output_dir.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")

features = [
    "temperature",
    "ph",
    "salinity",
    "turbidity",
    "do_mg_l"
]

targets = [
    "nitrate",
    "tin",
    "orthophosphate"
]

variables = features + targets

# 1. Correlation matrix
plt.figure(figsize=(11, 8))

sns.heatmap(
    df[variables].corr(),
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0
)

plt.title("Water Quality Correlation Matrix")
plt.tight_layout()
plt.savefig(output_dir / "correlation_matrix.png", dpi=300)
plt.close()

# 2. Variable distributions
df[variables].hist(
    figsize=(15, 10),
    bins=40,
    edgecolor="black"
)

plt.suptitle("Water Quality Variable Distributions")
plt.tight_layout()
plt.savefig(output_dir / "distributions.png", dpi=300)
plt.close()

# 3. Boxplots
fig, axes = plt.subplots(2, 4, figsize=(16, 9))

for ax, col in zip(axes.flatten(), variables):
    sns.boxplot(y=df[col], ax=ax)
    ax.set_title(col)

plt.suptitle("Water Quality Outlier Analysis")
plt.tight_layout()
plt.savefig(output_dir / "boxplots.png", dpi=300)
plt.close()

# 4. Annual nutrient evolution
df["year"] = df["date"].dt.year

annual = df.groupby("year")[targets].mean()

annual.plot(figsize=(12, 6), marker="o")

plt.title("Annual Mean Nutrient Concentrations")
plt.xlabel("Year")
plt.ylabel("Concentration (mg/L)")
plt.tight_layout()
plt.savefig(output_dir / "nutrient_evolution.png", dpi=300)
plt.close()

# 5. Annual observation count
plt.figure(figsize=(15, 6))

sns.countplot(data=df, x="year")

plt.title("Annual Surface Water Observations")
plt.xticks(rotation=90)
plt.tight_layout()
plt.savefig(output_dir / "annual_observations.png", dpi=300)
plt.close()

# 6. Feature-target correlations
print("\n=== FEATURE-TARGET CORRELATIONS ===")
print(df[variables].corr().loc[features, targets])

print("\n=== TOP 20 STATIONS ===")
print(df["station"].value_counts().head(20))

print("\n=== ANNUAL OBSERVATIONS ===")
print(df.groupby("year").size())

print("\n=== CENSORED VALUES ===")
for col in targets:
    print(col, df[f"{col}_censored"].sum())

print("\nEDA completed successfully.")
print("Figures saved in:", output_dir)