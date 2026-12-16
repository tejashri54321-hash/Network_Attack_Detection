import pandas as pd
import matplotlib.pyplot as plt

data = pd.read_csv(
    "feature_selection/feature_importance_results.csv"
)

top_features = data.head(15).sort_values(
    by="Importance"
)

plt.figure(figsize=(10, 7))

plt.barh(
    top_features["Feature"],
    top_features["Importance"]
)

plt.xlabel("Permutation Importance")
plt.ylabel("Network Features")
plt.title("Top 15 Important Features - Random Forest")

plt.tight_layout()

plt.savefig(
    "feature_selection/top_15_features.png",
    dpi=300
)

plt.show()

print("Feature importance graph saved successfully!")