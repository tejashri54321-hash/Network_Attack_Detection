import pandas as pd

# Load permutation importance results
data = pd.read_csv(
    "feature_selection/feature_importance_results.csv"
)

# Select the top 15 features
top_features = data.head(15)["Feature"].tolist()

# Save selected features
selected = pd.DataFrame({
    "Selected Features": top_features
})

selected.to_csv(
    "feature_selection/selected_features.csv",
    index=False
)

print("TOP 15 FEATURES SELECTED")
print("=" * 40)

for number, feature in enumerate(top_features, start=1):
    print(number, feature)

print("\nSelected features saved successfully!")