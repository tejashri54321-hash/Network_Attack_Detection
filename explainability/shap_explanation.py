import os
import joblib
import pandas as pd
import shap
import matplotlib.pyplot as plt

print("NETWORK ATTACK DETECTION")
print("SHAP EXPLAINABILITY")
print("=" * 50)

# Load trained model
model = joblib.load(
    "models/random_forest_selected_model.pkl"
)

# Load test dataset
data = pd.read_csv("dataset/test_processed.csv")

# Get the features used during training
features = list(model.feature_names_in_)

# Select only the required features
X = data[features]

# Use a small sample for SHAP
sample = X.sample(n=100, random_state=42)

print("Sample records:", len(sample))
print("Selected features:", len(features))

# Create SHAP explainer
explainer = shap.TreeExplainer(model)

# Calculate SHAP values
shap_values = explainer.shap_values(sample)

print("SHAP values calculated successfully!")

# Create output folder
os.makedirs("explainability", exist_ok=True)

# Generate feature importance graph
shap.summary_plot(
    shap_values[:, :, 1],
    sample,
    plot_type="bar",
    show=False
)

plt.tight_layout()
plt.savefig("explainability/shap_importance.png")
plt.close()
# Generate individual prediction explanation

individual_explanation = explainer(sample)

# Select the first record and ATTACK class
single_explanation = shap.Explanation(
    values=individual_explanation.values[0, :, 1],
    base_values=individual_explanation.base_values[0, 1],
    data=sample.iloc[0].values,
    feature_names=sample.columns.tolist()
)

# Generate waterfall plot
shap.plots.waterfall(
    single_explanation,
    show=False
)

plt.tight_layout()

plt.savefig(
    "explainability/individual_shap_explanation.png"
)

plt.close()

print("Individual SHAP explanation saved successfully!")

print("SHAP graph saved successfully!")
print("SHAP EXPLAINABILITY COMPLETED!")