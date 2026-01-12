import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# =============================
# Load parquet input files
# =============================
train_df = pd.read_parquet("UNSW_NB15_training-set.parquet")
test_df = pd.read_parquet("UNSW_NB15_testing-set.parquet")

print("Loaded dataset:")
print(train_df.shape, test_df.shape)

# =============================
# Remove unnecessary column
# attack_cat not needed because we have `label`
# =============================
train_df.drop(columns=["attack_cat"], inplace=True)
test_df.drop(columns=["attack_cat"], inplace=True)

# =============================
# Identify features & labels
# =============================
categorical_cols = ["proto", "service", "state"]
numeric_cols = [c for c in train_df.columns if c not in categorical_cols + ["label"]]

X_train_df = train_df.drop("label", axis=1)
y_train = train_df["label"].values

X_test_df = test_df.drop("label", axis=1)
y_test = test_df["label"].values

# =============================
# Transform Pipeline
# - OneHotEncode categorical
# - Scale numeric
# =============================
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_cols),
        ("cat", OneHotEncoder(sparse_output=False, handle_unknown="ignore"), categorical_cols),
    ]
)

# Fit preprocesser on training, apply to both
X_train = preprocessor.fit_transform(X_train_df)
X_test = preprocessor.transform(X_test_df)

print("\nProcessed Feature Shapes:")
print("X_train:", X_train.shape)
print("X_test:", X_test.shape)

# =============================
# Save NumPy arrays for RL Model
# =============================
np.save("X_train.npy", X_train)
np.save("y_train.npy", y_train)
np.save("X_test.npy", X_test)
np.save("y_test.npy", y_test)

print("\n🔥 Data preprocessing complete!")
print("Files saved: X_train.npy, y_train.npy, X_test.npy, y_test.npy")
