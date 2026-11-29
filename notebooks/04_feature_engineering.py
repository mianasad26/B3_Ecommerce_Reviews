
import pandas as pd
import numpy as np

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

# Load cleaned dataset
df = pd.read_csv("data/ecommerce_reviews_cleaned.csv")

# Create log-transformed feedback feature
df["Log Feedback"] = np.log1p(df["Positive Feedback Count"])

# Input feature groups
numeric_features = [
    "Age",
    "Log Feedback",
    "Review Length"
]

categorical_features = [
    "Division Name",
    "Department Name",
    "Class Name"
]

# Text feature transformer
text_transformer = TfidfVectorizer(
    max_features=20000,
    ngram_range=(1, 2),
    stop_words="english",
    min_df=2,
    sublinear_tf=True
)

# Numeric transformer
numeric_transformer = StandardScaler()

# Categorical transformer
categorical_transformer = OneHotEncoder(
    handle_unknown="ignore"
)

# Combined preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        ("text", text_transformer, "Full Review"),
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)

# Separate target and input
X = df[
    ["Full Review"] + numeric_features + categorical_features
]

y = df["Rating"]

print("Input shape:", X.shape)
print("Target shape:", y.shape)

print("\nTarget classes:")
print(y.value_counts().sort_index())

print("\nInput columns:")
print(X.columns.tolist())

print("\nRecommended IND included?", "Recommended IND" in X.columns)

print("\nFeature engineering configuration ready!")
