import pandas as pd
import numpy as np
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

# Load data
train = pd.read_csv("data/train.csv")
val = pd.read_csv("data/validation.csv")

# Convert 5 classes into 3 classes
def convert_rating(y):
    return y.map({1: 0, 2: 0, 3: 1, 4: 2, 5: 2})

y_train = convert_rating(train["Rating"])
y_val = convert_rating(val["Rating"])

# Features
text_features = "Full Review"
numeric_features = ["Age", "Positive Feedback Count", "Review Length"]
categorical_features = ["Division Name", "Department Name", "Class Name"]
feature_columns = (
    [text_features] + numeric_features + categorical_features
)

preprocessor = ColumnTransformer([
    ("text", TfidfVectorizer(
        max_features=20000,
        ngram_range=(1, 2),
        stop_words="english",
        min_df=2,
        sublinear_tf=True
    ), text_features),

    ("feedback", Pipeline([
        ("log", FunctionTransformer(np.log1p, validate=False)),
        ("scale", StandardScaler())
    ]), ["Positive Feedback Count"]),

    ("numeric", StandardScaler(), ["Age", "Review Length"]),

    ("categorical", OneHotEncoder(handle_unknown="ignore"),
     categorical_features)
])

# Model
model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    ))
])

# Train
print("Training 3-Class Logistic Regression...")
model.fit(train[feature_columns], y_train)

# Validation
pred = model.predict(val[feature_columns])

print("\n========== 3-CLASS RESULTS ==========")
print("Accuracy:", round(accuracy_score(y_val, pred), 4))
print("Macro-F1:", round(f1_score(y_val, pred, average="macro"), 4))
print("Weighted-F1:", round(f1_score(y_val, pred, average="weighted"), 4))

print("\nClassification Report:")
print(classification_report(
    y_val, pred,
    labels=[0, 1, 2],
    target_names=["Negative", "Neutral", "Positive"],
    zero_division=0
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_val, pred, labels=[0, 1, 2]))

# Save model
joblib.dump(model, "models/three_class_model.joblib")

print("\n3-Class model saved successfully!")
