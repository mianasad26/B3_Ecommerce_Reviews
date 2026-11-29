
import pandas as pd
import numpy as np
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report
)

# Load train and validation data
train_df = pd.read_csv("data/train.csv")
val_df = pd.read_csv("data/validation.csv")

numeric_features = [
    "Age",
    "Positive Feedback Count",
    "Review Length"
]

categorical_features = [
    "Division Name",
    "Department Name",
    "Class Name"
]

def create_pipeline(class_weight=None):

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "text",
                TfidfVectorizer(
                    max_features=20000,
                    ngram_range=(1, 2),
                    stop_words="english",
                    min_df=2,
                    sublinear_tf=True
                ),
                "Full Review"
            ),
            (
                "num",
                Pipeline([
                    ("log", FunctionTransformer(np.log1p,
                                                validate=False)),
                    ("scale", StandardScaler())
                ]),
                ["Positive Feedback Count"]
            ),
            (
                "other_num",
                StandardScaler(),
                ["Age", "Review Length"]
            ),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_features
            )
        ]
    )

    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", LogisticRegression(
            solver="lbfgs",
            max_iter=1000,
            class_weight=class_weight
        ))
    ])


# Import FunctionTransformer
from sklearn.preprocessing import FunctionTransformer

X_train = train_df[
    ["Full Review"] + numeric_features + categorical_features
]
y_train = train_df["Rating"]

X_val = val_df[
    ["Full Review"] + numeric_features + categorical_features
]
y_val = val_df["Rating"]

results = []

for name, weight in [
    ("Logistic Regression - No Weight", None),
    ("Logistic Regression - Balanced", "balanced")
]:

    print("\nTraining:", name)

    pipeline = create_pipeline(weight)

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_val)

    accuracy = accuracy_score(y_val, predictions)
    macro_f1 = f1_score(y_val, predictions, average="macro")
    weighted_f1 = f1_score(y_val, predictions, average="weighted")

    print("\nAccuracy:", round(accuracy, 4))
    print("Macro-F1:", round(macro_f1, 4))
    print("Weighted-F1:", round(weighted_f1, 4))

    print("\nClassification Report:")
    print(classification_report(
        y_val,
        predictions,
        labels=[1, 2, 3, 4, 5],
        zero_division=0
    ))

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Macro-F1": macro_f1,
        "Weighted-F1": weighted_f1
    })

    filename = (
        "models/logistic_balanced.joblib"
        if weight == "balanced"
        else "models/logistic_unweighted.joblib"
    )

    joblib.dump(pipeline, filename)

# Save comparison
results_df = pd.DataFrame(results)
results_df.to_csv(
    "models/logistic_comparison.csv",
    index=False
)

print("\n========== LOGISTIC REGRESSION COMPARISON ==========")
print(results_df.round(4).to_string(index=False))
print("\nModels and results saved successfully!")
