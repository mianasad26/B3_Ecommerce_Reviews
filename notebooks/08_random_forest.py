
import pandas as pd
import numpy as np
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, FunctionTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report

# Load datasets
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

    preprocessor = ColumnTransformer([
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
            "feedback",
            Pipeline([
                ("log", FunctionTransformer(np.log1p, validate=False)),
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
    ])

    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", RandomForestClassifier(
            n_estimators=150,
            max_depth=30,
            min_samples_leaf=2,
            max_features="sqrt",
            class_weight=class_weight,
            n_jobs=-1,
            random_state=42
        ))
    ])

feature_columns = (
    ["Full Review"] +
    numeric_features +
    categorical_features
)

X_train = train_df[feature_columns]
y_train = train_df["Rating"]

X_val = val_df[feature_columns]
y_val = val_df["Rating"]

results = []

for name, weight in [
    ("Random Forest - No Weight", None),
    ("Random Forest - Balanced", "balanced")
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
        "models/random_forest_balanced.joblib"
        if weight == "balanced"
        else "models/random_forest_unweighted.joblib"
    )

    joblib.dump(pipeline, filename)

results_df = pd.DataFrame(results)

results_df.to_csv(
    "models/random_forest_comparison.csv",
    index=False
)

print("\n========== RANDOM FOREST COMPARISON ==========")
print(results_df.round(4).to_string(index=False))

print("\nRandom Forest models and results saved successfully!")

