
import pandas as pd
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

# Load data
train = pd.read_csv("data/train.csv")
val = pd.read_csv("data/validation.csv")

target = "Rating"

numeric_features = ["Age", "Positive Feedback Count", "Review Length"]
categorical_features = ["Division Name", "Department Name", "Class Name"]

# Preprocessing for structured features
structured_preprocessor = ColumnTransformer([
    ("feedback", Pipeline([
        ("log", FunctionTransformer(np.log1p, validate=False)),
        ("scale", StandardScaler())
    ]), ["Positive Feedback Count"]),

    ("numeric", StandardScaler(), ["Age", "Review Length"]),

    ("categorical", OneHotEncoder(handle_unknown="ignore"),
     categorical_features)
])

# Text preprocessing
text_preprocessor = ColumnTransformer([
    ("text", TfidfVectorizer(
        max_features=20000,
        ngram_range=(1, 2),
        stop_words="english",
        min_df=2,
        sublinear_tf=True
    ), "Full Review")
])

# Combined preprocessing
combined_preprocessor = ColumnTransformer([
    ("text", TfidfVectorizer(
        max_features=20000,
        ngram_range=(1, 2),
        stop_words="english",
        min_df=2,
        sublinear_tf=True
    ), "Full Review"),

    ("feedback", Pipeline([
        ("log", FunctionTransformer(np.log1p, validate=False)),
        ("scale", StandardScaler())
    ]), ["Positive Feedback Count"]),

    ("numeric", StandardScaler(), ["Age", "Review Length"]),

    ("categorical", OneHotEncoder(handle_unknown="ignore"),
     categorical_features)
])

# Define experiments
experiments = {
    "Text Only": (text_preprocessor, ["Full Review"]),
    "Structured Only": (
        structured_preprocessor,
        numeric_features + categorical_features
    ),
    "Combined": (
        combined_preprocessor,
        ["Full Review"] + numeric_features + categorical_features
    )
}

results = []

for name, (preprocessor, features) in experiments.items():

    print(f"\nTraining: {name}")

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(
            solver="lbfgs",
            max_iter=1000,
            class_weight="balanced"
        ))
    ])

    model.fit(train[features], train[target])

    predictions = model.predict(val[features])

    accuracy = accuracy_score(val[target], predictions)
    macro_f1 = f1_score(val[target], predictions, average="macro")
    weighted_f1 = f1_score(val[target], predictions, average="weighted")

    print("Accuracy:", round(accuracy, 4))
    print("Macro-F1:", round(macro_f1, 4))
    print("Weighted-F1:", round(weighted_f1, 4))

    results.append({
        "Experiment": name,
        "Accuracy": accuracy,
        "Macro-F1": macro_f1,
        "Weighted-F1": weighted_f1
    })

# Save results
results_df = pd.DataFrame(results)
results_df = results_df.sort_values("Macro-F1", ascending=False)

results_df.to_csv("models/ablation_results.csv", index=False)

print("\n========== ABLATION STUDY RESULTS ==========")
print(results_df.to_string(index=False))
print("\nAblation results saved successfully!")
