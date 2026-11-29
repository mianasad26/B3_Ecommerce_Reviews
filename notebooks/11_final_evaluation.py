import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
)


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
FIGURE_DIR = ROOT / "figures"
LABELS = [1, 2, 3, 4, 5]
FEATURE_COLUMNS = [
    "Full Review",
    "Age",
    "Positive Feedback Count",
    "Review Length",
    "Division Name",
    "Department Name",
    "Class Name",
]


def main():
    test = pd.read_csv(DATA_DIR / "test.csv")
    model = joblib.load(MODEL_DIR / "logistic_balanced.joblib")

    missing_columns = sorted(set(FEATURE_COLUMNS) - set(test.columns))
    if missing_columns:
        raise ValueError(f"Test data is missing model input columns: {missing_columns}")

    # Keep target and recommendation fields out of the model input.
    X_test = test[FEATURE_COLUMNS]
    y_test = test["Rating"]
    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)
    weighted_f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)
    ordinal_mae = mean_absolute_error(y_test, y_pred)
    report = classification_report(
        y_test,
        y_pred,
        labels=LABELS,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_test, y_pred, labels=LABELS)

    metrics = {
        "model": "Logistic Regression (class_weight=balanced)",
        "evaluation_split": "test",
        "test_size": int(len(test)),
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "ordinal_mae": float(ordinal_mae),
        "labels": LABELS,
        "per_class_recall": {
            str(label): float(report[str(label)]["recall"]) for label in LABELS
        },
        "confusion_matrix": cm.tolist(),
    }

    predictions = test[
        [
            "Rating",
            "Age",
            "Positive Feedback Count",
            "Division Name",
            "Department Name",
            "Class Name",
            "Full Review",
            "Review Length",
        ]
    ].copy()
    predictions["Predicted Rating"] = y_pred
    predictions["Correct"] = predictions["Rating"] == y_pred
    predictions.to_csv(DATA_DIR / "test_predictions.csv", index=False)

    with (MODEL_DIR / "final_test_metrics.json").open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)

    report_frame = pd.DataFrame(report).T
    report_frame.index.name = "class"
    report_frame.to_csv(MODEL_DIR / "final_test_classification_report.csv")
    pd.DataFrame(cm, index=LABELS, columns=LABELS).rename_axis(
        index="Actual Rating", columns="Predicted Rating"
    ).to_csv(MODEL_DIR / "final_test_confusion_matrix.csv")

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=LABELS,
        yticklabels=LABELS,
    )
    plt.xlabel("Predicted Rating")
    plt.ylabel("Actual Rating")
    plt.title("Final Model - Test Confusion Matrix")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "05_final_confusion_matrix.png", dpi=300)
    plt.close()

    print("\n========== FINAL TEST RESULTS ==========")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Macro-F1: {macro_f1:.4f}")
    print(f"Weighted-F1: {weighted_f1:.4f}")
    print(f"Ordinal MAE: {ordinal_mae:.4f}")
    print("\nPer-class recall:")
    for label in LABELS:
        print(f"Rating {label}: {report[str(label)]['recall']:.4f}")
    print("\nConfusion Matrix (actual rows, predicted columns):")
    print(cm)
    print(f"\nPredictions saved to {DATA_DIR / 'test_predictions.csv'}")
    print(f"Metrics saved to {MODEL_DIR / 'final_test_metrics.json'}")
    print(f"Figure saved to {FIGURE_DIR / '05_final_confusion_matrix.png'}")


if __name__ == "__main__":
    main()
