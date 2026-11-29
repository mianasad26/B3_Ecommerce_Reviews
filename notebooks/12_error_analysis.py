from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
PREDICTIONS_PATH = ROOT / "data" / "test_predictions.csv"
EXAMPLES_PATH = ROOT / "data" / "error_analysis_examples.csv"
ADJACENT_ERRORS_PATH = ROOT / "models" / "adjacent_rating_confusions.csv"

EXAMPLE_SPECS = [
    (
        5,
        4,
        "The title says 'Pretty blouse,' while the review body focuses on uncertainty "
        "about sizing and shrinkage. That mixed tone may have pulled the prediction "
        "toward four stars despite the five-star label.",
    ),
    (
        4,
        5,
        "The review is strongly positive about the style and fit, with only a mild "
        "caveat. Positive wording may have outweighed that caveat and raised the "
        "prediction by one star.",
    ),
    (
        2,
        3,
        "The reviewer likes the brand, color, and material but says the item runs "
        "small and is being returned. Mixed positive and negative language may "
        "have moved the prediction toward the middle rating.",
    ),
]


def main():
    if not PREDICTIONS_PATH.is_file():
        raise FileNotFoundError(
            f"{PREDICTIONS_PATH} is missing; run notebooks/11_final_evaluation.py first."
        )

    df = pd.read_csv(PREDICTIONS_PATH)
    required = {"Rating", "Predicted Rating", "Correct", "Full Review", "Review Length"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Test predictions are missing required columns: {missing}")

    wrong = df.loc[df["Rating"] != df["Predicted Rating"]].copy()
    wrong["Rating Difference"] = (wrong["Predicted Rating"] - wrong["Rating"]).abs()

    examples = []
    for actual, predicted, explanation in EXAMPLE_SPECS:
        candidates = wrong.loc[
            (wrong["Rating"] == actual) & (wrong["Predicted Rating"] == predicted)
        ].copy()
        if candidates.empty:
            raise ValueError(
                f"No misclassified test reviews found for {actual} -> {predicted}."
            )

        # Choose a readable, representative review consistently from each pair.
        row = candidates.iloc[(candidates["Review Length"] - 300).abs().argmin()]
        examples.append(
            {
                "Actual Rating": int(row["Rating"]),
                "Predicted Rating": int(row["Predicted Rating"]),
                "Age": int(row["Age"]),
                "Department Name": row["Department Name"],
                "Class Name": row["Class Name"],
                "Review Length": int(row["Review Length"]),
                "Full Review": row["Full Review"],
                "Potential Explanation": explanation,
            }
        )

    examples_df = pd.DataFrame(examples)
    examples_df.to_csv(EXAMPLES_PATH, index=False)

    adjacent = wrong.loc[wrong["Rating Difference"] == 1].copy()
    adjacent["Rating Pair"] = adjacent.apply(
        lambda row: f"{min(row['Rating'], row['Predicted Rating'])}-"
        f"{max(row['Rating'], row['Predicted Rating'])}",
        axis=1,
    )
    adjacent_counts = (
        adjacent.groupby("Rating Pair")
        .size()
        .rename("Misclassified Reviews")
        .sort_values(ascending=False)
        .rename_axis("Adjacent Ratings")
        .reset_index()
    )
    adjacent_counts.to_csv(ADJACENT_ERRORS_PATH, index=False)

    print("\n========== THREE GENUINELY MISCLASSIFIED TEST REVIEWS ==========")
    for number, example in enumerate(examples, 1):
        print(f"\nExample {number}: actual {example['Actual Rating']} stars, "
              f"predicted {example['Predicted Rating']} stars")
        print(f"Department / class: {example['Department Name']} / "
              f"{example['Class Name']}")
        print(f"Review: {example['Full Review']}")
        print(f"Potential explanation: {example['Potential Explanation']}")
        print("-" * 72)

    print(f"\nIncorrect predictions: {len(wrong)} of {len(df)}")
    print("\nMost commonly confused adjacent ratings (both directions combined):")
    print(adjacent_counts.to_string(index=False))
    print(f"\nExamples saved to {EXAMPLES_PATH}")
    print(f"Adjacent confusion counts saved to {ADJACENT_ERRORS_PATH}")


if __name__ == "__main__":
    main()
