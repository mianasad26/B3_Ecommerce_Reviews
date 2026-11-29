import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "logistic_balanced.joblib"
DATA_PATH = ROOT / "data" / "ecommerce_reviews_cleaned.csv"
METRICS_PATH = ROOT / "models" / "final_test_metrics.json"
FIGURE_PATH = ROOT / "figures" / "05_final_confusion_matrix.png"
FEATURE_COLUMNS = [
    "Full Review",
    "Age",
    "Positive Feedback Count",
    "Review Length",
    "Division Name",
    "Department Name",
    "Class Name",
]
RATINGS = [1, 2, 3, 4, 5]
SENTIMENT = {
    1: "Negative",
    2: "Negative",
    3: "Neutral",
    4: "Positive",
    5: "Positive",
}

st.set_page_config(
    page_title="Clothing Review Rating Predictor",
    page_icon="★",
    layout="wide",
)


@st.cache_resource
def load_model():
    model = joblib.load(MODEL_PATH)
    if model.feature_names_in_.tolist() != FEATURE_COLUMNS:
        raise ValueError(
            "The saved model input schema does not match the dashboard feature schema."
        )
    return model


@st.cache_data
def load_project_data():
    data = pd.read_csv(DATA_PATH)
    with METRICS_PATH.open(encoding="utf-8") as file:
        metrics = json.load(file)
    return data, metrics


def load_validation_comparison():
    files = [
        ("Logistic Regression", "logistic_comparison.csv"),
        ("Linear SVM", "svm_comparison.csv"),
        ("Random Forest", "random_forest_comparison.csv"),
    ]
    tables = []
    for family, filename in files:
        table = pd.read_csv(ROOT / "models" / filename)
        table["Model"] = table["Model"].str.replace(
            family + " - ", "", regex=False
        ).map({"No Weight": f"{family} (unweighted)",
               "Balanced": f"{family} (balanced)"})
        tables.append(table)
    return pd.concat(tables, ignore_index=True)


st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem; padding-bottom: 2.5rem;}
    .hero {
        padding: 1.5rem 1.8rem; border-radius: 16px;
        background: linear-gradient(120deg, #162a43, #315c75);
        color: #fff; margin-bottom: 1.4rem;
    }
    .hero h1 {margin: 0 0 .45rem 0; color: #fff;}
    .hero p {margin: 0; color: #e6eef5; font-size: 1.05rem;}
    .note {color: #607080; font-size: .9rem;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero">
      <h1>Clothing Review Rating Predictor</h1>
      <p>Explore review sentiment and predict a customer star rating from review
      text and product context.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

model = load_model()
project_data, test_metrics = load_project_data()
comparison = load_validation_comparison()

predict_tab, performance_tab, about_tab = st.tabs(
    ["Predict a rating", "Model performance", "About"]
)

with predict_tab:
    st.subheader("Review and product details")
    with st.form("rating_prediction"):
        left, right = st.columns(2)
        with left:
            title = st.text_input("Review title (optional)", max_chars=200)
            review_text = st.text_area(
                "Review text",
                height=190,
                placeholder="Describe the product, fit, quality, and your experience…",
            )
            age = st.number_input(
                "Customer age",
                min_value=18,
                max_value=99,
                value=41,
                step=1,
            )
            feedback_count = st.number_input(
                "Positive feedback count",
                min_value=0,
                max_value=5000,
                value=0,
                step=1,
            )
        with right:
            categories = {}
            for column, label in [
                ("Division Name", "Division"),
                ("Department Name", "Department"),
                ("Class Name", "Class"),
            ]:
                options = sorted(
                    project_data[column].dropna().astype(str).unique().tolist()
                )
                if "Unknown" not in options:
                    options.append("Unknown")
                categories[column] = st.selectbox(label, options)

            st.markdown(
                """
                <div class="note">
                Review length is calculated from the title and review text.
                Feedback count is log-transformed inside the trained pipeline.
                </div>
                """,
                unsafe_allow_html=True,
            )
        submitted = st.form_submit_button(
            "Predict customer rating", type="primary", width="stretch"
        )

    if submitted:
        full_review = f"{title.strip()} {review_text.strip()}".strip()
        if not review_text.strip():
            st.warning("Enter review text before requesting a prediction.")
        else:
            input_row = pd.DataFrame(
                [
                    {
                        "Full Review": full_review,
                        "Age": int(age),
                        "Positive Feedback Count": int(feedback_count),
                        "Review Length": len(full_review),
                        **categories,
                    }
                ],
                columns=FEATURE_COLUMNS,
            )
            predicted_rating = int(model.predict(input_row)[0])
            sentiment = SENTIMENT[predicted_rating]

            st.divider()
            st.subheader("Prediction")
            result_col, context_col = st.columns([1, 2])
            with result_col:
                st.metric("Predicted rating", f"{predicted_rating} / 5")
                st.write(f"**Predicted sentiment:** {sentiment}")
            with context_col:
                st.info(
                    "This is a model estimate, not a guarantee of how every reader "
                    "would interpret the review."
                )

with performance_tab:
    st.subheader("Final five-class model — held-out test set")
    metric_cols = st.columns(4)
    metric_cols[0].metric("Accuracy", f"{test_metrics['accuracy']:.4f}")
    metric_cols[1].metric("Macro-F1", f"{test_metrics['macro_f1']:.4f}")
    metric_cols[2].metric("Weighted-F1", f"{test_metrics['weighted_f1']:.4f}")
    metric_cols[3].metric("Ordinal MAE", f"{test_metrics['ordinal_mae']:.4f}")
    st.caption(
        f"{test_metrics['model']} · {test_metrics['test_size']:,} test reviews. "
        "Test results are reported for final evaluation and were not used for "
        "model selection or training."
    )

    st.subheader("Rating distribution")
    rating_counts = (
        project_data["Rating"].value_counts().reindex(RATINGS, fill_value=0)
    )
    st.bar_chart(
        pd.DataFrame({"Number of reviews": rating_counts}),
        x_label="Star rating",
        y_label="Number of reviews",
        color="#527c91",
    )

    st.subheader("Validation model comparison")
    st.caption("Model comparisons below are from the validation split.")
    st.bar_chart(
        comparison.set_index("Model")[["Accuracy", "Macro-F1"]],
        x_label="Model",
        y_label="Validation score",
        color=["#527c91", "#d18b62"],
    )
    st.dataframe(
        comparison.sort_values("Macro-F1", ascending=False).reset_index(drop=True),
        hide_index=True,
        width="stretch",
        column_config={
            "Accuracy": st.column_config.NumberColumn(format="%.4f"),
            "Macro-F1": st.column_config.NumberColumn(format="%.4f"),
            "Weighted-F1": st.column_config.NumberColumn(format="%.4f"),
        },
    )

    st.subheader("Test confusion matrix")
    matrix = pd.DataFrame(
        test_metrics["confusion_matrix"],
        index=[f"Actual {rating}" for rating in RATINGS],
        columns=[f"Predicted {rating}" for rating in RATINGS],
    )
    st.dataframe(matrix, width="stretch")
    if FIGURE_PATH.is_file():
        st.image(FIGURE_PATH, caption="Final model test confusion matrix")

with about_tab:
    st.subheader("Model card")
    st.write(
        "The predictor uses the existing balanced logistic-regression pipeline. "
        "Review text is transformed with TF-IDF; age, positive feedback count, "
        "review length, and product categories are transformed by the fitted "
        "preprocessing pipeline."
    )
    st.write("**Input features:** " + ", ".join(FEATURE_COLUMNS))
    st.write(
        "**Explicitly excluded:** `Recommended IND`, the target rating, and "
        "clothing ID."
    )
    st.write(
        "**Sentiment mapping:** ratings 1–2 are Negative, 3 is Neutral, and "
        "4–5 are Positive."
    )
    st.write(
        "**Known limitation:** the dataset is strongly imbalanced toward five-star "
        "reviews, and the model has weaker recall on lower ratings. The prediction "
        "should be interpreted as a baseline estimate."
    )
