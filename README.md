# B3 — Predicting Star Ratings of Women's E-Commerce Reviews

This project predicts a clothing review's **1–5 star rating** from review text
and limited product/reviewer context. It uses the existing balanced logistic
regression pipeline and includes the original data workflow, evaluation
artifacts, error analysis, an interactive Streamlit dashboard, and a
print-ready two-page report.

## Results at a glance

| Evaluation | Accuracy | Macro-F1 | Weighted-F1 |
|---|---:|---:|---:|
| Best five-class validation model: balanced Logistic Regression | 0.6057 | 0.4469 | 0.6144 |
| Three-class validation model | 0.8118 | 0.6423 | 0.8221 |
| Final five-class held-out test model | 0.6197 | 0.4730 | 0.6291 |

Final test ordinal MAE is **0.4701**. The test set contains 3,397 reviews.
The best five-class model was selected using validation Macro-F1; the test set
was used only for final evaluation. See
[`report/project_report.html`](report/project_report.html) for the full report
and confusion matrix analysis.

## Setup

Python 3.14 was used for the saved model and dashboard in this project. Create
or activate the project's virtual environment, then install the pinned
dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The project already includes `.venv`; activate it with the command above or
run commands using `.venv/bin/python` and `.venv/bin/streamlit` directly.

## Run the dashboard

From the project directory:

```bash
.venv/bin/streamlit run app.py
```

The dashboard predicts a rating from review text (and optional title), age,
positive feedback count, division, department, and class. Review length is
calculated automatically. It also shows rating distribution, validation model
comparisons, test metrics, and the final test confusion matrix.

Open [`report/project_report.html`](report/project_report.html) in a browser to
read the report; use **Print → Save as PDF** for its A4, two-page layout.

The saved pipeline expects exactly these input columns:

```text
Full Review, Age, Positive Feedback Count, Review Length,
Division Name, Department Name, Class Name
```

`Recommended IND`, `Rating` (the target), and `Clothing ID` are not prediction
features. The existing model handles feedback count's log transform, numeric
scaling, text TF-IDF, and category encoding internally.

## Run the scripts

Run the numbered scripts from the project root using the virtual environment.
Scripts 01–05 inspect, clean, engineer, and split the data; 06–08 train the
five-class model families; 09 runs the ablation study; 10 trains the
three-class model; 11 evaluates the already-saved balanced logistic model;
and 12 analyzes saved test predictions.

```bash
.venv/bin/python notebooks/01_data_inspection.py
.venv/bin/python notebooks/02_data_cleaning.py
.venv/bin/python notebooks/03_eda.py
.venv/bin/python notebooks/04_feature_engineering.py
.venv/bin/python notebooks/05_train_test_split.py
.venv/bin/python notebooks/06_logistic_regression.py
.venv/bin/python notebooks/07_linear_svm.py
.venv/bin/python notebooks/08_random_forest.py
.venv/bin/python notebooks/09_ablation_study.py
.venv/bin/python notebooks/10_three_class.py
.venv/bin/python notebooks/11_final_evaluation.py
.venv/bin/python notebooks/12_error_analysis.py
```

**Important:** Scripts 02 and 05 rewrite the cleaned data and split CSVs.
Scripts 06–08 and 10 retrain models and overwrite their corresponding saved
model files. Do not run these training/data-generation steps when you only want
to use the existing artifacts. Scripts 11 and 12 do not train models; run 11
before 12 if test predictions need to be regenerated. The final-evaluation
script uses only the saved model and test features, not test labels, as model
inputs.

## Project structure

```text
app.py                              Streamlit prediction and results dashboard
data/
  Womens Clothing E-Commerce Reviews.csv  Original Kaggle dataset
  ecommerce_reviews_cleaned.csv     Cleaned working dataset
  train.csv, validation.csv, test.csv  Stratified 70/15/15 split
  test_predictions.csv              Final test predictions and outcomes
  error_analysis_examples.csv       Three representative misclassifications
figures/
  01–04_*.png                       EDA figures
  05_final_confusion_matrix.png     Final test confusion matrix
models/
  *_balanced.joblib                 Saved weighted model pipelines
  *_unweighted.joblib               Saved unweighted model pipelines
  *_comparison.csv                  Validation model comparisons
  ablation_results.csv              Validation ablation study
  final_test_metrics.json           Final test metrics and per-class recall
  final_test_classification_report.csv
  final_test_confusion_matrix.csv
  adjacent_rating_confusions.csv
notebooks/                          Numbered project scripts (01–12)
report/project_report.html          Print-ready two-page academic report
requirements.txt                    Pinned Python dependencies
```

## Data and results

The source is Kaggle's
[Women's E-Commerce Clothing Reviews dataset](https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews).
The original CSV has 23,486 rows; 845 reviews without review text were removed,
leaving 22,641 cleaned rows. The target distribution is imbalanced, with
five-star reviews representing 55.39% of the cleaned data.

Validation ablation Macro-F1: **Text Only 0.4465**, **Structured Only 0.2127**,
and **Combined 0.4469**. The three-class grouping maps ratings 1–2 to Negative,
3 to Neutral, and 4–5 to Positive. Detailed model comparisons, test class
recalls, confusion matrix, and limitations are in the report and saved outputs.

The test set is a final holdout. Do not use it to select models, tune
hyperparameters, or fit preprocessing/model parameters.
