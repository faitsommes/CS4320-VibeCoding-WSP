"""Compare regularization and class weights for logistic regression."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
ROOT = Path(__file__).resolve().parents[2]
WORKBOOK = ROOT / "data" / "default of credit card clients.xls"
TARGET = "default payment next month"
AMOUNTS = ["LIMIT_BAL", "BILL_AMT1", "PAY_AMT1", "PAY_AMT2", "PAY_AMT3"]
STATUS = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
DELAYS = [f"{name}_months_past_due" for name in STATUS]
FLAGS = ["PAY_0_code_minus2", "PAY_0_code_zero"]


def training_data():
    data = pd.read_excel(WORKBOOK, sheet_name="Data", header=1, engine="xlrd")
    train, _ = train_test_split(data, test_size=0.20, stratify=data[TARGET], random_state=SEED)
    delays = train[STATUS].clip(lower=0).set_axis(DELAYS, axis="columns")
    features = train[AMOUNTS].join(delays)
    features[FLAGS[0]] = train["PAY_0"].eq(-2).astype(int)
    features[FLAGS[1]] = train["PAY_0"].eq(0).astype(int)
    return features, train[TARGET]


if __name__ == "__main__":
    X, y = training_data()
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    metrics = ["balanced_accuracy", "average_precision", "accuracy", "recall"]
    preprocessing = ColumnTransformer([
        ("numeric", StandardScaler(), AMOUNTS + DELAYS),
        ("binary", "passthrough", FLAGS),
    ])
    model = Pipeline([
        ("preprocessor", preprocessing),
        ("classifier", LogisticRegression(max_iter=1000, random_state=SEED)),
    ])
    grid = {
        "classifier__C": [0.00001, 0.0001, 0.001, 0.01, 0.1, 1, 10, 100],
        "classifier__class_weight": [None, "balanced"],
    }
    search = GridSearchCV(model, grid, cv=folds, scoring=metrics, refit="balanced_accuracy")
    search.fit(X, y)
    results = pd.DataFrame(search.cv_results_).sort_values("rank_test_balanced_accuracy")
    columns = ["param_classifier__C", "param_classifier__class_weight"]
    for metric in metrics:
        columns.extend([f"mean_test_{metric}", f"std_test_{metric}"])
    print(results[columns].to_string(index=False))
    print("Best configuration:", search.best_params_)
