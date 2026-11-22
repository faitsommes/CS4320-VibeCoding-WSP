"""Evaluate the majority-class baseline."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import cross_validate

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
    model = DummyClassifier(strategy="most_frequent")
    results = cross_validate(model, X, y, cv=folds, scoring=metrics)
    scores = pd.DataFrame({metric: results[f"test_{metric}"] for metric in metrics})
    print("Dummy classifier | five-fold validation")
    print(pd.DataFrame({"mean": scores.mean(), "sd": scores.std(ddof=0)}).to_string())
