"""Run python -m src.train_logistic from the repository root.

Basic rows use logistic regression. Forest rows use random forests.
Compare rolling validation predictions using only aggregate metrics.
The model stays fixed while prior outcomes become available after 24 hours.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, f1_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .feature_engineering import BASIC, HISTORY, DATA


def compare(table):
    train = table.loc[table["split"] == "train"]
    valid = table.loc[table["split"] == "validation"]
    y = train["target"]
    observed = valid["target"]
    if set(y) != {0, 1} or valid.empty or not observed.isin([0, 1]).all():
        raise ValueError("Check training classes and validation labels.")

    predictions = {"Training rate": np.full(len(valid), y.mean())}
    for name, columns in [
        ("Basic", BASIC),
        ("Basic + history", BASIC + HISTORY),
    ]:
        # Fit both preprocessing steps exclusively on the training period.
        model = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(max_iter=1000),
        )
        model.fit(train[columns], y)
        predictions[name] = model.predict_proba(valid[columns])[:, 1]

        # Keep leaves large enough to smooth probabilities on a small sample.
        forest = make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestClassifier(
                n_estimators=300, min_samples_leaf=10, random_state=42, n_jobs=-1
            ),
        )
        forest.fit(train[columns], y)
        predictions["Forest " + name] = forest.predict_proba(valid[columns])[:, 1]

    scores = {}
    for name, p in predictions.items():
        scores[name] = {
            "Brier": brier_score_loss(observed, p),
            "ROC-AUC": roc_auc_score(observed, p) if observed.nunique() == 2 else np.nan,
            "F1@0.5": f1_score(observed, p >= 0.5, zero_division=0),
        }
    return pd.DataFrame.from_dict(scores, orient="index")


if __name__ == "__main__":
    data = pd.read_csv(DATA / "model_features.csv")
    scores = compare(data)
    print("Validation only | Lower Brier is better")
    print(scores.to_string(float_format=lambda v: f"{v:.4f}"))
    gain = scores.loc["Basic", "Brier"] - scores.loc["Basic + history", "Brier"]
    print(f"History gain in Brier (positive favors history): {gain:+.5f}")
    gain = scores.loc["Forest Basic", "Brier"] - scores.loc["Forest Basic + history", "Brier"]
    print(f"Forest history gain in Brier: {gain:+.5f}")
    scores.to_csv(DATA / "model_validation.csv", index_label="model")
    scores.loc[["Training rate", "Basic", "Basic + history"]].to_csv(DATA / "logistic_validation.csv", index_label="model")
