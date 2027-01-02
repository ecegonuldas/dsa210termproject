"""Build private, chronological model inputs from eligible conversations.

Run python src/feature_engineering.py after build_dataset.py.
Use BASIC and HISTORY as explicit predictor lists. Split and target are metadata.
History simulates rolling predictions, updating only after outcomes mature.
"""
from pathlib import Path

import numpy as np
import pandas as pd

DAY = 86400
DATA = Path(__file__).resolve().parents[1] / "data" / "processed"
BASIC = ["log_word_count", "question_count", "hour_sin", "hour_cos", "is_weekend"]
HISTORY = ["previous_7d_activity", "time_since_last_chat", "historical_followup_rate"]


def transform(frame):
    """Return predictors in stable chronological order, without identifiers."""
    df = frame.sort_values("start_epoch", kind="stable").reset_index(drop=True)
    t = df.start_epoch.to_numpy(dtype=float)
    if not len(t) or not np.isfinite(t).all() or not df.target.isin([0, 1]).all():
        raise ValueError("Check timestamps and binary outcomes.")
    if not df.hour.isin(range(24)).all() or not df.weekday.isin(range(7)).all():
        raise ValueError("Invalid local hour or weekday.")
    counts = df[["word_count", "question_count"]].to_numpy(dtype=float)
    if not np.isfinite(counts).all() or (counts < 0).any():
        raise ValueError("Invalid prompt counts.")

    # Exclude simultaneous starts. Count eligible openings in [t - 7 days, t).
    prior = np.searchsorted(t, t, side="left")
    recent = prior - np.searchsorted(t, t - 7 * DAY, side="left")
    gap = np.where(prior > 0, (t - t[prior - 1]) / 3600, np.nan)

    # Only outcomes whose 24-hour window ended strictly before prediction.
    mature = np.searchsorted(t + DAY, t, side="left")
    prefix = np.r_[0, df.target.to_numpy(dtype=int).cumsum()]
    rate = np.divide(prefix[mature], mature, out=np.full(len(t), np.nan),
                     where=mature > 0)
    angle = 2 * np.pi * df.hour / 24
    return pd.DataFrame({
        "log_word_count": np.log1p(df.word_count),
        "question_count": df.question_count,
        "hour_sin": np.sin(angle),
        "hour_cos": np.cos(angle),
        "is_weekend": (df.weekday >= 5).astype(int),
        "previous_7d_activity": recent,
        "time_since_last_chat": gap,  # hours
        "historical_followup_rate": rate,
    })


def build(frame):
    """Match the EDA split. Preserve gap rows for alignment, never for fitting."""
    df = frame.sort_values("start_epoch", kind="stable").reset_index(drop=True)
    x = transform(df)
    t = df.start_epoch
    val = t.iloc[int(len(t) * .70)]
    test = t.iloc[int(len(t) * .85)]
    x["split"] = np.select(
        [t + DAY < val, (t >= val) & (t + DAY < test), t >= test],
        ["train", "validation", "test"], default="gap")
    x["target"] = df.target
    return x


if __name__ == "__main__":
    table = build(pd.read_csv(DATA / "features.csv"))
    # Cold-start NaNs are intentional. Fit imputers on training data only.
    table.to_csv(DATA / "model_features.csv", index=False)
    print("Rows:", len(table), "| Predictors:", len(BASIC + HISTORY))
    print(table["split"].value_counts().to_string())
    print("Missing history values (cold starts):")
    print(table[HISTORY].isna().sum().to_string())
