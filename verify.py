import joblib
import numpy as np
import pandas as pd


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)  # guard against log(0)
    return np.log(p / (1 - p)).reshape(-1, 1)  # convert probability to log-odds


# 1. Verify held-out benchmark model against check.csv and test_data.csv
bench = joblib.load("model.joblib")
data = pd.read_csv("test_data.csv", parse_dates=["DATE", "target_date"])
check = pd.read_csv("check.csv", parse_dates=["DATE"])

assert len(data) > 0, "test_data.csv is empty!"
assert {"City", "DATE", "probability"}.issubset(check.columns), "check.csv missing required columns!"

data["DATE"] = data["DATE"].dt.normalize()
check["DATE"] = check["DATE"].dt.normalize()
assert not check.duplicated(["City", "DATE"]).any(), "Duplicate (City, DATE) rows in check.csv!"

data_dedup = data.drop_duplicates(["City", "DATE"])
rows = check.merge(data_dedup, on=["City", "DATE"], how="left")

assert not rows["probability"].isna().any(), "Missing probability values in check.csv!"
assert rows[bench["cols"]].isna().sum().sum() == 0, "Missing feature rows after merge!"

raw = bench["pipe"].predict_proba(rows[bench["cols"]])[:, 1]
p = bench["cal"].predict_proba(logit(raw))[:, 1]
assert np.allclose(p, rows["probability"], atol=1e-6), "Benchmark probability mismatch with Colab!"

# 2. Verify production model bundle for future predictions
prod = joblib.load("production_model.joblib")
required_keys = {"pipe", "cal", "thr", "cols"}
missing_keys = required_keys - set(prod.keys())
assert not missing_keys, f"production_model.joblib missing keys: {sorted(missing_keys)}"

trained_until = prod.get("trained_until", "unknown date")
total_rows = prod.get("total_rows", "unknown")
print(
    f"OK — Benchmark matches Colab ({len(check)} rows) & "
    f"production_model.joblib ready (trained through {trained_until}, {total_rows} rows)."
)