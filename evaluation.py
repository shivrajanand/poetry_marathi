
import os
import sys
import json
import pandas as pd
from tqdm import tqdm
from detect_ovi import detect_ovi


# ============================================================
# ARGUMENTS
# ============================================================

if len(sys.argv) != 2:
    raise SystemExit(
        "USAGE: python eval_ovi.py <input_csv_path>"
    )

INPUT_CSV = sys.argv[1]
OUTPUT_CSV = INPUT_CSV

# ============================================================
# LOAD DATA
# ============================================================

df = pd.read_csv(INPUT_CSV)

if "model_out" not in df.columns:
    raise ValueError("Input CSV must contain a 'model_out' column.")

print(f"Input file: {INPUT_CSV}")
print(f"Total samples: {len(df)}")


# ============================================================
# INITIALIZE EVALUATION COLUMNS
# ============================================================

df["is_ovi"] = pd.Series(
    pd.NA, index=df.index, dtype="Int64"
)

df["reason"] = ""
df["eval_status"] = ""


# ============================================================
# EVALUATION
# ============================================================

for i, r in tqdm(
    df.iterrows(),
    total=df.shape[0],
    desc="Evaluating Ovi"
):

    poetry = r["model_out"]

    # Handle missing or empty predictions
    if pd.isna(poetry) or not str(poetry).strip():

        df.at[i, "is_ovi"] = 0
        df.at[i, "reason"] = "Empty or missing model output"
        df.at[i, "eval_status"] = "empty"
        continue

    try:

        detect = detect_ovi(str(poetry))

        df.at[i, "is_ovi"] = int(bool(detect["is_ovi"]))
        df.at[i, "reason"] = str(detect.get("reason", ""))
        df.at[i, "eval_status"] = "success"

    except Exception as e:

        df.at[i, "reason"] = str(e)
        df.at[i, "eval_status"] = "error"


# ============================================================
# COMPUTE METRICS
# ============================================================

valid_evaluations = df["eval_status"] == "success"

# Empty outputs count as invalid Ovi.
# Evaluation errors are excluded from the denominator.
scored = df["eval_status"].isin(["success", "empty"])

total = len(df)
successful = int(valid_evaluations.sum())
errors = int((df["eval_status"] == "error").sum())
empty = int((df["eval_status"] == "empty").sum())

valid_ovi = int(
    (df.loc[scored, "is_ovi"] == 1).sum()
)

invalid_ovi = int(
    (df.loc[scored, "is_ovi"] == 0).sum()
)

ovi_percentage = (
    valid_ovi / scored.sum() * 100
    if scored.sum() > 0 else 0
)


# ============================================================
# SAVE RESULTS
# ============================================================

df.to_csv(
    INPUT_CSV,
    index=False,
    encoding="utf-8-sig"
)

print(f"\nUpdated original CSV: {INPUT_CSV}")


# ============================================================
# PRINT RESULTS
# ============================================================

print("\n" + "=" * 55)
print("             OVI EVALUATION RESULTS")
print("=" * 55)

print(f"Total samples          : {total}")
print(f"Successfully evaluated: {successful}")
print(f"Empty predictions      : {empty}")
print(f"Evaluation errors      : {errors}")

print("-" * 55)

print(f"Valid Ovi              : {valid_ovi}")
print(f"Invalid Ovi            : {invalid_ovi}")

print("-" * 55)

print(f"OVI COMPLIANCE SCORE   : {ovi_percentage:.2f}%")

print("=" * 55)

print(f"\nEvaluated CSV saved to: {OUTPUT_CSV}")
