import sys

import pandas as pd
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

from detect_ovi import detect_ovi, evaluate_ovi


# ============================================================
# ARGUMENTS
# ============================================================

if len(sys.argv) != 2:
    raise SystemExit(
        "USAGE: python evaluation.py <input_csv_path>"
    )

INPUT_CSV = sys.argv[1]
OUTPUT_CSV = INPUT_CSV

SEMANTIC_MODEL = "Trained_Models/bge-m3-marathi/final"
BATCH_SIZE = 32

# ============================================================
# LOAD DATA
# ============================================================

df = pd.read_csv(INPUT_CSV)

missing = [c for c in ["model_out", "marathi_source", "english"]
           if c not in df.columns]
if missing:
    raise ValueError(f"Input CSV is missing columns: {missing}")

print(f"Input file: {INPUT_CSV}")
print(f"Total samples: {len(df)}")


# ============================================================
# INITIALIZE EVALUATION COLUMNS
# ============================================================

df["is_ovi"] = pd.Series(
    pd.NA, index=df.index, dtype="Int64"
)

# Metrics reported in the paper (see evaluate_ovi)
df["ovi_v1"] = 0
df["ovi_v2"] = 0
df["end_rhyme_score"] = float("nan")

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

        ovi = evaluate_ovi(str(poetry))
        df.at[i, "ovi_v1"] = int(ovi["v1"])
        df.at[i, "ovi_v2"] = int(ovi["v2"])
        if ovi["end_rhyme_score"] is not None:
            df.at[i, "end_rhyme_score"] = ovi["end_rhyme_score"]

        df.at[i, "eval_status"] = "success"

    except Exception as e:

        df.at[i, "reason"] = str(e)
        df.at[i, "eval_status"] = "error"


# ============================================================
# SEMANTIC SIMILARITY
# ============================================================

def clean_marathi(s):
    # Same verse-number cleaning as in training
    return (s.fillna("").astype(str)
            .str.replace(r"॥\s*[०-९0-9]+\s*॥", "॥", regex=True)
            .str.strip())


def clean_english(s):
    return (s.fillna("").astype(str)
            .str.replace(r"\s*[0-9]+\s*$", "", regex=True)
            .str.strip())


pred = clean_marathi(df["model_out"])
ref = clean_marathi(df["marathi_source"])
src = clean_english(df["english"])

semantic_model = SentenceTransformer(SEMANTIC_MODEL)


def encode(texts):
    return semantic_model.encode(
        texts.tolist(),
        batch_size=BATCH_SIZE,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True,
    )


pred_emb = encode(pred)

# Cosine similarity, row by row (embeddings are normalized)
df["sim_reference"] = (pred_emb * encode(ref)).sum(axis=1)
df["sim_english"] = (pred_emb * encode(src)).sum(axis=1)

# A missing reference or source cannot be scored
df.loc[ref == "", "sim_reference"] = float("nan")
df.loc[src == "", "sim_english"] = float("nan")

# Empty predictions score 0
df.loc[pred == "", ["sim_reference", "sim_english"]] = 0.0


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

print(f"OVI COMPLIANCE SCORE   : {ovi_percentage:.2f}%  (dataset filter)")

for name, column in [("OVI V1", "ovi_v1"),
                     ("OVI V2", "ovi_v2")]:
    # Verses that could not be evaluated count as failures
    count = int(df[column].sum())
    percentage = count / total * 100 if total > 0 else 0
    print(f"{name:<23}: {percentage:.2f}% ({count}/{total})")

print("-" * 55)

# Average of sim_english over all rows (empty predictions count as 0)
final_semantic = df["sim_english"].mean()

print(f"FINAL SEMANTIC SCORE   : {final_semantic:.4f}")
print(f"Rows averaged          : {df['sim_english'].count()} of {total}")

print("=" * 55)

print(f"\nEvaluated CSV saved to: {OUTPUT_CSV}")