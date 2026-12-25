import pandas as pd
from transformers import AutoTokenizer

# ======================================================
# Hyperparameters
# ======================================================
MODEL_NAME = "unsloth/gemma-4-31B-it"
CSV_FILE = "Data/jnaneshvari-final.csv"
TEXT_COLUMNS = ['marathi_source',"english"]  #Uncomment this for training
# TEXT_COLUMNS = ['sa'] #Uncomment this for infernece  
SPLIT = "train"            

SYSTEM_PROMPT = """Objective:

Generate a Marathi verse in Ovi (ओवी) meter based on a given English meaning or theme while strictly following the metrical and rhyme rules.

Rules:

Verse Structure:

The verse must contain exactly 4 padas (lines/quarters).
Padas 1, 2, and 3 are of similar length (roughly 6–10 syllables each).
Pada 4 is noticeably shorter than the first three (roughly 3–6 syllables) -- it is the closing phrase.

Rhyme Scheme:

The last word of padas 1, 2, and 3 must rhyme with one another (A-A-A).
The last word of pada 4 must NOT rhyme with the first three (B).
This A-A-A-B pattern is the defining feature of Ovi.

Rhyme Quality -- antya-prāsa (अंत्यप्रास):

Rhyme is judged on the final consonant-vowel unit of the last word in each pada.

   a. Identical endings are ideal -- e.g., all three A-padas end in -द्या, -णें, or -शु.

   b. Long and short vowel counterparts count as the same rhyme:
      अ ≈ आ,  इ ≈ ई,  उ ≈ ऊ,  ए ≈ ऐ,  ओ ≈ औ

   c. Letters from the same place of articulation (sthāna) are valid near-rhymes:
      Sibilants:  स ≈ श ≈ ष   (e.g., -दासु rhymes with -प्रकाशु)
      Palatals:   च ≈ ज ≈ य
      Dentals:    त ≈ द ≈ न ≈ स
      Labials:    प ≈ ब ≈ म ≈ व
      Nasals:     ण ≈ न ≈ म   (anunāsika equivalence)

   d. Shared final consonant is acceptable even if the preceding vowel differs --
      e.g., -यव, -भाव, and -ठेव all end in व and form a valid A-A-A set.

Language:

The generated verse must be entirely in Marathi, in Devanagari script.
Use vocabulary appropriate to classical Marathi (Sant-sahitya register).
Do NOT include English words, transliteration, labels, or explanations.

Output Format:

Output exactly 4 lines, one pada per line. Nothing else."""

# ======================================================
# Load data
# ======================================================
df = pd.read_csv(CSV_FILE)

if SPLIT is not None:
    df = df[df["split"] == SPLIT].copy()

# ======================================================
# Load tokenizer
# ======================================================
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

# ======================================================
# Concatenate columns and compute token counts
# ======================================================
text = (
    SYSTEM_PROMPT + " " +
    df[TEXT_COLUMNS]
    .fillna("")
    .astype(str)
    .agg(" ".join, axis=1)
)

token_counts = text.apply(
    lambda x: len(tokenizer.encode(x, add_special_tokens=False))
)

# ======================================================
# Statistics
# ======================================================
stats = {
    "Samples": len(token_counts),
    "Min": int(token_counts.min()),
    "Median": int(token_counts.median()),
    "Mean": round(token_counts.mean(), 2),
    "90p": int(token_counts.quantile(0.90)),
    "95p": int(token_counts.quantile(0.95)),
    "99p": int(token_counts.quantile(0.99)),
    "Max": int(token_counts.max()),
}

# ======================================================
# Statistics as a one-row table
# ======================================================
summary_df = pd.DataFrame([{
    "Model": MODEL_NAME,
    "Dataset": CSV_FILE,
    "Split": SPLIT if SPLIT else "All",
    "Columns": ", ".join(TEXT_COLUMNS),
    "Samples": len(token_counts),
    "Min": int(token_counts.min()),
    "Median": int(token_counts.median()),
    "Mean": round(token_counts.mean(), 2),
    "90p": int(token_counts.quantile(0.90)),
    "95p": int(token_counts.quantile(0.95)),
    "99p": int(token_counts.quantile(0.99)),
    "Max": int(token_counts.max()),
}])

print(summary_df.to_markdown(index=False))