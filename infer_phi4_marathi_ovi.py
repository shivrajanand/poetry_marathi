import argparse
from pathlib import Path

import torch
import pandas as pd
from datasets import load_dataset
from unsloth import FastLanguageModel
from unsloth.chat_templates import get_chat_template


BASE_DIR = Path(__file__).resolve().parent
# Update this to the directory containing the saved adapter and tokenizer.
MODEL_PATH = BASE_DIR / "Trained_Models/Phi4-14B-Marathi-0shot/final_model"
DATA_FILE_PATH = BASE_DIR / "jnaneshvari_noNull_allOvi.csv"
OUTPUT_CSV = BASE_DIR / "marathi_ovi_test_predictions.csv"
MAX_SEQ_LENGTH = 800
MAX_NEW_TOKENS = 256
SAVE_EVERY = 10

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


def load_model():
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(MODEL_PATH),
        max_seq_length=MAX_SEQ_LENGTH,
        load_in_4bit=True,
    )
    tokenizer = get_chat_template(tokenizer, chat_template="phi-4")
    FastLanguageModel.for_inference(model)
    return model, tokenizer


def generate_ovi(model, tokenizer, meaning):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"Now Generate the Marathi verse in OVI for following.\n{meaning}\n\n",
        },
    ]
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            use_cache=True,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    generated_ids = output_ids[0, inputs["input_ids"].shape[1]:]
    return tokenizer.decode(generated_ids, skip_special_tokens=True).strip()


def main():
    parser = argparse.ArgumentParser(
        description="Generate Marathi Ovi verses for the test split of the training CSV."
    )
    parser.parse_args()

    dataset = load_dataset("csv", data_files=str(DATA_FILE_PATH))["train"]
    test_dataset = dataset.filter(lambda row: row["split"] == "test")
    test_df = test_dataset.to_pandas()
    if "english" not in test_df.columns:
        raise ValueError(f"CSV must contain an 'english' column: {DATA_FILE_PATH}")

    if OUTPUT_CSV.exists():
        results_df = pd.read_csv(OUTPUT_CSV)
        input_meanings = test_df["english"].fillna("").astype(str).reset_index(drop=True)
        saved_meanings = (
            results_df["english"].fillna("").astype(str).reset_index(drop=True)
            if "english" in results_df.columns
            else pd.Series(dtype=str)
        )
        if len(results_df) != len(test_df) or not saved_meanings.equals(input_meanings):
            raise ValueError(
                f"Existing output does not match the test split: {OUTPUT_CSV}"
            )
        if "model_out" not in results_df.columns:
            raise ValueError(f"Existing output is missing the 'model_out' column: {OUTPUT_CSV}")
    else:
        results_df = test_df.copy()
        results_df["model_out"] = ""

    pending_indices = [
        index
        for index, prediction in enumerate(results_df["model_out"])
        if pd.isna(prediction) or not str(prediction).strip()
    ]

    print(f"Test rows: {len(test_df)}")
    print(f"Rows remaining: {len(pending_indices)}")
    if not pending_indices:
        print(f"All test rows already have predictions in {OUTPUT_CSV}")
        return

    model, tokenizer = load_model()
    for completed, index in enumerate(pending_indices, start=1):
        meaning = str(results_df.at[index, "english"])
        results_df.at[index, "model_out"] = generate_ovi(model, tokenizer, meaning)

        if completed % SAVE_EVERY == 0:
            results_df.to_csv(OUTPUT_CSV, index=False)
            print(f"Generated {completed}/{len(pending_indices)} remaining rows")

    results_df.to_csv(OUTPUT_CSV, index=False)
    print(f"Saved predictions to {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
