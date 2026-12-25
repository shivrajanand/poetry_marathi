
import sys
import os

if len(sys.argv) != 5:
    raise SystemExit(
        "USAGE:\n"
        "python inf_qwen38_marathi_batch.py "
        "<LORA_PATH> <DATA_FILE_PATH> <OUTPUT_CSV> <N_SHOT: 0,1,3>"
    )

LORA_PATH = sys.argv[1]
DATA_FILE_PATH = sys.argv[2]
OUTPUT_CSV = sys.argv[3]

try:
    N_SHOT = int(sys.argv[4])
except ValueError:
    raise SystemExit("N_SHOT must be an integer.")

if N_SHOT not in [0, 1, 3]:
    raise SystemExit("Allowed N_SHOT values: 0, 1, 3")


import unsloth
from unsloth import FastLanguageModel
import torch
import pandas as pd
from tqdm import tqdm


# ============================================================
# CONFIGURATION
# ============================================================

BASE_MODEL = "unsloth/Qwen3.8-27B"

SPLIT = "test"
MAX_LEN = 1500
BATCH_SIZE = 8
MAX_NEW_TOKENS = 256
SAVE_FREQUENCY = 1

os.makedirs(
    os.path.dirname(os.path.abspath(OUTPUT_CSV)),
    exist_ok=True
)

print("Base Model:", BASE_MODEL)
print("LoRA Path:", LORA_PATH)
print("Dataset:", DATA_FILE_PATH)
print("N-shot:", N_SHOT)


# ============================================================
# SYSTEM PROMPT
# MUST MATCH TRAINING SCRIPT EXACTLY
# ============================================================

EXAMPLES = [
"""Example 1
Input: O God! Thou art Ganesha, the illuminator of all intelligence. The servant of Nivritti says, Attend to my story.
Output:
देवा तूंचि गणेशु।
सकलार्थमतिप्रकाशु।
म्हणे निवृत्तिदासु।
अवधारिजो जी॥""",

"""Example 2
Input: See how my body trembles, my mouth is parched, and weakness overtakes my limbs.
Output:
देखे देह कांपत।
तोंड असे कोरडें होत।
विकळता उपजत।
गात्रांसीही॥""",

"""Example 3
Input: Then Sanjaya said to the King, Listen, O King! Arjuna, being overcome with grief, began to weep.
Output:
मग संजयो म्हणे रायातें।
आईके तो पार्थु तेथें।
शोकाकुल रुदनातें।
करितु असे॥"""
]


BASE_SYSTEM_PROMPT = """Objective:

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


SYSTEM_PROMPT = BASE_SYSTEM_PROMPT

if N_SHOT > 0:
    SYSTEM_PROMPT += "\n\n" + "\n\n".join(EXAMPLES[:N_SHOT])


print("\nPrompt Configuration")
print("=" * 60)
print(SYSTEM_PROMPT)
print("=" * 60)


# ============================================================
# LOAD MODEL + LORA
# ============================================================

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=BASE_MODEL,
    max_seq_length=MAX_LEN,
    load_in_4bit=True,
    full_finetuning=False,
)

model = FastLanguageModel.get_peft_model(
    model,
    r=64,
    lora_alpha=128,
    lora_dropout=0.05,
    bias="none",
    use_gradient_checkpointing="unsloth",
    random_state=3407,
    finetune_vision_layers=False,
    finetune_language_layers=True,
    finetune_attention_modules=True,
    finetune_mlp_modules=True,
)

# Load trained adapter
from peft import PeftModel

model = PeftModel.from_pretrained(
    model,
    LORA_PATH,
)

# Merge adapter
model = model.merge_and_unload()

FastLanguageModel.for_inference(model)

tok = getattr(tokenizer, "tokenizer", tokenizer)

tok.padding_side = "left"

if tok.pad_token is None:
    tok.pad_token = tok.eos_token


# ============================================================
# PROMPT CONSTRUCTION
# ============================================================

def build_prompt(english):

    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT
        },
        {
            "role": "user",
            "content": (
                "Now Generate the Marathi verse in OVI for following.\n"
                f"{english}\n\n"
            )
        },
    ]

    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
        preserve_thinking=False,
    )

    return text.replace("<think>\n\n</think>\n\n", "")


# ============================================================
# LOAD TEST DATA / RESUME
# ============================================================

if os.path.exists(OUTPUT_CSV):

    print(f"\nResuming from {OUTPUT_CSV}")

    df = pd.read_csv(OUTPUT_CSV)

else:

    df = pd.read_csv(DATA_FILE_PATH)

    df = df[df["split"] == SPLIT].copy().reset_index(drop=True)

    df["model_out"] = ""


# Ensure output contains only test split
df = df[df["split"] == SPLIT].copy().reset_index(drop=True)

if "model_out" not in df.columns:
    df["model_out"] = ""

df["model_out"] = df["model_out"].astype("object")

pending_mask = (
    df["model_out"].isna()
    | (df["model_out"].astype(str).str.strip() == "")
)

pending_indices = df.index[pending_mask].tolist()

size = len(df)

print(f"\nTotal Samples     = {size}")
print(f"Already Completed = {size - len(pending_indices)}")
print(f"Remaining Samples = {len(pending_indices)}")


# ============================================================
# GENERATION
# ============================================================

for step, start in enumerate(
    tqdm(range(0, len(pending_indices), BATCH_SIZE)),
    start=1
):

    batch_idx = pending_indices[
        start:start + BATCH_SIZE
    ]

    prompts = [
        build_prompt(df.at[idx, "english"])
        for idx in batch_idx
    ]

    enc = tok(
        prompts,
        return_tensors="pt",
        padding=True,
        add_special_tokens=False,
        truncation=True,
        max_length=MAX_LEN,
    ).to(model.device)

    with torch.inference_mode():

        out = model.generate(
            **enc,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            use_cache=True,
            pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id,
        )

    new_tokens = out[:, enc["input_ids"].shape[1]:]

    batch_predictions = [
        p.strip()
        for p in tok.batch_decode(
            new_tokens,
            skip_special_tokens=True
        )
    ]

    df.loc[batch_idx, "model_out"] = batch_predictions

    if step % SAVE_FREQUENCY == 0:

        df.to_csv(
            OUTPUT_CSV,
            index=False,
            encoding="utf-8-sig"
        )


# ============================================================
# FINAL SAVE
# ============================================================

df.to_csv(
    OUTPUT_CSV,
    index=False,
    encoding="utf-8-sig"
)

print(f"\nSaved output to {OUTPUT_CSV}")
print(
    f"Completed: "
    f"{df['model_out'].notna().sum()}/{len(df)}"
)
