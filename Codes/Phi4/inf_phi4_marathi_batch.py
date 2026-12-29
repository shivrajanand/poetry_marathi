import unsloth
import torch
import pandas as pd
from transformers import AutoTokenizer, AutoModelForCausalLM
from tqdm import tqdm
from peft import PeftModel
from unsloth.chat_templates import get_chat_template
import os
import sys


# if len(sys.argv) != 5:
#     raise SystemExit(
#         "USAGE:\n"
#         "python inf_phi4_marathi_batch.py "
#         "<input_csv_path> <lora_checkpoint_path> "
#         "<output_csv_path> <n-shot: 0, 1, 3>\n\n"
#         "Examples:\n"
#         "python inf_phi4_marathi_batch.py Data/jnaneshvari-final.csv checkpoint-path Outputs/Phi4-0shot-FT.csv 0\n"
#         "python inf_phi4_marathi_batch.py Data/jnaneshvari-final.csv checkpoint-path Outputs/Phi4-1shot-FT.csv 1\n"
#         "python inf_phi4_marathi_batch.py Data/jnaneshvari-final.csv checkpoint-path Outputs/Phi4-3shot-FT.csv 3"
#     )

INPUT_CSV = sys.argv[1]
LORA_PATH = sys.argv[2]
OUTPUT_CSV = sys.argv[3]

try:
    N_SHOT = int(sys.argv[4])
except ValueError:
    raise SystemExit("n-shot must be an integer.")

if N_SHOT not in [0, 1, 3]:
    raise SystemExit("Allowed n-shot values: 0, 1, 3")

# ============================================================
# CONFIGURATION
# ============================================================

BASE_MODEL = "unsloth/phi-4"

MAX_NEW_TOKENS = 256
SAVE_FREQUENCY = 1
BATCH_SIZE = 12

os.makedirs(os.path.dirname(os.path.abspath(OUTPUT_CSV)), exist_ok=True)

print("Test File:", INPUT_CSV)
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
# LOAD MODEL
# ============================================================

device = "cuda" if torch.cuda.is_available() else "cpu"

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)

tokenizer = get_chat_template(
    tokenizer,
    chat_template="phi-4"
)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

tokenizer.padding_side = "left"

base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
    device_map="auto" if device == "cuda" else None,
)

if LORA_PATH.lower() in ["none", "base", "dummy"]:
    print("Running BASE MODEL inference. Skipping LoRA.")
    model = base_model
else:
    print(f"Loading LoRA checkpoint: {LORA_PATH}")

    model = PeftModel.from_pretrained(
        base_model,
        LORA_PATH,
    )

    model = model.merge_and_unload()

model.eval()

if device == "cpu":
    model.to(device)

print(f"Base model: {BASE_MODEL}")
print(f"LoRA checkpoint: {LORA_PATH}")


# ============================================================
# GENERATION
# ============================================================

def generate_batch(batch_df):

    messages = []

    for _, row in batch_df.iterrows():

        convo = [
            {
                "role": "system",
                "content": SYSTEM_PROMPT
            },
            {
                "role": "user",
                "content": (
                    "Now Generate the Marathi verse in OVI for following.\n"
                    f"{row['english']}\n\n"
                )
            }
        ]

        text = tokenizer.apply_chat_template(
            convo,
            tokenize=False,
            add_generation_prompt=True
        )

        messages.append(text)

    inputs = tokenizer(
        messages,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=1500,
    )

    inputs = inputs.to(model.device)

    with torch.inference_mode():

        outputs = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            use_cache=True,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    preds = []

    input_len = inputs["input_ids"].shape[1]

    for i in range(len(messages)):

        generated = outputs[i][input_len:]

        prediction = tokenizer.decode(
            generated,
            skip_special_tokens=True,
        ).strip()

        preds.append(prediction)

    return preds


# ============================================================
# LOAD TEST DATA / RESUME
# ============================================================

if os.path.exists(OUTPUT_CSV):

    print(f"\nResuming from: {OUTPUT_CSV}")

    df = pd.read_csv(OUTPUT_CSV)

else:

    df = pd.read_csv(INPUT_CSV)
    df = df[df["split"] == "test"].reset_index(drop=True)
    df["model_out"] = ""


df["model_out"] = df["model_out"].astype("object")

size = len(df)

pending_mask = (
    df["model_out"].isna()
    | (df["model_out"].astype(str).str.strip() == "")
)

pending_indices = df.index[pending_mask].tolist()

print(f"\nTotal Samples     = {size}")
print(f"Remaining Samples = {len(pending_indices)}")


# ============================================================
# INFERENCE LOOP
# ============================================================

for start in tqdm(
    range(0, len(pending_indices), BATCH_SIZE)
):

    batch_indices = pending_indices[
        start:start + BATCH_SIZE
    ]

    batch = df.loc[batch_indices]

    preds = generate_batch(batch)

    df.loc[batch_indices, "model_out"] = preds

    if ((start // BATCH_SIZE) + 1) % SAVE_FREQUENCY == 0:
        df.to_csv(OUTPUT_CSV, index=False,)



df.to_csv(OUTPUT_CSV, index=False,)

print("\nInference Completed")
print(f"Output saved to: {OUTPUT_CSV}")
