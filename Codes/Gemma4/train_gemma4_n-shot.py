import unsloth
from unsloth import FastModel
import torch
from datasets import load_dataset
from unsloth.chat_templates import get_chat_template
from trl import SFTConfig, SFTTrainer
from unsloth.chat_templates import train_on_responses_only
import json
from transformers import EarlyStoppingCallback
import random
import sys
import os
os.environ["HF_HUB_OFFLINE"] = "0"
os.environ["TRANSFORMERS_OFFLINE"] = "0"

random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)

N_SHOT = 0  # Change to 0, 1, or 3

if N_SHOT not in [0, 1, 3]:
    raise ValueError("N_SHOT must be 0, 1, or 3")

HYPERPARAMS = {
    "MODEL_NAME": "unsloth/gemma-4-31B-it",
    "MAX_LEN": 1024,
    "LOAD_IN_4BIT": True,
    "BATCH_SIZE": 16,
    "GRAD_ACC": 4,
    "EPOCHS": 5,
    "LR": 2.4e-4,
    "LOG_STEPS": 10,
    "SAVE_STEPS": 100,
    "SAVE_LIMIT": 3,
    "EVAL_STEPS": 100,
    "WEIGHT_DECAY": 0.00465,
    "WARMUP_RATIO": 0.05,
    "MAX_GRAD_NORM": 1.0,
    "LORA_R": 32,
    "LORA_ALPHA": 64,
    "LORA_DROPOUT": 0.1,
    "ES_THRESHOLD": 0.001,
    "ES_PATIENCE": 5,
    "DATA_FILE_PATH": "Data/jnaneshvari-final.csv",
    "OUTPUT_DIR": f"Trained_Models/Gemma4-Marathi-{N_SHOT}shot",
}

print(json.dumps(HYPERPARAMS, indent=4, default=str))

os.makedirs(HYPERPARAMS["OUTPUT_DIR"], exist_ok=True)

model, tokenizer = FastModel.from_pretrained(
    model_name = "unsloth/gemma-4-31B-it",
    dtype = None,
    max_seq_length = HYPERPARAMS["MAX_LEN"], 
    load_in_4bit = HYPERPARAMS["LOAD_IN_4BIT"], 
    full_finetuning = False,
    # device_map = "balanced", # Says it supports multigpu training
)

model = FastModel.get_peft_model(
    model,
    finetune_vision_layers     = False, # Turn off for just text!
    finetune_language_layers   = True,  # Should leave on!
    finetune_attention_modules = True,  # Attention good for GRPO
    finetune_mlp_modules       = True,  # Should leave on always!

    r = HYPERPARAMS["LORA_R"],           # Larger = higher accuracy, but might overfit
    lora_alpha = HYPERPARAMS["LORA_ALPHA"],  # Recommended alpha == r at least
    lora_dropout = HYPERPARAMS["LORA_DROPOUT"],
    bias = "none",
    random_state = 3407,
)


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

print("Prompt Used in Experiment") 
print("-"*50)   
print(SYSTEM_PROMPT)
print("-"*50) 

ds = load_dataset('csv', data_files=HYPERPARAMS["DATA_FILE_PATH"])["train"]

train_ds = ds.filter(lambda x: x["split"] == "train")
val_ds = ds.filter(lambda x: x["split"] == "val")
print(f"Train: {len(train_ds)}")
print(f"Val: {len(val_ds)}")


def format_and_tokenize(batch):
    texts = []

    for english, marathi in zip(
        batch["english"],
        batch["marathi_source"]
    ):
        convo = [
            {
                "role": "system",
                "content": SYSTEM_PROMPT
            },
            {
                "role": "user",
                "content": (
                    f"Now Generate the Marathi verse in OVI "
                    f"for following.\n{english}\n\n"
                )
            },
            {
                "role": "assistant",
                "content": marathi
            },
        ]

        text = tokenizer.apply_chat_template(
            convo,
            tokenize=False,
            add_generation_prompt=False
        )

        text = text.replace("<|channel>thought\n<channel|>", "")
        texts.append(text)

    return {"text": texts}

tokenizer = get_chat_template(tokenizer, chat_template="gemma-4")

train_ds = train_ds.map(format_and_tokenize, batched=True)
val_ds = val_ds.map(format_and_tokenize, batched=True)

print("--------------------------------------------------------------------------------------")
for key in train_ds[0].keys():
    print(key)
    print(train_ds[0][key])
    print()
print("--------------------------------------------------------------------------------------")


trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=train_ds,
    eval_dataset=val_ds,
    dataset_text_field="text",
    max_seq_length=HYPERPARAMS["MAX_LEN"],
    packing=False,
    dataset_num_proc=1,
    callbacks=[EarlyStoppingCallback(early_stopping_patience=HYPERPARAMS["ES_PATIENCE"], early_stopping_threshold = HYPERPARAMS["ES_THRESHOLD"])],
    args=SFTConfig(
        output_dir=HYPERPARAMS["OUTPUT_DIR"],

        per_device_train_batch_size=HYPERPARAMS["BATCH_SIZE"],
        gradient_accumulation_steps=HYPERPARAMS["GRAD_ACC"],
        num_train_epochs=HYPERPARAMS["EPOCHS"],

        learning_rate=HYPERPARAMS["LR"],
        lr_scheduler_type="cosine",
        warmup_ratio=HYPERPARAMS["WARMUP_RATIO"],
        weight_decay=HYPERPARAMS["WEIGHT_DECAY"],
        max_grad_norm=HYPERPARAMS["MAX_GRAD_NORM"],

        logging_steps=HYPERPARAMS["LOG_STEPS"],
        logging_strategy="steps",
        logging_dir=HYPERPARAMS["OUTPUT_DIR"] + "/runs",
        report_to="tensorboard",

        save_steps=HYPERPARAMS["SAVE_STEPS"],
        save_total_limit=HYPERPARAMS["SAVE_LIMIT"],

        eval_strategy="steps",
        eval_steps=HYPERPARAMS["EVAL_STEPS"],


        fp16=False,
        bf16=True,

        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        
        # max_steps=30,
        optim="adamw_8bit",
        seed=3407,
    ),
)

trainer = train_on_responses_only(
    trainer,
    instruction_part = "<|turn>user\n",
    response_part = "<|turn>model\n",
)

trainer.train()

trainer.save_model(HYPERPARAMS["OUTPUT_DIR"] + "/final_model")
tokenizer.save_pretrained(HYPERPARAMS["OUTPUT_DIR"] + "/final_model")

print("BEST MODEL STATS")
print(trainer.state.best_model_checkpoint)
print(trainer.state.best_metric)

essential_config = {
    "N_SHOT": N_SHOT,
    "HYPER-PARAMETERS": HYPERPARAMS,
    "TRAIN_DATASET_LEN": len(train_ds),
    "VAL_DATASET_LEN": len(val_ds),
    "best_model": {"best_model_checkpoint": trainer.state.best_model_checkpoint,
    "best_model_metric": trainer.state.best_metric}
}

with open(HYPERPARAMS["OUTPUT_DIR"]+"/essential_config.json", "w", encoding="utf-8") as f:
    json.dump(essential_config, f, indent=4, default=str)